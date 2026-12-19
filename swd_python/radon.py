"""Compute linear Radon dispersion spectra from common-shot gathers."""

import torch
import numpy as np


def _extract_traces_right(seismogram, ishot, m, M, offset_max, ng):
    """Select right-side traces in order of increasing source distance.

    Return the gather, offsets in receiver intervals and trace count. An empty selection
    returns two None values and a count of zero.
    """
    # Clip the far end of the window to the receiver array.
    nend_1based = m + offset_max - 1 + M * ishot + 1
    if nend_1based > ng:
        nend_1based = ng

    start_0based = M * ishot + m

    # Use the last one-based receiver number as the exclusive slice stop.
    if start_0based >= nend_1based:
        return None, None, 0

    uxt = seismogram[:, start_0based:nend_1based]
    offset = nend_1based - start_0based
    x = (m + np.linspace(0, offset - 1, offset))

    return uxt, x, offset


def _extract_traces_left(seismogram, ishot, m, M, offset_max, ng):
    """Select left-side traces in order of increasing source distance.

    Return the gather, offsets in receiver intervals and trace count. An empty selection
    returns two None values and a count of zero.
    """
    nend_1based = M * ishot + 1 - offset_max - m
    if nend_1based < 1:
        nend_1based = 0

    end_1based = M * ishot + 1 - m

    # Convert the receiver limits to a half-open array slice.
    start_0based = nend_1based
    end_0based_exclusive = end_1based

    if start_0based >= end_0based_exclusive:
        return None, None, 0

    # Reverse the traces so offsets increase on both sides of the shot.
    if isinstance(seismogram, torch.Tensor):
        uxt = torch.flip(seismogram[:, start_0based:end_0based_exclusive], dims=[1])
    else:
        uxt = np.fliplr(seismogram[:, start_0based:end_0based_exclusive])

    offset = end_0based_exclusive - start_0based
    x = (m + np.linspace(0, offset - 1, offset))

    return uxt, x, offset


def _radon_transform_core(uxt, x, df, dt, np_vel, vmin, vmax, fmin, fmax, ds):
    """Stack phase-shifted trace spectra over a trial velocity grid.

    Transform the time axis and stack the selected frequency bins. Return the
    peak-normalized spectrum and the raw magnitude, both with velocity rows and
    frequency columns.
    """
    offset = uxt.shape[1]

    ccn = int(1.0 / df / dt)

    # Transform each trace along the time axis.
    if isinstance(uxt, torch.Tensor):
        d = torch.fft.fft(uxt, n=ccn, dim=0)  # (ccn, offset)
    else:
        d = np.fft.fft(uxt, ccn, axis=0)  # (ccn, offset)

    # Keep both endpoints of the one-based frequency range.
    lf = int(round(fmin / df)) + 1   # 1-based
    nf = int(round(fmax / df)) + 1   # 1-based

    # Sample horizontal slowness on the velocity grid.
    if isinstance(uxt, torch.Tensor):
        vel_range = torch.linspace(vmin, vmax, np_vel, dtype=uxt.dtype, device=uxt.device)
        pp = 1.0 / vel_range  # (np_vel,)
        x_real = torch.tensor(x * ds, dtype=uxt.dtype, device=uxt.device)  # (offset,)
    else:
        vel_range = np.linspace(vmin, vmax, np_vel)
        pp = 1.0 / vel_range  # (np_vel,)
        x_real = x * ds  # (offset,)

    # Prepare the phase shifts for one frequency increment.
    if isinstance(uxt, torch.Tensor):
        ll0 = 1j * 2 * np.pi * df * pp.unsqueeze(1) * x_real.unsqueeze(0)
    else:
        ll0 = 1j * 2 * np.pi * df * np.outer(pp, x_real)

    # Process the selected frequencies as a batch.
    if isinstance(uxt, torch.Tensor):
        d_slice = d[lf - 1:nf, :]  # (npair, offset)

        # Broadcast the frequency indices over velocities and traces.
        freq_idx = torch.arange(lf - 1, nf, dtype=uxt.dtype, device=uxt.device)
        freq_idx = freq_idx.reshape(-1, 1, 1)  # (npair, 1, 1)

        L_batch = torch.exp(ll0.unsqueeze(0) * freq_idx)  # (npair, np_vel, offset)

        # Stack over traces and put velocity on the first axis.
        mm = torch.bmm(L_batch, d_slice.unsqueeze(-1)).squeeze(-1)  # (npair, np_vel)
        mm = mm.T  # (np_vel, npair)
    else:
        d_slice = d[lf - 1:nf, :]  # (npair, offset)
        freq_idx = np.arange(lf - 1, nf).reshape(-1, 1, 1)  # (npair, 1, 1)
        L_batch = np.exp(ll0[np.newaxis, :, :] * freq_idx)  # (npair, np_vel, offset)
        mm = np.einsum('pij,pj->ip', L_batch, d_slice)  # (np_vel, npair)

    if isinstance(uxt, torch.Tensor):
        ml = (mm.real ** 2 + mm.imag ** 2).sqrt()
    else:
        ml = np.abs(mm)

    # Normalize columns independently without modifying the raw magnitudes.
    if isinstance(uxt, torch.Tensor):
        col_maxes = ml.max(dim=0)[0].clamp(min=1e-12)  # (npair,)
        ml_norm = ml / col_maxes.unsqueeze(0)            # (np_vel, npair)
    else:
        col_maxes = ml.max(axis=0)
        col_maxes = np.maximum(col_maxes, 1e-12)
        ml_norm = ml / col_maxes[np.newaxis, :]

    return ml_norm, ml


def compute_dispersion_spectrum(seismogram, ishot, df, dt, np_vel, vmin, vmax,
                                fmin, fmax, ng, ds, offset_max, m, M, side='right'):
    """Compute a differentiable dispersion spectrum for one side of a shot.

    The input tensor has time rows and receiver columns. Use a zero-based shot index
    ishot and choose 'left' or 'right' for side. Specify shot spacing M and minimum
    offset m in receiver intervals. The window contains at most offset_max traces from
    the ng receivers.

    Specify receiver spacing ds in metres, dt in seconds and df, fmin and fmax in hertz.
    The velocity grid spans vmin to vmax in metres per second with np_vel samples.

    Return normalized and raw spectra plus window metadata. The valid flag indicates
    whether the window contains usable traces.
    """
    if side == 'right':
        uxt, x, offset = _extract_traces_right(
            seismogram, ishot, m, M, offset_max, ng)
    else:
        uxt, x, offset = _extract_traces_left(
            seismogram, ishot, m, M, offset_max, ng)

    if uxt is None:
        npair = nf - lf + 1 if 'nf' in dir() else int(round((fmax - fmin) / df)) + 1
        ml_norm = torch.zeros(np_vel, npair, device=seismogram.device)
        ml_raw = torch.zeros(np_vel, npair, device=seismogram.device)
        info = {'valid': False}
        return ml_norm, ml_raw, info

    ml_norm, ml_raw = _radon_transform_core(
        uxt, x, df, dt, np_vel, vmin, vmax, fmin, fmax, ds)

    info = {
        'valid': True,
        'offset': offset,
        'side': side,
    }

    return ml_norm, ml_raw, info


def compute_dispersion_spectrum_numpy(seismogram, ishot, df, dt, np_vel, vmin, vmax,
                                      fmin, fmax, ng, ds, offset_max, m, M, side='right'):
    """Compute a one-sided dispersion spectrum from a NumPy gather.

    Return the peak-normalized spectrum and the number of selected traces.
    """
    if side == 'right':
        uxt, x, offset = _extract_traces_right(
            seismogram, ishot, m, M, offset_max, ng)
    else:
        uxt, x, offset = _extract_traces_left(
            seismogram, ishot, m, M, offset_max, ng)

    if uxt is None:
        npair = int(round((fmax - fmin) / df)) + 1
        return np.zeros((np_vel, npair)), 0

    ml_norm, ml_raw = _radon_transform_core(
        uxt, x, df, dt, np_vel, vmin, vmax, fmin, fmax, ds)

    data_len = offset
    return ml_norm, data_len

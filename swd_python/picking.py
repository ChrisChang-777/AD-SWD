"""Pick dispersion curves from spectra with velocity rows and frequency columns.

Softmax, power-weighted and Gaussian picking support automatic differentiation. FDC and
column maxima provide discrete picks for observed data.
"""

import torch
import numpy as np
from scipy.signal import find_peaks


def softmax_dispersion_pick(ml, vmin, SoftArgNorm=1e4, space_M=None):
    """Pick a differentiable dispersion curve with softmax weights.

    This picker follows the softmax procedure in the MATLAB routine ADWDgrad_1.m. It
    compresses the spectral dynamic range before weighting the velocity rows. Larger
    SoftArgNorm values concentrate the weights near the peak.

    By default, space_M holds one-based row coordinates. The picker adds vmin as an
    offset. Return one pick per frequency and a weight tensor with the same shape as ml.
    """
    np_vel, npair = ml.shape

    if space_M is None:
        # Use one-based row coordinates by default.
        space_M = torch.linspace(1, np_vel, np_vel, device=ml.device).unsqueeze(1).expand(-1, npair)

    # Compress the dynamic range before applying softmax.
    ml_pow = torch.pow(ml.clamp(min=1e-30), 1.0 / 40.0)

    ml_N = torch.nn.functional.softmax(ml_pow * SoftArgNorm, dim=0)

    cr_pre = torch.sum(space_M * ml_N, dim=0) + vmin

    return cr_pre, ml_N


def lppower_dispersion_pick(ml, vmin, p=20, vel=None, contrast_c=5.0):
    """Estimate phase velocities by power-weighted picking.

    Normalize each frequency column by its peak. Set contrast_c to one to disable
    contrast stretching. Larger values of p concentrate the weights near the strongest
    peak.

    Supply velocity samples in vel or use unit spacing starting at vmin. Return the
    picked curve and the normalized weights.
    """
    np_vel, npair = ml.shape

    if vel is None:
        vel = torch.linspace(vmin, vmin + np_vel - 1, np_vel,
                             device=ml.device, dtype=ml.dtype)

    # Normalize each frequency independently.
    ml_clamped = ml.clamp(min=1e-30)
    ml_max = ml_clamped.max(dim=0, keepdim=True)[0]  # (1, npair)
    ml_norm = ml_clamped / ml_max.clamp(min=1e-30)

    # Reduce the shoulders of a peak while preserving its maximum.
    if contrast_c != 1.0:
        ml_stretched = ml_norm / (contrast_c - (contrast_c - 1.0) * ml_norm)
    else:
        ml_stretched = ml_norm

    ml_pow = torch.pow(ml_stretched, p)

    sum_pow = ml_pow.sum(dim=0, keepdim=True).clamp(min=1e-30)
    weights = ml_pow / sum_pow

    cr_pre = (vel.unsqueeze(1) * weights).sum(dim=0)

    return cr_pre, weights


def gaussian_dispersion_pick(ml, vmin, half_window=10, vel=None):
    """Estimate phase velocities with a Gaussian window around each spectral peak.

    The window follows a differentiable estimate of the peak position. Set half_window
    in velocity bins. Supply velocity samples in vel or use unit spacing starting at
    vmin. Return the picked curve and the normalized weights.
    """
    np_vel, npair = ml.shape

    if vel is None:
        vel = torch.linspace(vmin, vmin + np_vel - 1, np_vel,
                             device=ml.device, dtype=ml.dtype)

    # Estimate the peak position without a discrete index selection.
    ml_pow = torch.pow(ml.clamp(min=1e-30), 10.0)
    peak_weights = torch.nn.functional.softmax(ml_pow * 100, dim=0)  # (np_vel, npair)

    idx_peak = (torch.arange(np_vel, device=ml.device, dtype=ml.dtype).unsqueeze(1)
                * peak_weights).sum(dim=0)  # (npair,)

    # Center the Gaussian window on the continuous peak position.
    idx_all = torch.arange(np_vel, device=ml.device, dtype=ml.dtype).unsqueeze(1)  # (np_vel, 1)
    sigma = half_window / 2.0
    gaussian_mask = torch.exp(-0.5 * ((idx_all - idx_peak.unsqueeze(0)) / sigma) ** 2)  # (np_vel, npair)

    # Weight the spectrum within the window.
    ml_masked = ml * gaussian_mask  # (np_vel, npair)
    sum_E = ml_masked.sum(dim=0, keepdim=True).clamp(min=1e-30)  # (1, npair)
    weights = ml_masked / sum_E  # (np_vel, npair)

    cr_pre = (vel.unsqueeze(1) * weights).sum(dim=0)  # (npair,)

    return cr_pre, weights


def compute_swd_loss(ml_pred, cr_obs, vmin, method='softmax', **kwargs):
    """Return the mean squared curve misfit and the predicted dispersion curve.

    Choose 'softmax', 'lppower' or 'gaussian'. Extra keyword arguments pass to the
    selected picker.
    """
    if method == 'softmax':
        SoftArgNorm = kwargs.get('SoftArgNorm', 1e4)
        space_M = kwargs.get('space_M', None)
        cr_pred, _ = softmax_dispersion_pick(ml_pred, vmin, SoftArgNorm, space_M)
    elif method == 'lppower':
        p = kwargs.get('p', 20)
        vel = kwargs.get('vel', None)
        contrast_c = kwargs.get('contrast_c', 5.0)
        cr_pred, _ = lppower_dispersion_pick(ml_pred, vmin, p, vel, contrast_c)
    elif method == 'gaussian':
        half_window = kwargs.get('half_window', 10)
        vel = kwargs.get('vel', None)
        cr_pred, _ = gaussian_dispersion_pick(ml_pred, vmin, half_window, vel)
    else:
        raise ValueError(f"Unknown picking method: {method}; use 'softmax', 'lppower' or 'gaussian'")

    diff = cr_pred - cr_obs
    loss = torch.mean(diff ** 2)

    return loss, cr_pred


def fdc_pick(ml, ini=10, fg=2, lfg=4):
    """Track a dispersion ridge in both directions from a seed frequency.

    Start at the strongest peak in the one-based frequency column ini. Use nearby minima
    to bound the search. The parameters fg and lfg limit growth of the search interval
    toward higher and lower frequencies, respectively.

    Interpolate across rejected picks and return rounded, one-based velocity row
    indices.
    """
    a, b = ml.shape

    # Store velocity rows as one-based indices throughout ridge tracking.
    idx = np.zeros(b, dtype=int)       # Picked row
    dvmax = np.zeros(b, dtype=int)     # Upper search bound
    dvmin = np.zeros(b, dtype=int)     # Lower search bound
    qujian = np.full(b, np.nan)        # Search interval width
    chazhi = np.ones(b)                # Flag accepted picks for interpolation

    # Seed the ridge at the strongest peak in the starting column.
    idx[ini - 1] = np.argmax(ml[:, ini - 1]) + 1

    # Track toward lower frequencies.
    for i in range(ini - 1, 0, -1):
        i0 = i - 1  # 0-based
        i1 = i
        i1_0 = i    # Right neighbor in array coordinates

        if idx[i1_0] == a:
            idx[i0] = a
            dvmax[i0] = dvmax[i1_0]
            dvmin[i0] = dvmin[i1_0]
        else:
            # Find the nearest minimum on the higher-velocity side.
            if idx[i1_0] > a - 3:
                dvmax[i0] = a
            else:
                seg = -ml[idx[i1_0] - 1:a, i0]
                peaks, _ = find_peaks(seg)
                if len(peaks) == 0:
                    dvmax[i0] = a
                else:
                    dvmax[i0] = idx[i1_0] + min(peaks)

            # Find the nearest minimum on the lower-velocity side.
            if idx[i1_0] < 3:
                dvmin[i0] = 1
            else:
                seg = -ml[0:idx[i1_0], i0]
                peaks, _ = find_peaks(seg)
                if len(peaks) == 0:
                    dvmin[i0] = 1
                else:
                    dvmin[i0] = max(peaks) + 1

            qujian[i0] = dvmax[i0] - dvmin[i0]

            # Reject abrupt widening of the search interval.
            if not np.isnan(qujian[i1_0]) and qujian[i0] > lfg * qujian[i1_0]:
                idx[i0] = idx[i1_0]
                chazhi[i0] = 0
                dvmax[i0] = dvmax[i1_0]
                dvmin[i0] = dvmin[i1_0]
                qujian[i0] = dvmax[i0] - dvmin[i0]
            else:
                seg = ml[dvmin[i0] - 1:dvmax[i0], i0]
                id_max = np.argmax(seg)  # 0-based
                idx[i0] = dvmin[i0] + id_max  # 1-based

    # Track toward higher frequencies.
    for i in range(ini + 1, b + 1):
        i0 = i - 1  # 0-based
        i_prev_0 = i - 2

        if idx[i_prev_0] > a - 3:
            dvmax[i0] = a
        else:
            seg = -ml[idx[i_prev_0] - 1:a, i0]
            peaks, _ = find_peaks(seg)
            if len(peaks) == 0:
                dvmax[i0] = a
            else:
                dvmax[i0] = idx[i_prev_0] + min(peaks)

        if idx[i_prev_0] < 3:
            dvmin[i0] = 1
        else:
            seg = -ml[0:idx[i_prev_0], i0]
            peaks, _ = find_peaks(seg)
            if len(peaks) == 0:
                dvmin[i0] = 1
            else:
                dvmin[i0] = max(peaks) + 1

        qujian[i0] = dvmax[i0] - dvmin[i0]

        # Apply the interval test in the opposite direction.
        if not np.isnan(qujian[i_prev_0]) and qujian[i0] > fg * qujian[i_prev_0]:
            idx[i0] = idx[i_prev_0]
            chazhi[i0] = 0
            dvmax[i0] = dvmax[i_prev_0]
            dvmin[i0] = dvmin[i_prev_0]
            qujian[i0] = dvmax[i0] - dvmin[i0]
        else:
            seg = ml[dvmin[i0] - 1:dvmax[i0], i0]
            id_max = np.argmax(seg)
            idx[i0] = dvmin[i0] + id_max

    # Fill gaps between accepted picks.
    que = np.where(chazhi == 1)[0]  # 0-based
    if len(que) > 1:
        idxc = np.interp(np.arange(b), que, idx[que].astype(float))
        cr_0 = np.round(idxc).astype(int)
    else:
        cr_0 = idx

    # Keep interpolated rows inside the velocity grid.
    cr_0 = np.clip(cr_0, 1, a)

    return cr_0


def argmax_pick(ml, vmin):
    """Return the first maximum in each column as a one-based row index offset by vmin."""
    p_max = np.argmax(ml, axis=0) + 1
    cr_0 = p_max + vmin
    return cr_0


def lh_disp_pick(ml, vmin, cr_0_init, method=1, ini=10):
    """Return the mean squared misfit to the reference curve and the picked curve.

    Method 1 tracks the ridge with FDC. Other values select each column's maximum
    independently.
    """
    if method == 1:
        idx = fdc_pick(ml, ini, 2, 4)
        cr_pre = idx + vmin
    else:
        cr_pre = argmax_pick(ml, vmin)

    res = np.mean((cr_pre - cr_0_init) ** 2)
    return res, cr_pre

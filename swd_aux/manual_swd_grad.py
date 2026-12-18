"""Traditional SWD (hand-derived gradient) vs autograd SWD gradient comparison.

The math mirrors SWD-master (Zhang et al. 2026, `core/ADWDgrad_1.m` and its
forward `RTrADx.m`):
  forward (per shot, right-side gather):
    d   = fft(uxt, ccn)                     # (ccn = 1/df/dt, noff)
    mm[:,j] = exp(ll0*(lf-1+j)) @ d[:, j]   # ll0 = 1i*2*pi*df*(pp*x), pp = 1/vel
    ml  = |mm|                              # amplitudes (np_vel, npair)
  misfit J = sum_i (kappa_i - kappa_obs_i)^2, dJ/dkappa_i = 2*(kappa_i-kappa_obs_i)
  manual backward (SoftMax, hand-coded chain of ADWDgrad_1.m):
    dkappa/dx = beta*w*(space_M - kappa_raw);  dx/dn = (1/40)*n^(1/40-1)
    dJ/dmm = (mm/|ml|) * dJ/dml (complex phase factor)
    adjoint Radon: grad_d[o,j] = sum_v exp(-ll0[v,o]*k_j) * dJ/dmm[v,j]
    -> real(ifft) projected back to the trace gather
  manual backward (Lp-Power): analytic chain for
    n = clamp(ml)/colmax; s = n/(c-(c-1)n); pw = s^p; w = pw/sum(pw); kappa = sum vel*w
    (including the discrete argmax contribution from the per-frequency max)

The autograd reference uses the identical forward (and reuses deepwave's native
adjoint-state CUDA backward for the elastic propagator); the hand-coded chain below
covers only the post-propagation stages (Radon adjoint + pick derivatives + misfit).
"""
import numpy as np
import torch

_INT_POW32 = 1.0 / 40.0


def _trace_cols_right(ishot, m, M, offset_max, ng):
    """Right-side gather columns (0-based), consistent with
    swd_python.radon._extract_traces_right."""
    start_0based = M * ishot + m
    nend_1based = m + offset_max - 1 + M * ishot + 1
    if nend_1based > ng:
        nend_1based = ng
    cols = np.arange(start_0based, nend_1based)
    offset_count = len(cols)
    x_rel = m + np.linspace(0, offset_count - 1, offset_count)
    return cols, offset_count, np.asarray(x_rel)


def manual_swd_input_gradient(seismo, cr_obs, pick='softmax', vmin=500, vmax=1440,
                              df=0.1, dt=1.0/2666.7, fmin=10.0, fmax=80.0,
                              ng=None, ds=2.0, offset_max=60, m=0, M=3, ishot=0,
                              side='right', p=50.0, SoftArgNorm=1e4, contrast_c=5.0,
                              dtype=torch.float32, ml_raw=None):
    """Traditional SWD hand-coded gradient: one call computes dJ/dseismo (no autograd).

    seismo: (nt, ng) torch.Tensor; cr_obs: (npair,) torch.Tensor observed phase velocity.
    Returns (dJ/dseismo, info dict). If `ml_raw` (the amplitudes from the same
    forward used by autograd) is provided, it is reused so that both paths share
    one forward exactly.
    """
    assert side == 'right', 'This implementation targets the right-side gather (ADWDgrad_1 path).'
    device = seismo.device
    nt, ng_in = seismo.shape
    ng = ng_in if ng is None else ng
    np_vel = vmax - vmin + 1
    npair = len(np.arange(fmin, fmax + df / 2, df))
    lf0 = int(round(fmin / df))
    nf1 = int(round(fmax / df)) + 1
    ccn = int(1.0 / df / dt)

    cols, offset_count, x_rel = _trace_cols_right(ishot, m, M, offset_max, ng)
    if offset_count < 3:
        return None, {'valid': False}

    x_real = torch.tensor(x_rel * ds, device=device, dtype=dtype)
    vel_range = torch.linspace(vmin, vmax, np_vel, device=device, dtype=dtype)
    pp = 1.0 / vel_range
    ll0 = 1j * 2 * np.pi * df * pp.unsqueeze(1) * x_real.unsqueeze(0)
    k = torch.arange(lf0, nf1, device=device, dtype=dtype)
    space_M = torch.linspace(1, np_vel, np_vel, device=device, dtype=dtype).unsqueeze(1)
    vel_vec = torch.linspace(vmin, vmin + np_vel - 1, np_vel, device=device, dtype=dtype)
    L = torch.exp(ll0.unsqueeze(-1) * k.view(1, 1, -1))                     # (np_vel, noff, npair)

    with torch.no_grad():
        # ---- forward (fall back to a self-computed Radon spectrum if ml_raw absent) ----
        if ml_raw is None:
            d = torch.fft.fft(seismo[:, cols], n=ccn, dim=0).to(L.dtype)
            d_slice = d[lf0:nf1, :]
            mm = torch.einsum('von,no->vn', L, d_slice)
            ml = (mm.real ** 2 + mm.imag ** 2).sqrt()
        else:
            ml = ml_raw.to(device=seismo.device, dtype=dtype).detach()
        # complex mm rebuilt with the exact autograd-forward operations (needed for mm/|mm|)
        d = torch.fft.fft(seismo[:, cols], n=ccn, dim=0).to(L.dtype)
        d_slice = d[lf0:nf1, :]
        mm = torch.einsum('von,no->vn', L, d_slice)

        # ---- forward pick (identical to picking.py) ----
        if pick == 'softmax':
            n = ml.clamp(min=1e-30)
            x = torch.pow(n, _INT_POW32)
            w = torch.softmax(x * SoftArgNorm, dim=0)
            kappa_raw = torch.sum(space_M * w, dim=0)
            cr_pre = kappa_raw + vmin
            r = cr_pre - cr_obs
            grad_out = 2.0 * r
            dJ_dx = grad_out.unsqueeze(0) * SoftArgNorm * w * (space_M - kappa_raw.unsqueeze(0))
            dJ_dml = dJ_dx * (_INT_POW32 * torch.pow(n, _INT_POW32 - 1.0))
        elif pick == 'power':
            col_max = ml.max(dim=0)[0].clamp(min=1e-30)
            n = ml.clamp(min=1e-30) / col_max
            denom = contrast_c - (contrast_c - 1.0) * n
            s = n / denom
            pw = torch.pow(s, p)
            ssum = pw.sum(dim=0, keepdim=True).clamp(min=1e-30)
            w = pw / ssum
            kappa_raw = torch.sum(vel_vec.unsqueeze(1) * w, dim=0)
            cr_pre = kappa_raw + vmin
            r = cr_pre - cr_obs
            grad_out = 2.0 * r
            dJ_dw = grad_out.unsqueeze(0) * (vel_vec.unsqueeze(1) - kappa_raw.unsqueeze(0))
            dJ_dpw = (dJ_dw - (dJ_dw * w).sum(dim=0, keepdim=True)) / ssum
            dJ_ds = dJ_dpw * (p * torch.pow(s, p - 1.0))
            dJ_dn = dJ_ds * (contrast_c / torch.pow(denom, 2))
            dJ_dml = dJ_dn / col_max.unsqueeze(0)
            colsum = (dJ_dn * n).sum(dim=0, keepdim=True) / col_max.unsqueeze(0)
            dJ_dml.scatter_add_(0, ml.argmax(dim=0).unsqueeze(0), -colsum)
        else:
            raise ValueError(pick)

        # ---- dJ/dmm = (mm/|ml|) * dJ/dml ----
        dJ_dmm = (mm / ml.clamp(min=1e-30)) * dJ_dml
        dJ_dmm = dJ_dmm.to(L.dtype)

        # ---- adjoint Radon: grad_d[o, j] = sum_v exp(-ll0[v,o] k_j) * dJ/dmm[v, j] ----
        pc_adj = torch.exp(-ll0.unsqueeze(-1) * k.view(1, 1, -1))
        grad_d = torch.einsum('von,vn->on', pc_adj, dJ_dmm)               # (noff, npair)
        gpad = torch.nn.functional.pad(grad_d, (0, ccn - npair))          # (noff, ccn)
        # fft adjoint, torch convention (norm=None): adjoint = N * ifft
        grad_time = (ccn * torch.fft.ifft(gpad, n=ccn, dim=1)).real[:, :nt].T   # (nt, noff)

        grad_seismo = torch.zeros_like(seismo)
        grad_seismo[:, cols] = grad_time.to(seismo.dtype)

        info = {'valid': True, 'npair': npair, 'offset_count': offset_count,
                'cr_pre': cr_pre, 'residual': r, 'w': w, 'ml_raw': ml,
                'dJ_dml': dJ_dml, 'mm': mm}
        return grad_seismo, info


def autograd_swd_input_gradient(seismo, cr_obs, pick='softmax', vmin=500, vmax=1440,
                                df=0.1, dt=1.0/2666.7, fmin=10.0, fmax=80.0,
                                ng=None, ds=2.0, offset_max=60, m=0, M=3, ishot=0,
                                side='right', p=50.0, SoftArgNorm=1e4, contrast_c=5.0,
                                dtype=torch.float32):
    """Autograd counterpart: the same forward, dJ/dseismo via loss.backward().

    Returns (dJ/dseismo, ml_raw.grad, loss).
    """
    from swd_python.radon import compute_dispersion_spectrum
    import swd_python.picking as picking
    seismo_req = seismo.detach().clone().requires_grad_(True)
    np_vel = vmax - vmin + 1
    ml_norm, ml_raw, info = compute_dispersion_spectrum(
        seismo_req, ishot, df, dt, np_vel=np_vel, vmin=vmin, vmax=vmax,
        fmin=fmin, fmax=fmax, ng=ng if ng is not None else seismo.shape[1],
        ds=ds, offset_max=offset_max, m=m, M=M, side=side)
    assert info.get('valid', False)
    cr_obs = cr_obs.to(device=seismo.device, dtype=seismo.dtype)
    if pick == 'softmax':
        cr_pre, _ = picking.softmax_dispersion_pick(ml_raw, vmin, SoftArgNorm=SoftArgNorm)
    elif pick == 'power':
        cr_pre, _ = picking.lppower_dispersion_pick(ml_raw, vmin, p=p, contrast_c=contrast_c)
    else:
        raise ValueError(pick)
    loss = torch.sum((cr_pre - cr_obs) ** 2)
    loss.backward()
    return seismo_req.grad.detach(), ml_raw.grad, loss.detach()

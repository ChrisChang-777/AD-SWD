"""Elastic regional synthetic acquisition and gather processing."""

import numpy as np
import torch
import torch.nn.functional as F

from .forward import elastic_forward


def model_axes(config):
    p = config["forward"]
    return (np.arange(p["xmin_m"], p["xmax_m"] + p["dx"] * .25, p["dx"]) / 1000,
            np.arange(0., p["zmax_m"] + p["dx"] * .25, p["dx"]) / 1000)


def linear_locations(x_m, origin_m, dx_m, nx):
    """Two neighboring grid nodes and weights preserving actual positions."""
    coordinate = (np.asarray(x_m, dtype=float) - origin_m) / dx_m
    if not np.isfinite(coordinate).all() or (coordinate < 0).any() or (coordinate > nx - 1).any():
        raise ValueError("Acquisition coordinates lie outside the physical model")
    left = np.minimum(np.floor(coordinate).astype(np.int64), nx - 2)
    fraction = coordinate - left
    return np.stack((left, left + 1), axis=-1), np.stack((1 - fraction, fraction), axis=-1)


def brocher(vs):
    """The supplied reference code's Brocher polynomials, fully differentiable."""
    s = vs / 1000.
    p = .9409 + 2.0947*s - .8206*s**2 + .2683*s**3 - .0251*s**4
    rho = 1.6612*p - .4721*p**2 + .0671*p**3 - .0043*p**4 + .000106*p**5
    return p * 1000., rho * 1000.


def regional_forward(vs, source_x_m, receiver_x_m, config, *, forward_callback=None, callback_frequency=1):
    """Vertical particle-velocity gather (time, receiver), zero source delay.

    Irregular x coordinates use paired force injection and paired receiver
    interpolation. External boundary replication stays in the AD graph. The
    legacy detached-padding path is disabled explicitly.
    """
    p = config["forward"]
    x_km, z_km = model_axes(config)
    if vs.shape != (len(z_km), len(x_km)):
        raise ValueError("Regional model shape differs from physical axes")
    device, dtype = vs.device, vs.dtype
    sx, sw = linear_locations(np.atleast_1d(source_x_m), p["xmin_m"], p["dx"], vs.shape[1])
    rx, rw = linear_locations(receiver_x_m, p["xmin_m"], p["dx"], vs.shape[1])
    source = torch.zeros((1, 2, 2), dtype=torch.long, device=device)
    source[..., 0] = p["source_depth_index"]
    source[0, :, 1] = torch.as_tensor(sx.ravel() + p["pad_width"], device=device)
    receivers = torch.zeros((1, rx.size, 2), dtype=torch.long, device=device)
    receivers[..., 0] = p["receiver_depth_index"]
    receivers[0, :, 1] = torch.as_tensor(rx.ravel() + p["pad_width"], device=device)
    shift = int(round(p["source_peak_s"] / p["dt"]))
    if abs(shift*p["dt"] - p["source_peak_s"]) > 1e-10:
        raise ValueError("Source delay must align with the output time grid")
    time = torch.arange(p["nt"] + shift, device=device, dtype=dtype) * p["dt"]
    argument = torch.pi * p["source_frequency_hz"] * (time - p["source_peak_s"])
    wavelet = (1 - 2*argument.square()) * torch.exp(-argument.square()) * p["source_scale"]
    source_weights = torch.as_tensor(sw, dtype=dtype, device=device)
    amplitude = source_weights[..., None] * wavelet[None, None, :]
    pad = p["pad_width"]
    padded = F.pad(vs[None, None], (pad, pad, 0, pad), mode="replicate")[0, 0]
    vp, rho = brocher(padded)
    record, _ = elastic_forward(padded, p["dx"], p["dt"], source, receivers, amplitude,
                                rho=rho, vp_fixed=vp, pml_width=p["pml_width"], free_surface=True,
                                accuracy=p["accuracy"], pml_freq=p["source_frequency_hz"],
                                pad_width=0, max_vel=p["max_vel"], forward_callback=forward_callback,
                                callback_frequency=callback_frequency,
                                model_gradient_sampling_interval=p.get("model_gradient_sampling_interval", 1))
    record = record[0, :, shift:shift+p["nt"]].T.reshape(p["nt"], len(receiver_x_m), 2)
    weights = torch.as_tensor(rw, dtype=dtype, device=device)
    return (record * weights[None]).sum(dim=-1)


def process_gather(record, offsets_m, config):
    """Identical fixed, differentiable filter and Rayleigh window for both data."""
    p, d = config["forward"], config["dispersion"]
    nfft = 4 * p["nt"]
    f = torch.fft.rfftfreq(nfft, p["dt"], device=record.device, dtype=record.dtype)
    f0, f1, f2, f3 = d["filter_hz"]
    response = torch.sin(torch.pi/2 * ((f-f0)/(f1-f0)).clamp(0, 1)).square()
    response *= torch.sin(torch.pi/2 * ((f3-f)/(f3-f2)).clamp(0, 1)).square()
    filtered = torch.fft.irfft(torch.fft.rfft(record.contiguous(), n=nfft, dim=0) * response[:, None], n=nfft, dim=0)[:p["nt"]]
    t = torch.arange(p["nt"], device=record.device, dtype=record.dtype)[:, None] * p["dt"]
    offsets = torch.as_tensor(offsets_m, device=record.device, dtype=record.dtype)[None] / 1000
    left = ((t - offsets/d["window_fast_km_s"] + d["window_edge_s"]) / d["window_edge_s"]).clamp(0, 1)
    right = ((offsets/d["window_slow_km_s"] + d["window_edge_s"] - t) / d["window_edge_s"]).clamp(0, 1)
    return filtered * torch.sin(torch.pi*left/2).square() * torch.sin(torch.pi*right/2).square()

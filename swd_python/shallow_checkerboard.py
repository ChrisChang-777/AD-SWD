"""Model and illumination preparation for the shallow checkerboard."""
import copy

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

from .research import research_forward


CELLS = (3, 8)
AMPLITUDE_FRACTION = .10
CALLBACK_STRIDE = 10
SCALE_LIMITS = (.5, 2.)


def at_offset(config, maximum):
    settings = copy.deepcopy(config)
    settings["dispersion"]["max_offset"] = maximum
    return settings


def bounded_model(initial, config, scale=None):
    lower, upper = (config["model"][key] for key in ("lower", "upper"))
    centre = torch.logit((initial - lower) / (upper - lower))
    if scale is None:
        parameter = torch.nn.Parameter(centre)

        def current():
            return lower + (upper - lower) * torch.sigmoid(parameter)
    else:
        parameter = torch.nn.Parameter(torch.zeros_like(initial))

        def current():
            return lower + (upper - lower) * torch.sigmoid(centre + scale * parameter)
    return parameter, current


def source_illumination(initial, config):
    forward = config["forward"]
    pad = forward["pad_width"]
    top = 0 if forward["free_surface"] else pad
    nz, nx = initial.shape
    energy = torch.zeros_like(initial, dtype=torch.float64)
    frames = 0

    def collect(state):
        nonlocal frames
        vy = state.get_wavefield("vy_0")[0, top:top+nz, pad:pad+nx]
        vx = state.get_wavefield("vx_0")[0, top:top+nz, pad:pad+nx]
        energy.add_(vy.double().square() + vx.double().square())
        frames += 1

    with torch.no_grad():
        for shot in config["shots"]:
            record = research_forward(initial, forward, shot, forward_callback=collect,
                                      callback_frequency=CALLBACK_STRIDE)
        ordinary = research_forward(initial, forward, config["shots"][-1])
    torch.testing.assert_close(record, ordinary, rtol=1e-5, atol=float(ordinary.abs().max()) * 1e-6)
    raw = energy.cpu().numpy()
    active_start = int(forward["free_surface"])
    smoothed = gaussian_filter(raw[active_start:], sigma=1.)
    reference = float(np.median(smoothed))
    if frames == 0 or not np.isfinite(raw).all() or not reference > 0.:
        raise ValueError("Invalid initial-model source illumination")
    scale = np.ones_like(raw, dtype=np.float32)
    scale[active_start:] = np.clip(np.sqrt(reference / np.maximum(smoothed, .05 * reference)), *SCALE_LIMITS)
    return raw, scale, frames, reference


def make_checkerboard(initial, amplitude_fraction=AMPLITUDE_FRACTION):
    if not np.isfinite(amplitude_fraction) or amplitude_fraction <= 0:
        raise ValueError("The checkerboard amplitude fraction must be positive and finite")
    rows, cols = CELLS
    nz, nx = initial.shape
    if nz % rows or nx % cols or np.ptp(initial, axis=1).any():
        raise ValueError("Checkerboard requires divisible model4_1 grid and a laterally uniform background")
    zsize, xsize = nz // rows, nx // cols
    taper = np.outer(np.hanning(zsize), np.hanning(xsize))
    taper /= taper.max()
    signs = 1 - 2 * ((np.arange(rows)[:, None] + np.arange(cols)[None, :]) % 2)
    mean = float(initial.mean(dtype=np.float64))
    amplitude = amplitude_fraction * mean
    delta = amplitude * (signs[:, None, :, None] * taper[None, :, None, :]).reshape(initial.shape)
    truth = (initial.astype(np.float64) + delta).astype(initial.dtype)
    np.testing.assert_allclose([delta.min(), delta.max()], [-amplitude, amplitude], rtol=0., atol=1e-10)
    precision = np.finfo(initial.dtype).eps * float(truth.max())
    np.testing.assert_allclose(truth.astype(np.float64) - initial, delta, rtol=0., atol=precision)
    np.testing.assert_allclose(truth.mean(dtype=np.float64), mean, rtol=0., atol=precision)
    np.testing.assert_array_equal(taper[[0, -1]], np.zeros((2, xsize)))
    np.testing.assert_array_equal(taper[:, [0, -1]], np.zeros((zsize, 2)))
    return truth, taper, mean

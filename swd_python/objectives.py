"""Fixed-observation dispersion objectives on an explicit velocity axis."""
import math

import torch


class NoInformativeSpectrumError(ValueError):
    """An observed gather has no usable velocity-discriminating columns."""


def observation_weights(observed, weights=None, eps=1e-12):
    """Freeze frequency validity from observations; never mask by predictions.

    Empty and constant columns carry no velocity discrimination and are excluded.
    eps is relative to the maximum observed amplitude, fixed for each gather.
    """
    if observed.ndim != 2 or not observed.is_floating_point() or not torch.isfinite(observed).all() or (observed < 0).any():
        raise ValueError("Expected finite nonnegative amplitude matrix")
    if eps < 0 or not math.isfinite(eps):
        raise ValueError("eps must be finite and nonnegative")
    if weights is None:
        result = torch.ones_like(observed)
    else:
        result = torch.as_tensor(weights, dtype=observed.dtype, device=observed.device)
        if result.requires_grad or not torch.isfinite(result).all() or (result < 0).any():
            raise ValueError("Weights must be fixed, finite and nonnegative")
        result = torch.broadcast_to(result, observed.shape).clone()
    target = observed.detach()
    maximum = target.masked_fill(result <= 0, 0).amax(dim=0)
    minimum = target.masked_fill(result <= 0, math.inf).amin(dim=0)
    threshold = target.amax() * eps
    valid = (maximum > threshold) & (maximum - minimum > threshold)
    result = result * valid.unsqueeze(0)
    if not (result.sum() > 0):
        raise NoInformativeSpectrumError("No informative observed spectrum columns remain")
    return result


def power_pick(amplitude, velocities, power=10.):
    """A differentiable expectation of physical velocities, with no row offset."""
    if power < 1 or not math.isfinite(power):
        raise ValueError("power must be finite and at least one")
    velocities = torch.as_tensor(velocities, dtype=amplitude.dtype, device=amplitude.device)
    if velocities.ndim != 1 or velocities.numel() != amplitude.shape[0]:
        raise ValueError("Velocity axis must match the spectrum")
    maximum = amplitude.amax(dim=0, keepdim=True)
    # A zero prediction has no pick: return zero with a finite derivative.
    # Using dtype.tiny here can overflow the velocity-weighted backward.
    normalized = amplitude / torch.where(maximum > 0, maximum, torch.ones_like(maximum))
    weights = normalized.pow(power)
    total = weights.sum(dim=0, keepdim=True)
    weights = weights / torch.where(total > 0, total, torch.ones_like(total))
    return (velocities[:, None] * weights).sum(dim=0)


@torch.no_grad()
def observed_ridge_weights(observed, velocities, *, pick_power, core_mps=200., taper_end_mps=350.):
    """Freeze a velocity taper around the observed dispersion pick in each frequency column."""
    if not 0. < core_mps < taper_end_mps < math.inf:
        raise ValueError("Ridge widths must be finite, positive and ordered")
    velocity = torch.as_tensor(velocities, dtype=observed.dtype, device=observed.device)
    ridge = power_pick(observed, velocity, pick_power)
    distance = (velocity[:, None] - ridge[None]).abs()
    ramp = ((distance - core_mps) / (taper_end_mps - core_mps)).clamp(0., 1.)
    return .5 * (1. + torch.cos(torch.pi * ramp))


def dispersion_loss(predicted, observed, velocities, kind="spectrum_l2", weights=None, eps=1e-12,
                    pick_power=10., l2_normalization="peak", *, frequency_weights=None):
    """Return one scalar with the exact gradient used by the new optimiser.

    spectrum_l2 is a weighted pixel mean after independent peak normalisation.
    spectrum_ncc is a mean over informative frequencies of 1-cosine similarity.
    Frequency weights scale the contribution of each informative column.
    The optional unit norm is for the weighted L2/NCC equivalence experiment.
    """
    if predicted.shape != observed.shape or predicted.dtype != observed.dtype or predicted.device != observed.device:
        raise ValueError("Predicted and observed spectra must share shape, dtype and device")
    if not torch.isfinite(predicted).all() or (predicted < 0).any():
        raise ValueError("Predicted amplitude must be finite and nonnegative")
    w = observation_weights(observed, weights, eps)
    observed = observed.detach()
    # Exclude data before division/squaring: zero times infinity is still NaN.
    predicted = predicted.masked_fill(w <= 0, 0)
    observed = observed.masked_fill(w <= 0, 0)
    active = w.sum(dim=0) > 0
    if frequency_weights is not None:
        frequency_weights = torch.as_tensor(frequency_weights, dtype=observed.dtype, device=observed.device)
        if (frequency_weights.shape != active.shape or frequency_weights.requires_grad
                or not torch.isfinite(frequency_weights).all() or (frequency_weights <= 0).any()):
            raise ValueError("Frequency weights must be positive fixed values, one per column")
    eps_abs = observed.amax() * eps
    tiny = torch.finfo(observed.dtype).tiny

    def unit(a):
        norm = ((w * a.square()).sum(dim=0, keepdim=True) + eps_abs.square()).clamp_min(tiny).sqrt()
        return a / norm

    def mean_over_frequencies(values):
        values = values[active]
        if frequency_weights is None:
            return values.mean()
        effective = frequency_weights[active]
        return (effective * values).sum() / effective.sum()

    if kind == "curve_l2":
        mask = w > 0
        predicted_curve = power_pick(predicted * mask, velocities, pick_power)
        observed_curve = power_pick(observed * mask, velocities, pick_power)
        return mean_over_frequencies((predicted_curve - observed_curve).square())
    if kind == "spectrum_ncc":
        correlation = (w * unit(predicted) * unit(observed)).sum(dim=0)
        return mean_over_frequencies(1 - correlation)
    if kind != "spectrum_l2":
        raise ValueError("Unknown objective: " + str(kind))
    if l2_normalization == "unit":
        x, y = unit(predicted), unit(observed)
    elif l2_normalization == "peak":
        def peak(a):
            maximum = a.masked_fill(w <= 0, 0).amax(dim=0, keepdim=True)
            return a / maximum.clamp_min(eps_abs.clamp_min(tiny))
        x, y = peak(predicted), peak(observed)
    else:
        raise ValueError("l2_normalization must be peak or unit")
    effective = w if frequency_weights is None else w * frequency_weights
    return (effective * (x - y).square()).sum() / effective.sum()

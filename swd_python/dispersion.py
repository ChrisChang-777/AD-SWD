"""Differentiable direct-gather Radon and J0 frequency--Bessel transforms.

Only fixed geometry kernels use NumPy/SciPy. The wavefield path is entirely
torch: rFFT, linear spatial integration, and complex absolute value.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.special import j0, j1
import torch


@dataclass
class Spectrum:
    complex_spectrum: torch.Tensor
    amplitude: torch.Tensor
    frequencies: torch.Tensor
    velocities: torch.Tensor


def _fixed_vector(value, name):
    if isinstance(value, torch.Tensor) and value.requires_grad:
        raise ValueError(name + " must be fixed, not a differentiable parameter")
    tensor = torch.as_tensor(value, dtype=torch.float64, device="cpu")
    if tensor.ndim != 1 or tensor.numel() < 2 or not torch.isfinite(tensor).all():
        raise ValueError(name + " must contain at least two finite values")
    if not (tensor > 0).all() or not (tensor[1:] > tensor[:-1]).all():
        raise ValueError(name + " must be positive and strictly increasing")
    return tensor.clone()


def _fj_ncotes_kernel(frequencies, velocities, radii):
    """Integral of a piecewise-linear complex trace spectrum against r J0(kr).

    Uses the NCotes integration-by-parts formula in Yan's FJTransform.m,
    with the five-point closed Newton--Cotes rule for integral J0 dr.
    Raw FFT scaling is shared with Radon; MATLAB's 1/nfft factor is not applied.
    """
    k = 2 * np.pi * frequencies[:, None, None] / velocities[None, :, None]
    a = radii[None, None, :-1]
    b = radii[None, None, 1:]
    width = b - a
    integral_rj0 = (b * j1(k*b) - a * j1(k*a)) / k
    nodes = a[..., None] + width[..., None] * np.linspace(0., 1., 5)
    coefficients = np.array([7., 32., 12., 32., 7.]) / 90
    integral_j0 = width * (j0(k[..., None] * nodes) * coefficients).sum(axis=-1)
    integral_r2j0 = (b*b*j1(k*b) - a*a*j1(k*a)) / k
    integral_r2j0 += (b*j0(k*b) - a*j0(k*a) - integral_j0) / (k*k)
    left = (b * integral_rj0 - integral_r2j0) / width
    right = (integral_r2j0 - a * integral_rj0) / width
    kernel = np.zeros((len(frequencies), len(velocities), len(radii)), dtype=np.float64)
    kernel[..., :-1] += left
    kernel[..., 1:] += right
    return kernel


class DispersionTransform:
    """A fixed-axis transform; output matrices have shape (velocity, frequency).

    df is a requested maximum FFT spacing. nfft never truncates the record;
    actual sampled frequencies are returned, rather than nominal df labels.
    A direct J0 transform is an imaging operator, not a claim about source type.
    """
    def __init__(self, nt, dt, offsets, velocities, fmin, fmax, df, method="radon", *,
                 pws_power=1.,phase_epsilon=1e-6,frequency_chunk=64,gradient_checkpoint=True):
        if nt < 2 or not all(math.isfinite(v) for v in (dt, df, fmin, fmax)) or dt <= 0 or df <= 0:
            raise ValueError("Invalid time or frequency sampling")
        if not 0 < fmin <= fmax <= 0.5 / dt:
            raise ValueError("Frequency range must be positive and below Nyquist")
        if method not in ("radon", "fj_j0", "pwss"):
            raise ValueError("Unknown dispersion method: " + str(method))
        self.nt, self.dt, self.method = int(nt), float(dt), method
        self.pwss_options=dict(power=pws_power,relative_epsilon=phase_epsilon,
                               frequency_chunk=frequency_chunk,gradient_checkpoint=gradient_checkpoint)
        self.offsets = _fixed_vector(offsets, "offsets")
        self.velocities = _fixed_vector(velocities, "velocities")
        self.nfft = max(self.nt, math.ceil(1 / (df * dt)))
        full_freq = torch.fft.rfftfreq(self.nfft, self.dt, dtype=torch.float64)
        self.frequency_indices = torch.nonzero((full_freq >= fmin) & (full_freq <= fmax), as_tuple=False).flatten()
        self.frequencies = full_freq[self.frequency_indices]
        if self.frequencies.numel() == 0:
            raise ValueError("No actual FFT bins in the requested frequency range")
        f, c, r = self.frequencies.numpy(), self.velocities.numpy(), self.offsets.numpy()
        if method == "radon":
            self._kernel = torch.from_numpy(np.exp(2j*np.pi*f[:, None, None]*r[None, None, :]/c[None, :, None]))
        elif method == "fj_j0":
            self._kernel = torch.from_numpy(_fj_ncotes_kernel(f, c, r))
        else:
            self._kernel = None
        self._cache = {}

    def __call__(self, gather):
        if gather.ndim != 2 or gather.shape != (self.nt, self.offsets.numel()):
            raise ValueError("Gather shape differs from the fixed transform geometry")
        if gather.dtype not in (torch.float32, torch.float64):
            raise ValueError("Transforms require float32 or float64 real records")
        key = (gather.device, gather.dtype)
        if self.method!="pwss" and key not in self._cache:
            complex_dtype = torch.complex128 if gather.dtype == torch.float64 else torch.complex64
            self._cache[key] = self._kernel.to(device=gather.device, dtype=complex_dtype)
        # MKL rFFT rejects zero-stride expanded views; materialise the trace view.
        spectrum = torch.fft.rfft(gather.contiguous(), n=self.nfft, dim=0)
        selected = spectrum.index_select(0, self.frequency_indices.to(gather.device))
        if self.method=="pwss":
            from .pwss import phase_weighted_transform
            transformed=phase_weighted_transform(selected,self.frequencies.to(gather),self.velocities.to(gather),
                                                 self.offsets.to(gather),**self.pwss_options)
        else:
            transformed = torch.einsum("fcr,fr->cf", self._cache[key], selected)
        return Spectrum(transformed, transformed.abs(), self.frequencies.to(gather), self.velocities.to(gather))

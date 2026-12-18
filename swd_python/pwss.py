"""Differentiable frequency-domain phase-weighted slant stacking.

Matches the supplied FPhaseshift/phaseshiftdsp/Fstack(flag=1) rule:
whiten each trace, then measure Hilbert-phase coherence ALONG VELOCITY
at each frequency. This is not a power of the phase-shift amplitude.
"""
import math

import torch
from torch.utils.checkpoint import checkpoint


def _unit_phase(value, dimension, relative_epsilon):
    amplitude=value.abs()
    scale=amplitude.amax(dim=dimension,keepdim=True)
    # A dtype-based absolute floor only protects empty inputs. It stays far
    # below physical nonzero FFT coefficients and avoids squared underflow.
    absolute_floor=16*math.sqrt(torch.finfo(amplitude.dtype).tiny)
    floor=(relative_epsilon*scale).clamp_min(absolute_floor)
    return value/amplitude.clamp_min(floor)


def _velocity_analytic(real):
    count=real.shape[1]
    multiplier=torch.zeros(count,dtype=real.dtype,device=real.device)
    multiplier[0]=1
    multiplier[1:(count+1)//2]=2
    if count%2==0:multiplier[count//2]=1
    return torch.fft.ifft(torch.fft.fft(real,dim=1)*multiplier[None,:,None],dim=1)


def _frequency_block(selected,frequencies,velocities,offsets,power,epsilon):
    phase=2*torch.pi*frequencies[:,None,None]*offsets[None,None,:]/velocities[None,:,None]
    steering=torch.polar(torch.ones_like(phase),phase)
    whitened=_unit_phase(selected,-1,epsilon)
    aligned=steering*whitened[:,None,:]
    linear=aligned.mean(dim=2)
    if power==0:return linear
    analytic=_velocity_analytic(aligned.real)
    # Reference the analytic floor to all traces at this frequency. A silent
    # trace must not acquire an inverse-dtype-floor phase sensitivity while
    # the other traces keep the stack nonzero. Preserve the whitening floor's
    # attenuation using squared amplitude, giving a smooth dead-trace limit.
    trace_weight=whitened.abs().square().clamp_max(1.)
    phasors=_unit_phase(analytic,(1,2),epsilon)*trace_weight[:,None,:]
    coherence=phasors.mean(dim=2).abs().pow(power)
    return linear*coherence


def phase_weighted_transform(selected,frequencies,velocities,offsets,power=1.,
                             relative_epsilon=1e-6,frequency_chunk=64,gradient_checkpoint=True):
    """Return complex (velocity,frequency), with bounded temporary memory.

    Frequency chunks are independent; the complete velocity axis participates
    in every Hilbert transform. Checkpointing recomputes only spectral imaging,
    not elastic propagation. Every floor stays in the autograd graph.
    """
    if not math.isfinite(power) or (power!=0 and power<1):
        raise ValueError("PWSS power must be zero or at least one")
    if not math.isfinite(relative_epsilon) or not 0<relative_epsilon<1:
        raise ValueError("PWSS relative phase floor must lie between zero and one")
    if int(frequency_chunk)!=frequency_chunk or frequency_chunk<1:
        raise ValueError("PWSS frequency_chunk must be a positive integer")
    chunks=[]
    for start in range(0,len(frequencies),int(frequency_chunk)):
        end=min(start+int(frequency_chunk),len(frequencies))
        arguments=(selected[start:end],frequencies[start:end],velocities,offsets,power,relative_epsilon)
        if gradient_checkpoint and torch.is_grad_enabled() and selected.requires_grad:
            block=checkpoint(_frequency_block,*arguments,use_reentrant=False,preserve_rng_state=False)
        else:block=_frequency_block(*arguments)
        chunks.append(block)
    return torch.cat(chunks,dim=0).transpose(0,1)

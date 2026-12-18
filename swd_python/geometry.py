"""Fixed acquisition geometry for direct common-shot dispersion imaging."""
import math

import torch


def select_gather(data, source_x, receiver_x, side, min_offset=0., max_offset=math.inf):
    """Select one side, exclude r=0, and sort by increasing distance in metres.

    Returns the differentiable gather, fixed distances, and original trace indices.
    An empty side is returned explicitly; transforms require at least two traces.
    """
    if data.ndim != 2 or not data.is_floating_point():
        raise ValueError("Expected real floating data with shape (time, receiver)")
    if side not in ("left", "right"):
        raise ValueError("side must be left or right")
    if not math.isfinite(float(source_x)) or min_offset < 0 or max_offset < min_offset:
        raise ValueError("Invalid source coordinate or offset interval")
    if isinstance(receiver_x, torch.Tensor) and receiver_x.requires_grad:
        raise ValueError("Receiver coordinates must be fixed")
    receivers = torch.as_tensor(receiver_x, dtype=data.dtype, device=data.device)
    if receivers.ndim != 1 or receivers.numel() != data.shape[1] or not torch.isfinite(receivers).all():
        raise ValueError("Finite receiver coordinates must match the trace count")
    if receivers.unique().numel() != receivers.numel():
        raise ValueError("Duplicate receiver coordinates are not supported for a direct gather")
    signed = receivers - float(source_x)
    radius = signed.abs()
    selected = (signed > 0 if side == "right" else signed < 0)
    selected = selected & (radius >= min_offset) & (radius <= max_offset)
    indices = torch.nonzero(selected, as_tuple=False).flatten()
    indices = indices[torch.argsort(radius[indices])]
    return data.index_select(1, indices), radius[indices], indices

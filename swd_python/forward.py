"""Model elastic waves and generate synthetic shot gathers with Deepwave."""

import torch
import torch.nn.functional as F
import numpy as np
import deepwave


def elastic_forward(vs, dx, dt, source_locations_y, receiver_locations_y,
                    source_amplitudes_y, vp_vs_ratio=1.732, rho=None,
                    pml_width=20, free_surface=True, accuracy=4,
                    receiver_locations_x=None, pml_freq=None, vp_fixed=None,
                    pad_width=0, max_vel=None, *, forward_callback=None, callback_frequency=1,
                    model_gradient_sampling_interval=1):
    """Propagate elastic waves through a two-dimensional shear velocity model.

    Supply vs in metres per second on a depth-by-distance grid, dx in metres and dt in
    seconds. A fixed P-wave model overrides vp_vs_ratio. Density defaults to a uniform
    field of ones.

    Group locations by shot and point. Each pair of integer grid indices gives the depth
    index first and the horizontal index second. Source amplitudes have axes for shot,
    source and time. Specify padding and PML widths in grid cells. A sequence of PML
    widths follows top, bottom, left and right order.

    Set accuracy to the finite-difference order, pml_freq in hertz and max_vel in metres
    per second. Deepwave handles the optional forward callback and its frequency, as
    well as the model gradient sampling interval.

    Return vertical and horizontal particle velocities in shot, receiver, time order.
    The horizontal component is None when no horizontal receivers are requested.
    """
    device = vs.device

    if vp_fixed is not None:
        vp = vp_fixed
    else:
        vp = vs * vp_vs_ratio

    if rho is None:
        rho = torch.ones_like(vs)

    # Detach replicated cells so they do not amplify gradients at model edges.
    if pad_width > 0:
        nz, nx = vs.shape
        pad_top = 0 if free_surface else pad_width
        new_nz = nz + pad_top + pad_width
        new_nx = nx + 2 * pad_width

        def pad_with_detached(tensor, pad_top, pad_width, new_nz, new_nx):
            result = torch.zeros(new_nz, new_nx, dtype=tensor.dtype, device=tensor.device)
            # Keep the original model connected to the computation graph.
            result[pad_top:pad_top + nz, pad_width:pad_width + nx] = tensor
            with torch.no_grad():
                # Fill columns first so the padded rows include the corners.
                result[:, :pad_width] = result[:, pad_width:pad_width + 1].detach()
                result[:, pad_width + nx:] = result[:, pad_width + nx - 1:pad_width + nx].detach()
                if pad_top > 0:
                    result[:pad_top, :] = result[pad_top:pad_top + 1, :].detach()
                result[pad_top + nz:, :] = result[pad_top + nz - 1:pad_top + nz, :].detach()
            return result

        vs = pad_with_detached(vs, pad_top, pad_width, new_nz, new_nx)
        vp = pad_with_detached(vp, pad_top, pad_width, new_nz, new_nx)
        rho = pad_with_detached(rho, pad_top, pad_width, new_nz, new_nx)

        # Shift copies of the coordinates into the padded grid.
        source_locations_y = source_locations_y.clone()
        source_locations_y[..., 0] += pad_top   # depth
        source_locations_y[..., 1] += pad_width  # horizontal

        receiver_locations_y = receiver_locations_y.clone()
        receiver_locations_y[..., 0] += pad_top
        receiver_locations_y[..., 1] += pad_width

        if receiver_locations_x is not None:
            receiver_locations_x = receiver_locations_x.clone()
            receiver_locations_x[..., 0] += pad_top
            receiver_locations_x[..., 1] += pad_width

    # Set the top row to vacuum to impose the free surface.
    if free_surface:
        zeros_row = torch.zeros(1, vs.shape[1], device=device, dtype=vs.dtype)
        vp = torch.cat([zeros_row, vp[1:]], dim=0)
        vs = torch.cat([zeros_row, vs[1:]], dim=0)
        rho = torch.cat([zeros_row, rho[1:]], dim=0)

    lam, mu, buoyancy = deepwave.common.vpvsrho_to_lambmubuoyancy(vp, vs, rho)

    # Disable the top PML at a free surface when using a uniform width.
    if isinstance(pml_width, int):
        if free_surface:
            pml_w = [0, pml_width, pml_width, pml_width]
        else:
            pml_w = pml_width
    else:
        pml_w = pml_width

    kwargs = {
        'grid_spacing': dx,
        'dt': dt,
        'source_amplitudes_y': source_amplitudes_y,
        'source_locations_y': source_locations_y,
        'receiver_locations_y': receiver_locations_y,
        'accuracy': accuracy,
        'pml_width': pml_w,
    }

    if receiver_locations_x is not None:
        kwargs['receiver_locations_x'] = receiver_locations_x

    if pml_freq is not None:
        kwargs['pml_freq'] = pml_freq

    if max_vel is not None:
        kwargs['max_vel'] = max_vel
    if model_gradient_sampling_interval != 1:
        kwargs['model_gradient_sampling_interval'] = model_gradient_sampling_interval
    if forward_callback is not None:
        kwargs['forward_callback'] = forward_callback
        kwargs['callback_frequency'] = callback_frequency

    out = deepwave.elastic(lam, mu, buoyancy, **kwargs)

    receiver_y = out[-2]
    receiver_x = out[-1] if receiver_locations_x is not None else None

    return receiver_y, receiver_x


def elastic_forward_single_shot(vs, dx, dt, sx, sz, gx, gz, source_wavelet,
                                vp_vs_ratio=1.732, rho=None,
                                pml_width=20, free_surface=True, accuracy=4,
                                pml_freq=None, vp_fixed=None, pad_width=0, max_vel=None, *,
                                forward_callback=None, callback_frequency=1):
    """Model one shot from a one-dimensional source wavelet.

    Use zero-based grid indices for the source (sx, sz) and receivers (gx, gz). Return
    the horizontal and vertical gathers, each with time along rows and receivers along
    columns.
    """
    device = vs.device
    nt = source_wavelet.shape[0]
    ng = len(gx)

    source_locations_y = torch.tensor(
        [[sz, sx]], dtype=torch.long, device=device
    ).unsqueeze(0)  # (1, 1, 2)

    receiver_locations_y = torch.zeros(
        1, ng, 2, dtype=torch.long, device=device
    )
    receiver_locations_y[0, :, 0] = torch.tensor(gz, dtype=torch.long, device=device)
    receiver_locations_y[0, :, 1] = torch.tensor(gx, dtype=torch.long, device=device)

    receiver_locations_x = receiver_locations_y.clone()

    source_amplitudes_y = source_wavelet.reshape(1, 1, -1).to(device)

    receiver_y, receiver_x = elastic_forward(
        vs, dx, dt,
        source_locations_y, receiver_locations_y,
        source_amplitudes_y,
        vp_vs_ratio=vp_vs_ratio, rho=rho,
        pml_width=pml_width, free_surface=free_surface,
        accuracy=accuracy,
        receiver_locations_x=receiver_locations_x,
        pml_freq=pml_freq,
        vp_fixed=vp_fixed,
        pad_width=pad_width, max_vel=max_vel,
        forward_callback=forward_callback, callback_frequency=callback_frequency,
    )

    # Remove the shot dimension and put time first.
    seismo_w = receiver_y.squeeze(0).T
    seismo_u = receiver_x.squeeze(0).T if receiver_x is not None else torch.zeros_like(seismo_w)

    return seismo_u, seismo_w


def generate_observed_data(vs_true, dx, dt, sx_list, sz_list, gx, gz,
                           source_wavelet, vp_vs_ratio=1.732, rho=None,
                           pml_width=20, free_surface=True, accuracy=4,
                           pml_freq=None, device=None, pad_width=0):
    """Generate reference gathers without tracking gradients.

    Return a dictionary keyed by zero-based shot number. Each entry contains horizontal
    ('u') and vertical ('w') NumPy arrays in time, receiver order.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if isinstance(vs_true, np.ndarray):
        vs_true_t = torch.tensor(vs_true, dtype=torch.float32, device=device)
    else:
        vs_true_t = vs_true.clone().to(device)

    if isinstance(source_wavelet, np.ndarray):
        source_wavelet_t = torch.tensor(source_wavelet, dtype=torch.float32, device=device)
    else:
        source_wavelet_t = source_wavelet.clone().to(device)

    seismo_data = {}
    ns = len(sx_list)

    for ishot in range(ns):
        with torch.no_grad():
            seismo_u, seismo_w = elastic_forward_single_shot(
                vs_true_t, dx, dt,
                sx_list[ishot], sz_list[ishot],
                gx, gz, source_wavelet_t,
                vp_vs_ratio=vp_vs_ratio, rho=rho,
                pml_width=pml_width, free_surface=free_surface,
                accuracy=accuracy, pml_freq=pml_freq,
                pad_width=pad_width,
            )
        seismo_data[ishot] = {
            'u': seismo_u.detach().cpu().numpy(),
            'w': seismo_w.detach().cpu().numpy()
        }

    return seismo_data

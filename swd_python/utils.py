"""Utilities for wavelets, velocity models, smoothing and absorbing boundaries."""

import numpy as np
import torch
from scipy.io import loadmat
from scipy.sparse import spdiags


def ricker_wavelet(f, dt, nt):
    """Return a Ricker wavelet and its time samples.

    Specify frequency in hertz and the time step in seconds. The output length nt must
    accommodate the full pulse.
    """
    nw = int(2.2 / f / dt)
    nw = 2 * (nw // 2) + 1
    nc = nw // 2

    k = np.arange(1, nw + 1)
    alpha = (nc - k + 1) * f * dt * np.pi
    beta = alpha ** 2
    w0 = (1.0 - 2.0 * beta) * np.exp(-beta)

    w = np.zeros(nt)
    w[:len(w0)] = w0

    tw = np.arange(len(w)) * dt
    return w, tw


def smooth2d(matrix_in, nr, nc=None):
    """Smooth a NumPy array with a rectangular moving average.

    The row and column radii are nr and nc. The column radius defaults to the row
    radius. Omit NaNs from each average and preserve their original locations.
    """
    if nc is None:
        nc = nr

    matrix_in = np.array(matrix_in, dtype=np.float64)
    row, col = matrix_in.shape

    # Use sparse band matrices to sum each neighborhood.
    eL = spdiags(np.ones((2 * nr + 1, row)), np.arange(-nr, nr + 1), row, row).toarray()
    eR = spdiags(np.ones((2 * nc + 1, col)), np.arange(-nc, nc + 1), col, col).toarray()

    A = np.isnan(matrix_in)
    matrix_in_copy = matrix_in.copy()
    matrix_in_copy[A] = 0

    # Count valid samples separately to handle missing values and edges.
    nrmlize = eL @ (~A).astype(float) @ eR
    nrmlize[A] = np.nan

    matrix_out = eL @ matrix_in_copy @ eR
    matrix_out = matrix_out / nrmlize

    return matrix_out


def smooth2d_torch(matrix_in, nr, nc=None):
    """Apply a separable moving average to a two-dimensional tensor.

    Specify row and column radii in grid cells. The convolution uses zero padding.
    """
    if nc is None:
        nc = nr

    nz, nx = matrix_in.shape
    kernel_r = torch.ones(2 * nr + 1, 1, device=matrix_in.device) / (2 * nr + 1)
    kernel_c = torch.ones(1, 2 * nc + 1, device=matrix_in.device) / (2 * nc + 1)

    # Apply the horizontal and vertical filters in separate passes.
    x = matrix_in.unsqueeze(0).unsqueeze(0)

    x = torch.nn.functional.conv2d(
        x,
        kernel_c.unsqueeze(0).unsqueeze(0),
        padding=(0, nc)
    )
    x = torch.nn.functional.conv2d(
        x,
        kernel_r.unsqueeze(0).unsqueeze(0),
        padding=(nr, 0)
    )

    return x.squeeze(0).squeeze(0)


def create_boundary_taper(nz, nx, width=10):
    """Build a single-precision cosine taper for the sides and bottom of a grid.

    Specify the taper width in cells. The top boundary remains untapered.
    """
    taper = np.ones((nz, nx), dtype=np.float32)

    for i in range(width):
        val = np.cos(np.pi / 2 * (width - i) / width) ** 2
        taper[:, i] = np.minimum(taper[:, i], val)
        taper[:, nx - 1 - i] = np.minimum(taper[:, nx - 1 - i], val)

    for i in range(width):
        val = np.cos(np.pi / 2 * (width - i) / width) ** 2
        taper[nz - 1 - i, :] = np.minimum(taper[nz - 1 - i, :], val)

    # Leave the free surface untapered.

    return taper


def load_mat_model(filepath, varname='model8_2'):
    """Load a model from a MAT file as a single-precision NumPy array.

    If the requested variable is missing, use the first nonmetadata variable.
    """
    data = loadmat(filepath)
    if varname in data:
        return np.array(data[varname], dtype=np.float32)
    else:
        # Skip metadata when choosing a fallback variable.
        for key in data:
            if not key.startswith('__'):
                return np.array(data[key], dtype=np.float32)
        raise KeyError(f"Variable '{varname}' not found in file; available: {list(data.keys())}")


def init_vs_model(vs_true):
    """Create a laterally uniform starting model with a linear depth gradient.

    Use the minimum and maximum reference velocities at the top and bottom.
    """
    nz, nx = vs_true.shape
    vsmin = vs_true.min()
    vsmax = vs_true.max()

    vs_init = np.zeros((nz, nx), dtype=np.float32)
    for i in range(nx):
        vs_init[:, i] = np.linspace(vsmin, vsmax, nz)

    return vs_init


def calparam(vp, vs, den):
    """Return the P-wave modulus, shear modulus and first Lamé parameter.

    Use consistent units for the P-wave speed, S-wave speed and density.
    """
    ca = (vp ** 2) * den
    cm = (vs ** 2) * den
    cl = ca - 2 * cm
    return ca, cm, cl


def pad_model(p0, nbc, isfs=True, pad_top=1):
    """Extend the model by replicating its edges.

    Pad the sides and bottom by nbc cells. Use pad_top cells above a free surface and
    nbc cells otherwise.
    """
    # Extend the columns before filling the rows.
    p = np.concatenate([
        np.tile(p0[:, :1], (1, nbc)),
        p0,
        np.tile(p0[:, -1:], (1, nbc))
    ], axis=1)

    if isfs:
        p = np.concatenate([
            np.tile(p[:1, :], (pad_top, 1)),
            p,
            np.tile(p[-1:, :], (nbc, 1))
        ], axis=0)
    else:
        p = np.concatenate([
            np.tile(p[:1, :], (nbc, 1)),
            p,
            np.tile(p[-1:, :], (nbc, 1))
        ], axis=0)

    return p


def damp_circle(vmin, nzbc, nxbc, nbc, dx, isfs=True, pad_top=1):
    """Build a quadratic damping profile on the padded grid.

    Use the minimum wave speed and grid spacing to set the damping strength. Apply
    radial damping at the corners and omit top damping for a free surface.
    """
    nz = nzbc - nbc - pad_top
    nx = nxbc - 2 * nbc

    a = (nbc - 1) * dx
    kappa = 3.0 * vmin * np.log(1e7) / (2.0 * a)

    # Build the one-dimensional damping profile.
    damp1d = kappa * (np.arange(nbc) * dx / a) ** 2

    damp = np.zeros((nzbc, nxbc))

    for iz in range(pad_top, nz + pad_top):
        damp[iz, :nbc] = damp1d[::-1]
        damp[iz, nx + nbc:] = damp1d

    for ix in range(nbc, nx + nbc):
        if isfs:
            damp[:pad_top, ix] = 0.0
        else:
            damp[:pad_top, ix] = damp1d[::-1]
        damp[nzbc - nbc:, ix] = damp1d

    # Use radial distance where two absorbing boundaries meet.
    if not isfs:
        for iz in range(pad_top):
            for ix in range(nbc):
                dist = np.sqrt((ix - nbc - 1) ** 2 + (iz - pad_top - 1) ** 2)
                damp[iz, ix] = kappa * (dist / nbc) ** 2
        for iz in range(pad_top):
            for ix in range(nx + nbc, nxbc):
                dist = np.sqrt((ix - nx - nbc) ** 2 + (iz - pad_top - 1) ** 2)
                damp[iz, ix] = kappa * (dist / nbc) ** 2

    for iz in range(nz + pad_top + 1, nzbc):
        for ix in range(nbc):
            dist = np.sqrt((ix - nbc - 1) ** 2 + (iz - nz - pad_top) ** 2)
            damp[iz, ix] = kappa * (dist / nbc) ** 2

    for iz in range(nz + pad_top + 1, nzbc):
        for ix in range(nx + nbc, nxbc):
            dist = np.sqrt((ix - nbc - nx) ** 2 + (iz - nz - pad_top) ** 2)
            damp[iz, ix] = kappa * (dist / nbc) ** 2

    return damp


def mat_to_numpy(filepath, varname='model8_2'):
    """Read a named MAT variable as a single-precision NumPy array.

    Try SciPy first and fall back to HDF5 for version 7.3 files.
    """
    try:
        data = loadmat(filepath)
        return np.array(data[varname], dtype=np.float32)
    except Exception:
        # Version 7.3 files use HDF5 storage.
        import h5py
        with h5py.File(filepath, 'r') as f:
            return np.array(f[varname], dtype=np.float32).T  # Transpose the stored dimensions to restore the model orientation.

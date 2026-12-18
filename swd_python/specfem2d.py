"""SPECFEM2D 8.1 elastic P–SV forward/adjoint adapter for AD-SWD.

The standalone serial solver handles wave propagation. Torch handles the
Brocher material map, transfer between grids, time sampling and data objective.
Coordinates and materials use SI. The mesh has a fixed geometry throughout an
inversion and solver work files are private to each forward/adjoint pair.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from .regional import brocher


_GLL_WEIGHTS = np.array([1 / 10, 49 / 90, 32 / 45, 49 / 90, 1 / 10])
_PARAMETER = re.compile(r"^([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*)$")


def read_fortran_record(path, count):
    """Read exactly one GNU Fortran record of float32 or float64 values."""
    path = Path(path)
    blob = path.read_bytes()
    size = len(blob) - 8
    if (size <= 0 or size not in (4 * count, 8 * count)
            or int.from_bytes(blob[:4], "little") != size
            or int.from_bytes(blob[-4:], "little") != size):
        raise ValueError(f"Unexpected SPECFEM2D record size or markers in {path.name}")
    return np.frombuffer(blob, dtype=f"<f{size // count}", count=count, offset=4).copy()


def _write_material_record(path, values, solver_dtype):
    # GLL material inputs use CUSTOM_REAL. Coordinates are exported as REAL(4).
    data = np.asarray(values, dtype=solver_dtype).ravel().tobytes()
    marker = len(data).to_bytes(4, "little")
    Path(path).write_bytes(marker + data + marker)


def _set_parameters(template, parameters, tables=None):
    values = {key.lower(): value for key, value in parameters.items()}
    tables = {key.lower(): value for key, value in (tables or {}).items()}
    seen, result = set(), []
    remaining = 0
    for original in template.splitlines():
        active = original.partition("#")[0].strip()
        match = _PARAMETER.match(active)
        if remaining and active:
            if match:
                raise ValueError("SPECFEM2D parameter table ended early")
            remaining -= 1
            continue
        if match and (key := match[1].lower()) in values:
            seen.add(key)
            result.append(f"{match[1]} = {values[key]}")
            if key in tables:
                remaining = int(match[2])
                result.append(tables[key])
        else:
            result.append(original)
    if remaining or set(values) - seen:
        raise ValueError(f"Incompatible SPECFEM2D template, missing {sorted(set(values) - seen)}")
    return "\n".join(result) + "\n"


def _axis(values, name):
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size < 2 or not np.isfinite(vector).all() or not (np.diff(vector) > 0).all():
        raise ValueError(f"{name} must contain at least two finite, increasing values")
    return vector


def _brackets(axis, samples):
    positions = np.clip(samples, axis[0], axis[-1])
    index = np.searchsorted(axis, positions, side="right").clip(1, axis.size - 1) - 1
    fraction = (positions - axis[index]) / (axis[index + 1] - axis[index])
    return index, fraction


def _regular_values(field, x_m, depth_m, sample_x_m, sample_depth_m):
    x = _axis(x_m, "model x")
    depth = _axis(depth_m, "model depth")
    if field.shape != (depth.size, x.size):
        raise ValueError("Expected Vs with shape (depth, x)")
    i, wx = _brackets(x, sample_x_m)
    j, wz = _brackets(depth, sample_depth_m)
    i = torch.as_tensor(i, device=field.device)
    j = torch.as_tensor(j, device=field.device)
    wx, wz = field.new_tensor(wx), field.new_tensor(wz)
    top = field[j, i] * (1. - wx) + field[j, i + 1] * wx
    bottom = field[j + 1, i] * (1. - wx) + field[j + 1, i + 1] * wx
    return top * (1. - wz) + bottom * wz


def _sample_vertical(displacement, native_time, output_time, quantity):
    time = _axis(native_time, "solver time")
    output_time = _axis(output_time, "requested time")
    if quantity == "velocity":
        if time.size < 3:
            raise ValueError("Velocity sampling needs at least three displacement samples")
        spacing = displacement.new_tensor(time[2:] - time[:-2])[:, None]
        displacement = (displacement[2:] - displacement[:-2]) / spacing
        time = time[1:-1]
    elif quantity != "displacement":
        raise ValueError("Choose displacement or velocity")
    if output_time[0] < time[0] or output_time[-1] > time[-1]:
        raise ValueError("Requested gather extends past SPECFEM2D's time axis")
    index, fraction = _brackets(time, output_time)
    index = torch.as_tensor(index, device=displacement.device)
    weight = displacement.new_tensor(fraction)[:, None]
    return (1. - weight) * displacement[index] + weight * displacement[index + 1]


def _plane_strain_gradient(material, kernels, weights):
    """Convert SPECFEM2D 8.1.0 planar elastic kernels to absolute derivatives."""
    vs, vp, rho = material
    density, shear, bulk = kernels
    # The modulus used to scale the exported bulk kernel is kappa_2D.
    # The stress contraction uses 3-D deviatoric strain, so its volumetric
    # derivative is with respect to kappa_3D = rho*vp**2 - 4*mu/3.
    mu = rho * vs ** 2
    mu_over_bulk = mu / (rho * vp ** 2 - mu)
    grad_vs = 2. * weights * (shear - 4. / 3. * mu_over_bulk * bulk) / vs
    grad_vp = 2. * weights * (1. + mu_over_bulk) * bulk / vp
    grad_rho = weights * (density + shear + (1. - mu_over_bulk / 3.) * bulk) / rho
    return grad_vs, grad_vp, grad_rho


@dataclass(frozen=True)
class _Shot:
    x: float
    burial: float
    receivers: np.ndarray
    receiver_burial: float
    frequency: float
    scale: float
    steps: int
    prepad: float


class Specfem2D:
    """Fixed internal mesh with a traction-free upper boundary and Stacey sides.

    Supply the independently built solver root containing bin/ and DATA/ inputs,
    a piecewise-linear (x, elevation) surface, and bottom elevation in metres.
    The adapter uses a serial build with the standard five GLL nodes per axis.
    For CUDA, pass gpu=True and a single-precision CUDA-enabled build.
    """

    def __init__(self, root, *, surface, bottom_m, elements, dt, scratch=None, timeout=300., gpu=False):
        self.root = Path(root).resolve()
        self.gpu = gpu
        self.gpu_info = None
        self.mesh_exe = self.root / "bin/xmeshfem2D"
        self.solve_exe = self.root / "bin/xspecfem2D"
        self.par_template = (self.root / "DATA/Par_file").read_text()
        self.source_template = (self.root / "DATA/SOURCE").read_text()
        for binary in (self.mesh_exe, self.solve_exe):
            if not binary.is_file():
                raise FileNotFoundError(f"Expected SPECFEM2D solver executable {binary}")
        self.surface = np.array(surface, dtype=np.float64, copy=True)
        if self.surface.ndim != 2 or self.surface.shape[1] != 2 or not np.isfinite(self.surface).all():
            raise ValueError("Provide finite surface points with columns x and elevation")
        x = _axis(self.surface[:, 0], "surface x")
        self.bottom_m = float(bottom_m)
        self.dt, self.timeout = float(dt), float(timeout)
        self.nx, self.nz = elements
        if (not math.isfinite(self.bottom_m) or self.bottom_m >= self.surface[:, 1].min()
                or not all(isinstance(n, (int, np.integer)) and n >= 2 for n in elements)
                or not all(math.isfinite(v) and v > 0 for v in (self.dt, self.timeout))):
            raise ValueError("Invalid spectral-element mesh or time sampling")
        self.scratch = None if scratch is None else Path(scratch).resolve()
        if self.scratch is not None:
            self.scratch.mkdir(parents=True, exist_ok=True)
        self.count = len(_GLL_WEIGHTS) ** 2 * self.nx * self.nz
        self._surface_nodes = None
        center = float((x[0] + x[-1]) / 2.)
        burial = (float(self._elevation(center)) - self.bottom_m) / 3.
        shot = _Shot(center, burial, np.array([center]), burial, 1., 1., 8, 3.)
        with self._workspace() as workspace:
            directory = Path(workspace)
            self._prepare(directory, shot, "default", "binary", False)
            self._execute(directory, self.mesh_exe)
            self._execute(directory, self.solve_exe)
            if self.gpu:
                self.gpu_info = (directory / "OUTPUT_FILES/gpu_device_info.txt").read_text().strip()
            data = directory / "DATA"
            try:
                self.x_gll = read_fortran_record(data / "proc000000_x.bin", self.count)
                self.depth_gll = -read_fortran_record(data / "proc000000_z.bin", self.count)
                jacobian = read_fortran_record(data / "proc000000_jacobian.bin", self.count)
            except FileNotFoundError as error:
                log = (directory / "xspecfem2D.log").read_text(errors="replace")[-3500:]
                raise RuntimeError(f"SPECFEM2D did not export the GLL mesh\n{log}") from error
        if (not np.isfinite(self.x_gll).all() or not np.isfinite(self.depth_gll).all()
                or not np.isfinite(jacobian).all() or np.any(jacobian <= 0.)):
            raise ValueError("SPECFEM2D produced a nonfinite or inverted element")
        weights = np.outer(_GLL_WEIGHTS, _GLL_WEIGHTS).ravel()
        self.weights = jacobian * np.tile(weights, self.nx * self.nz)
        self.material_dtype = jacobian.dtype
        extent = max(1., abs(x[0]), abs(x[-1]), abs(self.bottom_m))
        tolerance = 2. * np.finfo(np.float32).eps * extent
        # Recover the native quadratic surface from its two endpoints and
        # midpoint per element. STATIONS uses explicit physical z values.
        half_step = (x[-1] - x[0]) / (2 * self.nx)
        scaled = (self.x_gll.astype(np.float64) - x[0]) / half_step
        node = np.rint(scaled).astype(np.int64)
        control_node = np.abs(scaled - node) <= tolerance / half_step
        surface_nodes = np.full(2 * self.nx + 1, -np.inf)
        np.maximum.at(surface_nodes, node[control_node], -self.depth_gll[control_node])
        if not np.isfinite(surface_nodes).all():
            raise ValueError("The GLL coordinates do not describe the expected internal mesh")
        self._surface_nodes = surface_nodes
        self._absorbing_edge = ((np.abs(self.x_gll - x[0]) <= tolerance)
                                | (np.abs(self.x_gll - x[-1]) <= tolerance)
                                | (np.abs(self.depth_gll + self.bottom_m) <= tolerance))
        self._boundary_vs = None

    def set_boundary_reference(self, initial_vs, x_m, depth_m):
        """Fix the outer absorbing-edge material to a shared reference Vs.

        Stacey boundary tractions depend on the edge material. The native
        volume kernels describe sensitivities at fixed absorbing impedance.
        """
        with torch.no_grad():
            sampled = _regular_values(initial_vs, x_m, depth_m, self.x_gll, self.depth_gll)
            self._boundary_vs = sampled.cpu().clone()

    def _workspace(self):
        return tempfile.TemporaryDirectory(prefix="adswd-specfem2d-", dir=self.scratch)

    def _elevation(self, x):
        if self._surface_nodes is None:
            return np.interp(x, self.surface[:, 0], self.surface[:, 1])
        left, right = self.surface[0, 0], self.surface[-1, 0]
        relative = np.clip((np.asarray(x) - left) / (right - left) * self.nx, 0., self.nx)
        element = np.minimum(relative.astype(np.int64), self.nx - 1)
        fraction = relative - element
        nodes = self._surface_nodes
        return ((1. - fraction) * (1. - 2. * fraction) * nodes[2 * element]
                + 4. * fraction * (1. - fraction) * nodes[2 * element + 1]
                + fraction * (2. * fraction - 1.) * nodes[2 * element + 2])

    def _parameters(self, shot, model, save_model, save_forward, simulation_type):
        boolean = lambda positive: ".true." if positive else ".false."
        values = {
            "title": "AD-SWD elastic P-SV",
            "SIMULATION_TYPE": simulation_type, "NOISE_TOMOGRAPHY": 0,
            "SAVE_FORWARD": boolean(save_forward), "NPROC": 1, "NSTEP": shot.steps,
            "DT": f"{self.dt:.17g}", "time_stepping_scheme": 1, "P_SV": ".true.", "AXISYM": ".false.",
            "NGNOD": 9, "setup_with_binary_database": 0, "MODEL": model, "SAVE_MODEL": save_model,
            "ATTENUATION_VISCOELASTIC": ".false.", "ATTENUATION_VISCOACOUSTIC": ".false.",
            "UNDO_ATTENUATION_AND_OR_PML": ".false.", "NO_BACKWARD_RECONSTRUCTION": ".false.",
            "NSOURCES": 1, "force_normal_to_surface": ".false.", "initialfield": ".false.",
            "seismotype": 1, "NTSTEP_BETWEEN_OUTPUT_SEISMOS": shot.steps,
            "NTSTEP_BETWEEN_OUTPUT_SAMPLE": 1, "USER_T0": f"{shot.prepad:.17g}",
            "USE_TRICK_FOR_BETTER_PRESSURE": ".false.",
            "save_ASCII_seismograms": ".true.", "save_binary_seismograms_single": ".false.",
            "save_binary_seismograms_double": ".false.", "SU_FORMAT": ".false.",
            "use_existing_STATIONS": ".true.", "anglerec": 0., "rec_normal_to_surface": ".false.",
            "save_ASCII_kernels": ".false.", "NTSTEP_BETWEEN_COMPUTE_KERNELS": 1,
            "APPROXIMATE_HESS_KL": ".false.", "PML_BOUNDARY_CONDITIONS": ".false.",
            "STACEY_ABSORBING_CONDITIONS": ".true.", "ADD_PERIODIC_CONDITIONS": ".false.",
            "read_external_mesh": ".false.",
            "interfacesfile": "interfaces.dat", "xmin": self.surface[0, 0],
            "xmax": self.surface[-1, 0], "nx": self.nx,
            "absorbbottom": ".true.", "absorbtop": ".false.",
            "absorbright": ".true.", "absorbleft": ".true.", "nbmodels": 1, "nbregions": 1,
            "NTSTEP_BETWEEN_OUTPUT_INFO": shot.steps, "output_grid_Gnuplot": ".false.",
            "output_grid_ASCII": ".false.", "output_color_image": ".false.",
            "output_postscript_snapshot": ".false.", "output_wavefield_dumps": ".false.",
            "GPU_MODE": boolean(self.gpu), "NUMBER_OF_SIMULTANEOUS_RUNS": 1,
        }
        tables = {
            "nbmodels": "1 1 2400 3000 1700 0 0 9999 9999 0 0 0 0 0 0",
            "nbregions": f"1 {self.nx} 1 {self.nz} 1",
        }
        return _set_parameters(self.par_template, values, tables)

    def _prepare(self, directory, shot, model, save_model, save_forward):
        data = directory / "DATA"
        data.mkdir()
        (directory / "OUTPUT_FILES").mkdir()
        (data / "Par_file").write_text(self._parameters(shot, model, save_model, save_forward, 1))
        interfaces = ["2", "2", f"{self.surface[0, 0]:.17g} {self.bottom_m:.17g}",
                      f"{self.surface[-1, 0]:.17g} {self.bottom_m:.17g}", str(len(self.surface))]
        interfaces += [f"{x:.17g} {height:.17g}" for x, height in self.surface]
        interfaces.append(str(self.nz))
        (data / "interfaces.dat").write_text("\n".join(interfaces) + "\n")
        # A 1 mm inset places a zero-burial point inside the domain despite
        # rounding of the exported single-precision geometry.
        source_z = self._elevation(shot.x) - max(shot.burial, .001)
        source = {
            "source_surf": ".false.",
            "xs": f"{shot.x:.17g}", "zs": f"{source_z:.17g}",
            "source_type": 1, "time_function_type": 1, "f0": f"{shot.frequency:.17g}",
            "tshift": 0., "anglesource": 0., "factor": f"{shot.scale:.17g}", "vx": 0., "vz": 0.,
        }
        (data / "SOURCE").write_text(_set_parameters(self.source_template, source))
        rows = [f"R{index:04d} AS {x:.17g} {height - max(shot.receiver_burial, .001):.17g} 0.0 0.0"
                for index, (x, height) in enumerate(zip(shot.receivers, self._elevation(shot.receivers)))]
        (data / "STATIONS").write_text("\n".join(rows) + "\n")

    def _execute(self, directory, executable):
        log = directory / f"{executable.name}.log"
        try:
            with log.open("w") as stream:
                subprocess.run([str(executable)], cwd=directory, stdout=stream, stderr=subprocess.STDOUT,
                               check=True, timeout=self.timeout)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            raise RuntimeError(f"{executable.name}: {error}\n{log.read_text(errors='replace')[-3500:]}") from error
        if self.gpu and executable == self.solve_exe:
            solver_log = directory / "OUTPUT_FILES/output_solver.txt"
            log_text = log.read_text(errors="replace")
            if solver_log.is_file():
                log_text += solver_log.read_text(errors="replace")
            device = directory / "OUTPUT_FILES/gpu_device_info.txt"
            if "GPU_MODE Active." not in log_text or not device.is_file() or device.stat().st_size == 0:
                raise RuntimeError(f"SPECFEM2D did not confirm CUDA execution\n{log_text[-3500:]}")

    def _forward(self, directory, shot, materials, save_forward):
        self._prepare(directory, shot, "gll", "default", save_forward)
        for name, values in zip(("vs", "vp", "rho"), materials):
            _write_material_record(directory / "DATA" / f"proc000000_{name}.bin", values, self.material_dtype)
        self._execute(directory, self.mesh_exe)
        self._execute(directory, self.solve_exe)
        store = directory / "OUTPUT_FILES"
        traces = []
        time = None
        for receiver in range(len(shot.receivers)):
            files = list(store.glob(f"AS.R{receiver:04d}.*Z.semd"))
            if len(files) != 1:
                log = (directory / "xspecfem2D.log").read_text(errors="replace")
                raise RuntimeError(f"Missing unique vertical displacement for receiver {receiver}\n{log[-3500:]}")
            values = np.loadtxt(files[0], ndmin=2)
            if values.shape != (shot.steps, 2) or not np.isfinite(values).all():
                raise ValueError(f"Invalid SPECFEM2D time series in {files[0].name}")
            if time is None:
                time = values[:, 0]
            elif not np.array_equal(time, values[:, 0]):
                raise ValueError("SPECFEM2D receivers used different sampling times")
            traces.append(values[:, 1])
        if not np.allclose(np.diff(time), self.dt, rtol=1e-6, atol=1e-10):
            raise ValueError("SPECFEM2D output sampling differs from the configured step")
        return time, np.column_stack(traces)

    def _backward(self, directory, shot, time, upstream, materials):
        sem = directory / "SEM"
        sem.mkdir(exist_ok=True)
        zero = np.column_stack((time, np.zeros_like(time)))
        for receiver, gradient in enumerate(upstream.T):
            basename = f"AS.R{receiver:04d}"
            for component in ("BXX", "BXY"):
                np.savetxt(sem / f"{basename}.{component}.adj", zero)
            # The kernel integral includes dt, and the solver reverses time internally.
            np.savetxt(sem / f"{basename}.BXZ.adj", np.column_stack((time, gradient / self.dt)))
        (directory / "DATA/Par_file").write_text(self._parameters(shot, "gll", "default", False, 3))
        kernels = [directory / "OUTPUT_FILES" / f"proc000000_{name}_kernel.bin"
                   for name in ("rho", "mu", "kappa")]
        for kernel in kernels:
            kernel.unlink(missing_ok=True)
        self._execute(directory, self.mesh_exe)
        self._execute(directory, self.solve_exe)
        if not all(path.is_file() for path in kernels):
            log = (directory / "xspecfem2D.log").read_text(errors="replace")
            raise RuntimeError(f"SPECFEM2D did not write all elastic kernels\n{log[-3500:]}")
        return _plane_strain_gradient(materials, [read_fortran_record(path, self.count) for path in kernels],
                                      self.weights)

    def gather(self, vs, x_m, depth_m, source_x_m, receiver_x_m, *, sample_times_s, source_frequency_hz,
               source_depth_m, receiver_depth_m=0., source_scale=1., quantity="velocity"):
        """Return a differentiable (time, receiver) globally vertical tensor.

        Model depth is positive below the common zero datum. Use the top-row
        value above the datum. Source and receiver burials use the local surface.
        """
        time = _axis(sample_times_s, "requested time")
        source = float(source_x_m)
        receivers = np.asarray(receiver_x_m, dtype=np.float64)
        positions = np.r_[source, receivers]
        if (receivers.ndim != 1 or not receivers.size or not np.isfinite(positions).all()
                or np.any(positions <= self.surface[0, 0]) or np.any(positions >= self.surface[-1, 0])):
            raise ValueError("Place the source and receivers inside both lateral mesh boundaries")
        geometry = self._elevation(positions) - np.r_[source_depth_m, np.full(receivers.size, receiver_depth_m)]
        if (not np.isfinite(geometry).all() or np.any(geometry <= self.bottom_m)
                or min(source_depth_m, receiver_depth_m) < 0.):
            raise ValueError("Source and receiver burial must be within the solid mesh")
        frequency, scale = float(source_frequency_hz), float(source_scale)
        if (not math.isfinite(frequency) or frequency <= 0. or not math.isfinite(scale) or scale == 0.
                or quantity not in ("displacement", "velocity") or vs.dtype not in (torch.float32, torch.float64)):
            raise ValueError("Invalid waveform, recording quantity, or material dtype")
        prepad = max(2. / frequency, 2. * self.dt - time[0])
        steps = math.ceil((prepad + time[-1]) / self.dt) + 3
        shot = _Shot(source, float(source_depth_m), receivers.copy(), float(receiver_depth_m),
                     frequency, scale, steps, prepad)
        values = _regular_values(vs, x_m, depth_m, self.x_gll, self.depth_gll)
        if self._boundary_vs is None:
            if values.requires_grad:
                raise ValueError("Set a fixed absorbing-edge model with set_boundary_reference before inversion")
        else:
            edge = torch.as_tensor(self._absorbing_edge, device=values.device)
            values = torch.where(edge, self._boundary_vs.to(values), values)
        vp, rho = brocher(values)
        time_native, displacement = _NativeGather.apply(values, vp, rho, self, shot)
        return _sample_vertical(displacement, time_native.numpy(), time, quantity)


class _NativeGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, vs, vp, rho, solver, shot):
        material = tuple(values.detach().cpu().numpy().astype(solver.material_dtype) for values in (vs, vp, rho))
        if not all(np.isfinite(values).all() and np.all(values > 0.) for values in material):
            raise ValueError("SPECFEM2D requires finite positive elastic materials")
        if np.any(material[1] <= np.sqrt(4. / 3.) * material[0]):
            raise ValueError("The elastic bulk modulus must be positive")
        save_forward = any(ctx.needs_input_grad[:3])
        workspace = solver._workspace()
        try:
            time, displacement = solver._forward(Path(workspace.name), shot, material, save_forward)
        except BaseException:
            workspace.cleanup()
            raise
        if save_forward:
            ctx.workspace = workspace
            ctx.solver, ctx.shot, ctx.time, ctx.material = solver, shot, time, material
        else:
            workspace.cleanup()
        timeline = torch.from_numpy(time)
        ctx.mark_non_differentiable(timeline)
        return timeline, vs.new_tensor(displacement)

    @staticmethod
    @once_differentiable
    def backward(ctx, _time_gradient, displacement_gradient):
        gradients = ctx.solver._backward(
            Path(ctx.workspace.name), ctx.shot, ctx.time, displacement_gradient.detach().cpu().numpy(), ctx.material,
        )
        if not all(np.isfinite(value).all() for value in gradients):
            raise ValueError("Nonfinite SPECFEM2D elastic gradient")
        return (*[displacement_gradient.new_tensor(value) for value in gradients], None, None)

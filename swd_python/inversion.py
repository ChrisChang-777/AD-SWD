"""Invert dispersion curves using differentiable elastic wave propagation."""

import torch
import numpy as np

from .utils import ricker_wavelet, smooth2d, load_mat_model, init_vs_model, create_boundary_taper
from .forward import elastic_forward_single_shot, generate_observed_data
from .radon import compute_dispersion_spectrum, compute_dispersion_spectrum_numpy
from .picking import (
    softmax_dispersion_pick, compute_swd_loss,
    lh_disp_pick, fdc_pick, argmax_pick
)


class SWDInversion:
    """Estimate a two-dimensional shear velocity model from shot gathers.

    Use line search, Adam or L-BFGS to update the model. Each optimizer manages the
    offset window and records model and residual histories.
    """

    def __init__(self, vs_true, params=None):
        """Set up the model, acquisition geometry and inversion parameters.

        Supply vs_true as a depth-by-distance NumPy array in metres per second. Its
        velocity range defines the model bounds and starting depth gradient. Entries in
        params override the defaults.
        """
        self.vs_true = vs_true.astype(np.float32)
        self.nz, self.nx = vs_true.shape

        self.vsmin = float(vs_true.min())
        self.vsmax = float(vs_true.max())
        self.vpmin = self.vsmin * 1.732
        self.vpmax = self.vsmax * 1.732

        default_params = {
            'fr': 30,               # Ricker peak frequency in Hz
            'dx': 1.0,             # Grid spacing in metres
            'nbc': 40,             # Boundary width overridden by the later padding setting
            'ds': 4,               # Shot spacing in cells
            'dg': 2,               # Receiver spacing in cells
            'vp_vs_ratio': 1.732,  # P-wave to S-wave speed ratio
            'free_surface': True,  # Enable the free surface
            'pml_width': 40,       # PML width in cells
            'accuracy': 4,         # Spatial finite-difference order

            # Radon transform
            'df': 0.1,             # Frequency spacing in Hz
            'fmin': 10,            # Lowest frequency in Hz
            'fmax': 80,            # Highest frequency in Hz
            'offset': 60,          # Initial window size in traces
            'offmin': 3,           # Minimum window size in traces
            'm': 0,                # Near offset in receiver intervals
            'w': 3,                # Window margin in receiver intervals

            # Inversion and curve picking
            'pur': -0.05,          # Initial step scale
            'err': 0.01,           # Threshold for reducing the offset
            'SoftArgNorm': 1e4,    # Softmax sharpness
            'iteration': 90,       # Maximum iterations
            'smoothZ': 1,          # Vertical smoothing radius
            'smoothX': 2,          # Horizontal smoothing radius
            'pickMethod': 1,       # Use 1 for FDC or 2 for the column maximum
            'pickMethodAD': 'softmax',  # Differentiable picker for synthetic data
            'lpPower': 50,         # Exponent for power-weighted picking
            'contrastC': 5.0,    # Set to one to disable contrast stretching
            'gaussianHalfWindow': 10,  # Half-width in velocity bins
            'ini': 10,             # One-based FDC seed column
            'device': 'cuda',      # Preferred compute device

            # Optimizer settings
            'optimizer': 'line_search',  # Choose line_search, adam or lbfgs
            'lr': None,            # Infer the initial learning rate when omitted
            'adam_beta1': 0.9,
            'adam_beta2': 0.999,
            'adam_weight_decay': 0,
            'lbfgs_max_iter': 20,  # Inner iterations per step
            'lbfgs_history_size': 10,  # Number of correction pairs
            'grad_clip': None,     # Disable clipping with None
            'adam_offset_patience': 3,  # Stalled steps before reducing the offset
            # Learning rate schedule
            'lr_scheduler': 'plateau',  # Choose plateau, cosine or None
            'lr_patience': 3,           # Plateau patience in steps
            'lr_factor': 0.5,           # Learning rate reduction factor
            'nbc': 10,               # Padding between the model and the PML in cells
            'taper_width': 0,        # Taper width in cells, disabled at zero
            'illumination_compensation': True,
            'illum_eps': 0.01,                   # Limit amplification in poorly illuminated regions
        }

        if params is not None:
            default_params.update(params)
        self.params = default_params

        device_str = self.params['device']
        if device_str == 'cuda' and not torch.cuda.is_available():
            print("CUDA not available, falling back to CPU")
            device_str = 'cpu'
            self.params['device'] = 'cpu'
        self.device = torch.device(device_str)
        if self.device.type == 'cuda':
            print(f"Using GPU: {torch.cuda.get_device_name(0)}")

        self._compute_time_params()

        self._setup_acquisition()

        self.vs = init_vs_model(vs_true)
        self.vp = self.vs * self.params['vp_vs_ratio']

        # Update the P-wave speed with the shear velocity at a fixed ratio.

        self.source_wavelet, _ = ricker_wavelet(
            self.params['fr'], self.dt, self.nt)

        self.vmin_rt = int(self.vsmin / 2)
        self.vmax_rt = int(self.vsmax * 1.2)
        self.np_vel = self.vmax_rt - self.vmin_rt + 1

        self.freq = np.arange(self.params['fmin'],
                              self.params['fmax'] + self.params['df'],
                              self.params['df'])
        self.npair = len(self.freq)

        # Use one-based velocity rows for softmax picking.
        self.space_M = torch.linspace(
            1, self.np_vel, self.np_vel, device=self.device
        ).unsqueeze(1).expand(-1, self.npair)

        self.vs_all = []
        self.dk_vs_all = []
        self.residual_history = []
        self.offset_history = []

        self.seismo_obs = None

        # Taper edge gradients near the absorbing boundaries.
        taper_width = self.params['taper_width']
        if taper_width > 0:
            self.taper = create_boundary_taper(self.nz, self.nx, taper_width)
        else:
            self.taper = np.ones((self.nz, self.nx), dtype=np.float32)

    def _compute_time_params(self):
        """Set the time step and record length for the current model and acquisition."""
        self.dt = self.params['dx'] / self.vpmax * 0.5
        self.dtx = self.dt / self.params['dx']
        nt_wf = 5
        self.nt = int((self.nx * self.params['dx'] / self.vsmin / self.dt + 1000) // 10 * 10 - 500)
        self.nt = max(self.nt, 100)

    def _setup_acquisition(self):
        """Set up zero-based source and receiver coordinates and shot spacing."""
        ds = self.params['ds']
        dg = self.params['dg']

        source_depth = 1 if self.params['free_surface'] else 0
        self.sx_list = list(range(0, self.nx, ds))
        self.sz_list = [source_depth] * len(self.sx_list)
        self.ns = len(self.sx_list)

        receiver_depth = 1 if self.params['free_surface'] else 0
        self.gx = list(range(0, self.nx, dg))
        self.gz = [receiver_depth] * len(self.gx)
        self.ng = len(self.gx)

        # Express shot spacing in receiver intervals.
        self.M = ds // dg

        # Defer the illumination calculation until the first gradient evaluation.
        self._illum_map = None
        self._raw_grad = None  # Retain the gradient before illumination compensation.

    def _compute_illumination(self):
        """Estimate normalized source illumination from geometric spreading."""
        X, Z = np.meshgrid(np.arange(self.nx), np.arange(self.nz))
        dx = self.params['dx']
        illum = np.zeros((self.nz, self.nx), dtype=np.float32)

        for ishot in range(self.ns):
            sx = self.sx_list[ishot] * dx
            sz = self.sz_list[ishot] * dx
            r = np.sqrt((X * dx - sx) ** 2 + (Z * dx - sz) ** 2).astype(np.float32)
            # Approximate geometric spreading in two dimensions.
            illum += 1.0 / (r + dx)

        illum = illum / illum.max()
        return illum

    def _rtr_condition(self, ishot):
        """Check whether the shot has enough receivers for a right-side window."""
        m = self.params['m']
        w = self.params['w']
        M = self.M
        return ishot < self.ns - int(m / M) - round(w / M)

    def _rtl_condition(self, ishot):
        """Check whether the shot has enough receivers for a left-side window."""
        m = self.params['m']
        w = self.params['w']
        M = self.M
        return ishot >= round(w / M) + int(m / M)

    def prepare_observed_data(self, seismo_obs=None):
        """Load observed gathers or simulate them from the reference model.

        Supply seismo_obs as a dictionary keyed by zero-based shot number. Each 'w'
        entry holds the vertical gather with time rows and receiver columns.
        """
        if seismo_obs is not None:
            self.seismo_obs = seismo_obs
        else:
            print("Generating observed data with the true model...")
            self.seismo_obs = generate_observed_data(
                self.vs_true, self.params['dx'], self.dt,
                self.sx_list, self.sz_list, self.gx, self.gz,
                self.source_wavelet,
                vp_vs_ratio=self.params['vp_vs_ratio'],
                pml_width=self.params['pml_width'],
                free_surface=self.params['free_surface'],
                accuracy=self.params['accuracy'],
                pml_freq=self.params['fr'],
                device=self.device,
                pad_width=self.params['nbc'],
            )
            print(f"Observed data generated, {self.ns} shots in total")

    def _compute_observed_dispersion(self, offset):
        """Pick observed curves for the current offset window.

        Return right and left arrays with frequency rows and shot columns.
        """
        m = self.params['m']
        M = self.M

        cr_obs_right = np.ones((self.npair, self.ns)) * self.vmin_rt
        cr_obs_left = np.ones((self.npair, self.ns)) * self.vmin_rt

        for ishot in range(self.ns):
            seismo_w = self.seismo_obs[ishot]['w']

            # Right-side gathers
            if self._rtr_condition(ishot):
                ml, _ = compute_dispersion_spectrum_numpy(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='right')
                _, cr = lh_disp_pick(
                    ml, self.vmin_rt,
                    cr_obs_right[:, ishot],
                    method=self.params['pickMethod'],
                    ini=self.params['ini'])
                cr_obs_right[:, ishot] = cr

            # Left-side gathers
            if self._rtl_condition(ishot):
                ml, _ = compute_dispersion_spectrum_numpy(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='left')
                _, cr = lh_disp_pick(
                    ml, self.vmin_rt,
                    cr_obs_left[:, ishot],
                    method=self.params['pickMethod'],
                    ini=self.params['ini'])
                cr_obs_left[:, ishot] = cr

        return cr_obs_right, cr_obs_left

    def _build_pick_kwargs(self, device=None):
        """Collect keyword arguments for the selected differentiable picker."""
        pick_method = self.params['pickMethodAD']
        pick_kwargs = {}
        if pick_method == 'softmax':
            pick_kwargs['SoftArgNorm'] = self.params['SoftArgNorm']
            pick_kwargs['space_M'] = self.space_M.to(device or self.device)
        elif pick_method == 'lppower':
            pick_kwargs['p'] = self.params['lpPower']
            pick_kwargs['contrast_c'] = self.params['contrastC']
        elif pick_method == 'gaussian':
            pick_kwargs['half_window'] = self.params['gaussianHalfWindow']
        return pick_kwargs

    def _compute_gradient_autograd(self, vs_tensor, offset, cr_obs_right, cr_obs_left):
        """Accumulate shear velocity gradients one shot at a time.

        Return the gradient with optional illumination compensation and the mean
        positive right-side pick misfit.
        """
        m = self.params['m']
        M = self.M
        pick_method = self.params['pickMethodAD']
        pick_kwargs = self._build_pick_kwargs(vs_tensor.device)

        if not vs_tensor.requires_grad:
            vs_tensor.requires_grad_(True)
        if vs_tensor.grad is not None:
            vs_tensor.grad.zero_()

        res_r = np.zeros(self.ns)
        res_r_fdc = np.zeros(self.ns)
        shot_count = 0

        source_wavelet_t = torch.tensor(
            self.source_wavelet, dtype=torch.float32, device=self.device)

        for ishot in range(self.ns):
            seismo_u, seismo_w = elastic_forward_single_shot(
                vs_tensor, self.params['dx'], self.dt,
                self.sx_list[ishot], self.sz_list[ishot],
                self.gx, self.gz, source_wavelet_t,
                vp_vs_ratio=self.params['vp_vs_ratio'],
                pml_width=self.params['pml_width'],
                free_surface=self.params['free_surface'],
                accuracy=self.params['accuracy'],
                pml_freq=self.params['fr'],
                pad_width=self.params['nbc'],
            )

            shot_loss = None

            # Right-side window
            if self._rtr_condition(ishot):
                ml_norm, ml_raw, info = compute_dispersion_spectrum(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='right')

                if info['valid']:
                    cr_obs_t = torch.tensor(
                        cr_obs_right[:, ishot],
                        dtype=torch.float32, device=vs_tensor.device)
                    loss_r, cr_pred_r = compute_swd_loss(
                        ml_raw, cr_obs_t, self.vmin_rt,
                        method=pick_method, **pick_kwargs)
                    shot_loss = loss_r if shot_loss is None else shot_loss + loss_r

                    with torch.no_grad():
                        res_r[ishot] = torch.mean(
                            (cr_pred_r - cr_obs_t) ** 2).item()
                        # Track the right-side pick misfit for offset control.
                        ml_norm_np = ml_norm.detach().cpu().numpy()
                        res_fdc, _ = lh_disp_pick(
                            ml_norm_np, self.vmin_rt,
                            cr_obs_right[:, ishot],
                            method=self.params['pickMethod'],
                            ini=self.params['ini'])
                        res_r_fdc[ishot] = res_fdc

            # Left-side window
            if self._rtl_condition(ishot):
                ml_norm, ml_raw, info = compute_dispersion_spectrum(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='left')

                if info['valid']:
                    cr_obs_t = torch.tensor(
                        cr_obs_left[:, ishot],
                        dtype=torch.float32, device=vs_tensor.device)
                    loss_l, cr_pred_l = compute_swd_loss(
                        ml_raw, cr_obs_t, self.vmin_rt,
                        method=pick_method, **pick_kwargs)
                    shot_loss = loss_l if shot_loss is None else shot_loss + loss_l

            # Release each shot's computation graph after backpropagation.
            if shot_loss is not None:
                shot_loss.backward(retain_graph=False)
                shot_count += 1

        if vs_tensor.grad is None:
            dk_vs = np.zeros_like(self.vs)
            print("  WARNING: gradient is None! The autograd graph is broken; no shot propagated gradients.")
        else:
            dk_vs = vs_tensor.grad.detach().cpu().numpy()

            # Compensate for illumination before smoothing the gradient.
            if self.params.get('illumination_compensation', False):
                if self._illum_map is None:
                    self._illum_map = self._compute_illumination()
                self._raw_grad = dk_vs.copy()
                eps = self.params.get('illum_eps', 0.01)
                dk_vs = dk_vs / (self._illum_map + eps)

            g_norm = np.sqrt(np.sum(dk_vs ** 2))
            if g_norm == 0:
                print("  WARNING: gradient is zero! The autograd graph may be broken.")
            else:
                print(f"  Gradient norm: {g_norm:.6e}, gradient range: [{dk_vs.min():.6e}, {dk_vs.max():.6e}]")

        total_res = np.mean(res_r_fdc[res_r_fdc > 0]) if np.any(res_r_fdc > 0) else 0.0
        return dk_vs, total_res

    def _compute_loss_for_optimizer(self, vs_param, offset, cr_obs_right, cr_obs_left):
        """Accumulate gradients from both sides of each shot in vs_param.grad.

        Return the total loss as a scalar and the right-side pick misfit used to adjust
        the offset window.
        """
        m = self.params['m']
        M = self.M
        pick_method = self.params['pickMethodAD']
        pick_kwargs = self._build_pick_kwargs(vs_param.device)

        total_loss_val = 0.0
        res_r_fdc = np.zeros(self.ns)
        source_wavelet_t = torch.tensor(
            self.source_wavelet, dtype=torch.float32, device=self.device)

        for ishot in range(self.ns):
            seismo_u, seismo_w = elastic_forward_single_shot(
                vs_param, self.params['dx'], self.dt,
                self.sx_list[ishot], self.sz_list[ishot],
                self.gx, self.gz, source_wavelet_t,
                vp_vs_ratio=self.params['vp_vs_ratio'],
                pml_width=self.params['pml_width'],
                free_surface=self.params['free_surface'],
                accuracy=self.params['accuracy'],
                pml_freq=self.params['fr'],
                pad_width=self.params['nbc'],
            )

            shot_loss = None

            # Right-side window
            if self._rtr_condition(ishot):
                ml_norm, ml_raw, info = compute_dispersion_spectrum(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='right')

                if info['valid']:
                    cr_obs_t = torch.tensor(
                        cr_obs_right[:, ishot],
                        dtype=torch.float32, device=vs_param.device)
                    loss_r, cr_pred_r = compute_swd_loss(
                        ml_raw, cr_obs_t, self.vmin_rt,
                        method=pick_method, **pick_kwargs)
                    shot_loss = loss_r if shot_loss is None else shot_loss + loss_r

                    # Use the same diagnostic as the line search.
                    with torch.no_grad():
                        ml_norm_np = ml_norm.detach().cpu().numpy()
                        res_fdc, _ = lh_disp_pick(
                            ml_norm_np, self.vmin_rt,
                            cr_obs_right[:, ishot],
                            method=self.params['pickMethod'],
                            ini=self.params['ini'])
                        res_r_fdc[ishot] = res_fdc

            # Left-side window
            if self._rtl_condition(ishot):
                ml_norm, ml_raw, info = compute_dispersion_spectrum(
                    seismo_w, ishot, self.params['df'], self.dt,
                    self.np_vel, self.vmin_rt, self.vmax_rt,
                    self.params['fmin'], self.params['fmax'],
                    self.ng, self.params['dg'] * self.params['dx'],
                    offset, m, M, side='left')

                if info['valid']:
                    cr_obs_t = torch.tensor(
                        cr_obs_left[:, ishot],
                        dtype=torch.float32, device=vs_param.device)
                    loss_l, cr_pred_l = compute_swd_loss(
                        ml_raw, cr_obs_t, self.vmin_rt,
                        method=pick_method, **pick_kwargs)
                    shot_loss = loss_l if shot_loss is None else shot_loss + loss_l

            # Accumulate gradients without keeping earlier shots in memory.
            if shot_loss is not None:
                shot_loss.backward(retain_graph=False)
                total_loss_val += shot_loss.item()

        fdc_residual = np.mean(res_r_fdc[res_r_fdc > 0]) if np.any(res_r_fdc > 0) else 0.0
        return total_loss_val, fdc_residual

    def _compute_residual(self, vs_model, offset, cr_obs_right, cr_obs_left):
        """Return the mean positive pick misfit for right-side windows.

        Return zero if there are no positive residuals.
        """
        m = self.params['m']
        M = self.M

        vs_t = torch.tensor(vs_model, dtype=torch.float32, device=self.device)
        res_r = np.zeros(self.ns)

        source_wavelet_t = torch.tensor(
            self.source_wavelet, dtype=torch.float32, device=self.device)

        for ishot in range(self.ns):
            with torch.no_grad():
                seismo_u, seismo_w = elastic_forward_single_shot(
                    vs_t, self.params['dx'], self.dt,
                    self.sx_list[ishot], self.sz_list[ishot],
                    self.gx, self.gz, source_wavelet_t,
                    vp_vs_ratio=self.params['vp_vs_ratio'],
                    pml_width=self.params['pml_width'],
                    free_surface=self.params['free_surface'],
                    accuracy=self.params['accuracy'],
                    pml_freq=self.params['fr'],
                    pad_width=self.params['nbc'],
                )

                seismo_w_np = seismo_w.detach().cpu().numpy()

                # Use right-side picks for the offset diagnostic.
                if self._rtr_condition(ishot):
                    ml_norm, _ = compute_dispersion_spectrum_numpy(
                        seismo_w_np, ishot, self.params['df'], self.dt,
                        self.np_vel, self.vmin_rt, self.vmax_rt,
                        self.params['fmin'], self.params['fmax'],
                        self.ng, self.params['dg'] * self.params['dx'],
                        offset, m, M, side='right')
                    res, _ = lh_disp_pick(
                        ml_norm, self.vmin_rt,
                        cr_obs_right[:, ishot],
                        method=self.params['pickMethod'],
                        ini=self.params['ini'])
                    res_r[ishot] = res

        valid_res = res_r[res_r > 0]
        return np.mean(valid_res) if len(valid_res) > 0 else 0.0

    def _line_search(self, vs, dk_vs, alpha, f1, res0, offset, cr_obs_right, cr_obs_left):
        """Choose a step by bracketing the minimum and fitting a quadratic.

        Constrain trial velocities to the model bounds. Return the selected model and
        its residual.
        """
        vs1 = vs + alpha * f1 * dk_vs
        vs1 = np.clip(vs1, self.vsmin, self.vsmax)
        res1 = self._compute_residual(vs1, offset, cr_obs_right, cr_obs_left)
        print(f"  Line search: f1={f1:.4f}, res1={res1:.6f}")

        if res1 > res0:
            # Shrink the step if the residual increases.
            f2 = f1
            res2 = res1
            while res1 > res0 and f1 > 1e-4:
                f2 = f1
                res2 = res1
                f1 = f1 * 0.5
                vs1 = vs + alpha * f1 * dk_vs
                vs1 = np.clip(vs1, self.vsmin, self.vsmax)
                res1 = self._compute_residual(vs1, offset, cr_obs_right, cr_obs_left)
                print(f"  Line search: f1={f1:.6f}, res1={res1:.6f}")
        else:
            # Try a longer step after a successful trial.
            f2 = f1 * 2
            vs2 = vs + alpha * f2 * dk_vs
            vs2 = np.clip(vs2, self.vsmin, self.vsmax)
            res2 = self._compute_residual(vs2, offset, cr_obs_right, cr_obs_left)
            print(f"  Line search: f2={f2:.4f}, res2={res2:.6f}")

        # Fit a quadratic to the trial residuals.
        denom = 2 * res0 * (f1 - f2) + 2 * res1 * f2 - 2 * res2 * f1
        if abs(denom) > 1e-30:
            gama = (f1**2 * (res0 - res2) + f2**2 * (res1 - res0)) / denom
        else:
            gama = f1

        if np.isinf(gama) or np.isnan(gama):
            gama = f1

        print(f"  Quadratic interpolation: gamma={gama:.6f}, step={gama*alpha:.6f}")

        vs_gama = vs + alpha * gama * dk_vs
        vs_gama = np.clip(vs_gama, self.vsmin, self.vsmax)
        res3 = self._compute_residual(vs_gama, offset, cr_obs_right, cr_obs_left)
        print(f"  Line search: gamma={gama:.6f}, res3={res3:.6f}")

        # Compare the interpolated step with the sampled candidates.
        if res3 > res1 or res3 > res2:
            if res1 > res2:
                gama = f2
                res1 = res2
            else:
                gama = f1
        else:
            res1 = res3

        vs_new = vs + alpha * gama * dk_vs
        vs_new = np.clip(vs_new, self.vsmin, self.vsmax)
        res_new = res1

        return vs_new, res_new

    def run(self, iterations=None, callback=None):
        """Run the selected optimizer and return the final model and residual history.

        The optional iterations argument overrides the configured iteration count. After
        each step, the callback receives the iteration index, current model and
        residual.
        """
        if iterations is None:
            iterations = self.params['iteration']

        if self.seismo_obs is None:
            raise RuntimeError("Call prepare_observed_data() before running the inversion")

        optimizer_type = self.params['optimizer']

        print(f"Starting SWD inversion, max iterations: {iterations}")
        print(f"Model size: {self.nz} x {self.nx}")
        print(f"Shots: {self.ns}, receivers: {self.ng}")
        print(f"Optimizer mode: {optimizer_type}")
        print("-" * 60)

        if optimizer_type == 'line_search':
            return self._run_line_search(iterations, callback)
        elif optimizer_type == 'adam':
            return self._run_optimizer(iterations, callback, optimizer_type)
        elif optimizer_type == 'lbfgs':
            return self._run_lbfgs(iterations, callback)
        else:
            raise ValueError(f"Unsupported optimizer mode: {optimizer_type}; use 'line_search', 'adam' or 'lbfgs'")

    def _run_line_search(self, iterations, callback):
        """Run line search and reduce the offset when improvement is insufficient."""
        offset = self.params['offset']
        f1 = 0.5  # Carry the trial step scale between iterations.

        for k in range(1, iterations + 1):
            print(f"\nIteration k={k}/{iterations}")

            cr_obs_right, cr_obs_left = self._compute_observed_dispersion(offset)

            vs_tensor = torch.tensor(
                self.vs, dtype=torch.float32, device=self.device, requires_grad=True)
            dk_vs, res_iter = self._compute_gradient_autograd(
                vs_tensor, offset, cr_obs_right, cr_obs_left)

            print(f"  Residual before update: {res_iter:.6f}")

            dk_vs = smooth2d(dk_vs, self.params['smoothZ'], self.params['smoothX'])

            dk_vs = dk_vs * self.taper

            v_mean = np.sqrt(np.sum(self.vs ** 2))
            g_mean = np.sqrt(np.sum(dk_vs ** 2))
            if g_mean > 0:
                alpha = v_mean / g_mean * self.params['pur']
            else:
                alpha = 0

            print(f"  v_mean={v_mean:.2f}, g_mean={g_mean:.6f}, alpha={alpha:.6f}")

            vs_new, res_new = self._line_search(
                self.vs, dk_vs, alpha, f1, res_iter, offset,
                cr_obs_right, cr_obs_left)

            self.vs = vs_new
            self.vs_all.append(self.vs.copy())
            self.dk_vs_all.append(dk_vs.copy())
            self.residual_history.append(res_iter)
            self.offset_history.append(offset)

            print(f"  Residual after update: {res_new:.6f}")

            # Narrow the window when progress slows.
            if k > 1 and res_iter > 0:
                if (res_iter - res_new) / res_iter < self.params['err']:
                    offset = max(offset - 3, self.params['offmin'])
                    f1 = 0.5  # Reset the trial scale for the new window.
                    print(f"  Offset decreased to: {offset}, f1 reset to 0.5")

            if offset <= self.params['offmin']:
                print("Minimum offset reached, inversion finished")
                break

            if callback is not None:
                callback(k, self.vs, res_new)

        dfs = np.mean((self.vs - self.vs_true) ** 2)
        print(f"\nInversion finished! Final MSE: {dfs:.4f}")

        return self.vs, self.residual_history

    def _run_lbfgs(self, iterations, callback):
        """Run L-BFGS with a strong Wolfe line search.

        Restart the optimizer whenever the offset window changes.
        """
        offset = self.params['offset']
        offset_decrement = self.params.get('offset_decrement', 3)

        # L-BFGS uses the learning rate to initialize its line search.
        lr = self.params.get('lr', None)
        if lr is None:
            lr = 1.0

        vs_param = torch.nn.Parameter(
            torch.tensor(self.vs, dtype=torch.float32, device=self.device))

        def create_optimizer():
            return torch.optim.LBFGS(
                [vs_param],
                lr=lr,
                max_iter=self.params['lbfgs_max_iter'],
                history_size=self.params['lbfgs_history_size'],
                line_search_fn='strong_wolfe',
                tolerance_change=1e-9,
                tolerance_grad=1e-7)

        optimizer = create_optimizer()
        print(f"L-BFGS optimizer: lr={lr}, max_iter={self.params['lbfgs_max_iter']}, "
              f"history_size={self.params['lbfgs_history_size']}")
        print(f"Offset strategy: decrease by {offset_decrement} m after every iteration")

        # The line search may evaluate the closure several times.
        fdc_residual_holder = [0.0]
        loss_holder = [0.0]

        for k in range(1, iterations + 1):
            print(f"\nIteration k={k}/{iterations}, offset={offset}")

            cr_obs_right, cr_obs_left = self._compute_observed_dispersion(offset)

            n_closure_calls = [0]

            def closure():
                n_closure_calls[0] += 1
                optimizer.zero_grad()

                # Keep trial velocities within bounds during the line search.
                with torch.no_grad():
                    vs_param.clamp_(self.vsmin, self.vsmax)

                try:
                    loss_val, fdc_res = self._compute_loss_for_optimizer(
                        vs_param, offset, cr_obs_right, cr_obs_left)
                except (RuntimeError, ValueError) as e:
                    # Reject unstable trials with a large loss and zero gradient.
                    print(f"    closure #{n_closure_calls[0]}: forward failed ({e}), returning large loss")
                    loss_val = 1e10
                    fdc_res = 1e10

                if torch.isnan(torch.tensor(loss_val)) or np.isnan(loss_val):
                    print(f"    closure #{n_closure_calls[0]}: loss=NaN, returning large loss")
                    loss_val = 1e10
                    fdc_res = 1e10

                if vs_param.grad is not None:
                    if torch.isnan(vs_param.grad).any() or torch.isinf(vs_param.grad).any():
                        print(f"    closure #{n_closure_calls[0]}: gradient contains NaN/Inf, set to zero")
                        vs_param.grad.zero_()
                    else:
                        grad_np = vs_param.grad.detach().cpu().numpy()

                        # Apply illumination compensation before smoothing.
                        if self.params.get('illumination_compensation', False):
                            if self._illum_map is None:
                                self._illum_map = self._compute_illumination()
                            self._raw_grad = grad_np.copy()
                            eps = self.params.get('illum_eps', 0.01)
                            grad_np = grad_np / (self._illum_map + eps)

                        grad_np = smooth2d(grad_np, self.params['smoothZ'], self.params['smoothX'])
                        grad_np = grad_np * self.taper
                        vs_param.grad = torch.tensor(
                            grad_np, dtype=torch.float32, device=self.device)

                if self.params['grad_clip'] is not None and vs_param.grad is not None:
                    torch.nn.utils.clip_grad_norm_(vs_param, self.params['grad_clip'])

                # Keep the diagnostics from the most recent closure evaluation.
                fdc_residual_holder[0] = fdc_res
                loss_holder[0] = loss_val

                if n_closure_calls[0] <= 3 or n_closure_calls[0] % 5 == 0:
                    g_norm = np.sqrt(np.sum(vs_param.grad.detach().cpu().numpy() ** 2)) if vs_param.grad is not None else 0
                    print(f"    closure #{n_closure_calls[0]}: loss={loss_val:.4f}, "
                          f"fdc_res={fdc_res:.4f}, g_norm={g_norm:.4e}")

                return torch.tensor(loss_val, dtype=torch.float32, device=self.device)

            optimizer.step(closure)

            with torch.no_grad():
                vs_param.clamp_(self.vsmin, self.vsmax)

            fdc_residual = fdc_residual_holder[0]
            loss_val = loss_holder[0]

            vs_np = vs_param.detach().cpu().numpy()
            self.vs = vs_np.copy()
            self.vs_all.append(vs_np.copy())
            if vs_param.grad is not None:
                self.dk_vs_all.append(vs_param.grad.detach().cpu().numpy().copy())
            self.residual_history.append(fdc_residual)
            self.offset_history.append(offset)

            print(f"  FDC residual: {fdc_residual:.6f}, loss={loss_val:.4f}, "
                  f"closure calls={n_closure_calls[0]}")

            # Reduce the offset after each outer L-BFGS step.
            new_offset = max(offset - offset_decrement, self.params['offmin'])
            if new_offset < offset:
                offset = new_offset
                print(f"  >>> Offset decreased to: {offset}")
                # Discard curvature history when the window changes.
                optimizer = create_optimizer()

            if offset <= self.params['offmin']:
                print("Minimum offset reached, inversion finished")
                break

            if callback is not None:
                callback(k, self.vs, fdc_residual)

        dfs = np.mean((self.vs - self.vs_true) ** 2)
        print(f"\nInversion finished! Final MSE: {dfs:.4f}")

        return self.vs, self.residual_history

    def _run_optimizer(self, iterations, callback, optimizer_type):
        """Run Adam with optional learning rate scheduling.

        Reduce the offset after the configured number of iterations without improvement
        and reset the optimizer moments for the new window.
        """
        offset = self.params['offset']

        vs_param = torch.nn.Parameter(
            torch.tensor(self.vs, dtype=torch.float32, device=self.device))

        lr = self.params['lr']
        if lr is None:
            vs_mean = np.mean(self.vs)
            lr = vs_mean * abs(self.params['pur'])
            print(f"Learning rate computed automatically: {lr:.4f}")
        optimizer = torch.optim.Adam(
            [vs_param],
            lr=lr,
            betas=(self.params['adam_beta1'], self.params['adam_beta2']),
            weight_decay=self.params['adam_weight_decay'])
        print(f"Adam optimizer: lr={lr:.6f}")

        scheduler = None
        if self.params['lr_scheduler'] == 'plateau':
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode='min', factor=self.params['lr_factor'],
                patience=self.params['lr_patience'])
        elif self.params['lr_scheduler'] == 'cosine':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=iterations, eta_min=lr * 0.01)

        patience = self.params['adam_offset_patience']
        no_improve_count = 0
        best_res = float('inf')

        for k in range(1, iterations + 1):
            print(f"\nIteration k={k}/{iterations}")

            cr_obs_right, cr_obs_left = self._compute_observed_dispersion(offset)

            # The loss routine accumulates gradients directly in vs_param.grad.
            optimizer.zero_grad()
            loss_val, fdc_residual = self._compute_loss_for_optimizer(
                vs_param, offset, cr_obs_right, cr_obs_left)

            if vs_param.grad is not None:
                grad_np = vs_param.grad.detach().cpu().numpy()

                # Apply illumination compensation before smoothing.
                if self.params.get('illumination_compensation', False):
                    if self._illum_map is None:
                        self._illum_map = self._compute_illumination()
                    self._raw_grad = grad_np.copy()
                    eps = self.params.get('illum_eps', 0.01)
                    grad_np = grad_np / (self._illum_map + eps)

                grad_np = smooth2d(grad_np, self.params['smoothZ'], self.params['smoothX'])
                grad_np = grad_np * self.taper
                vs_param.grad = torch.tensor(
                    grad_np, dtype=torch.float32, device=self.device)

            if self.params['grad_clip'] is not None and vs_param.grad is not None:
                torch.nn.utils.clip_grad_norm_(vs_param, self.params['grad_clip'])

            if vs_param.grad is not None:
                g_np = vs_param.grad.detach().cpu().numpy()
                g_norm = np.sqrt(np.sum(g_np ** 2))
                print(f"  loss={loss_val:.6f}, gradient norm={g_norm:.6e}")
            else:
                print("  WARNING: gradient is None!")

            optimizer.step()

            with torch.no_grad():
                vs_param.clamp_(self.vsmin, self.vsmax)

            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    scheduler.step(fdc_residual)
                else:
                    scheduler.step()

            vs_np = vs_param.detach().cpu().numpy()
            self.vs = vs_np.copy()
            self.vs_all.append(vs_np.copy())
            if vs_param.grad is not None:
                self.dk_vs_all.append(vs_param.grad.detach().cpu().numpy().copy())
            self.residual_history.append(fdc_residual)
            self.offset_history.append(offset)

            current_lr = optimizer.param_groups[0]['lr']
            print(f"  FDC residual: {fdc_residual:.6f}, lr={current_lr:.6e}, offset={offset}")

            # Wait for the configured number of stalled steps before reducing the offset.
            if fdc_residual < best_res:
                best_res = fdc_residual
                no_improve_count = 0
            else:
                no_improve_count += 1

            if no_improve_count >= patience:
                new_offset = max(offset - 3, self.params['offmin'])
                if new_offset < offset:
                    offset = new_offset
                    print(f"  >>> Offset decreased to: {offset} ({patience} consecutive non-improving residuals)")
                    # Reset Adam moments because the loss changes with the offset window.
                    if optimizer_type == 'adam':
                        for state in optimizer.state.values():
                            state['exp_avg'].zero_()
                            state['exp_avg_sq'].zero_()
                            if 'max_exp_avg_sq' in state:
                                state['max_exp_avg_sq'].zero_()
                    # Keep the current learning rate and restart the plateau counter.
                    if scheduler is not None and isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                        scheduler.num_bad_epochs = 0
                    no_improve_count = 0
                    best_res = fdc_residual

            if offset <= self.params['offmin']:
                print("Minimum offset reached, inversion finished")
                break

            if callback is not None:
                callback(k, self.vs, fdc_residual)

        dfs = np.mean((self.vs - self.vs_true) ** 2)
        print(f"\nInversion finished! Final MSE: {dfs:.4f}")

        return self.vs, self.residual_history

    def get_results(self):
        """Return reference and final models, saved iterates, gradients and histories."""
        return {
            'vs_final': self.vs,
            'vs_true': self.vs_true,
            'vs_all': self.vs_all,
            'dk_vs_all': self.dk_vs_all,
            'residual_history': self.residual_history,
            'offset_history': self.offset_history,
        }

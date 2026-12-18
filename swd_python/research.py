"""Consistent forward and deterministic inversion entry points for research.

The original notebook classes remain available for historical comparisons.
"""
import copy
import csv
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import socket
import time

import numpy as np
import torch
import torch.nn.functional as F

from .forward import elastic_forward_single_shot
from .geometry import select_gather
from .dispersion import DispersionTransform
from .objectives import dispersion_loss, observation_weights, NoInformativeSpectrumError


def research_forward(vs, config, shot, *, forward_callback=None, callback_frequency=1):
    """Model one shot with fully differentiable padding and fixed controls.

    Source/receiver locations are explicit integer grid indices. dx is in metres,
    velocities in m/s and dt in seconds. The returned vertical particle-velocity
    record has shape (time, receiver), as produced by Deepwave.
    """
    if vs.ndim != 2 or vs.dtype not in (torch.float32, torch.float64):
        raise ValueError("Vs must be a two-dimensional float32/float64 model")
    dx, dt, max_vel = (float(config[key]) for key in ("dx", "dt", "max_vel"))
    ratio = float(config.get("vp_vs_ratio", 1.732))
    if not all(math.isfinite(value) and value > 0 for value in (dx, dt, max_vel, ratio)):
        raise ValueError("Forward controls must be finite and positive")
    if not torch.isfinite(vs).all() or (vs <= 0).any() or vs.detach().max()*ratio > max_vel:
        raise ValueError("Model is invalid or exceeds the fixed maximum P-wave velocity")
    nz, nx = vs.shape
    receivers = list(config["receiver_x"])
    if not receivers or any(int(x) != x or not 0 <= x < nx for x in receivers):
        raise ValueError("Receiver positions must be in-model integer grid indices")
    if int(shot) != shot or not 0 <= shot < nx:
        raise ValueError("Shot position must be an in-model integer grid index")
    sz, gz = int(config.get("source_depth", 1)), int(config.get("receiver_depth", 1))
    if not 0 <= sz < nz or not 0 <= gz < nz:
        raise ValueError("Source/receiver depth lies outside the model")
    pad = int(config.get("pad_width", 0))
    if pad < 0:
        raise ValueError("pad_width cannot be negative")
    free_surface = bool(config.get("free_surface", True))
    top = 0 if free_surface else pad
    extended = F.pad(vs[None, None], (pad, pad, top, pad), mode="replicate")[0, 0] if pad else vs
    nt = int(config["nt"])
    frequency = float(config["source_frequency"])
    if nt < 2 or not 0 < frequency < 0.5/dt:
        raise ValueError("Invalid source wavelet sampling")
    time = torch.arange(nt, dtype=vs.dtype, device=vs.device)*dt - 1.5/frequency
    argument = (torch.pi*frequency*time).square()
    wavelet = float(config.get("source_amplitude", 1.))*(1-2*argument)*torch.exp(-argument)
    _, vertical = elastic_forward_single_shot(
        extended, dx, dt, int(shot)+pad, sz+top, [int(x)+pad for x in receivers],
        [gz+top]*len(receivers), wavelet, vp_vs_ratio=ratio,
        rho=float(config.get("density_kg_m3", 2000.0)),
        pml_width=config.get("pml_width", 20), free_surface=free_surface,
        accuracy=config.get("accuracy", 4), pml_freq=frequency, pad_width=0,
        max_vel=max_vel, forward_callback=forward_callback, callback_frequency=callback_frequency,
    )
    return vertical


class DispersionExperiment:
    """Fixed-data deterministic inversion, independent of any true model.

    The only model bounds come from config. Geometry, kernels and weights are
    frozen before optimisation. A new bounded model is constructed per shot so
    backward can release each propagator graph immediately.
    """
    def __init__(self, initial, observed, config, method="radon", objective="spectrum_l2"):
        start = time.perf_counter()
        self.initial = initial.detach().clone()
        self.observed = observed.detach().to(initial).clone()
        self.config = copy.deepcopy(config)
        self.method, self.objective = method, objective
        if initial.ndim != 2 or initial.dtype not in (torch.float32, torch.float64):
            raise ValueError("Initial model must be a two-dimensional floating array")
        if "shape" in config["model"] and tuple(config["model"]["shape"]) != tuple(initial.shape):
            raise ValueError("Initial model shape differs from the declared physical domain")
        if objective not in ("curve_l2", "spectrum_l2", "spectrum_ncc"):
            raise ValueError("Unknown objective")
        self.lower, self.upper = (float(config["model"][key]) for key in ("lower", "upper"))
        if not 0 < self.lower < self.upper or not torch.isfinite(initial).all():
            raise ValueError("Model bounds must be positive finite priors")
        if not ((initial > self.lower) & (initial < self.upper)).all():
            raise ValueError("Initial model must be strictly inside the prior bounds")
        forward = self.config["forward"]
        if self.upper*forward.get("vp_vs_ratio", 1.732) > forward["max_vel"]:
            raise ValueError("Fixed max_vel must cover the entire prior model range")
        expected = (len(config["shots"]), forward["nt"], len(forward["receiver_x"]))
        if self.observed.shape != expected or not torch.isfinite(self.observed).all():
            raise ValueError("Observed records do not match the explicit acquisition")
        p = self.config["dispersion"]
        if p["dv"] <= 0 or p["vmax"] <= p["vmin"] or p.get("min_traces", 2) < 2:
            raise ValueError("Invalid velocity axis or minimum trace count")
        self.velocities = torch.arange(p["vmin"], p["vmax"]+p["dv"]*.25, p["dv"], dtype=torch.float64)
        self.groups, self.skipped = {}, []
        transforms = {}
        for shot_index, source in enumerate(config["shots"]):
            groups = []
            for side in ("left", "right"):
                gather, radius, indices = select_gather(self.observed[shot_index], source*forward["dx"],
                    np.asarray(forward["receiver_x"])*forward["dx"], side, p["min_offset"], p["max_offset"])
                if radius.numel() < p.get("min_traces", 2):
                    self.skipped.append(dict(shot=source, side=side, reason="too few traces", count=radius.numel()))
                    continue
                key = tuple(radius.cpu().tolist())
                if key not in transforms:
                    transforms[key] = DispersionTransform(forward["nt"], forward["dt"], radius, self.velocities,
                                                          p["fmin"], p["fmax"], p["df"], method,**p.get("transform_options",{}))
                transform = transforms[key]
                with torch.no_grad():
                    target = transform(gather).amplitude
                gap = float((radius[1:]-radius[:-1]).max())
                sampling_mask = (transform.velocities[:, None] >= 2*gap*transform.frequencies[None, :]).to(target)
                try:
                    weights = observation_weights(target, sampling_mask, p.get("eps", 1e-12))
                except NoInformativeSpectrumError:
                    self.skipped.append(dict(shot=source, side=side, reason="no informative unaliased observations"))
                    continue
                groups.append(dict(side=side, indices=indices, transform=transform, target=target, weights=weights))
            if groups:
                self.groups[shot_index] = groups
        self.group_count = sum(len(groups) for groups in self.groups.values())
        if not self.group_count:
            raise ValueError("No valid shot/side gathers remain")
        self.forward_calls = self.backward_calls = self.closure_calls = 0
        if initial.is_cuda:
            torch.cuda.synchronize(initial.device)
        self.preprocess_seconds = time.perf_counter()-start

    def evaluate(self, model_fn, backward=False):
        total = 0.
        p = self.config["dispersion"]
        for shot_index, groups in self.groups.items():
            with torch.set_grad_enabled(backward):
                model = model_fn()
                record = research_forward(model, self.config["forward"], self.config["shots"][shot_index])
                self.forward_calls += 1
                shot_loss = None
                for group in groups:
                    prediction = group["transform"](record.index_select(1, group["indices"])).amplitude
                    loss = dispersion_loss(prediction, group["target"], self.velocities, kind=self.objective,
                                           weights=group["weights"], eps=p.get("eps", 1e-12), pick_power=p.get("pick_power", 10.))
                    shot_loss = loss/self.group_count if shot_loss is None else shot_loss+loss/self.group_count
                if backward:
                    shot_loss.backward()
                    self.backward_calls += 1
                total += shot_loss.item()
        return total

    def run(self, output, iterations=None, *, model_state=None, save_spectra=True, normalize_optimizer_loss=False):
        """Run L-BFGS with an optional carried model and a fixed optimizer loss scale."""
        output = Path(output)
        output.mkdir(parents=True, exist_ok=False)
        controls = self.config.get("inversion", {})
        iterations = int(controls.get("iterations", 5) if iterations is None else iterations)
        if iterations < 1:
            raise ValueError("iterations must be positive")
        self.forward_calls = self.backward_calls = self.closure_calls = 0
        resolved = copy.deepcopy(self.config) | dict(method=self.method, objective=self.objective, skipped_gathers=self.skipped,
                    group_count=self.group_count, boundary_parameterisation="fully differentiable replicate padding", gradient_preprocessing=False)
        resolved["inversion"] = dict(controls, iterations=iterations)
        if model_state is None:
            fraction = (self.initial-self.lower)/(self.upper-self.lower)
            parameter = torch.nn.Parameter(torch.logit(fraction))
            coordinate = "theta"

            def current():
                return self.lower+(self.upper-self.lower)*torch.sigmoid(parameter)
        else:
            parameter, current = model_state
            coordinate = "parameter"
            resolved["optimizer_coordinates"] = "carried model parameterization"
        if normalize_optimizer_loss:
            resolved["inversion"]["optimizer_loss_normalization"] = "fixed stage-start objective magnitude"
        parameter.grad = None
        (output/"resolved_config.json").write_text(json.dumps(resolved, indent=2)+"\n")
        manifest = {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in Path(__file__).parent.glob("*.py")}
        (output/"source_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        environment = dict(host=socket.gethostname(), job_id=os.environ.get("SLURM_JOB_ID"),
                           packages={name: importlib.metadata.version(name) for name in ("torch", "deepwave", "numpy", "scipy")},
                           dtype=str(self.initial.dtype), device=str(self.initial.device),
                           gpu=torch.cuda.get_device_name(self.initial.device) if self.initial.is_cuda else None)
        (output/"environment.json").write_text(json.dumps(environment, indent=2)+"\n")
        optimiser = torch.optim.LBFGS([parameter], lr=controls.get("lr", 1.), max_iter=1, max_eval=12,
                    history_size=controls.get("history_size", 10), line_search_fn="strong_wolfe", tolerance_grad=1e-12, tolerance_change=1e-12)
        if self.initial.is_cuda:
            torch.cuda.reset_peak_memory_stats(self.initial.device)
            torch.cuda.synchronize(self.initial.device)
        start = time.perf_counter()
        metrics = []
        gradient_column = f"gradient_{coordinate}_norm"
        closure_fields = ["iteration", "closure", "loss", gradient_column, "forward_calls", "backward_calls"]
        with (output/"closure_metrics.csv").open("w", newline="") as stream:
            csv.DictWriter(stream, fieldnames=closure_fields).writeheader()
        last_gradient_norm = 0.
        def save(iteration, value):
            if self.initial.is_cuda:
                torch.cuda.synchronize(self.initial.device)
            metrics.append(dict(iteration=iteration, loss=value, forward_calls=self.forward_calls,
                                backward_calls=self.backward_calls, closure_calls=self.closure_calls,
                                last_closure_gradient_norm=last_gradient_norm, elapsed_seconds=time.perf_counter()-start))
            np.save(output/f"model_{iteration:03d}.npy", current().detach().cpu().numpy())
            if parameter.grad is not None:
                # Label the parameter and evaluation point accurately.
                np.save(output/f"gradient_{coordinate}_last_closure_{iteration:03d}.npy", parameter.grad.detach().cpu().numpy())
            with (output/"metrics.csv").open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(metrics[0]))
                writer.writeheader()
                writer.writerows(metrics)
            print(json.dumps(metrics[-1]), flush=True)
        value = self.evaluate(current)
        loss_multiplier = (
            1. / max(abs(value), torch.finfo(parameter.dtype).eps)
            if normalize_optimizer_loss else 1.
        )
        save(0, value)
        status = "requested_updates_completed"
        for iteration in range(1, iterations+1):
            previous_parameter = parameter.detach().clone()
            previous_value = value
            def closure():
                nonlocal last_gradient_norm
                self.closure_calls += 1
                optimiser.zero_grad()
                cost = self.evaluate(current, backward=True)
                if parameter.grad is not None and normalize_optimizer_loss:
                    parameter.grad.mul_(loss_multiplier)
                if parameter.grad is None or not torch.isfinite(parameter.grad).all() or not math.isfinite(cost):
                    raise RuntimeError("Invalid objective/gradient; optimisation stopped without replacing gradients")
                last_gradient_norm = parameter.grad.norm().item()
                with (output/"closure_metrics.csv").open("a", newline="") as stream:
                    csv.DictWriter(stream, fieldnames=closure_fields).writerow(dict(iteration=iteration,
                        closure=self.closure_calls, loss=cost, **{gradient_column: last_gradient_norm},
                        forward_calls=self.forward_calls, backward_calls=self.backward_calls))
                return torch.tensor(cost * loss_multiplier, dtype=parameter.dtype, device=parameter.device)
            optimiser.step(closure)
            # This scalar belongs to the accepted model, not the last trial closure.
            value = self.evaluate(current)
            tolerance = 50 * torch.finfo(parameter.dtype).eps * max(1. / loss_multiplier, abs(previous_value))
            if value > previous_value + tolerance:
                with torch.no_grad():
                    parameter.copy_(previous_parameter)
                status = "line_search_rejected"
                break
            if torch.equal(parameter.detach(), previous_parameter):
                status = "converged_without_new_update"
                break
            save(iteration, value)
        model = current().detach()
        np.save(output/"model_final.npy", model.cpu().numpy())
        if save_spectra:
            spectra = {}
            for shot_index, groups in self.groups.items():
                with torch.no_grad():
                    record = research_forward(model, self.config["forward"], self.config["shots"][shot_index])
                self.forward_calls += 1
                for group in groups:
                    transform = group["transform"]
                    prefix = f"shot_{shot_index}_{group['side']}_"
                    with torch.no_grad():
                        spectra[prefix+"predicted"] = transform(record.index_select(1, group["indices"])).amplitude.cpu().numpy()
                    spectra[prefix+"observed"] = group["target"].cpu().numpy()
                    spectra[prefix+"weights"] = group["weights"].cpu().numpy()
                    spectra[prefix+"frequency_hz"] = transform.frequencies.numpy()
                    spectra[prefix+"velocity_mps"] = transform.velocities.numpy()
            np.savez_compressed(output/"spectra.npz", **spectra)
        if model.is_cuda:
            torch.cuda.synchronize(model.device)
        summary = dict(status=status, accepted_updates=len(metrics)-1, initial_loss=metrics[0]["loss"], final_loss=metrics[-1]["loss"],
                       forward_calls=self.forward_calls, backward_calls=self.backward_calls, closure_calls=self.closure_calls,
                       preprocess_seconds=self.preprocess_seconds, inversion_and_output_seconds=time.perf_counter()-start,
                       peak_cuda_bytes=torch.cuda.max_memory_allocated(model.device) if model.is_cuda else 0)
        if normalize_optimizer_loss:
            summary["optimizer_loss_multiplier"] = loss_multiplier
        (output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        return dict(model=model, metrics=metrics, **summary)

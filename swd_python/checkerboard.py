"""Regional synthetic processing, objectives and continuous L-BFGS.

The operators, checkerboard and optimization routines are adapted from the
North China Deepwave and SPECFEM2D experiment scripts used in the archive.
"""
import csv
import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .regional import model_axes, process_gather, regional_forward


METHOD, OBJECTIVE = "radon", "curve_l2"
METHODS = ("radon", "pwss")
OBJECTIVES = ("curve_l2", "spectrum_l2", "spectrum_ncc")
BANDS = ("long", "short")
ROWS, COLUMNS, IMAGING_DEPTH_KM = 3, 8, 60.
VS_SCALE_MPS = 100.
GATE_STEPS = (.004, .002, .001, .0005)
GATE_RTOL = .05
SPECTRUM_METRICS = {"spectrum_l2": "spectrum_peak_normalized_l2", "spectrum_ncc": "spectrum_1_minus_ncc"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def roughness(model, stride):
    dz, dx = stride
    return (torch.diff(model[::dz, ::dx], dim=1) / VS_SCALE_MPS).square().mean()


def control_stride(model_shape, control_shape):
    stride, remainder = np.divmod(np.asarray(model_shape) - 1, np.asarray(control_shape) - 1)
    if np.any(remainder) or np.any(stride <= 0):
        raise ValueError("The control grid must align with the archived Vs grid")
    return tuple(map(int, stride))


class SemOperator:
    def __init__(self, experiment, solver, x_km, z_km, receiver_depth_m):
        self.solver = solver
        self.x, self.depth = x_km * 1000., z_km * 1000.
        self.receiver_depth_m = receiver_depth_m
        self.times, self.source_depths = {}, {}
        for band_index, band in enumerate(experiment.splits["train"]):
            p = band.config["forward"]
            self.times[band_index] = np.arange(p["nt"], dtype=float) * p["dt"]
            self.source_depths[band_index] = p["source_depth_index"] * p["dx"]

    def gather(self, job, model):
        band_index, band, bundle = job
        p = band.config["forward"]
        sx, rx = band.station_x[bundle["source"]], band.station_x[bundle["receivers"]]
        record = self.solver.gather(
            model, self.x, self.depth, sx, rx, sample_times_s=self.times[band_index],
            source_frequency_hz=p["source_frequency_hz"], source_depth_m=self.source_depths[band_index],
            receiver_depth_m=self.receiver_depth_m, source_scale=p["source_scale"], quantity="velocity",
        )
        if record.shape != (p["nt"], len(rx)) or not torch.isfinite(record).all() or not torch.any(record):
            raise ValueError(f"Invalid {BANDS[band_index]} SPECFEM gather from {bundle['source_name']}")
        return process_gather(record.to(dtype=torch.float64, device=model.device), np.abs(rx - sx), band.config)


def checkerboard(x, z, endpoint, peak):
    """Use the separable Hann perturbations in the archived 3 by 8 test."""
    horizontal = np.sin(np.pi * COLUMNS * x / endpoint)
    vertical = np.sin(np.pi * ROWS * z / IMAGING_DEPTH_KM)
    horizontal[(x <= 0.) | (x >= endpoint)] = 0.
    vertical[(z <= 0.) | (z >= IMAGING_DEPTH_KM)] = 0.
    return peak * np.outer(vertical * np.abs(vertical), horizontal * np.abs(horizontal))


def target_spectra(band, bundle, record, method):
    return [band.spectrum(record, group, method).index_select(1, group["common_frequency_indices"].to(record.device))
            for group in bundle["groups"]]


def target_key(split, band, group, method):
    key = f"{split}_{BANDS[band]}_{group['id']}"
    return key if method == METHOD else f"{key}_{method}"


def emphasize_long_periods(experiment, method, minimum_hz, maximum_hz, factor):
    """Weight selected columns within the long-period training windows."""
    settings = experiment.config["dispersion"]
    if not settings["fmin"] <= minimum_hz < maximum_hz <= settings["fmax"]:
        raise ValueError("The emphasis interval must lie inside the archived long-period band")
    source_fractions = []
    affected_windows = 0
    for bundle in experiment.splits["train"][0].bundles:
        window_fractions = []
        for group in bundle["groups"]:
            frequencies = group["transform_for"][method].frequencies[group["common_frequency_indices"]]
            selected = (frequencies >= minimum_hz - 1e-12) & (frequencies <= maximum_hz + 1e-12)
            n_selected = int(selected.sum())
            weights = torch.ones_like(frequencies)
            weights[selected] = factor
            group["fit_frequency_weights"] = weights
            affected_windows += int(n_selected > 0)
            window_fractions.append((n_selected / frequencies.numel(), n_selected * factor / weights.sum().item()))
        source_fractions.append(np.mean(window_fractions, axis=0))
    if not affected_windows:
        raise ValueError("The emphasis interval has no retained training frequencies")
    before, after = np.mean(source_fractions, axis=0)
    return {
        "frequency_range_hz": [minimum_hz, maximum_hz], "column_weight_factor": factor,
        "affected_training_windows": affected_windows,
        "nominal_fraction_of_long_band_before": float(before),
        "nominal_fraction_of_long_band_after": float(after),
    }


class Objective:
    def __init__(self, experiment, operator, mapper, kind=OBJECTIVE, *, method=METHOD, weight_frequencies=False):
        self.experiment, self.operator, self.mapper = experiment, operator, mapper
        self.kind = kind
        self.method = method
        self.weight_frequencies = weight_frequencies
        self.forward_calls = self.backward_calls = 0

    def shot(self, job, control, backward=False):
        index, band, bundle = job
        with torch.set_grad_enabled(backward):
            theta = control.detach().requires_grad_(backward)
            processed = self.operator.gather(job, self.experiment.model(theta))
            groups = bundle["groups"]
            spectra = [band.spectrum(processed, group, self.method) for group in groups]
            weights = [group.get("fit_frequency_weights") if self.weight_frequencies else None for group in groups]
            terms = [band.loss(spectrum, group, self.method, self.kind, frequency_weights=weight)
                     for spectrum, group, weight in zip(spectra, groups, weights)]
            loss = torch.stack(terms).mean()
            gradient = torch.autograd.grad(loss, theta)[0] if backward else None
        curve_mse = loss.item()
        if self.kind != OBJECTIVE or any(weight is not None for weight in weights):
            with torch.no_grad():
                curve_mse = torch.stack([band.loss(spectrum, group, self.method, OBJECTIVE)
                                         for spectrum, group in zip(spectra, groups)]).mean().item()
        if not math.isfinite(loss.item()) or (backward and not torch.isfinite(gradient).all()):
            raise ValueError(f"Invalid {BANDS[index]} {self.kind} objective or gradient for {bundle['source_name']}")
        return loss.item(), gradient, curve_mse

    def evaluate(self, control, split, backward=False):
        jobs = list(self.experiment.jobs(split))
        samples = list(self.mapper(lambda job: self.shot(job, control, backward), jobs))
        by_band = [[sample for (index, _, _), sample in zip(jobs, samples) if index == band_index]
                   for band_index in range(len(BANDS))]
        losses = tuple(math.fsum(loss for loss, _, _ in band) / len(band) for band in by_band)
        curves = tuple(math.fsum(curve for _, _, curve in band) / len(band) for band in by_band)
        self.forward_calls += len(jobs)
        gradients = None
        if backward:
            gradients = [torch.stack([grad for _, grad, _ in band]).mean(dim=0) for band in by_band]
            self.backward_calls += len(jobs)
        return losses, gradients, curves

    def heldout(self, control):
        losses, _, curves = self.evaluate(control, "heldout")
        report = {"heldout": band_scores(curves)}
        if self.kind != OBJECTIVE:
            report[f"heldout_{SPECTRUM_METRICS[self.kind]}"] = dict(zip(BANDS, losses))
        return report

    def cost(self, control, backward=False):
        e = self.experiment
        losses, gradients, curves = self.evaluate(control, "train", backward)
        with torch.set_grad_enabled(backward):
            penalty = e.weight * roughness(e.model(control), e.stride)
        if backward:
            gradient = sum(g / scale for g, scale in zip(gradients, e.scales)) / len(BANDS)
            control.grad = gradient + torch.autograd.grad(penalty, control)[0]
        data_loss = math.fsum(v / scale for v, scale in zip(losses, e.scales)) / len(BANDS)
        report = {"objective": data_loss + penalty.item(), "normalized_data_loss": data_loss,
                  "lateral_penalty": penalty.item(), "training": band_scores(curves)}
        if self.kind != OBJECTIVE:
            report[f"training_{SPECTRUM_METRICS[self.kind]}"] = dict(zip(BANDS, losses))
        return report

    def gradient_gate(self, *, depth_window_km=None):
        e = self.experiment
        theta = e.initial_control()
        z = torch.linspace(0., torch.pi, theta.shape[0], dtype=theta.dtype)[:, None]
        x = torch.linspace(0., torch.pi, theta.shape[1], dtype=theta.dtype)[None]
        direction = .55 + .45 * torch.cos(x) * torch.cos(z)
        description = "Smooth nonzero depth and distance cosine modulation in bounded Vs controls"
        if depth_window_km is not None:
            top, bottom = depth_window_km
            depth = torch.linspace(e.z[0], e.z[-1], theta.shape[0], dtype=theta.dtype)[:, None]
            phase = ((depth - top) / (bottom - top)).clamp(0., 1.)
            direction = torch.where((depth > top) & (depth < bottom),
                                    direction * torch.sin(torch.pi * phase).square(), 0.)
            if not torch.any(direction):
                raise ValueError("The depth window must contain a control node")
            description = f"Bounded Vs control perturbation restricted to {top:g}–{bottom:g} km"

        def check(job):
            index, _, bundle = job
            begin = time.perf_counter()
            before, gradient, _ = self.shot(job, theta, backward=True)
            adjoint_seconds = time.perf_counter() - begin
            ad = float((gradient * direction).sum())
            steps = []
            for h in GATE_STEPS:
                begin = time.perf_counter()
                plus, _, _ = self.shot(job, theta + h * direction)
                minus, _, _ = self.shot(job, theta - h * direction)
                fd = (plus - minus) / (2. * h)
                relative_error = abs(fd - ad) / max(abs(fd), abs(ad), 1e-20)
                steps.append({"step_control": h, "finite_difference": fd, "relative_error": relative_error,
                              "forward_seconds_per_shot": (time.perf_counter() - begin) / 2.})
                if len(steps) > 1 and all(row["relative_error"] <= GATE_RTOL for row in steps[-2:]):
                    break
            passed = (abs(ad) / e.scales[index] > 1e-8 and len(steps) > 1
                      and all(row["relative_error"] <= GATE_RTOL for row in steps[-2:]))
            loss_key = "loss_mps2" if self.kind == OBJECTIVE else SPECTRUM_METRICS[self.kind].replace("spectrum_", "loss_", 1)
            return {"band": BANDS[index], "source": bundle["source_name"], loss_key: before,
                    "groups": len(bundle["groups"]), "receivers": len(bundle["receivers"]),
                    "autograd_derivative": ad, "forward_plus_gradient_seconds": adjoint_seconds,
                    "passed": passed, "steps": steps}

        rows = list(self.mapper(check, e.jobs("train", representative=True)))
        return {"passed": all(row["passed"] for row in rows), "relative_tolerance": GATE_RTOL,
                "direction": description,
                "criterion": "Nonzero end-to-end derivative and two adjacent centered-difference steps",
                "sources": rows}


def band_scores(losses):
    return {label: {"curve_mse_mps2": value, "curve_rms_mps": math.sqrt(value)}
            for label, value in zip(BANDS, losses)}


def invert(experiment, objective, output, updates, *, score_steps=(), perturbation=None):
    theta = torch.nn.Parameter(experiment.initial_control())
    settings = experiment.config["inversion"]
    optimizer = torch.optim.LBFGS(
        [theta], lr=settings["lr"], max_iter=1, max_eval=settings["max_eval"],
        history_size=settings["history_size"], line_search_fn="strong_wolfe",
        tolerance_grad=1e-9, tolerance_change=1e-9,
    )
    start = time.perf_counter()
    before_heldout = objective.heldout(theta)
    initial = current = objective.cost(theta)
    if not initial["objective"] > 0.:
        raise ValueError("The starting objective must be positive")
    accepted, closure_calls = 0, 0
    status = "requested_updates_completed"
    checkpoints = {}
    fields = ("iteration", "objective", "relative_loss", "long_curve_rms_mps", "short_curve_rms_mps",
              "lateral_penalty", "forward_calls", "backward_calls", "closure_calls", "seconds")

    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        def save(step):
            np.save(output / f"model_{step:03d}.npy", experiment.model(theta).detach().numpy())
            row = dict(iteration=step, objective=current["objective"],
                       relative_loss=current["objective"] / initial["objective"],
                       long_curve_rms_mps=current["training"]["long"]["curve_rms_mps"],
                       short_curve_rms_mps=current["training"]["short"]["curve_rms_mps"],
                       lateral_penalty=current["lateral_penalty"], forward_calls=objective.forward_calls,
                       backward_calls=objective.backward_calls, closure_calls=closure_calls,
                       seconds=time.perf_counter() - start)
            writer.writerow(row)
            stream.flush()
            print("STEP", row, flush=True)

        save(0)
        for step in range(1, updates + 1):
            before = theta.detach().clone()
            candidates = []

            def closure():
                nonlocal closure_calls
                optimizer.zero_grad()
                score = objective.cost(theta, backward=True)
                if not math.isfinite(score["objective"]) or not torch.isfinite(theta.grad).all():
                    raise ValueError("Nonfinite L-BFGS objective or gradient")
                closure_calls += 1
                candidates.append((theta.detach().clone(), score))
                return theta.new_tensor(score["objective"])

            optimizer.step(closure)
            if torch.equal(theta, before):
                status = "converged_without_new_update"
                break
            score = next((score for state, score in reversed(candidates) if torch.equal(state, theta)), None)
            if score is None:
                score = objective.cost(theta)
            if score["objective"] > current["objective"] + 1e-9 * max(1., current["objective"]):
                with torch.no_grad():
                    theta.copy_(before)
                status = "line_search_rejected"
                break
            current, accepted = score, step
            save(step)
            if step in score_steps:
                model_path = output / f"model_{step:03d}.npy"
                estimate = np.load(model_path) - experiment.initial
                state = optimizer.state[theta]
                optimizer_path = output / f"optimizer_{step:03d}.pt"
                pending_optimizer = optimizer_path.with_suffix(".tmp")
                torch.save({"step": step, "control": theta.detach(), "optimizer": optimizer.state_dict()},
                           pending_optimizer)
                pending_optimizer.replace(optimizer_path)
                checkpoints[step] = {
                    "objective": current["objective"], "model_sha256": sha256(model_path),
                    "lbfgs_iterations": state["n_iter"], "lbfgs_history_pairs": len(state["old_dirs"]),
                    "resolution_metrics": recovery_metrics(experiment, perturbation, estimate),
                } | objective.heldout(theta)
                pending_scores = output / "scored_checkpoints.tmp"
                write_json(pending_scores, checkpoints)
                pending_scores.replace(output / "scored_checkpoints.json")

    model = experiment.model(theta).detach().numpy()
    np.save(output / "model_final.npy", model)
    np.save(output / "control_final.npy", theta.detach().numpy())
    after_heldout = ({key: value for key, value in checkpoints[accepted].items() if key.startswith("heldout")}
                     if accepted in checkpoints else objective.heldout(theta))
    summary = {
        "status": status, "accepted_updates": accepted, "requested_updates": updates,
        "initial": initial | before_heldout,
        "final": current | after_heldout,
        "forward_calls": objective.forward_calls, "backward_calls": objective.backward_calls,
        "closure_calls": closure_calls, "seconds": time.perf_counter() - start,
        "final_model_sha256": sha256(output / "model_final.npy"),
    }
    if score_steps:
        summary["checkpoints"] = checkpoints
    return model, summary


def recovery_metrics(experiment, expected, estimate):
    def rmse(error):
        return float(np.sqrt(np.mean(error ** 2)))

    x, z = experiment.x, experiment.z
    profile = (x >= 0.) & (x <= experiment.endpoint)
    region = np.ix_(z <= IMAGING_DEPTH_KM, profile)
    truth = expected[region]
    result = estimate[region]
    x_edges = np.linspace(0., experiment.endpoint, COLUMNS + 1)
    z_edges = np.linspace(0., IMAGING_DEPTH_KM, ROWS + 1)
    layers = []
    for top, bottom in zip(z_edges[:-1], z_edges[1:]):
        row = (z >= top) & (z < bottom)
        cells = [np.ix_(row, (x >= left) & (x < right)) for left, right in zip(x_edges[:-1], x_edges[1:])]
        amplitudes = [float(100. * np.vdot(expected[cell], estimate[cell]) / np.vdot(expected[cell], expected[cell]))
                      for cell in cells]
        layers.append({"depth_range_km": [top, bottom], "final_rmse_mps": rmse((estimate - expected)[row][:, profile]),
                       "correct_sign_cells": sum(value > 0. for value in amplitudes),
                       "signed_amplitude_percent_west_to_east": amplitudes})
    return {"initial_rmse_mps": rmse(truth), "final_rmse_mps": rmse(result - truth),
            "correlation": float(np.corrcoef(truth.ravel(), result.ravel())[0, 1]) if np.ptp(result) else None,
            "below_imaging_region_update_rms_mps": rmse(estimate[z > IMAGING_DEPTH_KM][:, profile]),
            "layers": layers}


class DeepwaveOperator:
    def __init__(self, configs, device):
        self.configs = configs
        self.device = device
        self.axes = [model_axes(config) for config in configs]

    def on_grid(self, index, model):
        x, z = self.axes[index]
        field = model.to(self.device)
        if field.shape == (z.size, x.size):
            return field
        return F.interpolate(field[None, None], (z.size, x.size), mode="bilinear", align_corners=True)[0, 0]

    def gather(self, job, model, **callback):
        index, band, bundle = job
        field = model[index] if isinstance(model, tuple) else self.on_grid(index, model)
        sx, rx = band.station_x[bundle["source"]], band.station_x[bundle["receivers"]]
        record = regional_forward(field, sx, rx, self.configs[index], **callback)
        return process_gather(record, np.abs(rx - sx), band.config)

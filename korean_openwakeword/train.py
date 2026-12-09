"""Explicit training loop, immutable inputs, bounded caches and resumable state.

No experimental AST rewriting or machine-specific paths are used by this API.
The selected CNN, sampler, dropout hook, optimizer and schedule math are retained.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from contextvars import ContextVar
import json
import math
import os
import random
import time
from pathlib import Path
import numpy as np

from .common import digest, host_memory_headroom, identity, now, read_json, resolved, write_json, append_row, writer_lock
from .common import windows_job_commit_headroom as _windows_job_commit_headroom
from .checkpoint_io import publish_checkpoint, write_checkpoint_json
from .features import FeatureGenerationPaused, verify_cache
from .project import BATCH, LEGACY_BATCH, training_batch, load_project, workload_summary
from .resource_limits import available_host_bytes, native_cpu_threads
from .storage import project_storage


_TRAINING_PROGRESS = ContextVar("training_progress_callback", default=None)
_RECOVERY_INTERVAL_S = 60.0
_RECOVERY_INTERVAL_UPDATES = 1000
_ORDERED_MMAP_MIN_BYTES = 1024 ** 3
# The small, repeated native trials recovered setup after about 37–56 updates.
_GRAPH_MIN_UPDATES = 80
_GRAPH_RESERVE_BYTES = 1024**3


class TrainingPaused(RuntimeError):
    """Model training stopped after safely saving its completed updates."""


def _training_implementation_sha256(frames=16):
    from .studio import _compute_dispatch_compatible_digest

    context = {"context_frames": frames} if frames != 16 else {}
    return _compute_dispatch_compatible_digest("train.py", digest(__file__), **context)


@contextmanager
def training_progress(callback):
    """Scope optional preparation telemetry to one training invocation."""
    if callback is not None and not callable(callback):
        raise ValueError("Training progress callback must be callable or None")
    token = _TRAINING_PROGRESS.set(callback)
    try:
        yield
    finally:
        _TRAINING_PROGRESS.reset(token)


def _report_training_progress(phase, label, done=None, total=None, unit="개", **details):
    callback = _TRAINING_PROGRESS.get()
    if callback is not None:
        callback({"phase": phase, "label": label, "done": done, "total": total, "unit": unit, **details})


def validate_training_scale(config, metadata):
    """A chosen budget is a real experiment, not automatically a smoke test.

    Keep input admission and evaluation requirements independent of compute
    budget. R comparisons must hold the selected original pool fixed; 100k is
    the historical reference workload, not a hard-coded eligibility rule.
    """
    positive = metadata["positive"]
    target, rounds = config["targets"]["positive_originals"], config["augmentation_rounds"]
    if positive["original_count"] != target or positive["rounds"] != rounds or positive["feature_rows"] != target * rounds:
        raise ValueError("Positive cache must match the selected TTS original count and N×rounds; use a separate matching configuration")
    for role, target_hours in (("generic_negative", config["targets"]["generic_hours"]),
                               ("korean_negative", config["targets"]["korean_hours"])):
        m = metadata[role]
        hours = m.get("publisher_declared_hours") if m.get("legacy_generic_bridge") else m.get("unique_source_hours")
        if hours is None or not math.isfinite(hours) or hours < target_hours:
            raise ValueError(f"{role} scale is below {target_hours}h (publisher nominal must remain distinct)")


class PoolSampler:
    def __init__(self, sizes, seed, batch=None):
        self.batch = dict(batch if batch is not None else LEGACY_BATCH if set(sizes) == set(LEGACY_BATCH) else BATCH)
        if set(sizes) != set(self.batch) or not sizes or min(sizes.values()) < 1:
            raise ValueError("Every declared batch role needs a nonempty feature pool")
        self.sizes = dict(sizes)
        self.rngs = {r: np.random.default_rng(np.random.SeedSequence([seed, i])) for i, r in enumerate(self.batch)}
        self.draws = dict.fromkeys(self.batch, 0)
        self.seen = {r: np.zeros(n, bool) for r, n in sizes.items()}

    def next_indices(self):
        indices = self.draw_indices()
        self.record_indices(indices)
        return indices

    def draw_indices(self):
        return {role: self.rngs[role].integers(self.sizes[role], size=count)
                for role, count in self.batch.items()}

    def record_indices(self, indices):
        for r, count in self.batch.items():
            self.draws[r] += count
            self.seen[r][indices[r]] = True

    def rng_state(self):
        return {r: g.bit_generator.state for r, g in self.rngs.items()}

    def state(self, rng=None):
        return {"rng": self.rng_state() if rng is None else rng,
                "draws": dict(self.draws), "seen": {r: x.copy() for r, x in self.seen.items()}}

    def restore(self, state):
        self.draws = dict(state["draws"])
        for r in self.batch:
            self.rngs[r].bit_generator.state = state["rng"][r]
            self.seen[r][:] = state["seen"][r]


def build_classifier(name="cnn128", dropout=.1):
    import torch
    from torch import nn
    if name.startswith("cnn"):
        width = int(name[3:])
        class TimeChannels(nn.Module):
            def forward(self, x):
                return x.transpose(1, 2)
        model = nn.Sequential(TimeChannels(), nn.Conv1d(96, width, 5, padding=2), nn.GroupNorm(8, width), nn.ReLU(),
            nn.Conv1d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.ReLU(),
            nn.Conv1d(width, width, 3, padding=1), nn.GroupNorm(8, width), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(width, 1))
    elif name.startswith("mlp"):
        width = int(name[3:])
        model = nn.Sequential(nn.Flatten(), nn.Linear(1536, width), nn.LayerNorm(width), nn.ReLU(),
            nn.Linear(width, width), nn.LayerNorm(width), nn.ReLU(), nn.Linear(width, 1))
    else:
        raise ValueError("Unknown stable classifier")
    if dropout:
        final = next(m for m in reversed(list(model.modules())) if isinstance(m, nn.Linear))
        def drop(module, inputs):
            return (torch.nn.functional.dropout(inputs[0], p=dropout, training=module.training),)
        final.register_forward_pre_hook(drop)
    return model


def apply_backend(settings):
    import torch
    torch.backends.cudnn.deterministic = settings["cudnn_deterministic"]
    torch.backends.cudnn.benchmark = settings["cudnn_benchmark"]
    torch.backends.cuda.matmul.allow_tf32 = settings["CUDA_matmul_TF32"]
    torch.backends.cudnn.allow_tf32 = settings["cudnn_TF32"]
    torch.backends.mha.set_fastpath_enabled(settings["MHA_fastpath"])


def lr_at(step, settings):
    if settings["schedule"] == "constant":
        return settings["learning_rate"]
    total = settings["schedule_horizon"]
    warm = max(1, int(total * .02))
    factor = step / warm if step <= warm else .5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
    return settings["learning_rate"] * factor


def _windows_available_commit():
    """Report the additional system memory the current Windows process can commit."""
    if os.name != "nt":
        return None
    return host_memory_headroom().get("windows_host_commit")


def _cuda_cache_plan(device, budget_mb, preloaded_bytes=0, *, reserve=2 * 1024**3):
    import torch

    free, total = torch.cuda.mem_get_info(device)
    limits = {"available_vram": max(0, free - reserve)}
    commit_available = _windows_available_commit()
    if commit_available is not None:
        # Windows GPU allocations can also consume host commit.
        limits["windows_host_commit"] = max(0, commit_available - reserve)
    job_headroom = _windows_job_commit_headroom()
    limits.update({name: max(0, headroom - reserve) for name, headroom in job_headroom.items()})
    get_fraction = getattr(torch.cuda, "get_per_process_memory_fraction", None)
    if get_fraction is not None:
        fraction = get_fraction(device)
        if fraction < 1:
            remaining = int(total * fraction) - torch.cuda.memory_reserved(device)
            limits["pytorch_allocator"] = max(0, remaining - reserve)
    if budget_mb:
        limits["configured_cache_cap"] = max(0, budget_mb * 1024**2 - preloaded_bytes)
    constraint = min(limits, key=limits.__getitem__)
    return {"device_free_bytes": free, "device_total_bytes": total,
            "windows_available_commit_bytes": commit_available, "windows_job_commit_headroom_bytes": job_headroom,
            "reserved_for_training_bytes": reserve,
            "cache_limits_bytes": limits, "cache_budget_bytes": limits[constraint], "limiting_factor": constraint}


class _TrainingUpdate:
    """Capture fixed-shape loss and gradients, leaving AdamW and its state eager."""

    def __init__(self, model, optimizer, device, settings, remaining):
        import torch
        self.torch, self.model, self.optimizer = torch, model, optimizer
        self.device, self.weight = device, settings["positive_loss_weight"]
        self.parameters = tuple(model.parameters())
        self.graph = self.static = None
        self.remaining = remaining
        self.probe_interval = settings["log_every"]
        self.report = {"route": "eager", "graph_updates": 0}
        self.qualify = (device.startswith("cuda") and torch.version.hip is None
                        and torch.__version__.split("+", 1)[0] == "2.8.0"
                        and settings["architecture"] == "cnn128" and settings["optimizer"] == "AdamW"
                        and settings["backend"]["cudnn_deterministic"]
                        and not settings["backend"]["cudnn_benchmark"] and remaining >= _GRAPH_MIN_UPDATES)
        if not self.qualify:
            self.report["reason"] = ("short_workload" if remaining < _GRAPH_MIN_UPDATES
                                     else "unsupported_device_or_backend")

    def _headroom(self):
        plan = _cuda_cache_plan(self.device, 0, reserve=_GRAPH_RESERVE_BYTES)
        limits = dict(plan["cache_limits_bytes"])
        physical = host_memory_headroom().get("available_ram")
        if physical is not None:
            limits["available_ram"] = max(0, physical - _GRAPH_RESERVE_BYTES)
        limiting = min(limits, key=limits.__getitem__)
        budget = {"above_reserve_bytes": limits[limiting], "limiting_factor": limiting,
                  "reserve_bytes": _GRAPH_RESERVE_BYTES}
        self.report["resources"] = budget
        return budget["above_reserve_bytes"] > 0

    def _backward(self, x, y, *, clear=True):
        if clear:
            self.optimizer.zero_grad(set_to_none=True)
        # The audited Generic cache retains its original 16-frame windows.
        # Both lengths share the same CNN weights and contribute to one update.
        logits = self.torch.cat([self.model(chunk) for chunk in x]) if isinstance(x, tuple) else self.model(x)
        elements = self.torch.nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none")
        loss = elements.mean() if self.weight == 1 else (elements * (1 + (self.weight - 1) * y)).mean()
        loss.backward()
        return loss

    def _rng(self):
        return self.torch.get_rng_state().clone(), self.torch.cuda.get_rng_state(self.device).clone()

    def _restore_rng(self, state):
        self.torch.set_rng_state(state[0])
        self.torch.cuda.set_rng_state(state[1], self.device)

    def _timed(self, operation):
        self.torch.cuda.synchronize(self.device)
        started = time.perf_counter()
        result = operation()
        self.torch.cuda.synchronize(self.device)
        return result, time.perf_counter() - started

    def _capture(self, x, y, original_rng):
        torch = self.torch
        started = time.perf_counter()
        static_x, static_y = x.clone(), y.clone()
        current, warm = torch.cuda.current_stream(self.device), torch.cuda.Stream(device=self.device)
        warm.wait_stream(current)
        with torch.cuda.stream(warm):
            for _ in range(3):
                self._backward(static_x, static_y)
        current.wait_stream(warm)
        self.optimizer.zero_grad(set_to_none=True)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            loss = self._backward(static_x, static_y, clear=False)
        self._restore_rng(original_rng)
        torch.cuda.synchronize(self.device)
        self.graph, self.static = graph, (static_x, static_y, loss)
        return time.perf_counter() - started

    def _replay(self, x, y):
        static_x, static_y, loss = self.static
        static_x.copy_(x)
        static_y.copy_(y)
        self.graph.replay()
        return loss

    def _fallback(self, reason):
        self.close()
        # Captured .grad tensors can keep their entire private pool alive.
        self.optimizer.zero_grad(set_to_none=True)
        if self.report["graph_updates"]:
            self.report["fallback_reason"] = reason
        else:
            self.report["reason"] = reason
        self.torch.cuda.empty_cache()

    def _qualify(self, x, y):
        torch = self.torch
        selected = torch.device(self.device).index
        # torch.cuda.graph uses the current device's default capture stream.
        if selected is not None and selected != torch.cuda.current_device():
            self.report["reason"] = "selected_cuda_device_is_not_current"
            return self._backward(x, y)
        if not self._headroom():
            self.report["reason"] = "insufficient_cuda_or_host_headroom"
            return self._backward(x, y)
        original_rng = self._rng()
        eager, eager_seconds = self._timed(lambda: self._backward(x, y).detach().clone())
        gradients = tuple(p.grad.detach().clone() for p in self.parameters)
        eager_rng = self._rng()
        started = time.perf_counter()
        try:
            self._restore_rng(original_rng)
            capture_seconds = self._capture(x, y, original_rng)
            replay, graph_seconds = self._timed(lambda: self._replay(x, y))
            exact = (torch.equal(eager, replay)
                     and all(torch.equal(p.grad, grad) for p, grad in zip(self.parameters, gradients, strict=True))
                     and all(torch.equal(left, right) for left, right in zip(self._rng(), eager_rng, strict=True)))
            overhead = time.perf_counter() - started
            savings = (eager_seconds - graph_seconds) * (self.remaining - 1)
            self.report["qualification"] = {"exact_loss_gradients_rng": exact, "capture_seconds": capture_seconds,
                "eager_seconds": eager_seconds, "graph_seconds": graph_seconds,
                "overhead_seconds": overhead, "projected_saved_seconds": savings}
            if exact and savings > overhead:
                self.report.update(route="cuda_forward_backward_graph_eager_optimizer", reason="exact_and_amortized")
                return replay
            reason = "capture_cost_exceeds_projected_gain" if exact else "loss_gradients_or_rng_differ"
        except (ValueError, RuntimeError, TypeError, AttributeError) as error:
            reason = str(error)
        # A local reference to the captured loss would retain its CUDA pool.
        replay = None
        self._fallback(reason)
        for parameter, gradient in zip(self.parameters, gradients, strict=True):
            parameter.grad = gradient
        self._restore_rng(eager_rng)
        return eager

    def __call__(self, x, y, step):
        if self.qualify:
            self.qualify = False
            loss = self._qualify(x, y)
        elif self.graph is not None:
            same = all(a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
                       for a, b in zip((x, y), self.static[:2], strict=True))
            if not same or step % self.probe_interval == 0 and not self._headroom():
                self._fallback("input_shape_or_resources_changed")
                loss = self._backward(x, y)
            else:
                rng = self._rng()
                try:
                    loss = self._replay(x, y)
                except (ValueError, RuntimeError, TypeError, AttributeError) as error:
                    reason = str(error)
                else:
                    reason = None
                if reason is not None:
                    self._fallback(reason)
                    self._restore_rng(rng)
                    loss = self._backward(x, y)
        else:
            loss = self._backward(x, y)
        self.optimizer.step()
        if self.graph is not None:
            self.report["graph_updates"] += 1
        return loss

    def close(self):
        self.graph = self.static = None


class _GenericCachePrime:
    """Hold a CUDA prefix until the original NPY verification succeeds."""

    def __init__(self, device, budget_mb, *, support_pools=None, support_batch=None, planned_draws=None,
                 pause_requested=None):
        self.device, self.budget_mb = device, budget_mb
        self.tensor, self.plan, self.rows = None, None, 0
        self.capacity = 0
        self.support_pools = support_pools or {}
        self.support_batch = support_batch
        self.planned_draws = planned_draws
        self.pause_requested = pause_requested
        self.cached_support = {}

    def __call__(self, header):
        import torch

        if header.dtype != np.float16 or not torch.cuda.is_available():
            return None
        if self.support_pools:
            support = InputDelivery(self.support_pools, self.device, self.budget_mb, batch=self.support_batch,
                                    pause_requested=self.pause_requested)
            self.cached_support = support.cached
        support_bytes = sum(self.support_pools[role].nbytes for role in self.cached_support)
        plan = _cuda_cache_plan(self.device, self.budget_mb, support_bytes)
        row_bytes = header.strides[0]
        self.capacity = min(len(header), plan["cache_budget_bytes"] // row_bytes)
        self.plan = {**plan, "support_cache_bytes": support_bytes, "support_cache_roles": list(self.cached_support),
                     "affordable_generic_rows": self.capacity, "planned_generic_draws": self.planned_draws}
        # Avoid splitting every training batch for a small cached fraction.
        if not self.capacity or self.capacity * row_bytes < min(header.nbytes, _ORDERED_MMAP_MIN_BYTES):
            self.plan["decision"] = "insufficient_budget_for_generic_cache"
            return None
        if (self.capacity < len(header) and self.planned_draws is not None and self.planned_draws < self.capacity):
            self.plan["decision"] = "partial_cache_larger_than_planned_draws"
            return None
        try:
            self.tensor = torch.empty((self.capacity, *header.shape[1:]), dtype=torch.float16, device=self.device)
        except torch.cuda.OutOfMemoryError:
            self.plan["decision"] = "generic_cache_allocation_failed"
            return None
        self.plan["decision"] = "whole_generic_cache" if self.capacity == len(header) else "generic_prefix_cache"
        return self._copy_rows

    def _copy_rows(self, rows):
        import torch

        count = min(len(rows), self.capacity - self.rows)
        if not count:
            return
        end = self.rows + count
        # The verifier's buffer is read-only. PyTorch needs a writable view.
        self.tensor[self.rows:end].copy_(torch.from_numpy(rows[:count].copy()))
        self.rows = end


class InputDelivery:
    """Preserve stored dtype on GPU, convert sampled rows to float32 exactly.

    Large pools are copied in bounded sequential chunks only if they fit the
    measured budget. For mixed CUDA runs, CPU read-ahead prepares the next
    sampled rows from uncached mmap pools.
    """
    def __init__(self, pools, device, budget_mb=0, mode="auto", batch=None, *, pause_requested=None, generic_cache=None):
        import torch
        self.batch_counts = dict(batch if batch is not None else LEGACY_BATCH if set(pools) == set(LEGACY_BATCH) else BATCH)
        self.pools, self.device, self.cached = pools, device, {}
        budget = 0
        self.cache_plan = None
        self.generic_prefix = None
        preloaded_bytes = 0
        preloaded_rows = 0
        if generic_cache is not None:
            for role, tensor in generic_cache.cached_support.items():
                if generic_cache.device != device or pools[role] is not generic_cache.support_pools[role]:
                    raise ValueError("Preloaded support does not match its verified training pool")
                self.cached[role] = tensor
                preloaded_bytes += pools[role].nbytes
        if generic_cache is not None and generic_cache.tensor is not None:
            generic_pool = pools["generic_negative"]
            preloaded_rows = generic_cache.rows
            if (generic_cache.device != device or preloaded_rows != generic_cache.capacity
                    or preloaded_rows > len(generic_pool)):
                raise ValueError("Verified Generic cache does not match its training pool")
            if preloaded_rows == len(generic_pool):
                self.cached["generic_negative"] = generic_cache.tensor
            else:
                self.generic_prefix = generic_cache.tensor
            preloaded_bytes += preloaded_rows * generic_pool.strides[0]
        if device.startswith("cuda") and mode != "mmap":
            self.cache_plan = _cuda_cache_plan(device, budget_mb, preloaded_bytes)
            budget = self.cache_plan["cache_budget_bytes"]
            if generic_cache is not None and generic_cache.plan is not None:
                self.cache_plan["generic_cache_preparation"] = generic_cache.plan
            if preloaded_rows:
                self.cache_plan["verification_stream"] = {"bytes": preloaded_rows * generic_pool.strides[0], "rows": preloaded_rows,
                                                          "admission": generic_cache.plan}
        elif device.startswith("cuda"):
            self.cache_plan = {"cache_budget_bytes": 0, "limiting_factor": "requested_mmap"}
        ordered = sorted((role for role in pools if role not in self.cached
                          and (role != "generic_negative" or self.generic_prefix is None)),
                         key=lambda r: pools[r].nbytes, reverse=True)
        selected = []
        remaining = budget
        for role in ordered:
            if pools[role].nbytes <= remaining:
                selected.append(role)
                remaining -= pools[role].nbytes
        cache_bytes = budget - remaining
        copied_bytes = 0
        allocation_failures = set()
        if cache_bytes:
            _report_training_progress("gpu_cache_loading", "학습 자료를 GPU에 준비", 0, cache_bytes, "bytes")
        for role in selected:
            array = pools[role]
            try:
                cached = torch.empty(array.shape, dtype=torch.float16 if array.dtype == np.float16 else torch.float32,
                                     device=device)
            except torch.cuda.OutOfMemoryError:
                # Another process can claim free VRAM after the admission check.
                # The original verified array is still available for ordered reads.
                allocation_failures.add(role)
                cache_bytes -= array.nbytes
                _report_training_progress("gpu_cache_loading", "학습 자료를 GPU에 준비", copied_bytes, cache_bytes, "bytes")
                continue
            for i in range(0, len(array), 4096):
                if pause_requested is not None and pause_requested():
                    raise TrainingPaused("모델 학습을 일시정지했습니다.")
                block = np.array(array[i:i + 4096], copy=True)
                cached[i:i + len(block)].copy_(torch.from_numpy(block))
                copied_bytes += block.nbytes
                _report_training_progress("gpu_cache_loading", "학습 자료를 GPU에 준비", copied_bytes, cache_bytes, "bytes")
            self.cached[role] = cached
        self.report = {r: {"mode": "GPU_pool_cache" if r in self.cached else "CPU_mmap_gather",
                          "rows": len(a), "storage_bytes": a.nbytes} for r, a in pools.items()}
        self.ordered_mmap_roles = {
            role for role, array in pools.items()
            if device.startswith("cuda") and role not in self.cached
            and isinstance(array, np.memmap) and array.nbytes >= _ORDERED_MMAP_MIN_BYTES
        }
        for role in self.ordered_mmap_roles:
            self.report[role]["read_order"] = "storage_order_then_sampler_order"
        if preloaded_rows:
            self.report["generic_negative"]["cache_preparation"] = "verification_stream"
            if self.generic_prefix is not None:
                self.report["generic_negative"].update(mode="GPU_prefix_cache_mmap", cached_rows=preloaded_rows)
        for role in allocation_failures:
            self.report[role]["cache_fallback"] = "cuda_allocation_failed"
        if self.cache_plan is not None:
            self.cache_plan["selected_cache_bytes"] = preloaded_bytes + copied_bytes
        self._coalesce_mmap = False
        self._mmap_labels = None
        if (device.startswith("cuda") and not self.cached and self.generic_prefix is None and len(pools) > 1
                and all(isinstance(array, np.memmap) for array in pools.values())
                and len({array.shape[1:] for array in pools.values()}) == 1):
            # Allow the assembled batch, role gathers and the one queued next batch.
            shape = next(iter(pools.values())).shape[1:]
            staging_bytes = 4 * sum(self.batch_counts.values()) * math.prod(shape) * np.dtype(np.float32).itemsize
            if staging_bytes <= 128 * 1024**2 and (available_host_bytes() or 0) >= staging_bytes + 64 * 1024**2:
                self._coalesce_mmap = True
                for row in self.report.values():
                    row["transfer"] = "one_copy_per_batch"

    @property
    def uses_read_ahead(self):
        return self.device.startswith("cuda") and len(self.cached) < len(self.pools)

    def _read_rows(self, role, indices):
        array = self.pools[role]
        if role in self.ordered_mmap_roles:
            # Read physical rows in ascending order to reduce HDD seeks, then
            # restore the original sampler order and every repeated draw.
            storage_rows, sampler_positions = np.unique(indices, return_inverse=True)
            return np.asarray(array[storage_rows], dtype=np.float32)[sampler_positions]
        return np.asarray(array[indices], dtype=np.float32)

    def read_uncached(self, indices):
        if self._coalesce_mmap:
            return np.concatenate([self._read_rows(role, indices[role]) for role in self.batch_counts])
        return {role: self._read_rows(role, self._uncached_indices(role, indices[role]))
                for role in self.batch_counts if role not in self.cached}

    def _uncached_indices(self, role, indices):
        if role == "generic_negative" and self.generic_prefix is not None:
            return indices[indices >= len(self.generic_prefix)]
        return indices

    def batch(self, indices, prepared=None):
        import torch
        if self._coalesce_mmap:
            if self._mmap_labels is None:
                labels = np.concatenate([np.full((count, 1), role == "positive", dtype=np.float32)
                                         for role, count in self.batch_counts.items()])
                self._mmap_labels = torch.from_numpy(labels).to(self.device)
            inputs = self.read_uncached(indices) if prepared is None else prepared
            return torch.from_numpy(inputs).to(self.device), self._mmap_labels
        groups = {}
        for role, count in self.batch_counts.items():
            if role in self.cached:
                x = self.cached[role][torch.as_tensor(indices[role], device=self.device)].float()
            else:
                data = (prepared[role] if prepared is not None
                        else self._read_rows(role, self._uncached_indices(role, indices[role])))
                x = torch.from_numpy(data).to(self.device)
                if role == "generic_negative" and self.generic_prefix is not None:
                    selected = indices[role]
                    cached = selected < len(self.generic_prefix)
                    restored = torch.empty((count, *x.shape[1:]), dtype=torch.float32, device=self.device)
                    restored[torch.as_tensor(np.flatnonzero(~cached), device=self.device)] = x
                    restored[torch.as_tensor(np.flatnonzero(cached), device=self.device)] = self.generic_prefix[
                        torch.as_tensor(selected[cached], device=self.device)].float()
                    x = restored
            xs, ys = groups.setdefault(x.shape[1:], ([], []))
            xs.append(x)
            ys.append(torch.full((count, 1), float(role == "positive"), device=self.device))
        inputs = tuple(torch.cat(xs) for xs, _ in groups.values())
        labels = torch.cat([label for _, ys in groups.values() for label in ys])
        return (inputs[0] if len(inputs) == 1 else inputs), labels


    def validate_member(self, pools, device, batch):
        """Reuse only the same verified array objects, device and role order."""
        if (self.device != device or list(self.batch_counts.items()) != list(batch.items())
                or set(self.pools) != set(pools)
                or any(self.pools[role] is not pools[role] for role in pools)):
            raise ValueError("Shared input delivery needs identical verified pools, device and batch order")


class _SharedInputDelivery:
    """Invocation-local cache, constructed after the first unfinished model.

    InputDelivery's usual free-VRAM measurement and 2 GiB model/optimizer
    reserve apply to the remaining pools after model allocation. A large
    verified Generic copy can be reused directly. No sampler or RNG is shared.
    """
    def __init__(self, pools, settings, *, pause_requested=None, generic_cache=None):
        self.pools, self.settings = pools, settings
        self.pause_requested = pause_requested
        self.generic_cache = generic_cache
        self.value, self.creations, self.member_uses = None, 0, 0

    def __call__(self, device, batch):
        created = self.value is None
        if created:
            options = {"generic_cache": self.generic_cache} if self.generic_cache is not None else {}
            self.value = InputDelivery(self.pools, device,
                self.settings.get("gpu_cache_budget_mb", 0), self.settings.get("delivery", "auto"), batch,
                pause_requested=self.pause_requested, **options)
            self.creations += 1
        self.value.validate_member(self.pools, device, batch)
        self.member_uses += 1
        self.value._member_reuse_receipt = {
            "scope": "Same immutable verified pools within this train invocation only",
            "cache_constructions_this_invocation": self.creations,
            "member_uses_this_invocation": self.member_uses,
            "created_for_this_member": created,
            "sampler_and_random_states_shared": False,
        }
        return self.value


def _training_batches(delivery, sampler, count):
    if not getattr(delivery, "uses_read_ahead", False):
        for _ in range(count):
            yield delivery.batch(sampler.next_indices()), None
        return
    if count == 0:
        return
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="training-mmap") as executor:
        indices = sampler.draw_indices()
        pending = executor.submit(delivery.read_uncached, indices)
        try:
            for remaining in range(count - 1, -1, -1):
                prepared = pending.result()
                sampler.record_indices(indices)
                current = indices
                next_rng = None
                if remaining:
                    # A subsequent checkpoint records the RNG before the unused draw.
                    next_rng = sampler.rng_state()
                    indices = sampler.draw_indices()
                    pending = executor.submit(delivery.read_uncached, indices)
                yield delivery.batch(current, prepared), next_rng
        finally:
            pending.cancel()


def _resume_training_checkpoint(output, contract_id, device, updates):
    import torch

    candidates = []
    for filename in ("last_checkpoint.json", "recovery_checkpoint.json"):
        pointer = output / filename
        if pointer.exists():
            candidates.append((read_json(pointer), filename))
    for record, filename in sorted(candidates, key=lambda item: item[0]["update"], reverse=True):
        step = record["update"]
        filenames = {f"checkpoint_{step:06d}.pt"} if filename == "last_checkpoint.json" else {
            "recovery_checkpoint_0.pt", "recovery_checkpoint_1.pt"}
        if not 1 <= step <= updates or record["path"] not in filenames:
            raise ValueError("Invalid resume checkpoint record")
        path = output / record["path"]
        if not path.is_file() or digest(path) != record["sha256"]:
            continue
        # Load only this run's own hash-bound trusted file, never an arbitrary pickle.
        state = torch.load(path, map_location=device, weights_only=False)
        if state["contract_id"] != contract_id or state["step"] != step:
            raise ValueError("Checkpoint belongs to a different experiment or update")
        return state
    if candidates:
        raise ValueError("Resume checkpoint changed")
    return None


def _restore_training_log(path, step):
    if not path.exists():
        return
    with path.open("r+b") as stream:
        offset = 0
        for raw in stream:
            if not raw.endswith(b"\n") or json.loads(raw)["update"] > step:
                break
            offset += len(raw)
        if stream.seek(0, os.SEEK_END) != offset:
            stream.truncate(offset)
            stream.flush()
            os.fsync(stream.fileno())


def _save_training_checkpoint(output, state, milestone):
    import torch

    step = state["step"]
    if milestone:
        pointer = output / "last_checkpoint.json"
        path = output / f"checkpoint_{step:06d}.pt"
    else:
        pointer = output / "recovery_checkpoint.json"
        latest = read_json(pointer)["path"] if pointer.exists() else None
        slot = 1 if latest == "recovery_checkpoint_0.pt" else 0
        path = output / f"recovery_checkpoint_{slot}.pt"
    publish_checkpoint(path, lambda stream: torch.save(state, stream))
    record = {"path": path.name, "sha256": digest(path), "update": step}
    if milestone:
        write_json(pointer, record)
    else:
        write_checkpoint_json(pointer, record)


def _train_member(config, root, metadata, pools, seed, output, smoke, resume,
                  selected_device=None, delivery=None, pause_requested=None):
    if pause_requested is not None and pause_requested():
        raise TrainingPaused("모델 학습을 일시정지했습니다.")
    _report_training_progress("model_initialization", "학습 모델 준비")
    import torch
    from .training_context import feature_frames

    frames = feature_frames(config.get("runtime", {}))
    settings = config["training"]
    device = selected_device or settings["device"]
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; install CUDA PyTorch or explicitly select CPU")
    cpu_threads = settings["cpu_threads"]
    if device.startswith("cuda"):
        cpu_threads = native_cpu_threads(cpu_threads)
    torch.set_num_threads(cpu_threads)
    apply_backend(settings["backend"])
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    model = build_classifier(settings["architecture"], settings["dropout"]).to(device)
    optimizer = {"Adam": torch.optim.Adam, "AdamW": torch.optim.AdamW}[settings["optimizer"]](model.parameters(),
        lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    batch = training_batch(config)
    sampler = PoolSampler({r: len(a) for r, a in pools.items()}, seed, batch)
    versions = {"torch": torch.__version__, "numpy": np.__version__}
    contract = {"schema_version": 1, "config": config, "seed": seed, "smoke_test_only": smoke,
        "metadata": metadata, "device": device, "versions": versions,
        "implementation_sha256": _training_implementation_sha256(frames) if frames != 16 else _training_implementation_sha256()}
    contract_id = identity(contract)
    with writer_lock(output):
        prior = output / "contract.json"
        if prior.exists():
            if not resume or read_json(prior) != contract:
                raise ValueError("Existing training output or changed resume contract")
            if (output / "receipt.json").exists():
                receipt = read_json(output / "receipt.json")
                if digest(output / "model.onnx") != receipt["model_sha256"]:
                    raise ValueError("Completed model changed")
                return receipt
        else:
            write_json(prior, contract)
        # The lazy shared factory is invoked only after contract/completion
        # checks and this member's model allocation. Cache copies use no RNG;
        # every member retains its own seeded model, optimizer and sampler.
        if delivery is None:
            delivery = InputDelivery(pools, device, settings.get("gpu_cache_budget_mb", 0),
                                     settings.get("delivery", "auto"), batch, pause_requested=pause_requested)
        elif callable(delivery):
            delivery = delivery(device, batch)
        delivery.validate_member(pools, device, batch)
        delivery_reuse = dict(getattr(delivery, "_member_reuse_receipt", {
            "scope": "Single member or explicit caller-owned delivery",
            "sampler_and_random_states_shared": False,
        }))
        step = 0
        state = _resume_training_checkpoint(output, contract_id, device, settings["updates"]) if resume else None
        if state is not None:
            model.load_state_dict(state["model"]); optimizer.load_state_dict(state["optimizer"])
            sampler.restore(state["sampler"]); step = state["step"]
            torch.set_rng_state(state["torch_rng"].cpu()); np.random.set_state(state["numpy_rng"]); random.setstate(state["python_rng"])
            if device.startswith("cuda"):
                torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda_rng"]])
            del state
        if resume:
            _restore_training_log(output / "training.jsonl", step)
        _report_training_progress("training", "모델 학습", step, settings["updates"], "학습 업데이트")
        started = time.perf_counter()
        write_json(output / "progress.json", {"state": "running", "pid": __import__("os").getpid(),
            "started_at": now(), "completed_updates": step, "total_updates": settings["updates"], "device": device})
        rate_step, rate_stamp = step, time.perf_counter()
        saved_step, saved_at = rate_step, rate_stamp
        update = _TrainingUpdate(model, optimizer, device, settings, settings["updates"] - step)
        if frames != 16:
            update.qualify = False
            update.report["reason"] = "extended_feature_context"
        batches = _training_batches(delivery, sampler, settings["updates"] - step)
        with closing(batches), closing(update):
            for step, ((x, y), next_rng) in enumerate(batches, step + 1):
                # Release the previous graph-owned loss before a possible fallback.
                loss = None
                for group in optimizer.param_groups:
                    group["lr"] = lr_at(step, settings)
                loss = update(x, y, step)
                if step == 1 or step % settings["log_every"] == 0 or step == settings["updates"]:
                    loss_value = float(loss.detach().cpu())
                    if not math.isfinite(loss_value):
                        raise ValueError("Nonfinite training loss")
                    row = {"update": step, "loss": loss_value, "elapsed_s": time.perf_counter() - started,
                           "learning_rate": optimizer.param_groups[0]["lr"], "draws": dict(sampler.draws)}
                    append_row(output / "training.jsonl", row)
                    write_json(output / "progress.json", {"state": "running", **row, "total_updates": settings["updates"]})
                    stamp = time.perf_counter()
                    _report_training_progress("training", "모델 학습", step, settings["updates"], "학습 업데이트",
                                              rate_sample=(step - rate_step, stamp - rate_stamp))
                    rate_step, rate_stamp = step, stamp
                    print(f"seed {seed}: {step}/{settings['updates']} loss={loss_value:.6f}", flush=True)
                milestone = step in settings["checkpoints"] or step == settings["updates"]
                paused = pause_requested is not None and pause_requested()
                if (milestone or paused or step - saved_step >= _RECOVERY_INTERVAL_UPDATES
                        or time.perf_counter() - saved_at >= _RECOVERY_INTERVAL_S):
                    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                        "sampler": sampler.state(next_rng), "step": step, "contract_id": contract_id,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else [],
                        "numpy_rng": np.random.get_state(), "python_rng": random.getstate()}
                    _save_training_checkpoint(output, state, milestone)
                    del state
                    saved_step, saved_at = step, time.perf_counter()
                if paused:
                    write_json(output / "progress.json", {"state": "paused", "completed_updates": step,
                               "total_updates": settings["updates"], "device": device, "step_execution": update.report})
                    raise TrainingPaused("모델 학습을 일시정지했습니다.")
        loss = None
        _report_training_progress("training_finalizing", "학습 모델 내보내기·검증", eta_eligible=False)
        model.eval().cpu()
        scoring = torch.nn.Sequential(model, torch.nn.Sigmoid()).eval()
        torch.onnx.export(scoring, torch.zeros(1, frames, 96), str(output / "model.onnx"), input_names=["input"],
            output_names=["wake_score"], dynamic_axes={"input": {0: "batch"}, "wake_score": {0: "batch"}},
            opset_version=17, dynamo=False)
        import onnxruntime as ort
        probe = np.random.default_rng(seed).normal(size=(8, frames, 96)).astype(np.float32)
        actual = ort.InferenceSession(str(output / "model.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input": probe})[0]
        with torch.no_grad():
            expected = scoring(torch.from_numpy(probe)).numpy()
        if not np.allclose(actual, expected, atol=1e-5, rtol=1e-4):
            raise ValueError("ONNX export mismatch")
        exposure = {r: {"drawn": sampler.draws[r], "distinct_feature_rows": int(sampler.seen[r].sum()),
            "distinct_originals": len(np.unique(np.flatnonzero(sampler.seen[r]) // metadata[r].get("rounds", 1))),
            "pool_rows": len(pools[r]), "unique_source_hours": metadata[r].get("unique_source_hours")} for r in batch}
        receipt = {"state": "smoke_trained_not_performance_validated" if smoke else "trained_not_final_evaluated",
            "model_sha256": digest(output / "model.onnx"), "contract_id": contract_id,
            "seed": seed, "updates": step, "exposure": exposure, "delivery": delivery.report,
            "input_delivery_reuse": delivery_reuse,
            "input_read_ahead_batches": int(bool(getattr(delivery, "uses_read_ahead", False))),
            "device": device, "compute_precision": "float32 with recorded backend; no AMP",
            "cpu_threads": cpu_threads,
            "step_execution": update.report,
            "elapsed_this_invocation_s": time.perf_counter() - started,
            "onnx_max_absolute_export_error": float(np.max(np.abs(actual - expected))), "completed_at": now()}
        receipt["selected_workload"] = workload_summary(config)
        if getattr(delivery, "cache_plan", None) is not None:
            receipt["input_cache_plan"] = delivery.cache_plan
        write_json(output / "receipt.json", receipt)
        write_json(output / "progress.json", {"state": "completed", "completed_updates": step})
        return receipt


@project_storage
def train(project, output=None, smoke=False, resume=False, *, pause_requested=None):
    from .training_context import feature_frames

    root, config = load_project(project)
    frames = feature_frames(config.get("runtime", {}))
    workload = workload_summary(config)
    name = f"{config['project_id']}_{config['training']['architecture']}_R{config['augmentation_rounds']}"
    if workload["workload_kind"] != "reference_100k_R5_50k" or workload["model_count"] != 3:
        name += f"_N{workload['positive_tts_originals']}_U{workload['updates_per_model']}_M{workload['model_count']}"
    directory = Path(output).resolve() if output else root / "runs" / name
    settings = config["training"]
    configured_device = settings["device"]
    selected_backend = os.environ.get("KOWW_STUDIO_TORCH_BACKEND")
    prior = directory / f"member1_seed{settings['seeds'][0]}" / "contract.json"
    selected_device = None
    if resume and prior.exists() and (configured_device == "auto" or selected_backend in ("cpu", "cu128")):
        selected_device = read_json(prior)["device"]
    elif selected_backend == "cpu":
        selected_device = "cpu"
    elif selected_backend == "cu128":
        selected_device = configured_device if configured_device.startswith("cuda") else "cuda:0"
    prime_device = selected_device or configured_device
    completed = resume and all((directory / f"member{index}_seed{seed}" / "receipt.json").is_file()
                               for index, seed in enumerate(settings["seeds"], 1))
    metadata, pools = {}, {}
    roles = training_batch(config)
    generic_cache = None
    prepare_generic = (prime_device.startswith("cuda") and settings.get("delivery", "auto") != "mmap" and not completed)
    verification_order = list(roles)
    if prepare_generic and "generic_negative" in roles:
        # A small complete pool is reused far more often than a Generic prefix.
        verification_order.remove("generic_negative")
        verification_order.append("generic_negative")
    labels = {"generic_negative": "일반 비호출", "korean_negative": "한국어 비호출",
              "positive": "호출어 음성", "hard_negative": "유사어 음성"}
    for index, role in enumerate(verification_order):
        if pause_requested is not None and pause_requested():
            raise TrainingPaused("모델 학습을 일시정지했습니다.")
        _report_training_progress("feature_validation", labels.get(role, role) + " 학습 자료 검증", index, len(roles), "개 자료")
        cache = resolved(root, config["pool_features"][role])
        options = {"pause_requested": pause_requested} if pause_requested else {}
        if role == "generic_negative" and prepare_generic:
            generic_cache = _GenericCachePrime(prime_device, settings.get("gpu_cache_budget_mb", 0),
                support_pools=dict(pools), support_batch={name: roles[name] for name in pools},
                planned_draws=roles[role] * settings["updates"] * len(settings["seeds"]), pause_requested=pause_requested)
            options["_prepare_generic_copy"] = generic_cache
        try:
            meta = verify_cache(cache, **options)
        except FeatureGenerationPaused as error:
            raise TrainingPaused("모델 학습을 일시정지했습니다.") from error
        if meta.get("role") != role or meta.get("split") != "train" or not meta.get("split_audit_passed"):
            raise ValueError("Wrong pool role/split/audit")
        if not smoke and (meta.get("smoke_test_only") or meta.get("quality_review") != "accepted"):
            raise ValueError("Formal training refuses smoke or unapproved feature inputs")
        metadata[role] = meta
        pools[role] = np.load(resolved(cache, meta.get("feature_path", "features.npy")), mmap_mode="r", allow_pickle=False)
        if frames != 16:
            expected = 16 if role == "generic_negative" and meta.get("legacy_generic_bridge") else frames
            if pools[role].shape[1:] != (expected, 96):
                raise ValueError("Training input does not match the declared model context")
        _report_training_progress("feature_validation", labels.get(role, role) + " 학습 자료 검증", index + 1, len(roles), "개 자료")
    # The delivery and checkpoint use the established role order.
    metadata = {role: metadata[role] for role in roles}
    pools = {role: pools[role] for role in roles}
    ids = {m["frontend_id"] for m in metadata.values() if not m.get("legacy_generic_bridge")}
    if len(ids) != 1:
        raise ValueError("Feature pools use different frontend identities")
    if metadata["generic_negative"].get("legacy_generic_bridge"):
        from .frontend import PINNED_ASSETS
        from .assets import GENERIC_SHA
        bridge = metadata["generic_negative"]
        canonical = {"melspectrogram": PINNED_ASSETS["melspectrogram.onnx"], "embedding": PINNED_ASSETS["embedding_model.onnx"]}
        if bridge.get("canonical_frontend_assets") != canonical or bridge["feature_sha256"] != GENERIC_SHA or bridge.get("scanned_rows") != 5625000:
            raise ValueError("Legacy Generic bridge does not match the qualified publisher/frontend binding")
    positive = metadata["positive"]
    if positive["rounds"] != config["augmentation_rounds"]:
        raise ValueError("Positive cache rounds differ from the declared experiment")
    if not smoke:
        validate_training_scale(config, metadata)
    receipts = []
    if selected_device is None and configured_device == "auto":
        _report_training_progress("device_selection", "학습 장치 확인")
        from .benchmark import benchmark_training, doctor
        resource = doctor()
        if "GPU" in resource:
            resource["GPU"].pop("free_bytes", None)
        probe_key = identity([resource, config["training"]["architecture"], training_batch(config), _training_implementation_sha256()])[:16]
        probe_path = root / "reports" / f"resource_probe_{probe_key}.json"
        probe = read_json(probe_path) if probe_path.exists() else benchmark_training(probe_path, steps=10, architecture=config["training"]["architecture"], batch=training_batch(config))
        selected_device = probe["fastest_measured"]
    shared_delivery = _SharedInputDelivery(pools, settings, pause_requested=pause_requested,
                                          generic_cache=generic_cache)
    for index, seed in enumerate(config["training"]["seeds"], 1):
        receipts.append(_train_member(config, root, metadata, pools, seed,
            directory / f"member{index}_seed{seed}", smoke, resume, selected_device, shared_delivery, pause_requested))
    return {"directory": str(directory), "members": receipts, "formal_training": not smoke,
            "selected_workload": workload_summary(config),
            "input_delivery_reuse": {"scope": "This invocation only; exact pools/device/batch; independent member RNGs",
                                     "cache_constructions": shared_delivery.creations,
                                     "unfinished_members_using_delivery": shared_delivery.member_uses},
            "next": "Development evaluation and threshold selection; then freeze and independent Final"}

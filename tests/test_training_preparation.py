"""Preparation telemetry uses real copy bytes and preserves training results."""
from copy import deepcopy
from itertools import cycle
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import korean_openwakeword.train as module
from korean_openwakeword.project import training_batch
from test_korean_library_shared_delivery import _equal, tiny_inputs


@pytest.mark.parametrize("mode", ["graph", "mismatch", "capture_error", "replay_oom", "pressure", "short", "other_device"])
def test_training_step_qualification_and_fallback_keep_native_rng_and_update(monkeypatch, mode):
    import torch
    from korean_openwakeword.project import default_profile

    settings = default_profile()["training"]
    model = torch.nn.Sequential(torch.nn.Dropout(.1), torch.nn.Linear(4, 1))
    reference = deepcopy(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0001)
    native = torch.optim.AdamW(reference.parameters(), lr=.0001)
    cuda_rng = torch.Generator().manual_seed(557)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1 if mode == "other_device" else 0)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: cuda_rng.get_state().clone())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda rng, device: cuda_rng.set_state(rng.clone()))
    released = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(True))
    graph = module._TrainingUpdate(model, optimizer, "cuda:0", settings, 2 if mode == "short" else 250)
    eager = module._TrainingUpdate(reference, native, "cpu", settings, 2)
    monkeypatch.setattr(graph, "_headroom", lambda: mode != "pressure")
    timings = cycle((.050, .001))
    monkeypatch.setattr(graph, "_timed", lambda operation: (operation(), next(timings)))

    def simulate_rng(stepper):
        original = stepper._backward

        def run(x, y, *, clear=True):
            torch.rand(1, generator=cuda_rng)
            return original(x, y, clear=clear)
        monkeypatch.setattr(stepper, "_backward", run)

    simulate_rng(graph)
    simulate_rng(eager)

    def capture(x, y, original_rng):
        # Capturing may consume random state, but cannot apply an optimizer update.
        graph._backward(x, y)
        if mode == "capture_error":
            raise TypeError("capture is unsupported")
        graph._restore_rng(original_rng)
        graph.graph, graph.static = object(), (x.clone(), y.clone(), None)
        return .040

    calls = []

    def replay(x, y):
        result = graph._backward(x, y)
        calls.append(True)
        if mode == "replay_oom" and len(calls) == 2:
            raise torch.cuda.OutOfMemoryError("capture buffers cannot be used")
        return result + 1 if mode == "mismatch" else result

    monkeypatch.setattr(graph, "_capture", capture)
    monkeypatch.setattr(graph, "_replay", replay)
    x, y = torch.ones(3, 4), torch.zeros(3, 1)
    before = torch.get_rng_state(), cuda_rng.get_state()
    expected = [eager(x, y, step).detach() for step in (1, 2)]
    expected_state = torch.get_rng_state(), cuda_rng.get_state()
    torch.set_rng_state(before[0])
    cuda_rng.set_state(before[1])
    actual = [graph(x, y, step).detach() for step in (1, 2)]

    assert all(torch.equal(left, right) for left, right in zip(expected, actual, strict=True))
    assert all(torch.equal(left, right) for left, right in zip(model.parameters(), reference.parameters(), strict=True))
    assert torch.equal(torch.get_rng_state(), expected_state[0])
    assert torch.equal(cuda_rng.get_state(), expected_state[1])
    assert graph.report["graph_updates"] == {"graph": 2, "replay_oom": 1}.get(mode, 0)
    assert bool(released) is (mode in ("capture_error", "mismatch", "replay_oom"))
    if mode == "other_device":
        assert graph.report["reason"] == "selected_cuda_device_is_not_current"


def test_training_graph_budget_includes_physical_host_memory(monkeypatch):
    import torch
    from korean_openwakeword.project import default_profile

    settings = default_profile()["training"]
    model = torch.nn.Linear(4, 1)
    step = module._TrainingUpdate(model, torch.optim.AdamW(model.parameters()), "cuda:0", settings, 250)
    monkeypatch.setattr(module, "_cuda_cache_plan",
                        lambda device, budget, reserve: {"cache_limits_bytes": {"available_vram": 10 * reserve}})
    monkeypatch.setattr(module, "host_memory_headroom", lambda: {"available_ram": module._GRAPH_RESERVE_BYTES - 1})
    assert not step._headroom()
    assert step.report["resources"]["limiting_factor"] == "available_ram"


def test_training_progress_context_is_optional_nested_and_restored():
    outer, inner = [], []
    module._report_training_progress("unobserved", "not recorded")
    with module.training_progress(outer.append):
        module._report_training_progress("outer", "first")
        with pytest.raises(RuntimeError, match="fixture"):
            with module.training_progress(inner.append):
                module._report_training_progress("inner", "nested")
                raise RuntimeError("fixture")
        module._report_training_progress("outer", "restored")
        with module.training_progress(None):
            module._report_training_progress("unobserved", "temporarily disabled")
    module._report_training_progress("unobserved", "after scope")
    assert [row["label"] for row in outer] == ["first", "restored"]
    assert [row["label"] for row in inner] == ["nested"]
    assert set(outer[0]) == {"phase", "label", "done", "total", "unit"}
    with pytest.raises(ValueError, match="callable"):
        with module.training_progress("not a callback"):
            pytest.fail("invalid callback entered")


def _fake_torch(monkeypatch, free_bytes, *, total_bytes=None, fraction=1.0, reserved_bytes=0):
    allocations, writes = [], []

    class Tensor:
        def __init__(self, data, write=None):
            self.data = data
            self.write = write

        def __getitem__(self, index):
            return Tensor(self.data[index], (self.data.shape, index.start, index.stop))

        def copy_(self, value):
            writes.append(self.write)
            self.data[...] = value.data

    def empty(shape, *, dtype, device):
        assert device == "cuda:0"
        value = Tensor(np.empty(shape, dtype=dtype))
        allocations.append(value)
        return value

    torch = SimpleNamespace(cuda=SimpleNamespace(
        mem_get_info=lambda device: (free_bytes, total_bytes or free_bytes),
        is_available=lambda: True,
        get_per_process_memory_fraction=lambda device: fraction,
        memory_reserved=lambda device: reserved_bytes),
        empty=empty, float16=np.float16, float32=np.float32,
        from_numpy=lambda data: Tensor(data))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(module, "_windows_available_commit", lambda: None)
    monkeypatch.setattr(module, "_windows_job_commit_headroom", lambda: {})
    return allocations, writes


def test_verified_generic_copy_is_reused_and_counts_toward_the_cache_cap(monkeypatch):
    _fake_torch(monkeypatch, 2 * 1024**3 + 2 * 1024**2)
    generic = np.ones((200, 16, 96), dtype=np.float16)
    positive = np.zeros((100, 16, 96), dtype=np.float32)
    staged = module._GenericCachePrime("cuda:0", 1)
    copy = staged(generic)
    copy(generic[:29])
    copy(generic[29:])
    delivery = module.InputDelivery({"generic_negative": generic, "positive": positive}, "cuda:0", budget_mb=1,
                                    batch={"generic_negative": 1, "positive": 1}, generic_cache=staged)

    assert delivery.cached["generic_negative"] is staged.tensor
    assert np.array_equal(staged.tensor.data, generic)
    assert "positive" not in delivery.cached
    assert delivery.cache_plan["selected_cache_bytes"] == generic.nbytes
    assert delivery.cache_plan["cache_limits_bytes"]["configured_cache_cap"] == 1024**2 - generic.nbytes
    assert delivery.report["generic_negative"]["cache_preparation"] == "verification_stream"


def test_cuda_generic_prefix_restores_hit_and_miss_draws_in_original_order(tmp_path, monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for cache/mmap input parity")
    path = tmp_path / "generic.npy"
    values = np.arange(12 * 16 * 96, dtype=np.float16).reshape(12, 16, 96)
    np.save(path, values)
    generic = np.load(path, mmap_mode="r", allow_pickle=False)
    monkeypatch.setattr(module, "_ORDERED_MMAP_MIN_BYTES", 1)
    real_plan = module._cuda_cache_plan

    def limited_plan(device, budget_mb, preloaded_bytes=0):
        plan = real_plan(device, budget_mb, preloaded_bytes)
        return {**plan, "cache_budget_bytes": max(0, 5 * generic.strides[0] - preloaded_bytes)}

    monkeypatch.setattr(module, "_cuda_cache_plan", limited_plan)
    staged = module._GenericCachePrime("cuda:0", 0)
    copy = staged(generic)
    copy(generic[:3])
    copy(generic[3:])
    delivery = module.InputDelivery({"generic_negative": generic}, "cuda:0", batch={"generic_negative": 5},
                                    generic_cache=staged)
    assert delivery.report["generic_negative"]["cached_rows"] == 5
    assert delivery.uses_read_ahead
    for ids in ([7, 2, 3, 2, 11], [3, 0, 1, 0, 4], [7, 5, 11, 8, 7]):
        indices = {"generic_negative": np.array(ids)}
        prepared = delivery.read_uncached(indices)
        assert len(prepared["generic_negative"]) == sum(row >= 5 for row in ids)
        for input_rows in (prepared, None):
            features, labels = delivery.batch(indices, input_rows)
            assert np.array_equal(features.cpu().numpy(), values[ids].astype(np.float32))
            assert torch.count_nonzero(labels).item() == 0


def test_coalesced_mmap_transfer_preserves_order_and_labels(tmp_path, monkeypatch):
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for mmap transfer parity")
    pools = {}
    for role, values in (("positive", [[1, 2], [3, 4], [5, 6]]), ("generic_negative", [[7, 8], [9, 10], [11, 12]])):
        path = tmp_path / f"{role}.npy"
        np.save(path, np.asarray(values, dtype=np.float16))
        pools[role] = np.load(path, mmap_mode="r", allow_pickle=False)
    indices = {"positive": np.array([2, 0, 2]), "generic_negative": np.array([1, 0])}
    batch = {role: len(rows) for role, rows in indices.items()}
    monkeypatch.setattr(module, "_ORDERED_MMAP_MIN_BYTES", 1)
    monkeypatch.setattr(module, "available_host_bytes", lambda: 0)
    reference = module.InputDelivery(pools, "cuda:0", mode="mmap", batch=batch)
    monkeypatch.setattr(module, "available_host_bytes", lambda: 1024**3)
    coalesced = module.InputDelivery(pools, "cuda:0", mode="mmap", batch=batch)
    original = reference.batch(indices)
    for prepared in (None, coalesced.read_uncached(indices)):
        actual = coalesced.batch(indices, prepared)
        assert all(torch.equal(left, right) for left, right in zip(original, actual, strict=True))
    assert all(row["transfer"] == "one_copy_per_batch" for row in coalesced.report.values())


def test_gpu_mmap_read_restores_sampler_order_duplicates_and_dtype(tmp_path, monkeypatch):
    _fake_torch(monkeypatch, 0)
    monkeypatch.setattr(module, "_ORDERED_MMAP_MIN_BYTES", 1)
    pool = np.lib.format.open_memmap(tmp_path / "pool.npy", "w+", dtype=np.float16, shape=(8, 2))
    pool[:] = np.arange(16, dtype=np.float16).reshape(8, 2) / 4
    indices = np.array([7, 2, 3, 2, 0, 7])
    delivery = module.InputDelivery({"positive": pool}, "cuda:0", mode="mmap",
                                    batch={"positive": len(indices)})

    actual = delivery.read_uncached({"positive": indices})["positive"]
    expected = np.asarray(pool[indices], dtype=np.float32)
    assert actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()
    assert delivery.report["positive"]["read_order"] == "storage_order_then_sampler_order"


def test_gpu_preparation_reports_only_selected_pool_bytes_and_copies_in_original_order(monkeypatch):
    # The largest and smallest pools fit; the middle pool stays on mmap.
    pools = {"large": np.arange(8200 * 2, dtype=np.float32).reshape(8200, 2),
             "middle": np.zeros((8200, 2), dtype=np.float16),
             "small": np.arange(2000 * 2, dtype=np.float16).reshape(2000, 2)}
    allocations, writes = _fake_torch(monkeypatch, 2 * 1024**3 + 75000)
    records = []
    with module.training_progress(records.append):
        delivery = module.InputDelivery(pools, "cuda:0", batch={role: 1 for role in pools})
    assert list(delivery.cached) == ["large", "small"]
    assert [array.data.shape for array in allocations] == [(8200, 2), (2000, 2)]
    assert [start for _, start, _ in writes] == [0, 4096, 8192, 0]
    assert np.array_equal(delivery.cached["large"].data, pools["large"])
    assert np.array_equal(delivery.cached["small"].data, pools["small"])
    assert [row["done"] for row in records] == [0, 32768, 65536, 65600, 73600]
    assert all(row["total"] == 73600 and row["unit"] == "bytes" for row in records)
    assert all(row["phase"] == "gpu_cache_loading" for row in records)
    assert delivery.report["middle"]["mode"] == "CPU_mmap_gather"


def test_gpu_cache_allocation_race_reuses_verified_mmap_pool(tmp_path, monkeypatch):
    _fake_torch(monkeypatch, 2 * 1024**3 + 1024**2)
    torch = sys.modules["torch"]
    native_empty = torch.empty

    class OutOfMemoryError(RuntimeError):
        pass

    def allocate(shape, **kwargs):
        if shape[0] == 3:
            raise OutOfMemoryError("competing device allocation")
        return native_empty(shape, **kwargs)

    torch.cuda.OutOfMemoryError = OutOfMemoryError
    torch.empty = allocate
    large = np.lib.format.open_memmap(tmp_path / "large.npy", "w+", dtype=np.float16, shape=(3, 2))
    large[:] = [[1, 2], [3, 4], [5, 6]]
    small = np.ones((2, 2), dtype=np.float32)
    delivery = module.InputDelivery({"large": large, "small": small}, "cuda:0",
                                    batch={"large": 2, "small": 1})

    assert list(delivery.cached) == ["small"]
    assert delivery.cache_plan["selected_cache_bytes"] == small.nbytes
    assert delivery.report["large"]["cache_fallback"] == "cuda_allocation_failed"
    assert np.array_equal(delivery.read_uncached({"large": np.array([2, 0])})["large"], [[5, 6], [1, 2]])


def test_gpu_cache_budget_accounts_for_the_process_allocator_limit(monkeypatch):
    gib = 1024**3
    _fake_torch(monkeypatch, 20 * gib, total_bytes=24 * gib, fraction=0.125, reserved_bytes=gib - 64)
    pools = {"large": np.full((32,), 7, dtype=np.float32),
             "small": np.full((4,), 3, dtype=np.float32)}
    delivery = module.InputDelivery(pools, "cuda:0", batch={role: 1 for role in pools})

    assert list(delivery.cached) == ["small"]
    assert delivery.cache_plan == {
        "device_free_bytes": 20 * gib, "device_total_bytes": 24 * gib,
        "windows_available_commit_bytes": None, "windows_job_commit_headroom_bytes": {},
        "reserved_for_training_bytes": 2 * gib,
        "cache_limits_bytes": {"available_vram": 18 * gib, "pytorch_allocator": 64},
        "cache_budget_bytes": 64, "limiting_factor": "pytorch_allocator", "selected_cache_bytes": 16,
    }


def test_gpu_cache_budget_leaves_host_commit_for_windows_training(monkeypatch):
    gib = 1024**3
    _fake_torch(monkeypatch, 20 * gib)
    monkeypatch.setattr(module, "_windows_available_commit", lambda: 2 * gib + 32)
    pools = {"positive": np.ones((16,), dtype=np.float32)}
    delivery = module.InputDelivery(pools, "cuda:0", batch={"positive": 1})

    assert not delivery.cached
    assert delivery.cache_plan["limiting_factor"] == "windows_host_commit"
    assert delivery.cache_plan["windows_available_commit_bytes"] == 2 * gib + 32
    assert delivery.cache_plan["cache_budget_bytes"] == 32


@pytest.mark.parametrize("constraint", ["windows_job_commit", "windows_process_commit"])
def test_windows_job_commit_cap_controls_cache_before_any_copy(monkeypatch, constraint):
    gib = 1024**3
    allocations, writes = _fake_torch(monkeypatch, 20 * gib)
    monkeypatch.setattr(module, "_windows_available_commit", lambda: 12 * gib)
    headroom = {"windows_job_commit": 5 * gib, "windows_process_commit": 5 * gib, constraint: gib}
    monkeypatch.setattr(module, "_windows_job_commit_headroom", lambda: headroom)
    pool = np.ones((16, 16, 96), dtype=np.float16)
    prime = module._GenericCachePrime("cuda:0", 0)
    delivery = module.InputDelivery({"generic_negative": pool}, "cuda:0", batch={"generic_negative": 1})

    assert prime(pool) is None
    assert not allocations and not writes and not delivery.cached
    assert delivery.cache_plan["limiting_factor"] == constraint
    assert delivery.cache_plan["windows_job_commit_headroom_bytes"] == headroom
    assert delivery.cache_plan["cache_budget_bytes"] == 0
    assert delivery.device == "cuda:0"


@pytest.mark.parametrize("device,mode", [("cpu", "auto"), ("cuda:0", "mmap")])
def test_uncached_delivery_does_not_claim_gpu_copy_progress(monkeypatch, device, mode):
    allocations, writes = _fake_torch(monkeypatch, 2 * 1024**3 + 75000)
    pools = {"positive": np.ones((3, 16, 96), dtype=np.float32)}
    records = []
    with module.training_progress(records.append):
        delivery = module.InputDelivery(pools, device, mode=mode, batch={"positive": 1})
    assert not allocations and not writes and not records and not delivery.cached


def test_preparation_callbacks_preserve_every_checkpoint_and_exported_model(tiny_inputs):
    import torch
    _, root, config, metadata, pools = tiny_inputs
    seed = config["training"]["seeds"][0]
    baseline_dir, observed_dir = root / "baseline", root / "observed"
    baseline = module._train_member(config, root, metadata, pools, seed, baseline_dir, True, False)
    records = []

    def observe(row):
        if row["phase"] == "training" and row["done"] == 0:
            # The initial training event is emitted before the progress file.
            assert not (observed_dir / "progress.json").exists()
        records.append(deepcopy(row))

    with module.training_progress(observe):
        actual = module._train_member(config, root, metadata, pools, seed, observed_dir, True, False)
    assert [row["phase"] for row in records] == [
        "model_initialization", "training", "training", "training", "training", "training_finalizing"
    ]
    updates = [row for row in records if row["phase"] == "training"]
    assert [row["done"] for row in updates] == [0, 1, 2, 4]
    assert all(row["total"] == 4 for row in updates)
    for field in ("model_sha256", "contract_id", "exposure", "delivery", "updates"):
        assert actual[field] == baseline[field]
    for update in config["training"]["checkpoints"]:
        left = torch.load(baseline_dir / f"checkpoint_{update:06d}.pt", weights_only=False)
        right = torch.load(observed_dir / f"checkpoint_{update:06d}.pt", weights_only=False)
        assert _equal(left, right), f"Preparation telemetry changed update {update}"


def test_train_reports_pool_verification_before_auto_device_selection(tiny_inputs, monkeypatch):
    import korean_openwakeword.benchmark as benchmark
    project, root, config, metadata, pools = tiny_inputs
    config = deepcopy(config)
    config["training"]["device"] = "auto"
    for role, array in pools.items():
        cache = root / config["pool_features"][role]
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / "features.npy", array)
    monkeypatch.setattr(module, "load_project", lambda project: (root, config))
    monkeypatch.setattr(module, "verify_cache", lambda cache: metadata[next(
        role for role, relative in config["pool_features"].items() if root / relative == cache)])
    monkeypatch.setattr(benchmark, "doctor", lambda: {})
    monkeypatch.setattr(benchmark, "benchmark_training", lambda *a, **kw: {"fastest_measured": "cpu"})
    members = []
    monkeypatch.setattr(module, "_train_member", lambda *a: members.append(a) or {"seed": a[4]})
    records = []
    with module.training_progress(records.append):
        module.train(project, root / "runs/preparation", smoke=True)
    validation = [row for row in records if row["phase"] == "feature_validation"]
    assert [row["done"] for row in validation] == [0, 1, 1, 2, 2, 3, 3, 4]
    assert all(row["total"] == len(training_batch(config)) for row in validation)
    assert records[-1]["phase"] == "device_selection"
    assert [args[4] for args in members] == config["training"]["seeds"]
    assert all(args[8] == "cpu" for args in members)


def test_train_keeps_verified_support_cached_when_short_workload_skips_generic_prefix(tiny_inputs, monkeypatch):
    project, root, config, metadata, pools = tiny_inputs
    config["training"].update(device="cuda:0", gpu_cache_budget_mb=1)
    monkeypatch.delenv("KOWW_STUDIO_TORCH_BACKEND", raising=False)
    monkeypatch.setattr(module, "_ORDERED_MMAP_MIN_BYTES", 1)
    _fake_torch(monkeypatch, 2 * 1024**3 + 4 * 1024**2)
    roles = training_batch(config)
    generic = "generic_negative"
    support = [role for role in roles if role != generic]
    pools[generic] = np.zeros((1024, 16, 96), dtype=np.float16)
    verified = []
    for role, array in pools.items():
        cache = root / config["pool_features"][role]
        cache.mkdir(parents=True, exist_ok=True)
        np.save(cache / "features.npy", array)

    def verify(cache, **options):
        role = next(role for role in pools if root / config["pool_features"][role] == cache)
        verified.append(role)
        if role == generic:
            assert options["_prepare_generic_copy"](pools[role]) is None
        return metadata[role]

    def member(*args):
        assert list(args[2]) == list(args[3]) == list(roles)
        delivery = args[9]("cuda:0", roles)
        assert set(delivery.cached) == set(support)
        assert delivery.report[generic]["mode"] == "CPU_mmap_gather"
        plan = delivery.cache_plan["generic_cache_preparation"]
        assert plan["decision"] == "partial_cache_larger_than_planned_draws"
        assert plan["support_cache_bytes"] == sum(pools[role].nbytes for role in support)
        return {"seed": args[4]}

    monkeypatch.setattr(module, "load_project", lambda project: (root, config))
    monkeypatch.setattr(module, "verify_cache", verify)
    monkeypatch.setattr(module, "_train_member", member)
    result = module.train(project, root / "runs/cache-priority", smoke=True)
    assert verified == [*support, generic]
    assert result["input_delivery_reuse"]["cache_constructions"] == 1

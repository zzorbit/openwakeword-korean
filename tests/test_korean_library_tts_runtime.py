"""Runtime optimization must preserve sampling and fail safely before loading."""
from contextlib import contextmanager, nullcontext
from itertools import cycle
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from korean_openwakeword.project import create_project
from korean_openwakeword.tts_runtime import CloneRuntime, generate_with_runtime
from korean_openwakeword import tts_runtime


def test_studio_binds_only_its_own_tts_execution_reports(tmp_path, monkeypatch):
    from korean_openwakeword import studio_steps, studio_worker
    from korean_openwakeword.common import bound_file, digest, read_json, write_json

    project = create_project(tmp_path / "project", "보라야", "worker")
    root = project.parent
    global_report = root / "runtime/tts_execution.json"
    monkeypatch.delenv("KOWW_STUDIO_TORCH_BACKEND", raising=False)
    baseline = CloneRuntime("fixture", {}, root, "eager")
    baseline.report["qualifications"].append({"reason": "outside any Studio request"})
    baseline._save()

    def run(project, workspace, settings, stage, context, *, pause_requested=None):
        if stage in ("features", "hard_generation"):
            return {"state": "completed"}
        first = CloneRuntime("fixture", {}, root)
        first.report["qualifications"].append({"reason": stage})
        first._save()
        if stage == "pilot":
            second = CloneRuntime("fixture", {}, root, "eager")
            second.report["qualifications"].append({"reason": "another pilot runtime"})
            second._save()
            first.report["qualifications"].append({"reason": "final pilot decision"})
            first._save()
            first.report["qualifications"].append({"reason": "an unsaved mutation"})
            return {"state": "completed"}
        if stage == "hard_pilot":
            # Use the exception type consumed by the real pausable stage.
            from korean_openwakeword.hard_tts import HardGenerationPaused
            raise HardGenerationPaused("fixture pause")
        if stage == "positives":
            raise RuntimeError("fixture failure")
        pytest.fail(f"Unexpected stage {stage}")

    monkeypatch.setattr(studio_steps, "run_stage", run)

    def run_job(stage, expected_state):
        job = root / ".studio/jobs" / stage
        req = job / "request.json"
        result_path = job / "result.json"
        write_json(req, {"task_id": stage, "project": str(project), "workspace": str(root),
            "settings": {}, "stage": stage, "config_sha256": digest(project), "result_path": str(result_path)})
        assert studio_worker._execute(req) == int(expected_state == "error")
        result = read_json(result_path)
        if stage in ("features", "hard_generation"):
            assert "tts_execution" not in result and not (job / "tts-execution.json").exists()
            return
        binding = result["tts_execution"]
        report_path = bound_file(root, binding)
        assert report_path == job / "tts-execution.json" and binding in result["artifact_bindings"]
        saved = read_json(report_path)
        assert (saved["task_id"], saved["stage"], saved["request_sha256"], saved["state"]) == (
            stage, stage, digest(req), expected_state)
        assert studio_worker._execute(req) == int(expected_state == "error") and digest(report_path) == binding["sha256"]
        return report_path, saved

    pilot_path, pilot = run_job("pilot", "completed")
    assert [row["qualifications"] for row in pilot["runtimes"]] == [
        [{"reason": "pilot"}, {"reason": "final pilot decision"}], [{"reason": "another pilot runtime"}]]
    assert read_json(global_report) == pilot["runtimes"][0]
    _, failed = run_job("positives", "error")
    assert [row["qualifications"] for row in failed["runtimes"]] == [[{"reason": "positives"}]]
    _, paused = run_job("hard_pilot", "paused")
    assert [row["qualifications"] for row in paused["runtimes"]] == [[{"reason": "hard_pilot"}]]
    run_job("hard_generation", "completed")
    run_job("features", "completed")
    assert tts_runtime._EXECUTION_REPORTS.get() is None
    baseline._save()
    assert read_json(pilot_path) == pilot and read_json(global_report) == baseline.report


def test_unapproved_and_final_locked_generation_never_loads_weights(tmp_path, monkeypatch):
    project = create_project(tmp_path / "word", "보라야", "bora")
    def forbidden(*args, **kwargs):
        pytest.fail("Weights loaded before approval/Final checks")
    monkeypatch.setattr(CloneRuntime, "_load", forbidden)
    with pytest.raises(ValueError, match="Approve"):
        generate_with_runtime(project)
    with pytest.raises(ValueError, match="Final"):
        generate_with_runtime(project, split="final")


def fake_cuda_runtime(tmp_path, monkeypatch, difference="none", warm_seconds=.5, cold_seconds=2, backend="auto"):
    # An independent CPU generator stands in for CUDA; the two RNG states
    # advance independently so a CUDA-only regression cannot escape the test.
    cuda_rng = torch.Generator(device="cpu")
    cuda_rng.manual_seed(812)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: None)
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: cuda_rng.get_state().clone())
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: cuda_rng.set_state(state.clone()))
    @contextmanager
    def fork_rng(devices):
        state = torch.get_rng_state().clone(); gpu_state = cuda_rng.get_state().clone()
        try:
            yield
        finally:
            torch.set_rng_state(state); cuda_rng.set_state(gpu_state)
    monkeypatch.setattr(torch.random, "fork_rng", fork_rng)
    eager = object(); fast = object()
    predictor = SimpleNamespace(generate=eager)
    inner = SimpleNamespace(forward=eager)
    t = np.arange(9600)/16000
    class Model:
        model = SimpleNamespace(talker=SimpleNamespace(code_predictor=predictor, model=inner))
        graph_calls = 0
        stages = []
        def generate_voice_clone(self, **kwargs):
            value = torch.rand(1).item() + torch.rand(1, generator=cuda_rng).item()
            wave = np.rint((.1*np.sin(2*np.pi*250*t) + value*.002)*32768)/32768
            stage = "eager"
            if predictor.generate is fast:
                self.graph_calls += 1
                stage = "cold" if self.graph_calls == 1 else "warm" if self.graph_calls == 2 else "fast"
                if difference == stage + "_pcm": wave = wave + .03
                if difference == stage + "_qc": wave = wave + 1e-9
                if difference == stage + "_cpu_rng": torch.rand(1)
                if difference == stage + "_cuda_rng": torch.rand(1, generator=cuda_rng)
            self.stages.append(stage)
            return [wave], 16000
    runtime = CloneRuntime("unused", {}, tmp_path, backend=backend)
    runtime.model = Model()
    def enable():
        runtime.predictor = {"original_generate": eager}
        runtime.talker = {"original_forward": eager}
        predictor.generate = inner.forward = fast
    monkeypatch.setattr(runtime, "_enable", enable)
    clocks = cycle((0, 1, 0, cold_seconds, 0, warm_seconds))
    monkeypatch.setattr(tts_runtime, "time", SimpleNamespace(perf_counter=lambda: next(clocks)))
    return runtime, cuda_rng, eager, fast


def one_eager_call(runtime, cuda_rng):
    torch.manual_seed(73)
    before_cuda = cuda_rng.get_state().clone()
    expected, _ = runtime.model.generate_voice_clone()
    expected_rng = torch.get_rng_state().clone()
    expected_cuda = cuda_rng.get_state().clone()
    torch.manual_seed(73)
    cuda_rng.set_state(before_cuda)
    return expected, expected_rng, expected_cuda


@pytest.mark.parametrize("difference", ["none", "cold_pcm", "cold_qc", "cold_cpu_rng", "cold_cuda_rng",
                                       "warm_pcm", "warm_qc", "warm_cpu_rng", "warm_cuda_rng"])
def test_cuda_qualification_preserves_one_sample_rng_and_uses_eager_on_difference(tmp_path, monkeypatch, difference):
    runtime, cuda_rng, eager, fast = fake_cuda_runtime(tmp_path, monkeypatch, difference)
    expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
    prompt = [object()]
    result, _ = runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=prompt)
    assert np.array_equal(result[0], expected[0])
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(cuda_rng.get_state(), expected_cuda)
    assert runtime.disabled is (difference != "none")
    assert runtime.report["qualification_clips_added_to_training"] == 0
    qualification = runtime.report["qualifications"][-1]
    if difference == "none":
        assert qualification["accepted"]
        assert qualification["graph_warm_seconds"] == .5
        assert qualification["minimum_warm_speedup_met"]
        assert qualification["warm_cpu_rng_equal"] and qualification["warm_cuda_rng_equal"]
    if difference != "none":
        assert not qualification["accepted"]
        if difference.endswith("_qc"):
            assert qualification[difference.split("_")[0] + "_pcm_samples_equal"]
            assert not qualification[difference.split("_")[0] + "_quality_checks_equal"]
        # Following requests must continue to use original eager methods.
        expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
        result, _ = runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=prompt)
        assert np.array_equal(result[0], expected[0])
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert torch.equal(cuda_rng.get_state(), expected_cuda)
        assert runtime.model.model.talker.code_predictor.generate is eager
        assert runtime.model.model.talker.model.forward is eager


@pytest.mark.parametrize("warm_seconds,accepted", [(.5, True), (.95, True), (.951, False), (1, False), (1.2, False)])
def test_only_equivalent_warm_backend_with_five_percent_speedup_is_selected(tmp_path, monkeypatch, warm_seconds, accepted):
    runtime, cuda_rng, eager, fast = fake_cuda_runtime(tmp_path, monkeypatch, warm_seconds=warm_seconds, cold_seconds=20)
    expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
    prompt = [object()]
    result, _ = runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=prompt)
    assert np.array_equal(result[0], expected[0])
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(cuda_rng.get_state(), expected_cuda)
    qualification = runtime.report["qualifications"][-1]
    assert qualification["accepted"] is accepted
    assert qualification["minimum_warm_speedup_met"] is accepted
    assert qualification["graph_cold_seconds"] == 20  # Cold cost never selects the backend.
    assert qualification["graph_warm_seconds"] == warm_seconds
    assert not runtime.disabled
    if accepted:
        # The same reference is not qualified or repeated on later requests.
        runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=prompt)
        assert len(runtime.report["qualifications"]) == 1
        assert runtime.model.stages[-1] == "fast"
    else:
        assert "5% faster" in qualification["reason"]
        assert qualification["fallback_scope"] == "prompt"
        assert runtime.report["actual_backend"] == "eager"


def test_explicit_eager_never_qualifies_or_repeats(tmp_path, monkeypatch):
    runtime, cuda_rng, eager, fast = fake_cuda_runtime(tmp_path, monkeypatch, backend="eager")
    expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
    def forbidden(): pytest.fail("Explicit eager must never create graphs")
    monkeypatch.setattr(runtime, "_enable", forbidden)
    result, _ = runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=[object()])
    assert np.array_equal(result[0], expected[0])
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(cuda_rng.get_state(), expected_cuda)
    assert runtime.report["qualifications"] == []


def test_qualification_telemetry_excludes_warmup_without_changing_sample_or_rng(tmp_path, monkeypatch):
    from korean_openwakeword.task_progress import task_progress

    runtime, cuda_rng, _, _ = fake_cuda_runtime(tmp_path, monkeypatch)
    expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
    prompt = [object()]
    records = []
    with task_progress(records.append):
        actual, _ = runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=prompt)
        assert np.array_equal(actual[0], expected[0])
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert torch.equal(cuda_rng.get_state(), expected_cuda)
        runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=prompt)
    assert [(record["phase"], record["eta_eligible"]) for record in records] == [
        ("tts_qualification", False), ("tts_generation", True), ("tts_generation", True)]
    assert all(record["done"] is None and record["total"] is None for record in records)
    assert len(runtime.report["qualifications"]) == 1


def test_prompt_preparation_is_not_counted_as_utterance_generation(tmp_path):
    from korean_openwakeword.task_progress import task_progress

    prompt = object()
    runtime = CloneRuntime("unused", {}, tmp_path)
    runtime.model = SimpleNamespace(create_voice_clone_prompt=lambda **kwargs: prompt)
    records = []
    with task_progress(records.append):
        assert runtime.create_voice_clone_prompt(ref_text="기준 문장") is prompt
    assert [(record["phase"], record["eta_eligible"]) for record in records] == [
        ("tts_prompt_preparation", False), ("tts_generation", True)]
    assert runtime.report["qualifications"] == []


@pytest.mark.parametrize("free_gib, cap_gib, limiter", [(17, 5, "pytorch_allocator"), (0.5, 20, "available_vram")])
def test_first_batch_capture_returns_eager_when_memory_is_tight(tmp_path, monkeypatch, free_gib, cap_gib, limiter):
    runtime, _, _, _ = fake_cuda_runtime(tmp_path, monkeypatch)
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (int(free_gib * gib), 24 * gib))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: cap_gib / 24)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: int(4.75 * gib))
    eager = object()

    def run_batch(kwargs, limit, *, accelerated):
        assert not accelerated
        return eager

    monkeypatch.setattr(runtime, "_run_batch", run_batch)
    report, fallback = {}, []
    assert runtime._qualify_batch({"text": ["보라야"] * 4}, 18, 8, report, fallback) is None
    assert fallback == [eager] and 4 not in runtime._batch_graphs
    assert report["capture_budget"]["limiting_factor"] == limiter
    assert report["capture_budget"]["available_bytes"] < report["capture_budget"]["required_headroom_bytes"]
    assert "graph_cold_seconds" not in report


@pytest.mark.parametrize("mode", ["qualified", "quality_mismatch", "capture_oom", "replay_oom", "tight_memory", "small_job", "pair"])
def test_mixed_voice_predictor_preserves_audio_rng_and_eager_fallback(tmp_path, monkeypatch, mode):
    runtime, cuda_rng, _, _ = fake_cuda_runtime(tmp_path, monkeypatch, cold_seconds=.65, warm_seconds=.4)
    runtime._cuda_graph_capable = True
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "manual_seed", cuda_rng.manual_seed)
    gib = 1024**3
    free = gib // 2 if mode == "tight_memory" else 12 * gib
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (free, 24 * gib))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 8 / 24)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: 5 * gib)
    monkeypatch.setattr(tts_runtime, "_same_batch_audio", lambda lhs, rhs, limit: lhs == rhs)
    calls = []

    def empty_cache():
        assert runtime._mixed_predictor_graph is None
        calls.append("released")

    def run_batch(kwargs, limit, *, accelerated):
        values = [torch.rand(1).item(), torch.rand(1, generator=cuda_rng).item()]
        calls.append("graph" if accelerated else "eager")
        if accelerated:
            assert accelerated == tts_runtime._MIXED_PREDICTOR_BACKEND
            if mode == "capture_oom" or mode == "replay_oom" and calls.count("graph") == 3:
                raise torch.cuda.OutOfMemoryError("synthetic allocator pressure")
            runtime._mixed_predictor_graph = object()
            if mode == "quality_mismatch":
                values[0] += 1
        return values, 16000, ["eos"] * len(kwargs["text"])

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(runtime, "_run_batch", run_batch)
    before_cpu, before_cuda = torch.get_rng_state(), cuda_rng.get_state()
    seed = 91
    expected = torch.rand(1, generator=torch.Generator().manual_seed(seed)).item()
    size = 2 if mode == "pair" else 4
    kwargs = {"text": ["보라야"] * size}
    result, accelerated = runtime._run_mixed_voice_batch(torch, kwargs, 18, seed, 1 if mode == "small_job" else 6)
    assert result == ([expected, expected], 16000, ["eos"] * size)
    assert accelerated == (mode in ("qualified", "replay_oom"))

    if mode == "replay_oom":
        result, accelerated = runtime._run_mixed_voice_batch(torch, kwargs, 18, seed, 1)
        assert result == ([expected, expected], 16000, ["eos"] * size)
        assert not accelerated and calls == ["eager", "graph", "graph", "graph", "released", "eager"]
    elif mode == "qualified":
        assert calls == ["eager", "graph", "graph"]
        assert runtime.report["mixed_predictor_qualifications"][-1]["accepted"] is True
    elif mode == "quality_mismatch":
        assert calls == ["eager", "graph"]
        assert runtime.report["mixed_predictor_qualifications"][-1]["cold_parity"] is False
    elif mode == "capture_oom":
        assert calls == ["eager", "graph", "released"]
    else:
        assert calls == ["eager"]
    assert torch.equal(torch.get_rng_state(), before_cpu)
    assert torch.equal(cuda_rng.get_state(), before_cuda)


def test_mixed_predictor_uses_native_talker_and_restores_existing_graph(tmp_path, monkeypatch):
    from korean_openwakeword import tts_cuda_graph

    runtime, _, eager, scalar = fake_cuda_runtime(tmp_path, monkeypatch)
    runtime._enable()
    predictor_graph = object()
    talker = runtime.model.model.talker

    def enable_predictor(model, *, exact_shapes, batch_size):
        assert exact_shapes and batch_size == 4
        assert talker.code_predictor.generate is eager and talker.model.forward is eager
        talker.code_predictor.generate = predictor_graph

    monkeypatch.setattr(tts_cuda_graph, "enable_predictor_graph", enable_predictor)
    for _ in range(2):
        with runtime._use_batch_graph(predictor_only=True):
            assert talker.code_predictor.generate is predictor_graph
            assert talker.model.forward is eager
        assert talker.code_predictor.generate is scalar and talker.model.forward is scalar


@pytest.mark.parametrize("pressure", ["headroom", "runtime_error", "typed_error", "eager_error"])
def test_retained_graph_memory_is_released_before_same_seed_cuda_batch(tmp_path, monkeypatch, pressure):
    from korean_openwakeword import tts
    from korean_openwakeword.common import identity

    runtime, cuda_rng, original, _ = fake_cuda_runtime(tmp_path, monkeypatch)
    runtime._enable()
    runtime._batch_graphs[4] = (object(), object(), {20: object()})
    runtime._cuda_graph_capable = runtime._mixed_voice_batch_capable = True
    prompt, seed = [object()], 679
    inputs = {"text": "보라야", "language": "Korean", "voice_clone_prompt": prompt}
    key = (id(prompt), identity({"text": ["보라야"] * 4, "language": "Korean", "max_new_tokens": 18}))
    retained = runtime._batch_rejected if pressure == "eager_error" else runtime._batch_checked
    retained[key] = prompt
    monkeypatch.setattr(tts, "_short_clone_token_limit", lambda *args, **kwargs: 18)
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "manual_seed", cuda_rng.manual_seed)
    gib = 1024**3
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (16 * gib, 24 * gib))
    monkeypatch.setattr(torch.cuda, "get_per_process_memory_fraction", lambda device: 8 / 24)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda device: int((7.5 if pressure == "headroom" else 6) * gib))
    calls = []

    def empty_cache():
        assert 4 not in runtime._batch_graphs and runtime.predictor is None
        assert runtime.model.model.talker.model.forward is original
        calls.append("released")

    def run_batch(kwargs, limit, *, accelerated):
        draws = (torch.rand(1).item(), torch.rand(1, generator=cuda_rng).item())
        if 4 in runtime._batch_graphs:
            assert accelerated is (pressure != "eager_error")
            calls.append("failed")
            if pressure == "typed_error":
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            raise RuntimeError("CUDA error: out of memory\nCUDA kernel errors might be asynchronous")
        assert not accelerated
        calls.append("eager")
        return draws, 16000, ["eos"] * 4

    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)
    monkeypatch.setattr(runtime, "_run_batch", run_batch)
    cpu_before, cuda_before = torch.get_rng_state(), cuda_rng.get_state()
    expected_draw = torch.rand(1, generator=torch.Generator().manual_seed(seed)).item()
    assert runtime.generate_short_clone_batch(batch_seed=seed, allow_eager=True, **inputs) == (
        (expected_draw, expected_draw), 16000, 18, ["eos"] * 4)
    assert calls == (["released", "eager"] if pressure == "headroom" else ["failed", "released", "eager"])
    assert torch.equal(torch.get_rng_state(), cpu_before) and torch.equal(cuda_rng.get_state(), cuda_before)
    assert runtime._batch_disabled and runtime.disabled and not runtime._batch_checked
    assert not runtime._eager_same_voice_disabled
    assert runtime.report["cuda_graph_memory_fallback"]["reason"]


@pytest.mark.parametrize("setup_error", [ValueError, RuntimeError, TypeError, AttributeError])
def test_partial_graph_setup_failure_restores_both_methods_and_one_call_rng(tmp_path, monkeypatch, setup_error):
    from korean_openwakeword import tts_cuda_graph
    runtime, cuda_rng, eager, fast = fake_cuda_runtime(tmp_path, monkeypatch)
    expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
    # Exercise the actual _enable restoration rather than the fake helper.
    monkeypatch.setattr(runtime, "_enable", CloneRuntime._enable.__get__(runtime))
    def predictor_setup(model, exact_shapes):
        model.model.talker.code_predictor.generate = fast
        torch.rand(1); torch.rand(1, generator=cuda_rng)
        return {"original_generate": eager}
    def talker_setup(model):
        model.model.talker.model.forward = fast
        torch.rand(1); torch.rand(1, generator=cuda_rng)
        raise setup_error("partial talker setup failure")
    monkeypatch.setattr(tts_cuda_graph, "enable_predictor_graph", predictor_setup)
    monkeypatch.setattr(tts_cuda_graph, "enable_exact_talker_graph", talker_setup)
    result, _ = runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=[object()])
    assert np.array_equal(result[0], expected[0])
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(cuda_rng.get_state(), expected_cuda)
    assert runtime.disabled
    assert runtime.model.model.talker.code_predictor.generate is eager
    assert runtime.model.model.talker.model.forward is eager
    assert "partial talker" in runtime.report["qualifications"][-1]["reason"]


def test_another_reference_gets_its_own_same_seed_warm_qualification(tmp_path, monkeypatch):
    runtime, cuda_rng, eager, fast = fake_cuda_runtime(tmp_path, monkeypatch)
    first_prompt, second_prompt = [object()], [object()]
    for prompt in (first_prompt, second_prompt):
        expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
        result, _ = runtime.generate_voice_clone(text="보라야", language="Korean", voice_clone_prompt=prompt)
        assert np.array_equal(result[0], expected[0])
        assert torch.equal(torch.get_rng_state(), expected_rng)
        assert torch.equal(cuda_rng.get_state(), expected_cuda)
    assert len(runtime.report["qualifications"]) == 2
    assert len(runtime.checked) == 2
    assert all(q["accepted"] and q["minimum_warm_speedup_met"] for q in runtime.report["qualifications"])
    assert runtime.report["qualification_clips_added_to_training"] == 0


def test_one_utterance_uses_eager_and_small_job_accounts_for_capture(tmp_path, monkeypatch):
    runtime, _, _, _ = fake_cuda_runtime(tmp_path, monkeypatch, cold_seconds=20)
    one = CloneRuntime("unused", {}, tmp_path, expected_reuses=1)
    one.model = runtime.model
    one.generate_voice_clone(text="보라야", voice_clone_prompt=[object()])
    assert one.model.stages == ["eager"] and one.report["qualifications"] == []

    prompt = [object()]
    runtime.generate_voice_clone(text="보라야", voice_clone_prompt=prompt, expected_reuses=2)
    qualification = runtime.report["qualifications"][0]
    assert qualification["minimum_warm_speedup_met"]
    assert not qualification["accepted"]
    assert qualification["fallback_scope"] == "prompt"
    runtime.generate_voice_clone(text="보라야", voice_clone_prompt=prompt)
    assert runtime.model.stages[-1] == "eager"


def test_replay_out_of_memory_returns_same_seed_from_eager_and_releases_graphs(tmp_path, monkeypatch):
    runtime, cuda_rng, eager, fast = fake_cuda_runtime(tmp_path, monkeypatch)
    prompt = [object()]
    runtime.generate_voice_clone(text="보라야", voice_clone_prompt=prompt)
    generate = runtime.model.generate_voice_clone

    def out_of_memory(**kwargs):
        if runtime.model.model.talker.code_predictor.generate is fast:
            torch.rand(1)
            torch.rand(1, generator=cuda_rng)
            raise torch.cuda.OutOfMemoryError("graph allocation failed")
        return generate(**kwargs)

    with torch.random.fork_rng(devices=[0]):
        expected, _ = runtime._eager({"text": "보라야", "voice_clone_prompt": prompt})
        cpu_after, cuda_after = torch.get_rng_state(), cuda_rng.get_state()
    monkeypatch.setattr(runtime.model, "generate_voice_clone", out_of_memory)
    result, _ = runtime.generate_voice_clone(text="보라야", voice_clone_prompt=prompt)
    assert np.array_equal(result[0], expected[0])
    assert torch.equal(torch.get_rng_state(), cpu_after)
    assert torch.equal(cuda_rng.get_state(), cuda_after)
    assert runtime.model.model.talker.code_predictor.generate is eager
    assert runtime.disabled and runtime.predictor is None and runtime.talker is None
    assert runtime.report["replay_fallbacks"][0]["scope"] == "runtime"


def test_reused_graph_buckets_need_only_two_exact_comparisons(tmp_path, monkeypatch):
    runtime, cuda_rng, _, _ = fake_cuda_runtime(tmp_path, monkeypatch)
    runtime.generate_voice_clone(text="보라야", voice_clone_prompt=[object()])
    runtime.talker["graphs"] = {10: object()}
    clocks = cycle((0, 1, 0, .1))
    monkeypatch.setattr(tts_runtime, "time", SimpleNamespace(perf_counter=lambda: next(clocks)))
    prompt = [object()]
    expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
    before = len(runtime.model.stages)
    actual, _ = runtime.generate_voice_clone(text="보라야", voice_clone_prompt=prompt)
    assert np.array_equal(actual[0], expected[0])
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(cuda_rng.get_state(), expected_cuda)
    assert runtime.model.stages[before:] == ["eager", "fast"]
    assert runtime.report["qualifications"][-1]["reused_graph_buckets"]
    assert runtime.report["qualifications"][-1]["accepted"]


def test_failed_eager_qc_skips_graph_replays_and_keeps_rng(tmp_path, monkeypatch):
    runtime, cuda_rng, _, fast = fake_cuda_runtime(tmp_path, monkeypatch)
    expected, expected_rng, expected_cuda = one_eager_call(runtime, cuda_rng)
    prompt = [object()]
    long_wave = np.tile(expected[0], 35)
    original = runtime.model.generate_voice_clone

    def generate(**kwargs):
        assert runtime.model.model.talker.code_predictor.generate is not fast
        original(**kwargs)
        return [long_wave], 16000

    monkeypatch.setattr(runtime.model, "generate_voice_clone", generate)
    actual, _ = runtime.generate_voice_clone(text="춘식아", language="Korean", voice_clone_prompt=prompt)
    assert np.array_equal(actual[0], long_wave)
    assert torch.equal(torch.get_rng_state(), expected_rng)
    assert torch.equal(cuda_rng.get_state(), expected_cuda)
    assert runtime.model.stages == ["eager", "eager"]
    assert not runtime.disabled and not runtime.checked and not runtime.eager_prompts
    skipped = runtime.report["qualifications"][-1]
    assert skipped["skipped"] == "technical_qc_failed"
    assert skipped["quality_reasons"] == ["duration_outlier"]


@pytest.mark.parametrize("during_replay", [False, True])
def test_capacity_fallback_restores_rng_and_preserves_other_graph_prompts(tmp_path, monkeypatch, during_replay):
    runtime, cuda_rng, eager, fast = fake_cuda_runtime(tmp_path, monkeypatch)
    healthy, over_capacity = [object()], [object()]
    runtime.generate_voice_clone(text="춘식아", voice_clone_prompt=healthy)
    if during_replay:
        runtime.generate_voice_clone(text="춘식아", voice_clone_prompt=over_capacity)
    original = runtime.model.generate_voice_clone

    def generate(**kwargs):
        if kwargs["voice_clone_prompt"] is over_capacity and runtime.model.model.talker.code_predictor.generate is fast:
            torch.rand(1)
            torch.rand(1, generator=cuda_rng)
            raise ValueError("Graph capacity exceeded")
        return original(**kwargs)

    monkeypatch.setattr(runtime.model, "generate_voice_clone", generate)
    for _ in range(2):
        with torch.random.fork_rng(devices=[0]):
            expected, _ = runtime._eager({"text": "춘식아", "voice_clone_prompt": over_capacity})
            cpu_after, gpu_after = torch.get_rng_state(), cuda_rng.get_state()
        actual, _ = runtime.generate_voice_clone(text="춘식아", voice_clone_prompt=over_capacity)
        assert np.array_equal(actual[0], expected[0])
        assert torch.equal(torch.get_rng_state(), cpu_after)
        assert torch.equal(cuda_rng.get_state(), gpu_after)
        assert runtime.model.model.talker.code_predictor.generate is fast
        assert runtime.model.model.talker.model.forward is fast

    runtime.generate_voice_clone(text="춘식아", voice_clone_prompt=healthy)
    assert not runtime.disabled and runtime.model.stages[-1] == "fast"
    assert len(runtime.eager_prompts) == 1 and len(runtime.checked) == 1
    if during_replay:
        assert runtime.report["replay_fallbacks"][0]["scope"] == "prompt"
    else:
        assert runtime.report["qualifications"][-1]["fallback_scope"] == "prompt"


def test_repeated_prompt_preparation_reuses_only_the_same_wav_and_settings(tmp_path, monkeypatch):
    runtime, _, _, _ = fake_cuda_runtime(tmp_path, monkeypatch)
    runtime.report["parameter_devices"] = ["cuda:0"]
    audio = tmp_path / "reference.wav"
    audio.write_bytes(b"reference-a")
    made = []

    def prepare(**kwargs):
        prompt = [object()]
        made.append(prompt)
        return prompt

    monkeypatch.setattr(runtime.model, "create_voice_clone_prompt", prepare, raising=False)
    first = runtime.create_voice_clone_prompt(ref_audio=str(audio), ref_text="기준 문장")
    runtime.generate_voice_clone(text="춘식아", voice_clone_prompt=first)
    cached = runtime.create_voice_clone_prompt(ref_audio=str(audio), ref_text="기준 문장", x_vector_only_mode=False)
    assert cached is first
    runtime.generate_voice_clone(text="춘식아", voice_clone_prompt=cached)
    assert len(made) == 1 and len(runtime.report["qualifications"]) == 1
    assert runtime.create_voice_clone_prompt(ref_audio=str(audio), ref_text="다른 문장") is not first
    audio.write_bytes(b"reference-b")
    assert runtime.create_voice_clone_prompt(ref_audio=str(audio), ref_text="기준 문장") is not first


def test_cpu_model_retains_original_path_without_cuda_rng_access(tmp_path, monkeypatch):
    from korean_openwakeword import tts
    import sys
    # The model loader is a fixture, so its optional Transformers dependency
    # must also be a fixture on the CPU-only [train,dev] installation.
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="test-fixture"))
    calls = []
    model = SimpleNamespace(
        model=SimpleNamespace(parameters=lambda: iter([torch.nn.Parameter(torch.zeros(1))])),
        generate_voice_clone=lambda **kwargs: ([np.ones(1000)*.1], 16000),
        create_voice_clone_prompt=lambda **kwargs: calls.append(kwargs) or [object()])
    monkeypatch.setattr(tts_runtime, "_cpu_thread_budget", lambda requested: 2)
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def forbidden(*args, **kwargs): pytest.fail("A CPU model must not touch CUDA qualification")
    monkeypatch.setattr(torch.cuda, "get_rng_state", forbidden)
    monkeypatch.setattr(tts, "_load_model", lambda *args: model)
    runtime = CloneRuntime("unused", {"device": "cpu", "attention": "sdpa"}, tmp_path)
    monkeypatch.setattr(runtime, "_enable", forbidden)
    result, rate = runtime.generate_voice_clone(text="보라야", voice_clone_prompt=[object()])
    assert rate == 16000 and np.all(result[0] == .1)
    assert runtime.disabled and runtime.report["qualifications"] == []
    audio = tmp_path / "reference.wav"
    audio.write_bytes(b"reference")
    first = runtime.create_voice_clone_prompt(ref_audio=str(audio), ref_text="기준 문장")
    assert runtime.create_voice_clone_prompt(ref_audio=str(audio), ref_text="기준 문장") is first
    assert calls == [2, {"ref_audio": str(audio), "ref_text": "기준 문장"}]


def test_cpu_threads_follow_process_and_blas_limits(monkeypatch):
    monkeypatch.setattr(tts_runtime.os, "process_cpu_count", lambda: 8, raising=False)
    if hasattr(tts_runtime.os, "sched_getaffinity"):
        monkeypatch.setattr(tts_runtime.os, "sched_getaffinity", lambda pid: range(4))
    monkeypatch.setenv("OMP_NUM_THREADS", "3,2")
    monkeypatch.setenv("MKL_NUM_THREADS", "broken")
    assert tts_runtime._cpu_thread_budget(12) == 3
    assert tts_runtime._cpu_thread_budget(1) == 1


def test_token_cache_reuses_exact_single_input_without_changing_batch_calls():
    calls = []
    model = SimpleNamespace(_tokenize_texts=lambda texts: calls.append(texts) or [object() for _ in texts])
    tts_runtime._cache_tokenization(model)
    first = model._tokenize_texts(["보라야"])
    second = model._tokenize_texts(["보라야"])
    assert first is not second and first[0] is second[0]
    assert model._tokenize_texts(["보라야", "가영아"])[0] is not first[0]
    assert calls == [["보라야"], ["보라야", "가영아"]]


def test_graph_measurements_use_loaded_cuda_device(tmp_path, monkeypatch):
    runtime, _, _, _ = fake_cuda_runtime(tmp_path, monkeypatch)
    runtime.cuda_device = 2
    calls = []
    original_sync = torch.cuda.synchronize
    original_get = torch.cuda.get_rng_state
    original_set = torch.cuda.set_rng_state
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(device) or original_sync(device))
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda device: calls.append(device) or original_get(device))
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, device: calls.append(device) or original_set(state, device))
    prompt = [object()]
    runtime.generate_voice_clone(text="보라야", voice_clone_prompt=prompt)
    runtime.generate_voice_clone(text="보라야", voice_clone_prompt=prompt)
    assert calls and set(calls) == {2}
    assert runtime.report["qualifications"][-1]["accepted"]

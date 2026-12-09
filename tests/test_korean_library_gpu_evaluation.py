"""CUDA evaluation keeps one device's scores across batching and streaming."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from korean_openwakeword.common import digest, identity, read_json, write_json


MODEL_IDS = ["head_a", "head_b", "head_c", "mean"]
RUNTIME = {"threshold": .5, "consecutive_frames": 2, "cooldown_s": .16,
           "warmup_s": .16, "call_postroll_s": .08}
QUALIFICATION = {"kind": "isolated-test-qualification", "user_approved_numerical_differences": True}


def _scores(members):
    values = np.asarray(members, dtype=np.float32)
    mean = ((values[:, 0].astype(np.float64) + values[:, 1].astype(np.float64)
             + values[:, 2].astype(np.float64)) / 3).astype(np.float32)
    return np.column_stack((values, mean))


def _wave(tmp_path, marker, *, frames=8, tail=0, index=100, kind="negative"):
    path = tmp_path / f"session_{marker}.wav"
    sf.write(path, np.full(frames * 1280 + tail, marker, np.int16), 16000, subtype="PCM_16")
    row = {"sample_id": f"source_{marker}", "source_id": f"fixture:{marker}",
           "kind": kind, "category": "environment", "path": str(path), "sha256": digest(path),
           "split": "validation", "provenance": "isolated_test_fixture", "calls": []}
    if kind == "positive":
        row["calls"] = [{"start_s": .24, "end_s": .48}]
    return index, row, path


def _fake_scorer(monkeypatch, gpu_values):
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    batches = []

    class Scorer:
        def __init__(self, bundle, model_ids, stats):
            assert model_ids == MODEL_IDS
            self.runtime = RUNTIME

        def score_batch(self, pcms):
            markers = [int(pcm[0:1][0]) for pcm in pcms]
            batches.append(markers)
            assert all(len(pcm) % 1280 == 0 for pcm in pcms)
            return [gpu_values[marker][:len(pcm) // 1280].copy() for marker, pcm in zip(markers, pcms)]

    monkeypatch.setattr(module, "_GpuBatchScorer", Scorer)
    return module, batches


@pytest.mark.parametrize("near_column", ["member", "mean"])
def test_near_threshold_member_and_mean_scores_stay_on_cuda(monkeypatch, tmp_path, near_column):
    actual = _scores([[.9, .8, .7]] * 8)
    actual[3] = _scores([[.50025, .1, .2] if near_column == "member" else [.7, .6, .2]])[0]
    module, batches = _fake_scorer(monkeypatch, {10: actual})
    item = _wave(tmp_path, 10, index=19450, kind="positive")
    stats = {}
    [(index, clip, scores)] = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, [item],
                                       qualification=QUALIFICATION, stats=stats))
    assert index == 19450 and batches == [[10]]
    assert np.array_equal(scores.view("u4"), actual.view("u4"))
    assert clip["evaluation_compute"] == {"backend": "cuda_batch_fp32"}
    assert stats["gpu_sessions"] == 1 and stats["gpu_frames"] == 8


@pytest.mark.parametrize("near_frame,events", [(2, []), (3, [.32])])
def test_cuda_replay_uses_frame_start_for_non_aligned_warmup(monkeypatch, tmp_path, near_frame, events):
    monkeypatch.setitem(RUNTIME, "warmup_s", .17)
    monkeypatch.setitem(RUNTIME, "consecutive_frames", 1)
    actual = _scores([[.1, .2, .3]] * 8)
    actual[near_frame] = _scores([[.5001, .1, .2]])[0]
    module, _ = _fake_scorer(monkeypatch, {10: actual})
    [(_, clip, scores)] = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, [_wave(tmp_path, 10)],
                                 qualification=QUALIFICATION))
    assert clip["results"]["head_a"]["events_s"] == events
    assert np.array_equal(scores.view("u4"), actual.view("u4"))


def test_batch_order_tail_drop_and_negative_reset_history_are_preserved(monkeypatch, tmp_path):
    values = {10: _scores([[.9, .8, .7]] * 8),
              20: _scores([[.1, .2, .3]] * 5),
              30: _scores([[.8, .7, .6]] * 8)}
    module, batches = _fake_scorer(monkeypatch, values)
    items = [_wave(tmp_path, 10, tail=777, index=512),
             _wave(tmp_path, 20, frames=5, tail=1, index=513),
             _wave(tmp_path, 30, index=514)]
    output = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, iter(items), batch_size=2,
                  qualification=QUALIFICATION))
    assert [index for index, _, _ in output] == [512, 513, 514]
    assert batches == [[10, 20], [30]]
    for (_, row, path), (_, clip, scores) in zip(items, output):
        assert clip["sample_id"] == row["sample_id"]
        assert clip["duration_s"] == len(scores) * .08
        assert len(scores) == sf.info(path).frames // 1280
        assert np.array_equal(scores.view("u4"), values[int(sf.read(path, dtype="int16")[0][0])].view("u4"))
    assert output[1][1]["results"]["head_a"]["false_activations"] == 0


def _timeline_scorer(monkeypatch, *, second_tile_fault=None):
    from korean_openwakeword import gpu_evaluation as module

    class Session:
        def __init__(self, run):
            self.calculate = run
            self.shapes = []

        def get_inputs(self):
            return [SimpleNamespace(name="input")]

        def run(self, _, inputs):
            data = inputs["input"]
            self.shapes.append(data.shape)
            return [self.calculate(data)]

    def mel(values):
        rows = 5 if values.shape[1] == 1280 else 8
        marker = values[:, -1].reshape(-1, 1, 1, 1) / np.float32(128)
        return marker + np.arange(rows * 32, dtype=np.float32).reshape(1, 1, rows, 32)

    faults = []

    def embedding(values):
        vectors = values[:, -4:, :24, 0].copy().reshape(len(values), 96)
        if len(values) == 8:
            faults.append(len(values))
            if len(faults) == 2 and second_tile_fault == "runtime":
                raise RuntimeError("test larger tile allocation failed")
            if second_tile_fault == "bits":
                vectors[0, 0] += np.float32(.125)
        return vectors

    head = lambda x: (np.mean(x, axis=(1, 2), dtype=np.float32) * np.float32(.02))[:, None]
    scorer = object.__new__(module._GpuBatchScorer)
    scorer.ort, scorer.embedding_sha256 = None, "fixture"
    scorer.mel, scorer.embedding = Session(mel), Session(embedding)
    scorer.heads = [Session(head) for _ in range(3)]
    scorer.initial_features = np.zeros((37, 96), dtype=np.float32)
    scorer.embedding_qualification = None
    monkeypatch.setattr(module, "EMBEDDING_TILE", 8)
    monkeypatch.setattr(module, "MINIMUM_TIMELINE_FRAMES", 12)
    monkeypatch.setattr(module, "qualify_runtime", lambda *args: ("runtime_matched", {"test": True}))
    monkeypatch.setattr(module, "qualify_headroom", lambda: ("resources_matched", {"test": True}))
    pcm = np.repeat(np.arange(20, dtype=np.int16), 1280)
    return module, scorer, pcm


def test_temporal_embeddings_preserve_audio_windows_head_shapes_and_tail(monkeypatch):
    _, scorer, pcm = _timeline_scorer(monkeypatch)
    [actual] = scorer.score_batch([pcm])
    assert scorer.last_group_dispatch["method"] == "time_batched_embedding_cuda"
    assert scorer.last_group_dispatch["qualification"]["first_input_tile"]["matched_fp32_bits"] is True
    assert [shape[0] for shape in scorer.embedding.shapes] == [8] + [1] * 8 + [8] + [1] * 4
    assert scorer.mel.shapes == [(1, 1280)] + [(1, 1760)] * 19
    assert all(head.shapes == [(1, 16, 96)] * 20 for head in scorer.heads)
    [expected] = scorer._score_framewise([pcm])
    assert np.array_equal(actual.view("u4"), expected.view("u4"))
    assert not actual[:5].any() and actual[5:].any()


@pytest.mark.parametrize("fault,reason", [("bits", "embedding_tile_bit_mismatch"),
                                          ("runtime", "embedding_tile_execution_failed")])
def test_temporal_embedding_qualification_or_later_tile_failure_replays_framewise(monkeypatch, fault, reason):
    _, scorer, pcm = _timeline_scorer(monkeypatch, second_tile_fault=fault)
    [actual] = scorer.score_batch([pcm])
    [expected] = scorer._score_framewise([pcm])
    assert np.array_equal(actual.view("u4"), expected.view("u4"))
    assert scorer.last_group_dispatch["method"] == "framewise_cuda"
    assert scorer.last_group_dispatch["reason"] == reason


def test_temporal_embeddings_keep_existing_mixed_group_shapes_and_unrecognized_runtime(monkeypatch):
    module, scorer, pcm = _timeline_scorer(monkeypatch)
    monkeypatch.setattr(module, "qualify_headroom", lambda: pytest.fail("Unknown runtime must not probe a device"))
    monkeypatch.setattr(module, "qualify_runtime", lambda *args: ("runtime_layout_unrecognized", {}))
    scorer.score_batch([pcm, pcm[:13 * 1280]])
    assert scorer.last_group_dispatch["reason"] == "multiple_sessions"
    assert scorer.mel.shapes == [(2, 1280)] + [(2, 1760)] * 12 + [(1, 1760)] * 7
    assert scorer.embedding_qualification is None
    scorer.score_batch([pcm[:5 * 1280]])
    assert scorer.last_group_dispatch["reason"] == "short_session"
    scorer.score_batch([pcm])
    assert scorer.last_group_dispatch["reason"] == "runtime_layout_unrecognized"


@pytest.mark.parametrize("fault,reason", [(None, "qualified_single_timeline_tail"),
    ("bits", "embedding_tile_bit_mismatch"), ("runtime", "embedding_tile_execution_failed")])
def test_temporal_embeddings_switch_only_after_last_neighbor_and_keep_absolute_frame(monkeypatch, fault, reason):
    _, scorer, pcm = _timeline_scorer(monkeypatch, second_tile_fault=fault)
    items = [pcm[:2 * 1280] + 10, pcm, pcm[:3 * 1280] + 20]
    actual = scorer.score_batch(items)
    assert scorer.last_group_dispatch["tail_start_frame"] == 3
    assert scorer.last_group_dispatch["tail_frame_count"] == 17
    assert scorer.last_group_dispatch["survivor_group_index"] == 1
    assert scorer.last_group_dispatch["reason"] == reason
    assert [shape for shape in scorer.mel.shapes if shape[0] > 1] == [(3, 1280), (3, 1760), (2, 1760)]
    for output, expected in zip(actual, scorer._score_framewise(items), strict=True):
        assert np.array_equal(output.view("u4"), expected.view("u4"))
    assert not actual[1][:5].any() and actual[1][5].any()


def test_gpu_dispatch_identifies_survivor_from_original_group_when_a_subset_is_emitted(monkeypatch, tmp_path):
    values = {marker: _scores([[.1, .2, .3]] * 8) for marker in (10, 20)}
    module, _ = _fake_scorer(monkeypatch, values)
    original = module._GpuBatchScorer.score_batch

    def scored(scorer, pcms):
        scorer.last_group_dispatch = {"method": "time_batched_embedding_cuda", "reason": "test",
            "survivor_group_index": 0, "tail_start_frame": 3, "tail_frame_count": 5}
        return original(scorer, pcms)

    monkeypatch.setattr(module._GpuBatchScorer, "score_batch", scored)
    items = [_wave(tmp_path, 10, index=100), _wave(tmp_path, 20, index=101)]
    stats = {}
    published = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, items, stats=stats, emit_from=101,
                                               qualification=QUALIFICATION))
    assert [index for index, _, _ in published] == [101]
    assert stats["last_group_dispatch"]["scored_group_start"] == 100
    assert stats["last_group_dispatch"]["scored_group_end"] == 102
    assert stats["last_group_dispatch"]["survivor_session_index"] == 100


def test_temporal_embedding_runtime_checks_provider_and_loaded_stack(monkeypatch, tmp_path):
    from korean_openwakeword import gpu_evaluation_embedding as module

    write_json(tmp_path / "receipt.json", {"kind": "project_isolated_cuda_runtime_v1", "state": "completed",
                                         "versions": module.PINS})
    monkeypatch.setenv("KOWW_GPU_RUNTIME_PATH", str(tmp_path))
    monkeypatch.setattr(module, "_managed_reason", lambda: None)
    monkeypatch.setattr(module, "_versions", lambda root: module.PINS)
    monkeypatch.setattr(module, "_loaded_native_in", lambda root: True)
    ort = SimpleNamespace(__version__=module.PINS["onnxruntime-gpu"],
                          __file__=str(tmp_path / "onnxruntime/__init__.py"), get_build_info=lambda: "audited-build")
    options = module._PROVIDER_OPTIONS.copy()
    session = SimpleNamespace(get_providers=lambda: ["CUDAExecutionProvider"],
                              get_provider_options=lambda: {"CUDAExecutionProvider": options})
    embedding_sha256 = module.PINNED_ASSETS["embedding_model.onnx"]
    reason, evidence = module.qualify_runtime(ort, session, embedding_sha256)
    assert reason == "runtime_matched" and evidence["batch_shape"] == [128, 76, 32, 1]
    assert module.qualify_runtime(ort, session, "wrong-sha")[0] == "embedding_model_unrecognized"
    monkeypatch.setattr(module, "_loaded_native_in", lambda root: False)
    assert module.qualify_runtime(ort, session, embedding_sha256)[0] == "runtime_layout_unrecognized"
    options["use_tf32"] = "1"
    assert module.qualify_runtime(ort, session, embedding_sha256)[0] == "provider_options_unrecognized"


def test_temporal_embedding_falls_back_if_host_or_vram_headroom_is_too_low(monkeypatch):
    from korean_openwakeword import gpu_evaluation_embedding as module

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(module, "host_memory_headroom", lambda: {"available_ram": 2 * 1024 ** 3})
    monkeypatch.setattr(module, "windows_job_commit_headroom", lambda: {"windows_job_commit": 32 * 1024 ** 2})
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: pytest.fail("Low host headroom must skip GPU probe"))
    assert module.qualify_headroom()[0] == "host_memory_headroom"

    monkeypatch.setattr(module, "windows_job_commit_headroom", lambda: {})
    response = SimpleNamespace(stdout="GPU-0, NVIDIA GeForce RTX 4090, 610.62, 256, 8.9\n")
    monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: response)
    assert module.qualify_headroom()[0] == "vram_headroom"
    response.stdout = response.stdout.replace(", 256,", ", 1024,")
    assert module.qualify_headroom()[0] == "resources_matched"
    response.stdout = response.stdout.replace("610.62", "610.63")
    assert module.qualify_headroom()[0] == "cuda_device_unrecognized"


def test_cuda_dispatch_audit_keeps_order_and_old_prefix_on_new_checkpoints(tmp_path):
    from korean_openwakeword.evaluation_workers import EvaluationJournal

    scores = _scores([[.1, .2, .3]])
    framewise = {"method": "framewise_cuda", "reason": "short_session"}
    optimized = {"method": "time_batched_embedding_cuda", "reason": "qualified_single_timeline",
                 "qualification": {"matched": True}}
    args = (tmp_path, "existing-cuda-v1-binding", [0, 1, 2, 3, 4], MODEL_IDS)
    journal = EvaluationJournal(*args, checkpoint_every=None)
    journal.add(0, {"id": 0}, scores)
    journal.commit()
    journal.close()

    journal = EvaluationJournal(*args, resume=True, checkpoint_every=None)
    for index in (1, 2):
        journal.add(index, {"id": index}, scores)
        journal.record_gpu_dispatch(framewise)
        journal.commit()
    journal.close()

    journal = EvaluationJournal(*args, resume=True, checkpoint_every=None)
    journal.add(3, {"id": 3}, scores)
    journal.record_gpu_dispatch(optimized)
    journal.commit()
    assert journal.gpu_dispatch == {"previous_unrecorded_sessions": 1, "groups": [
        {**framewise, "session_start": 1, "session_end": 3, "group_count": 2},
        {**optimized, "session_start": 3, "session_end": 4, "group_count": 1}]}
    assert np.array_equal(journal.scores, np.repeat(scores, 4, axis=0))
    assert read_json(journal.state_path)["gpu_dispatch_sha256"] == identity(journal.gpu_dispatch)
    journal.close()


@pytest.mark.parametrize("change,message", [("digest", "digest"), ("range", "ranges"),
                                             ("survivor", "surviving session bounds")])
def test_cuda_dispatch_audit_detects_tampered_lineage_on_resume(tmp_path, change, message):
    from korean_openwakeword.evaluation_workers import EvaluationJournal

    args = (tmp_path, "fixed-v1-binding", [0, 2, 5], MODEL_IDS)
    journal = EvaluationJournal(*args, checkpoint_every=None)
    for index, count in enumerate((2, 3)):
        journal.add(index, {"id": index}, _scores([[.1, .2, .3]] * count))
    journal.record_gpu_dispatch({"method": "time_batched_embedding_cuda", "reason": "test",
        "scored_group_start": 0, "scored_group_end": 2, "survivor_group_index": 1,
        "survivor_session_index": 1, "tail_start_frame": 2, "tail_frame_count": 1})
    journal.commit()
    state_path = journal.state_path
    journal.close()

    state = read_json(state_path)
    legacy = dict(state)
    legacy.pop("gpu_dispatch_sha256")
    write_json(state_path, legacy)
    old = EvaluationJournal(*args, resume=True, checkpoint_every=None)
    assert old.gpu_dispatch == legacy["gpu_dispatch"]
    old.close()

    group = state["gpu_dispatch"]["groups"][0]
    if change == "digest":
        group["reason"] = "changed after checkpoint"
    else:
        if change == "range":
            group["session_start"] += 1
        else:
            group["tail_frame_count"] += 1
        state["gpu_dispatch_sha256"] = identity(state["gpu_dispatch"])
    write_json(state_path, state)
    with pytest.raises(ValueError, match=message):
        EvaluationJournal(*args, resume=True, checkpoint_every=None)


def test_audio_memory_budget_reduces_batch_size_without_changing_inputs(monkeypatch, tmp_path):
    values = {marker: _scores([[.1, .2, .3]] * 8) for marker in (10, 20, 30)}
    module, batches = _fake_scorer(monkeypatch, values)
    items = [_wave(tmp_path, marker, index=index) for index, marker in enumerate(values)]
    budget = 8 * 1280 * 2 + 16
    result = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, items, batch_size=128,
                  qualification=QUALIFICATION, max_audio_bytes=budget))
    assert batches == [[10], [20], [30]]
    assert [index for index, _, _ in result] == [0, 1, 2]
    assert all(np.array_equal(scores, values[int(index * 10 + 10)]) for index, _, scores in result)


def test_host_pcm_budget_keeps_group_shapes_results_and_resume_boundaries(monkeypatch, tmp_path):
    values = {marker: _scores([[.1, .2, .3]] * 8) for marker in (10, 20, 30, 40, 50)}
    module, batches = _fake_scorer(monkeypatch, values)
    items = [_wave(tmp_path, marker, index=index) for index, marker in enumerate(values)]
    group_limit = 3 * 8 * 1280 * 2
    first_file_bytes = 8 * 1280 * 2
    variants = [(module._HOST_PCM_RESERVE + 4 * group_limit, group_limit, 0),
                (module._HOST_PCM_RESERVE + 4 * first_file_bytes, first_file_bytes, 3),
                (None, 0, 5)]
    expected = None
    for headroom, pcm_bytes, streams in variants:
        monkeypatch.setattr(module, "available_host_bytes", lambda: headroom)
        stats, committed = {}, []
        actual = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, items, qualification=QUALIFICATION,
            max_audio_bytes=group_limit, stats=stats, emit_from=1,
            on_group_complete=lambda: committed.append(stats["last_group_dispatch"].copy())))
        comparable = [(index, clip, scores.tobytes()) for index, clip, scores in actual]
        if expected is None:
            expected = comparable
        assert comparable == expected
        assert stats["maximum_cached_pcm_bytes"] == pcm_bytes
        assert stats["pcm_storage"]["cache_limit_bytes"] == pcm_bytes
        assert stats["gpu_streamed_sessions"] == streams
        assert [(group["scored_group_start"], group["scored_group_end"]) for group in committed] == [(0, 3), (3, 5)]
    assert batches == [[10, 20, 30], [40, 50]] * 3


def test_stream_read_ahead_returns_exact_overlapping_windows_across_blocks_and_rewind(tmp_path):
    from korean_openwakeword.gpu_evaluation import _open_stream_pcm

    frames, tail = 73, 271
    values = np.random.default_rng(11).integers(-32768, 32768, frames * 1280 + tail, dtype=np.int16)
    path = tmp_path / "prefetch.wav"
    sf.write(path, values, 16000, subtype="PCM_16")
    stats = {"stream_read_calls": 0, "stream_read_wall_seconds": 0.0}
    with _open_stream_pcm(path, digest(path), len(values), buffer_samples=8 * 1280, stats=stats) as pcm:
        assert len(pcm) == frames * 1280
        # A failed timeline optimization may return to an earlier frame.
        for frame in [*range(frames), 17, 18, 19]:
            end = (frame + 1) * 1280
            span = slice(max(0, end - 1760), end)
            window = pcm[span]
            assert np.array_equal(window, values[span])
            assert not window.flags.writeable
    assert 8 < stats["stream_read_calls"] < 16


def test_stream_buffer_divides_its_byte_budget_across_the_existing_group(monkeypatch, tmp_path):
    values = {marker: _scores([[.1, .2, .3]] * 8) for marker in (10, 20, 30)}
    module, batches = _fake_scorer(monkeypatch, values)
    budget = 3 * 5 * module._PCM_FRAME_BYTES
    monkeypatch.setattr(module, "_STREAM_BUFFER_LIMIT", budget)
    monkeypatch.setattr(module, "available_host_bytes", lambda: module._HOST_PCM_RESERVE)
    items = [_wave(tmp_path, marker, index=index) for index, marker in enumerate(values)]
    stats = {}
    output = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, items, qualification=QUALIFICATION, stats=stats))
    assert [index for index, _, _ in output] == [0, 1, 2]
    assert batches == [[10, 20, 30]]
    assert stats["gpu_streamed_sessions"] == 3 and stats["stream_read_calls"] == 3
    assert stats["maximum_cached_pcm_bytes"] == 0
    assert stats["maximum_stream_buffer_bytes"] == budget


def test_long_single_session_streams_through_cuda_without_exceeding_pcm_budget(monkeypatch, tmp_path):
    values = {10: _scores([[.1, .2, .3]] * 8)}
    module, batches = _fake_scorer(monkeypatch, values)
    stats = {}
    result = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, [_wave(tmp_path, 10)],
                  qualification=QUALIFICATION, max_audio_bytes=1024, stats=stats))
    assert batches == [[10]] and stats["gpu_streamed_sessions"] == 1
    assert stats["maximum_cached_pcm_bytes"] == 0
    assert np.array_equal(result[0][2], values[10])


def test_cached_and_streamed_cuda_accept_call_ending_in_partial_frame(monkeypatch, tmp_path):
    values = _scores([[.9, .8, .7]] * 8)
    module, batches = _fake_scorer(monkeypatch, {10: values})
    monkeypatch.setattr(module, "available_host_bytes", lambda: module._HOST_PCM_RESERVE + 4 * module.GPU_MAX_PCM_BYTES)
    item = _wave(tmp_path, 10, tail=12, kind="positive")
    item[1]["calls"][0]["end_s"] = (8 * 1280 + 10) / 16000

    [(_, streamed, streamed_scores)] = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, [item],
        qualification=QUALIFICATION, max_audio_bytes=1024))
    [(_, cached, cached_scores)] = list(module.score_gpu_sessions(tmp_path, MODEL_IDS, [item],
        qualification=QUALIFICATION))

    assert batches == [[10], [10]]
    assert cached == streamed and cached["duration_s"] == .64
    assert cached["results"]["head_a"]["calls"][0]["success"]
    assert len(cached_scores) == 8
    assert np.array_equal(cached_scores.view("u4"), streamed_scores.view("u4"))


def test_changed_streamed_cuda_input_never_yields_a_committable_session(monkeypatch, tmp_path):
    values = {10: _scores([[.1, .2, .3]] * 8)}
    module, _ = _fake_scorer(monkeypatch, values)
    item = _wave(tmp_path, 10)
    path = item[2]
    original = module._GpuBatchScorer.score_batch

    def changed(scorer, pcms):
        result = original(scorer, pcms)
        before = Path(path).stat()
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1000000000))
        return result

    monkeypatch.setattr(module._GpuBatchScorer, "score_batch", changed)
    published = []
    with pytest.raises(ValueError, match="(?i)(changed|verification)"):
        for result in module.score_gpu_sessions(tmp_path, MODEL_IDS, [item], qualification=QUALIFICATION,
                      max_audio_bytes=1024):
            published.append(result)
    assert not published


def test_changed_adaptive_stream_rejects_entire_group_before_publication(monkeypatch, tmp_path):
    values = {marker: _scores([[.1, .2, .3]] * 8) for marker in (10, 20)}
    module, _ = _fake_scorer(monkeypatch, values)
    monkeypatch.setattr(module, "available_host_bytes", lambda: module._HOST_PCM_RESERVE)
    items = [_wave(tmp_path, marker, index=index) for index, marker in enumerate(values)]
    path = items[1][2]
    original = module._GpuBatchScorer.score_batch

    def changed(scorer, pcms):
        result = original(scorer, pcms)
        before = path.stat()
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1000000000))
        return result

    monkeypatch.setattr(module._GpuBatchScorer, "score_batch", changed)
    committed = []
    scores = module.score_gpu_sessions(tmp_path, MODEL_IDS, items, qualification=QUALIFICATION,
                                        on_group_complete=lambda: committed.append(True))
    with pytest.raises(ValueError, match="changed during scoring"):
        next(scores)
    assert not committed


def test_gpu_requires_explicit_numerical_difference_approval_before_loading(monkeypatch, tmp_path):
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    monkeypatch.setattr(module, "_GpuBatchScorer", lambda *args, **kwargs: pytest.fail("Unapproved GPU cannot initialize"))
    for qualification in (None, {}, {"user_approved_numerical_differences": False}):
        with pytest.raises(ValueError, match="(?i)(approv|qualif|numerical)"):
            list(module.score_gpu_sessions(tmp_path, MODEL_IDS, [], qualification=qualification))


@pytest.mark.parametrize("parameter,value", [("batch_size", 0), ("batch_size", True),
    ("batch_size", 129), ("max_audio_bytes", True), ("max_audio_bytes", 0)])
def test_invalid_gpu_workload_options_fail_before_any_model_load(monkeypatch, tmp_path, parameter, value):
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    monkeypatch.setattr(module, "_GpuBatchScorer", lambda *args, **kwargs: pytest.fail("Invalid GPU options cannot initialize"))
    options = {"qualification": QUALIFICATION, parameter: value}
    with pytest.raises(ValueError):
        list(module.score_gpu_sessions(tmp_path, MODEL_IDS, [], **options))


@pytest.mark.parametrize("defect", ["shape", "precision", "nonfinite", "probability", "mean"])
def test_unexpected_score_shape_or_arithmetic_fails_closed(monkeypatch, tmp_path, defect):
    values = _scores([[.1, .2, .3]] * 8)
    if defect == "shape":
        values = values[:, :2]
    elif defect == "precision":
        values = values.astype(np.float64)
    elif defect == "nonfinite":
        values[0, 0] = np.nan
    elif defect == "probability":
        values[0, 0] = 1.1
    else:
        values[0, 3] += .001
    malformed = {10: values}
    module, _ = _fake_scorer(monkeypatch, malformed)
    with pytest.raises(ValueError, match="(?i)(shape|column|score|mean)"):
        list(module.score_gpu_sessions(tmp_path, MODEL_IDS, [_wave(tmp_path, 10)],
             qualification=QUALIFICATION))


def test_cpu_only_runtime_is_rejected_instead_of_silent_gpu_fallback(monkeypatch):
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    import onnxruntime as ort
    monkeypatch.delenv("KOWW_GPU_RUNTIME_PATH", raising=False)
    monkeypatch.delenv("KOWW_GPU_DLL_PATHS", raising=False)
    monkeypatch.setattr(ort, "get_available_providers", lambda: ["CPUExecutionProvider"])
    with pytest.raises(RuntimeError, match="CUDA 실행 공급자"):
        module._cuda_runtime()


def test_cuda_runtime_moves_existing_path_ahead_of_cpu_installation(tmp_path):
    cpu, gpu = (tmp_path / label for label in ("cpu", "gpu"))
    for root, provider in ((cpu, "CPUExecutionProvider"), (gpu, "CUDAExecutionProvider")):
        package = root / "onnxruntime"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text(
            f"def get_available_providers(): return [{provider!r}]\n", encoding="utf-8")
    source = Path(__file__).resolve().parents[1]
    environment = {**os.environ, "PYTHONPATH": os.pathsep.join(map(str, (gpu, source))),
                   "KOWW_GPU_RUNTIME_PATH": str(gpu), "PYTHONIOENCODING": "utf-8"}
    environment.pop("KOWW_GPU_DLL_PATHS", None)
    environment.pop("PYTHONSAFEPATH", None)
    result = subprocess.run([sys.executable, "-B", "-c",
        "from korean_openwakeword.gpu_evaluation import _cuda_runtime; "
        "ort, _ = _cuda_runtime(); print(ort.__file__)"],
        cwd=cpu, env=environment, capture_output=True, encoding="utf-8", timeout=15)
    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == gpu / "onnxruntime" / "__init__.py"


@pytest.mark.parametrize("providers,tf32", [(["CPUExecutionProvider"], "0"),
                                             (["CUDAExecutionProvider", "CPUExecutionProvider"], "1")])
def test_actual_session_provider_and_tf32_are_verified(monkeypatch, tmp_path, providers, tf32):
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    calls = []
    class Session:
        def get_providers(self):
            return providers
        def get_provider_options(self):
            return {"CUDAExecutionProvider": {"use_tf32": tf32}}
    def create(source, *, sess_options, providers):
        calls.append((sess_options, providers))
        return Session()
    config = {}
    ort = SimpleNamespace(SessionOptions=lambda: SimpleNamespace(add_session_config_entry=config.__setitem__),
                          InferenceSession=create,
                          __version__="test-only", __file__=str(tmp_path / "fake_ort.py"))
    manifest = {"members": [{"path": name + ".onnx", "sha256": str(index) * 64}
                            for index, name in enumerate(MODEL_IDS[:3])], "runtime": RUNTIME,
                "frontend": [{"path": "melspectrogram.onnx"}, {"path": "embedding_model.onnx"}]}
    monkeypatch.setattr(module, "_cuda_runtime", lambda: (ort, []))
    monkeypatch.setattr(module, "verify_bundle", lambda bundle: manifest)
    monkeypatch.setattr(module, "_per_session_mel_model", lambda path: (b"isolated-graph", {}))
    with pytest.raises(RuntimeError, match="(?i)(fell back|TF32)"):
        module._GpuBatchScorer(tmp_path, MODEL_IDS, {})
    assert calls[0][1] == [("CUDAExecutionProvider", {"use_tf32": "0", "cudnn_conv_algo_search": "DEFAULT",
        "gpu_mem_limit": str(2 * 1024 ** 3), "do_copy_in_default_stream": "1"})]
    assert calls[0][0].intra_op_num_threads == calls[0][0].inter_op_num_threads == 1
    assert config == {"session.disable_cpu_ep_fallback": "1"}


@pytest.mark.parametrize("samples", [1280, 1760])
def test_derived_mel_batch_matches_independent_cpu_sessions_without_cross_session_floor(samples):
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    from korean_openwakeword.runtime import sample_bundle
    import onnxruntime as ort
    original = sample_bundle() / "frontend/melspectrogram.onnx"
    before = digest(original)
    derived, lineage = module._per_session_mel_model(original)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    reference = ort.InferenceSession(str(original), sess_options=options, providers=["CPUExecutionProvider"])
    batched = ort.InferenceSession(derived, sess_options=options, providers=["CPUExecutionProvider"])
    base = np.random.default_rng(101).normal(0, 3000, samples).astype(np.float32)
    audio = np.stack([base * gain for gain in (1, .3, .1, .03, .01, .001, .0001, 0)]).astype(np.float32)
    independent = np.concatenate([reference.run(None, {reference.get_inputs()[0].name: value[None]})[0]
                                   for value in audio])
    old_batch = reference.run(None, {reference.get_inputs()[0].name: audio})[0]
    new_batch = batched.run(None, {batched.get_inputs()[0].name: audio})[0]
    assert not np.array_equal(old_batch.view("u4"), independent.view("u4")), "Fixture must expose the original cross-session coupling"
    assert np.array_equal(new_batch.view("u4"), independent.view("u4"))
    assert lineage["source_sha256"] == before and lineage["source_model_modified"] is False
    assert digest(original) == before


def test_unrecognized_mel_or_changed_opset_fails_closed(monkeypatch, tmp_path):
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    from korean_openwakeword.runtime import sample_bundle
    import onnx
    wrong = tmp_path / "wrong.onnx"
    wrong.write_bytes(b"not the pinned model")
    with pytest.raises(ValueError, match="audited pinned"):
        module._per_session_mel_model(wrong)
    original = sample_bundle() / "frontend/melspectrogram.onnx"
    model = onnx.load(original)
    model.opset_import[0].version += 1
    onnx.save(model, wrong)
    # Even a deliberately overridden test pin must not bypass semantic checks.
    monkeypatch.setitem(module.PINNED_ASSETS, "melspectrogram.onnx", digest(wrong))
    with pytest.raises(ValueError, match="opset changed"):
        module._per_session_mel_model(wrong)


def test_cpu_resume_identity_is_unchanged_and_gpu_policy_and_prefix_are_bound(tmp_path):
    from korean_openwakeword.evaluate import evaluation_binding
    from korean_openwakeword.runtime import bundle_candidates, deployment_candidate
    project, manifest, bundle = tmp_path / "project.json", tmp_path / "manifest.jsonl", tmp_path / "bundle"
    write_json(project, {"test": "unchanged-config"})
    manifest.write_text("fixed-inputs\n", encoding="utf-8")
    package = {"members": [{"path": name + ".onnx", "sha256": str(index) * 64}
                           for index, name in enumerate(MODEL_IDS[:3])]}
    write_json(bundle / "manifest.json", package)
    legacy = identity({"project_sha256": digest(project), "bundle_sha256": digest(bundle / "manifest.json"),
        "manifest_sha256": digest(manifest), "stage": "development", "candidate": deployment_candidate(package)["id"],
        "smoke": False, "model_ids": [row["id"] for row in bundle_candidates(package)],
        "scoring_protocol": "reference_cpu_session_v1"})
    assert evaluation_binding(project, bundle, manifest) == legacy
    prefix = {"committed_sessions": 64, "cpu_binding": "exact-previous-cpu-binding",
              "frame_prefix_sha256": "1" * 64, "journal_prefix_sha256": "2" * 64}
    original = evaluation_binding(project, bundle, manifest, backend="cuda", cpu_prefix=prefix)
    assert original != legacy
    assert evaluation_binding(project, bundle, manifest, backend="cuda", cpu_prefix=prefix,
                              boundary_margin=.002) != original
    assert evaluation_binding(project, bundle, manifest, backend="cuda", cpu_prefix=prefix,
                              gpu_batch_size=64) != original
    assert evaluation_binding(project, bundle, manifest, backend="cuda",
                              cpu_prefix={**prefix, "frame_prefix_sha256": "3" * 64}) != original
    with pytest.raises(ValueError, match="backend"):
        evaluation_binding(project, bundle, manifest, backend="silently-auto")


@pytest.mark.parametrize("stage,approved,message", [("development", False, "explicit approval"),
                                                       ("final", True, "Development only")])
def test_evaluate_rejects_unapproved_gpu_and_independent_final_before_any_scoring(tmp_path, stage, approved, message):
    from korean_openwakeword.evaluate import evaluate
    from korean_openwakeword.project import create_project
    from korean_openwakeword.runtime import sample_bundle
    project = create_project(tmp_path / "project", "춘식아", "chunsik")
    with pytest.raises(ValueError, match=message):
        evaluate(project, sample_bundle(), tmp_path / "forbidden", stage=stage,
                 backend="cuda", numerical_differences_approved=approved)
    assert not (tmp_path / "forbidden").exists()


@pytest.mark.parametrize("defect,message", [("hash", "Missing or changed"),
    ("header", "mono16kHz PCM16"), ("call", "call boundaries"),
    ("interval", "source interval"), ("frames", "frame count")])
def test_exact_use_gpu_input_validation_rejects_each_immutable_input_defect(tmp_path, defect, message):
    from korean_openwakeword.evaluate import _verified_gpu_items
    _, row, path = _wave(tmp_path, 10)
    offsets = [0, 8]
    if defect == "hash":
        row["sha256"] = "0" * 64
    elif defect == "header":
        values, rate = sf.read(path, dtype="int16")
        sf.write(path, np.column_stack([values, values]), rate, subtype="PCM_16")
        row["sha256"] = digest(path)
    elif defect == "call":
        row["calls"] = [{"start_s": .24, "end_s": 99}]
    elif defect == "interval":
        row.update(start_s=1, end_s=0)
    else:
        offsets = [0, 9]
    with pytest.raises(ValueError, match=message):
        list(_verified_gpu_items(tmp_path, [row], [path], offsets, 0))


def test_exact_use_input_validation_detects_mutation_and_does_not_reopen_cpu_prefix(tmp_path):
    from korean_openwakeword.evaluate import _verified_gpu_items
    _, row, path = _wave(tmp_path, 10)
    absent = tmp_path / "already-committed-prefix-need-not-be-reopened.wav"
    iterator = _verified_gpu_items(tmp_path, [{"path": str(absent)}, row], [absent, path], [0, 8, 16], 1)
    assert next(iterator)[0] == 1
    before = path.stat()
    with path.open("r+b") as stream:
        stream.seek(-1, 2)
        value = stream.read(1)
        stream.seek(-1, 2)
        stream.write(bytes([value[0] ^ 1]))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 1000000000))
    with pytest.raises(ValueError, match="changed during GPU consumption"):
        next(iterator)


def test_explicit_cpu_evaluation_uses_reference_cpu_without_entering_gpu(monkeypatch, tmp_path):
    from korean_openwakeword import evaluate
    from test_korean_library_evaluation_preflight import _evaluation_inputs
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    monkeypatch.setattr(module, "score_gpu_sessions", lambda *args, **kwargs: pytest.fail("Explicit CPU must not enter CUDA"))
    project, root, bundle, manifest, _ = _evaluation_inputs(tmp_path)
    result = evaluate.evaluate(project, bundle, root / "reports/explicit-cpu", manifest=manifest, workers=1, smoke=True, backend="cpu")
    assert result["execution"]["backend"] == "cpu"
    assert result["evaluation_binding"] == evaluate.evaluation_binding(project, bundle, manifest, smoke=True)


@pytest.mark.skipif(not os.environ.get("KOWW_GPU_QUALIFICATION_BUNDLE"), reason="Explicit isolated CUDA qualification only")
def test_real_cuda_batch_and_stream_keep_identical_scores_and_inputs(monkeypatch):
    module = importlib.import_module("korean_openwakeword.gpu_evaluation")
    monkeypatch.setattr(module, "available_host_bytes", lambda: module._HOST_PCM_RESERVE + 4 * module.GPU_MAX_PCM_BYTES)
    from korean_openwakeword.runtime import bundle_candidates, verify_bundle
    bundle = Path(os.environ["KOWW_GPU_QUALIFICATION_BUNDLE"])
    if source := os.environ.get("KOWW_GPU_QUALIFICATION_MANIFEST"):
        identifier = os.environ.get("KOWW_GPU_QUALIFICATION_SAMPLE", "original_0879_reverb_moderate_music_section1_snr0")
        with Path(source).open(encoding="utf-8-sig") as stream:
            row = next(row for row in map(json.loads, stream) if row["sample_id"] == identifier)
    else:
        identifier = os.environ.get("KOWW_GPU_QUALIFICATION_SAMPLE", "validation_standalone_003495_a0__clean")
        rows = json.loads((bundle / "audio_manifest.json").read_text(encoding="utf-8"))
        row = next(row for row in rows if row["sample_id"] == identifier)

    manifest = verify_bundle(bundle)
    ids = [item["id"] for item in bundle_candidates(manifest)]
    path = bundle / row["path"]
    bindings = {bundle / item["path"]: item["sha256"] for item in manifest["members"] + manifest["frontend"]}
    bindings[path] = row["sha256"]
    cached_stats, streamed_stats, buffered_stats = {}, {}, {}
    item = (19450, row, path)
    [(index, cached, cached_scores)] = list(module.score_gpu_sessions(bundle, ids, [item],
        qualification=QUALIFICATION, stats=cached_stats))
    [(streamed_index, streamed, streamed_scores)] = list(module.score_gpu_sessions(bundle, ids, [item],
        qualification=QUALIFICATION, stats=streamed_stats, max_audio_bytes=1))
    storage_budget = module._pcm_storage_budget
    monkeypatch.setattr(module, "_pcm_storage_budget",
                        lambda limit: {**storage_budget(limit), "cache_limit_bytes": 0})
    [(buffered_index, buffered, buffered_scores)] = list(module.score_gpu_sessions(bundle, ids, [item],
        qualification=QUALIFICATION, stats=buffered_stats))

    assert index == streamed_index == buffered_index == 19450
    assert all(stats["providers"][0] == "CUDAExecutionProvider"
               for stats in (cached_stats, streamed_stats, buffered_stats))
    assert cached_stats["gpu_streamed_sessions"] == 0
    assert streamed_stats["gpu_streamed_sessions"] == buffered_stats["gpu_streamed_sessions"] == 1
    assert streamed_stats["maximum_stream_buffer_bytes"] == 0 < buffered_stats["maximum_stream_buffer_bytes"]
    assert cached == streamed == buffered and cached["evaluation_compute"] == {"backend": "cuda_batch_fp32"}
    assert np.array_equal(cached_scores.view("u4"), streamed_scores.view("u4"))
    assert np.array_equal(cached_scores.view("u4"), buffered_scores.view("u4"))
    assert all(digest(path) == sha for path, sha in bindings.items())

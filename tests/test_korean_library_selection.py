"""Selection must deploy the exact judged heads, with no network/audio rerun."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
import os
from pathlib import Path
import shutil
from threading import Event

import numpy as np
import pytest
import soundfile as sf

from korean_openwakeword import selection as selection_module
from korean_openwakeword.common import digest, read_json, require_final_lock, write_json
from korean_openwakeword.project import create_project, load_project
from korean_openwakeword.runtime import (WakeWordDetector, bundle_candidates,
                                        deployment_candidate, sample_bundle, verify_bundle)
from korean_openwakeword.evaluate import adoption, adoption_criteria, candidate_adoptions, summarize
from korean_openwakeword.tune import replay, tune, select_runtime
from korean_openwakeword.selection import select_candidate, verified_evaluation
from korean_openwakeword.bundle import freeze
from korean_openwakeword.cache_analysis import FrozenClipRows
from korean_openwakeword.tune import compare_cached, select_cached_configuration, _analysis_rows


@pytest.fixture
def experiment(tmp_path):
    """Tiny synthetic score fixture, not performance evidence for packaged heads."""
    project = create_project(tmp_path / "project", "춘식아", "selection_fixture")
    bundle = tmp_path / "source_bundle"
    shutil.copytree(sample_bundle(), bundle)
    package = verify_bundle(bundle)
    _, config = load_project(project)
    config["runtime"] = deepcopy(package["runtime"])
    config["targets"]["development_negative_hours"] = [.0001, .001]
    write_json(project, config)
    candidates = bundle_candidates(package)
    ids = [row["id"] for row in candidates]
    clips, arrays, offsets = [], [], [0]
    conditions = [("clean", None)] + [(category, snr) for category in ("environment", "music", "competing_speech") for snr in (10, 5)]
    for index, (category, snr) in enumerate(conditions):
        row = {"sample_id": f"p{index}", "original_id": "fixture", "kind": "positive",
               "category": category, "snr_db": snr, "provenance": "qwen_tts",
               "duration_s": 3.6, "eligible_seconds": 3.6 - package["runtime"]["warmup_s"],
               "calls": [{"start_s": 2.0, "end_s": 2.8}]}
        values = np.zeros((45, 4), np.float32)
        values[25:35, :3] = [.99, .999, .1]
        values[:, 3] = ((values[:, 0].astype(np.float64) + values[:, 1].astype(np.float64)
                          + values[:, 2].astype(np.float64)) / 3).astype(np.float32)
        clips.append(row); arrays.append(values); offsets.append(offsets[-1] + len(values))
    clips.append({"sample_id": "n1", "kind": "negative", "category": "environment", "provenance": "public_dataset",
                  "duration_s": 4.0, "eligible_seconds": 4.0 - package["runtime"]["warmup_s"], "calls": []})
    arrays.append(np.zeros((50, 4), np.float32)); offsets.append(offsets[-1] + 50)
    scores, offsets = np.concatenate(arrays), np.asarray(offsets, np.int64)
    clips = replay(clips, scores, offsets, ids, package["runtime"])
    summaries = summarize(clips, config, candidates)
    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    np.savez_compressed(evaluation / "scores.npz", scores=scores, offsets=offsets, model_ids=np.asarray(ids))
    report = {"schema_version": 1, "wakeword": "춘식아", "stage": "development", "smoke_test_only": False,
              "sessions": len(clips), "runtime": package["runtime"], "models": summaries,
              "candidate_definitions": candidates, "selected_candidate": ids[-1],
              "deployment_candidate": deployment_candidate(package),
              "candidate_adoptions": candidate_adoptions(summaries, config), "adoption": adoption(summaries, config),
              "score_cache_sha256": digest(evaluation / "scores.npz"), "bundle_manifest_sha256": digest(bundle / "manifest.json")}
    write_json(evaluation / "clips.json", clips); write_json(evaluation / "report.json", report)
    _receipt(evaluation, bundle)
    return project, bundle, evaluation, ids


def _receipt(evaluation, bundle):
    write_json(evaluation / "receipt.json", {"report_sha256": digest(evaluation / "report.json"),
                "clips_sha256": digest(evaluation / "clips.json"), "bundle_sha256": digest(bundle / "manifest.json")})


def test_each_candidate_has_independent_adoption_and_no_silent_best_choice(experiment):
    project, bundle, evaluation, ids = experiment
    report = read_json(evaluation / "report.json")
    assert report["candidate_adoptions"][ids[1]]["passed"]
    assert not report["candidate_adoptions"]["mean"]["passed"]
    assert report["adoption"]["candidate"] == "mean"
    assert report["models"][0]["kind"] == "single"
    _, config = load_project(project)
    with pytest.raises(ValueError, match="Unknown evaluated candidate"):
        adoption(report["models"], config, "not_a_model")


@pytest.mark.parametrize("position", [0, 1, 2, 3])
def test_explicit_selection_is_portable_exact_and_immutable(experiment, tmp_path, monkeypatch, position):
    project, bundle, evaluation, ids = experiment
    protected = {p: digest(p) for directory in (bundle, evaluation) for p in directory.rglob("*") if p.is_file()}
    def network_forbidden(*args, **kwargs):
        raise AssertionError("Selection must not rerun inference")
    monkeypatch.setattr(WakeWordDetector, "__init__", network_forbidden)
    result = select_candidate(project, bundle, evaluation, tmp_path / "selected", ids[position])
    package = verify_bundle(result["bundle"])
    selected = read_json(Path(result["evaluation"]) / "report.json")
    expected = 3 if position == 3 else 1
    assert len(package["members"]) == expected
    assert package["aggregation"] == ("ordered_float64_mean_to_float32" if position == 3 else "single")
    assert deployment_candidate(package)["id"] == ids[position]
    assert selected["adoption"] == read_json(evaluation / "report.json")["candidate_adoptions"][ids[position]]
    assert selected["adoption_criteria"] == adoption_criteria(load_project(project)[1])
    assert read_json(tmp_path / "selected/selection.json")["adoption_criteria"] == selected["adoption_criteria"]
    assert result["runtime"] == read_json(evaluation / "report.json")["runtime"]
    assert result["network_rerun"] is False
    with np.load(evaluation / "scores.npz") as old, np.load(Path(result["evaluation"]) / "scores.npz") as new:
        expected_scores = old["scores"] if position == 3 else old["scores"][:, [position]]
        assert np.array_equal(new["scores"].view("u4"), expected_scores.view("u4"))
        assert np.array_equal(old["offsets"], new["offsets"])
    assert protected == {p: digest(p) for p in protected}
    assert digest(Path(result["bundle"]) / "THIRD_PARTY_NOTICES.md") == digest(bundle / "THIRD_PARTY_NOTICES.md")
    verified_evaluation(project, result["bundle"], result["evaluation"])
    with pytest.raises(ValueError, match="immutable"):
        select_candidate(project, bundle, evaluation, tmp_path / "selected", ids[position])


def test_select_legacy_completed_report_without_rewriting_it(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    report = read_json(evaluation / "report.json")
    for key in ("candidate_definitions", "selected_candidate", "deployment_candidate", "candidate_adoptions"):
        report.pop(key)
    write_json(evaluation / "report.json", report); _receipt(evaluation, bundle)
    original = digest(evaluation / "report.json")
    result = select_candidate(project, bundle, evaluation, tmp_path / "selected", ids[1])
    assert result["adoption"]["passed"]
    assert "adoption_criteria" not in report  # The old report itself stays immutable.
    assert read_json(Path(result["evaluation"]) / "report.json")["adoption_criteria"] == adoption_criteria(load_project(project)[1])
    assert digest(evaluation / "report.json") == original


def test_selection_can_retry_after_a_failure_writing_staged_results(experiment, tmp_path, monkeypatch):
    project, bundle, evaluation, ids = experiment
    output = tmp_path / "selected"
    output.mkdir()

    def fail_clip_export(*args):
        raise OSError("interrupted clip export")

    with monkeypatch.context() as patches:
        patches.setattr(selection_module, "write_clip_array", fail_clip_export)
        with pytest.raises(OSError, match="interrupted clip export"):
            select_candidate(project, bundle, evaluation, output, ids[0])
    assert not any(output.iterdir())
    assert not any(output.parent.glob(".bundle-*"))

    result = select_candidate(project, bundle, evaluation, output, ids[0])
    assert Path(result["bundle"]) == output / "bundle"
    assert Path(result["evaluation"]) == output / "evaluation"
    verified_evaluation(project, result["bundle"], result["evaluation"])


def test_competing_selection_cannot_replace_a_completed_export(experiment, tmp_path, monkeypatch):
    project, bundle, evaluation, ids = experiment
    output = tmp_path / "selected"
    copy_candidate = selection_module.copy_candidate_bundle
    published = {}

    def publish_other_candidate(*args, **kwargs):
        if not published:
            with monkeypatch.context() as inner:
                inner.setattr(selection_module, "copy_candidate_bundle", copy_candidate)
                select_candidate(project, bundle, evaluation, output, ids[1])
            published.update({path: digest(path) for path in output.rglob("*") if path.is_file()})
        return copy_candidate(*args, **kwargs)

    monkeypatch.setattr(selection_module, "copy_candidate_bundle", publish_other_candidate)
    with pytest.raises(ValueError, match="immutable"):
        select_candidate(project, bundle, evaluation, output, ids[0])
    assert published
    assert published == {path: digest(path) for path in output.rglob("*") if path.is_file()}
    assert deployment_candidate(verify_bundle(output / "bundle"))["id"] == ids[1]
    verified_evaluation(project, output / "bundle", output / "evaluation")
    assert not any(output.parent.glob(".bundle-*"))


@pytest.mark.parametrize("source", ["project", "report", "score cache"])
def test_selection_refuses_changed_inputs_after_loading_evidence(experiment, tmp_path, monkeypatch, source):
    project, bundle, evaluation, ids = experiment
    path = {"project": project, "report": evaluation / "report.json",
            "score cache": evaluation / "scores.npz"}[source]
    original = path.read_bytes()
    restrict = selection_module.restrict_evaluation

    def restrict_then_change(*args):
        result = restrict(*args)
        path.write_bytes(original + b" ")
        return result

    output = tmp_path / "selected"
    monkeypatch.setattr(selection_module, "restrict_evaluation", restrict_then_change)
    with pytest.raises(ValueError, match="evidence changed during candidate selection"):
        select_candidate(project, bundle, evaluation, output, ids[1])
    assert not output.exists()


def test_verified_evaluation_loads_the_score_bytes_it_verified(experiment, tmp_path, monkeypatch):
    project, bundle, evaluation, _ = experiment
    path = evaluation / "scores.npz"
    original = path.read_bytes()
    load = np.load
    spool = selection_module.SpooledTemporaryFile
    with load(path) as archive:
        values = {name: archive[name] for name in archive.files}
    expected = values["scores"].copy()
    values["scores"][0, 0] = .25
    replacement = tmp_path / "replacement.npz"
    np.savez_compressed(replacement, **values)

    def force_disk_snapshot(**kwargs):
        assert kwargs["dir"] == selection_module.storage_paths(project.parent)["temp"]
        return spool(**{**kwargs, "max_size": 1})

    def read_while_source_is_different(file, *args, **kwargs):
        path.write_bytes(replacement.read_bytes())
        try:
            with load(file, *args, **kwargs) as archive:
                return nullcontext({name: archive[name] for name in archive.files})
        finally:
            path.write_bytes(original)

    monkeypatch.setattr(selection_module.np, "load", read_while_source_is_different)
    monkeypatch.setattr(selection_module, "SpooledTemporaryFile", force_disk_snapshot)
    assert np.array_equal(verified_evaluation(project, bundle, evaluation)[5], expected)


def test_lazy_clip_iteration_checks_evaluation_bytes_even_if_size_and_mtime_match(experiment):
    project, bundle, evaluation, _ = experiment
    clips = verified_evaluation(project, bundle, evaluation)[4]
    path = evaluation / "clips.json"
    stat = path.stat()
    original = path.read_bytes()
    changed = original.replace(b'"sample_id": "p0"', b'"sample_id": "q0"', 1)
    assert changed != original and len(changed) == len(original)
    path.write_bytes(changed)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(ValueError, match="clips changed"):
        list(clips)
    with pytest.raises(ValueError, match="clips changed"):
        clips[0]


def test_freeze_rejects_single_judgement_with_three_deployed_heads(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    report = read_json(evaluation / "report.json")
    report["selected_candidate"] = ids[1]
    report["adoption"] = report["candidate_adoptions"][ids[1]]
    write_json(evaluation / "report.json", report); _receipt(evaluation, bundle)
    with pytest.raises(ValueError, match="deployed members/aggregation"):
        freeze(project, bundle, evaluation / "report.json")
    result = select_candidate(project, bundle, evaluation, tmp_path / "selected", ids[1])
    lock = freeze(project, result["bundle"], Path(result["evaluation"]) / "report.json")
    assert lock["selected_candidate"]["id"] == ids[1]
    assert len(lock["selected_candidate"]["members"]) == 1
    with pytest.raises(ValueError, match="frozen"):
        select_candidate(project, bundle, evaluation, tmp_path / "after_final", ids[1])


def test_competing_freezes_cannot_overwrite_the_published_final_lock(experiment, tmp_path, monkeypatch):
    from korean_openwakeword import bundle as bundle_module

    project, bundle, evaluation, ids = experiment
    selected = select_candidate(project, bundle, evaluation, tmp_path / "selected", ids[1])
    arguments = project, selected["bundle"], Path(selected["evaluation"]) / "report.json"
    lock_path = project.parent / "final_lock.json"
    publishing, release = Event(), Event()
    original_write = bundle_module.write_json

    def pause_first_write(path, value):
        if not publishing.is_set():
            publishing.set()
            assert release.wait(timeout=60)
        original_write(path, value)

    monkeypatch.setattr(bundle_module, "write_json", pause_first_write)
    with ThreadPoolExecutor(max_workers=1) as worker:
        first = worker.submit(freeze, *arguments)
        try:
            assert publishing.wait(timeout=60)
            with pytest.raises(RuntimeError, match="Writer lock exists"):
                freeze(*arguments)
            assert not lock_path.exists()
        finally:
            release.set()
        published = first.result()

    assert read_json(lock_path) == published
    original_bytes = lock_path.read_bytes()
    with pytest.raises(ValueError, match="Final lock is immutable"):
        freeze(*arguments)
    assert lock_path.read_bytes() == original_bytes


@pytest.mark.parametrize("changed", ["project", "report"])
def test_freeze_rejects_inputs_updated_after_adoption_check(experiment, tmp_path, monkeypatch, changed):
    from korean_openwakeword import evaluate as evaluation_module

    project, bundle, evaluation, ids = experiment
    selected = select_candidate(project, bundle, evaluation, tmp_path / "selected", ids[1])
    report = Path(selected["evaluation"]) / "report.json"
    changed_path = project if changed == "project" else report
    original_bytes = changed_path.read_bytes()

    def adoption_then_update(*args):
        result = adoption(*args)
        changed_path.write_bytes(original_bytes + b"\n")
        return result

    with monkeypatch.context() as patches:
        patches.setattr(evaluation_module, "adoption", adoption_then_update)
        with pytest.raises(ValueError, match="changed before freeze publication"):
            freeze(project, selected["bundle"], report)
    assert not (project.parent / "final_lock.json").exists()

    changed_path.write_bytes(original_bytes)
    lock = freeze(project, selected["bundle"], report)
    assert lock["project_config_sha256"] == digest(project)
    assert lock["development_report_sha256"] == digest(report)
    assert require_final_lock(project) == lock


def test_tune_default_and_explicit_heads_are_actually_deployed(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    threshold = read_json(evaluation / "report.json")["runtime"]["threshold"]
    default = tune(project, bundle, evaluation, tmp_path / "default", [threshold])
    explicit = tune(project, bundle, evaluation, tmp_path / "single", [threshold], candidate=ids[1])
    assert default["candidate"] == "mean" and not default["adoption"]["passed"]
    assert len(verify_bundle(default["bundle"])["members"]) == 3
    assert explicit["candidate"] == ids[1] and explicit["adoption"]["passed"]
    assert len(verify_bundle(explicit["bundle"])["members"]) == 1
    verified_evaluation(project, explicit["bundle"], explicit["evaluation"])
    assert read_json(Path(explicit["evaluation"]) / "report.json")["models"][0]["id"] == ids[1]
    criteria = adoption_criteria(load_project(project)[1])
    for result, directory in ((default, "default"), (explicit, "single")):
        assert read_json(Path(result["evaluation"]) / "report.json")["adoption_criteria"] == criteria
        assert read_json(tmp_path / directory / "comparison.json")["adoption_criteria"] == criteria


@pytest.mark.parametrize("change", ["score_hash", "candidate_hash", "columns", "duration", "final_stage"])
def test_selection_rejects_invalid_evidence(experiment, tmp_path, change):
    project, bundle, evaluation, ids = experiment
    report = read_json(evaluation / "report.json")
    if change == "score_hash":
        report["score_cache_sha256"] = "0" * 64
    elif change == "candidate_hash":
        report["candidate_definitions"][1]["members"][0]["sha256"] = "0" * 64
    elif change == "columns":
        with np.load(evaluation / "scores.npz") as cache:
            np.savez_compressed(evaluation / "scores.npz", scores=cache["scores"], offsets=cache["offsets"], model_ids=np.asarray(ids[::-1]))
        report["score_cache_sha256"] = digest(evaluation / "scores.npz")
    elif change == "duration":
        clips = read_json(evaluation / "clips.json"); clips[-1]["eligible_seconds"] = 36000
        write_json(evaluation / "clips.json", clips)
    else:
        report["stage"] = "final"
    write_json(evaluation / "report.json", report); _receipt(evaluation, bundle)
    with pytest.raises(ValueError):
        select_candidate(project, bundle, evaluation, tmp_path / "invalid", ids[1])


def test_mean_named_head_has_distinct_ensemble_identity(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    package = read_json(bundle / "manifest.json")
    original = package["members"][0]["path"]
    package["members"][0]["path"] = "models/mean.onnx"
    shutil.copyfile(bundle / original, bundle / "models/mean.onnx")
    write_json(bundle / "manifest.json", package)
    candidates = bundle_candidates(verify_bundle(bundle))
    assert candidates[0]["id"] == "mean" and candidates[0]["kind"] == "single"
    assert candidates[-1]["id"] == "_mean" and candidates[-1]["kind"] == "ensemble"


def test_bundle_rejects_selected_metadata_that_disagrees_with_actual_heads(experiment):
    project, bundle, evaluation, ids = experiment
    package = read_json(bundle / "manifest.json")
    package["selected_candidate"] = bundle_candidates(package)[1]
    write_json(bundle / "manifest.json", package)
    with pytest.raises(ValueError, match="deployed members/aggregation"):
        verify_bundle(bundle)


def test_runtime_can_be_explicitly_selected_from_candidate_bundle(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    result = select_candidate(project, bundle, evaluation, tmp_path / "selected", ids[1])
    original = read_json(project)
    outcome = select_runtime(project, result["bundle"])
    assert outcome["runtime"] == original["runtime"]
    assert read_json(project) == original


def test_final_cannot_select_a_different_candidate(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    from korean_openwakeword.evaluate import evaluate
    with pytest.raises(ValueError, match="frozen deployed candidate"):
        evaluate(project, bundle, tmp_path / "forbidden_final", stage="final", candidate=ids[1])


def test_actual_single_head_scores_and_events_match_original_evaluation(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    result = select_candidate(project, bundle, evaluation, tmp_path / "selected", ids[1])
    original = WakeWordDetector(bundle)
    single = WakeWordDetector(result["bundle"])
    from korean_openwakeword.events import EventDetector
    runtime = original.runtime
    gate = EventDetector(runtime["threshold"], runtime["consecutive_frames"], runtime["cooldown_s"])
    audio = read_json(bundle / "audio_manifest.json")[0]
    seen = 0
    with sf.SoundFile(bundle / audio["path"]) as sound:
        while True:
            frame = sound.read(1280, dtype="int16")
            if len(frame) != 1280:
                break
            score = original.score_members(frame)[1]
            actual = single.process(frame)
            decision = gate.update(float(score), (seen + 1) * .08, seen * .08 + 1e-9 >= runtime["warmup_s"])
            assert np.float32(actual["score"]).view("u4") == score.view("u4")
            assert actual["event"] == decision["event"]
            seen += 1
    assert seen > 25


def test_verified_evaluation_streams_large_metadata_and_selection_preserves_it(experiment, tmp_path, monkeypatch):
    project, bundle, evaluation, ids = experiment
    clips = read_json(evaluation / "clips.json")
    for index, row in enumerate(clips):
        row["unrecognized_source_metadata"] = {"notes": "x" * 700000, "index": index}
    write_json(evaluation / "clips.json", clips)
    _receipt(evaluation, bundle)
    from korean_openwakeword import selection
    original_read = selection.read_json
    def no_whole_archive(path):
        assert Path(path).name != "clips.json", "Large source archives must be streamed"
        return original_read(path)
    monkeypatch.setattr(selection, "read_json", no_whole_archive)
    verified = verified_evaluation(project, bundle, evaluation)
    assert isinstance(verified[4], FrozenClipRows)
    assert len(verified[4]) == len(clips)
    result = select_candidate(project, bundle, evaluation, tmp_path / "streamed", ids[1])
    from korean_openwakeword.paged_site import iter_clip_array
    for before, after in zip(clips, iter_clip_array(Path(result["evaluation"]) / "clips.json")):
        assert after == dict(before, results={ids[1]: before["results"][ids[1]]})


def test_compact_replay_retains_exact_all_model_statistics(experiment):
    project, bundle, evaluation, ids = experiment
    _, config, package, _, clips, scores, offsets, candidates = verified_evaluation(project, bundle, evaluation)
    runtime = dict(package["runtime"], threshold=.5)
    full = replay(clips, scores, offsets, ids, runtime)
    compact = _analysis_rows(clips, scores, offsets, ids, runtime)
    assert summarize(compact, config, candidates) == summarize(full, config, candidates)
    assert "calls" not in compact[0] and "events_s" not in compact[0]["results"][ids[1]]
    assert next(iter(clips))["results"] != compact[0]["results"]


def test_compare_is_explicit_read_only_and_reuses_current_summary(experiment, tmp_path, monkeypatch):
    project, bundle, evaluation, ids = experiment
    report = read_json(evaluation / "report.json")
    before = {path: digest(path) for directory in (bundle, evaluation) for path in directory.rglob("*") if path.is_file()}
    before[project] = digest(project)
    from korean_openwakeword import tune as module
    monkeypatch.setattr(module, "_analysis_rows", lambda *args, **kwargs: pytest.fail("Unchanged scores should reuse their frozen summary"))
    result = compare_cached(project, bundle, evaluation, tmp_path / "comparison", [report["runtime"]["threshold"]], candidate=ids[1])
    assert result["selection_applied"] is False and result["network_rerun"] is False
    assert result["comparisons"][0]["models"] == [next(row for row in report["models"] if row["id"] == ids[1])]
    assert not (tmp_path / "comparison/bundle").exists()
    assert before == {path: digest(path) for path in before}


def test_compare_changed_settings_matches_exact_selected_column(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    result = compare_cached(project, bundle, evaluation, tmp_path / "comparison", [.5], consecutive=[1], candidate=ids[1])
    _, config, package, _, clips, scores, offsets, candidates = verified_evaluation(project, bundle, evaluation)
    runtime = dict(package["runtime"], threshold=.5, consecutive_frames=1)
    expected = summarize(replay(clips, scores[:, [1]], offsets, [ids[1]], runtime), config, [candidates[1]])
    assert result["comparisons"][0]["models"] == expected
    selected = select_cached_configuration(project, bundle, evaluation, tmp_path / "explicit", ids[1], .5, 1, comparison=result["comparison"])
    assert selected["runtime"] == runtime and selected["network_rerun"] is False
    assert read_json(project)["runtime"] == package["runtime"]
    exported = read_json(Path(selected["evaluation"]) / "report.json")
    assert exported["models"] == expected
    verified_evaluation(project, selected["bundle"], selected["evaluation"])


@pytest.mark.parametrize("change", ["unmeasured", "candidate", "tamper", "project"])
def test_selection_requires_exact_bound_comparison_choice(experiment, tmp_path, change):
    project, bundle, evaluation, ids = experiment
    result = compare_cached(project, bundle, evaluation, tmp_path / "comparison", [.5], consecutive=[1], candidate=ids[1])
    threshold, candidate = .5, ids[1]
    if change == "unmeasured":
        threshold = .6
    elif change == "candidate":
        candidate = ids[0]
    elif change == "tamper":
        value = read_json(result["comparison"])
        value["comparisons"][0]["runtime"]["threshold"] = .6
        write_json(result["comparison"], value)
    else:
        value = read_json(project)
        value["runtime"]["threshold"] = .6
        write_json(project, value)
    with pytest.raises(ValueError):
        select_cached_configuration(project, bundle, evaluation, tmp_path / "forbidden", candidate, threshold, 1, comparison=result["comparison"])
    assert not (tmp_path / "forbidden").exists()


def test_changed_settings_require_comparison_and_final_stays_locked(experiment, tmp_path):
    project, bundle, evaluation, ids = experiment
    with pytest.raises(ValueError, match="Compare changed"):
        select_cached_configuration(project, bundle, evaluation, tmp_path / "uncompared", ids[1], .5, 1)
    write_json(Path(project).parent / "final_lock.json", {"frozen": True})
    with pytest.raises(ValueError, match="frozen"):
        compare_cached(project, bundle, evaluation, tmp_path / "final_forbidden", [.5], candidate=ids[1])

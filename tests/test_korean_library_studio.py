"""Local Studio orchestration/HTTP tests: synthetic fixtures, no downloads or GPU."""
import http.client
import errno
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import wave
from urllib.parse import urljoin

import pytest

from korean_openwakeword import studio
from korean_openwakeword.common import digest, identity, now, read_json, write_json
from korean_openwakeword.project import create_project, load_project


def page_config(page):
    return json.loads(re.search(r'<script id="koww-page-config" type="application/json">(.*?)</script>', page).group(1))


class Worker:
    def __init__(self, pid, request, identities):
        self.pid, self.request_path, self.identities = pid, Path(request), identities
        self.returncode = None

    def poll(self):
        return self.returncode

    def finish(self, output=None, *, error=None, **overrides):
        request = read_json(self.request_path)
        result = {"task_id": request["task_id"], "request_sha256": digest(self.request_path),
                  "config_sha256": request["config_sha256"], "result_config_sha256": digest(request["project"]),
                  "result": output or {"state": "completed"}, "completed_at": now()}
        if error:
            result["error"] = error
        result.update(overrides)
        write_json(request["result_path"], result)
        self.returncode = 1 if error else 0
        self.identities.pop(self.pid, None)
        return Path(request["result_path"])


class Workers:
    def __init__(self):
        self.items, self.identities, self.calls = [], {}, []

    def __call__(self, args, **kwargs):
        assert args[1:3] == ["-m", "korean_openwakeword.studio_worker"]
        self.calls.append((args, kwargs))
        worker = Worker(41000 + len(self.items), args[-1], self.identities)
        self.items.append(worker)
        self.identities[worker.pid] = "birth-" + str(worker.pid)
        return worker


@pytest.fixture
def manager(tmp_path, monkeypatch):
    workers = Workers()
    monkeypatch.setattr(studio, "process_identity", lambda pid: workers.identities.get(pid))
    service = studio.StudioManager(tmp_path / "workspace", popen=workers)
    service.workers = workers
    yield service
    service.close()


def create(manager, **kwargs):
    return manager.create({"wakeword": "보라야", "preset": "check", **kwargs})


def put_state(manager, project_id, **changes):
    state = manager._load(project_id)
    state.update(changes)
    manager._save(state)
    return state


def reference_queue(manager, project_id, *, kind="references"):
    state = manager._load(project_id)
    root, config = load_project(state["project"])
    audio = root / "data" / "fixture.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00" * 1600)
    queue = root / "review" / "fixture.jsonl"
    row = {"sample_id": "fixture-1", "path": str(audio.relative_to(root)), "sha256": digest(audio),
           "text": "검수 프로토콜용 합성 시험 자료", "voice_family_id": "fixture-family",
           "generation_method": "clone", "tts_settings_id": identity(config["tts"])}
    queue.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    descriptor = {"id": "fixture", "kind": kind, "queue": str(queue), "queue_sha256": digest(queue)}
    put_state(manager, project_id, status="waiting_review", index=0,
              plan=[{"id": "fixture_review", "label": "시험 검수", "kind": "review"}],
              results={"fixture_review": {"state": "waiting_review", "reviews": [descriptor]}}, auto_continue=False)
    return audio, queue


@pytest.mark.parametrize("preset,originals,rounds,updates,korean", [
    ("check", 1000, 1, 10000, 1), ("trial", 20000, 3, 50000, 500),
    ("production", 100000, 5, 100000, 1500)])
def test_create_presets_only_configure_without_work(manager, preset, originals, rounds, updates, korean):
    view = create(manager, preset=preset)
    state = manager._load(view["id"])
    _, config = load_project(state["project"])
    assert config["targets"]["positive_originals"] == originals
    assert config["augmentation_rounds"] == rounds
    assert config["training"]["updates"] == updates
    assert config["targets"]["korean_hours"] == pytest.approx(korean)
    assert config["audio_storage_policy"] == "canonical_flac_only_v1"
    assert "common_download_policy" not in config
    assert "common_download_policy" not in state["settings"]
    assert view["status"] == "ready" and not manager.workers.items
    assert not (Path(state["project"]).parent / "final_lock.json").exists()



def test_new_official_example_selection_policy_is_frozen_but_not_added_to_legacy_resume(manager):
    view = create(manager)
    state = manager._load(view["id"])
    assert state["settings"]["official_noise_acquisition_policy"] == "selective_fma_small_v1"
    assert read_json(state["project"])["official_noise_acquisition_policy"] == "selective_fma_small_v1"
    registered = manager.create({"wakeword": "다음아", "preset": "check"})
    legacy_state = manager._load(registered["id"])
    legacy = Path(legacy_state["project"])
    config = read_json(legacy)
    config.pop("official_noise_acquisition_policy")
    write_json(legacy, config)
    legacy_state["settings"].pop("official_noise_acquisition_policy")
    manager._save(legacy_state)
    before = digest(legacy)
    attached = manager.create({"wakeword": "다음아", "preset": "check"})
    attached_state = manager._load(attached["id"])
    assert "official_noise_acquisition_policy" not in attached_state["settings"]
    assert digest(legacy) == before


def test_retired_common_transport_is_preserved_on_resume_without_rewriting_config(manager):
    registered = manager.create({"wakeword": "다음아", "preset": "check"})
    saved_state = manager._load(registered["id"])
    project = Path(saved_state["project"])
    config = read_json(project)
    config["common_download_policy"] = "selected_common_zip_v1"
    write_json(project, config)
    saved_state["settings"]["common_download_policy"] = "selected_common_zip_v1"
    manager._save(saved_state)
    before = project.read_bytes()
    view = manager.create({"wakeword": "다음아", "preset": "check"})
    saved = manager._load(view["id"])
    assert saved["settings"]["common_download_policy"] == "selected_common_zip_v1"
    assert view["status"] == "ready"
    assert project.read_bytes() == before


def test_automatic_training_view_separates_targets_candidates_admissions_and_nominal_features(manager):
    view = create(manager)
    state = manager._load(view["id"])
    assert state["settings"]["material_acquisition_policy"] == "automatic_v3"
    state["results"].update({
        "data_download": {"result": {"candidate_unique_hours": {"generic_negative": 0, "korean_negative": 1.1},
                                    "generic_feature_import": {"publisher_declared_hours": 2000},
                                    "automatic_source_preparation": {"storage_policy": "canonical_flac_only_v1",
                                        "canonical_storage_bytes": 4096, "source_storage_bytes": 8192,
                                        "retired_original_bytes": 16384, "acquired_original_peak_bytes": 32768}}},
        "data_connect": {"result": {"admitted_unique_hours": {"generic_negative": 0, "korean_negative": 1}}}})
    actual = manager.describe(state)["training_materials"]
    assert actual["targets"] == {"generic_negative": 2000, "korean_negative": 1}
    assert actual["candidate"] == {"generic_negative": 0, "korean_negative": 1.1}
    assert actual["admitted"] == {"generic_negative": 0, "korean_negative": 1}
    assert actual["generic_publisher_nominal_hours"] == 2000
    assert actual["storage"]["canonical_storage_bytes"] == 4096
    assert actual["storage"]["source_storage_bytes"] == 8192
    state["settings"].pop("material_acquisition_policy")
    assert "training_materials" not in manager.describe(state)


def test_recipes_preview_has_three_budgets_known_sources_and_no_network(manager):
    recipes = manager.recipes()
    assert [row["id"] for row in recipes["presets"]] == ["check", "trial", "production"]
    assert all(row["known_download_bytes"] > 0 for row in recipes["presets"])
    assert all(row["assets"] or row.get("automatic_source_plan", {}).get("components")
               for row in recipes["presets"])
    assert all(row["material_acquisition_policy"] == "automatic_v3" for row in recipes["presets"])
    assert all(row["human_review_required"] is False for row in recipes["presets"])
    assert all(row["custom_material_human_review_required"] is True for row in recipes["presets"])
    assert all(row["material_review_policy"] == "library_fixed_sources_v1" for row in recipes["presets"])
    policies = [row["evaluation_policy"] for row in recipes["presets"]]
    assert all(policy == policies[0] for policy in policies)
    assert policies[0]["validation_originals"] == 2000
    assert manager.workers.calls == []


def test_recipe_and_saved_project_share_dependency_requirements(manager, monkeypatch):
    from korean_openwakeword import studio_steps
    from korean_openwakeword.gpu_runtime_install import PINS

    monkeypatch.setattr(studio_steps, "_recommended_dependency_backend", lambda: "cu128")
    setup = manager.recipes()["dependency_setup"]
    assert setup["recommended_backend"] == "cu128"
    common = ["qwen-tts==0.1.1", "onnx>=1.16", "openwakeword==0.6.0"]
    cpu_torch = "2.8.0" if sys.platform == "darwin" else "2.8.0+cpu"
    runtime = [f"{name}=={version}" for name, version in PINS.items()]
    assert setup["packages"] == {
        "cpu": [f"torch=={cpu_torch}", f"torchaudio=={cpu_torch}", *common],
        "cu128": ["torch==2.8.0+cu128", "torchaudio==2.8.0+cu128", *common, "faster-qwen3-tts==0.2.6", *runtime],
    }
    assert setup["evaluation_runtime_packages"] == runtime

    def unexpected_probe():
        raise AssertionError("Project polling must not probe NVIDIA hardware")

    monkeypatch.setattr(studio_steps, "_recommended_dependency_backend", unexpected_probe)
    for word, choice in (("보라야", {}), ("가영아", {"dependency_backend": "cu128"})):
        backend = "cu128"
        view = create(manager, wakeword=word, navigation_checkpoints=True, **choice)
        assert view["dependency_backend"] == backend
        assert view["dependency_setup_selected"] is True
        assert view["dependency_packages"] == setup["packages"][backend]
        assert view["dependency_download_bytes"] == setup["download_bytes"][backend]
        assert view.get("evaluation_runtime_packages", []) == (runtime if backend == "cu128" else [])
        assert view["navigation_checkpoint"] == {"policy": "explicit_story_v1", "step": "downloads", "state": "awaiting_start"}
        assert manager._load(view["id"])["inputs"] == {"dependency_backend": backend}
    assert manager.workers.calls == []

    manager.start(view["id"])
    request = read_json(manager.workers.items[0].request_path)
    assert request["stage"] == "frontend"
    assert request["context"]["inputs"] == {"dependency_backend": "cu128"}


def test_download_setup_rows_follow_the_current_worker_and_survive_completion(manager, monkeypatch):
    monkeypatch.delenv("KOWW_GPU_RUNTIME_PATH", raising=False)
    project = create(manager, navigation_checkpoints=True, dependency_backend="cu128")
    project_id = project["id"]
    planned = {row["id"]: row["state"] for row in project["download_setup_items"]}
    assert planned["torch"] == planned["onnxruntime-gpu"] == planned["frontend-assets"] == "waiting"
    assert all(row.get("filename") for row in project["download_files"] if row["id"].startswith("base:"))

    manager.start(project_id)
    state = manager._load(project_id)
    log = Path(state["job"]["log"])
    log.write_text("필요한 학습 패키지 설치: torch==2.8.0+cu128 torchaudio==2.8.0+cu128 --index-url https://download.pytorch.org/whl/cu128\n"
                   "Downloading https://download.pytorch.org/whl/cu128/torch-2.8.0%2Bcu128-cp312-win_amd64.whl (3461.4 MB)\n",
                   encoding="utf-8")
    phase = "environment_install"
    monkeypatch.setattr(manager, "_owned_task_progress", lambda *_: {"phase": phase})
    view = manager.describe(state)
    rows = {row["id"]: row for row in view["download_setup_items"]}
    assert rows["environment-check"]["state"] == "complete"
    assert rows["torch"]["state"] == "installing"
    assert rows["torch"]["filename"] == "torch-2.8.0+cu128-cp312-win_amd64.whl"
    assert rows["torchaudio"]["state"] == rows["qwen-tts"]["state"] == "waiting"
    assert view["progress"]["setup_items"] == view["download_setup_items"]

    with log.open("a", encoding="utf-8") as output:
        output.write("Installing collected packages: torch, torchaudio\n")
    rows = {row["id"]: row for row in manager.describe(state)["download_setup_items"]}
    assert rows["torch"]["state"] == rows["torchaudio"]["state"] == "installing"
    assert "filename" not in rows["torch"]

    with log.open("a", encoding="utf-8") as output:
        output.write("필요한 학습 패키지 설치: onnx>=1.16\n")
    rows = {row["id"]: row for row in manager.describe(state)["download_setup_items"]}
    assert rows["torch"]["state"] == rows["torchaudio"]["state"] == rows["qwen-tts"]["state"] == "complete"
    assert rows["onnx"]["state"] == "installing"

    phase = "environment_onnx"
    rows = {row["id"]: row for row in manager.describe(state)["download_setup_items"]}
    assert rows["onnxruntime-gpu"]["state"] == "complete"
    assert rows["environment-onnx"]["state"] == "installing"
    phase = "frontend_assets"
    rows = {row["id"]: row for row in manager.describe(state)["download_setup_items"]}
    assert rows["environment-onnx"]["state"] == "complete"
    assert rows["frontend-assets"]["state"] == "installing"

    manager.workers.items[0].finish()
    assert manager._finish_job(state)
    assert all(row["state"] == "complete" for row in manager.describe(state)["download_setup_items"])


@pytest.mark.parametrize("first_backend", [None, "cu128"])
def test_dependency_choice_does_not_rewrite_a_matched_model(manager, first_backend):
    original = create(manager, **({"dependency_backend": first_backend} if first_backend is not None else {}))
    path = manager._path(original["id"])
    contents = path.read_bytes()
    matched = create(manager, dependency_backend="cu128")
    assert matched["id"] == original["id"]
    assert matched["dependency_backend"] == "cu128"
    assert matched["dependency_setup_selected"] is True
    assert path.read_bytes() == contents


def test_gpu_workflow_cannot_resume_a_started_cpu_project(manager):
    original = create(manager)
    project_id = original["id"]
    put_state(manager, project_id, index=1, status="paused", inputs={"dependency_backend": "cpu"})
    before = manager._path(project_id).read_bytes()
    with pytest.raises(ValueError, match="CPU 연산에 묶여"):
        manager.start(project_id)
    assert manager._path(project_id).read_bytes() == before
    assert not manager.workers.items
    replacement = create(manager)
    assert replacement["id"] != project_id and replacement["dependency_backend"] == "cu128"
    assert manager._path(project_id).read_bytes() == before


@pytest.mark.parametrize("device", ["cuda", "cuda:0", "cuda:1", "cpu"])
def test_training_worker_preserves_only_cuda_checkpoints_for_gpu_studio(tmp_path, device):
    from korean_openwakeword.studio_worker import _training_torch_backend

    seed = 20260928
    contract = tmp_path / "runs/studio_run" / f"member1_seed{seed}" / "contract.json"
    write_json(contract, {"device": device, "versions": {"torch": "2.8.0+cu128"}})
    config = {"training": {"seeds": [seed]}}
    if device == "cpu":
        with pytest.raises(ValueError, match="CPU 연산에 묶여"):
            _training_torch_backend(tmp_path, config, "cu128")
    else:
        assert _training_torch_backend(tmp_path, config, "cu128") == "cu128"


def test_existing_dependency_prompt_still_submits_and_resumes_frontend(manager):
    original = create(manager, navigation_checkpoints=True)
    manager.start(original["id"])
    manager.workers.items[-1].finish({"state": "waiting_input", "input_kind": "dependency_setup",
                                      "message": "CPU 또는 NVIDIA GPU를 선택하세요."})
    manager.tick()
    waiting = manager.describe(manager._load(original["id"]))
    assert waiting["input"]["kind"] == "dependency_setup"
    assert waiting["next_action"] == waiting["input"]["description"]
    assert waiting["dependency_backend"] == "cu128"
    assert waiting["dependency_setup_selected"] is True

    resumed = manager.submit_input(original["id"], {"dependency_backend": "cu128"})
    assert resumed["dependency_backend"] == "cu128"
    assert resumed["dependency_setup_selected"] is True
    request = read_json(manager.workers.items[-1].request_path)
    assert request["stage"] == "frontend"
    assert request["context"]["inputs"] == {"dependency_backend": "cu128"}


def test_gpu_install_can_be_deferred_before_installation_and_after_failure(manager):
    project = create(manager, navigation_checkpoints=True, dependency_backend="cu128")
    project_id = project["id"]
    before = manager._path(project_id).read_bytes()
    with pytest.raises(ValueError, match="NVIDIA GPU"):
        manager.submit_input(project_id, {"dependency_backend": "cpu", "defer_dependency_install": True})
    assert manager._path(project_id).read_bytes() == before
    project = manager.submit_input(project_id, {"dependency_backend": "cu128", "defer_dependency_install": True})
    assert project["dependency_backend"] == "cu128" and project["dependency_backend_editable"]
    assert project["dependency_install_pending"] and not manager.workers.items
    assert project["evaluation_runtime_packages"]
    assert any(row["id"] == "onnxruntime-gpu" for row in project["download_setup_items"])

    with pytest.raises(ValueError, match="선택이나 현재 단계가 바뀌었습니다"):
        manager.start(project_id, expected_dependency_backend="cpu")
    assert not manager.workers.items
    launched = manager.start(project_id, expected_dependency_backend="cu128")
    assert not launched["dependency_backend_editable"]
    first = manager.workers.items[0]
    assert read_json(first.request_path)["context"]["inputs"]["dependency_backend"] == "cu128"
    with pytest.raises(ValueError, match="학습 도구"):
        manager.submit_input(project_id, {"dependency_backend": "cu128", "defer_dependency_install": True})

    first.finish(error={"message": "설치 실패"})
    manager.tick()
    retry = manager.submit_input(project_id, {"dependency_backend": "cu128", "defer_dependency_install": True})
    assert retry["status"] == "paused" and not retry["error"] and retry["dependency_install_pending"]
    manager.tick()
    assert len(manager.workers.items) == 1
    with pytest.raises(ValueError, match="선택이나 현재 단계가 바뀌었습니다"):
        manager.start(project_id, expected_evaluation_backend="cpu")
    manager.start(project_id, expected_dependency_backend="cu128")
    second = read_json(manager.workers.items[1].request_path)
    assert second["context"]["inputs"]["dependency_backend"] == "cu128"


def test_studio_evaluation_uses_gpu_and_rejects_override(manager, http_server):
    selection, archived, expected = "cu128", "cpu", "cuda"
    project = create(manager, dependency_backend=selection)
    project_id = project["id"]
    original = manager._load(project_id)
    stage_index = next(index for index, step in enumerate(original["plan"]) if step["id"] == "evaluation")
    inputs = {**original["inputs"], "evaluation_backend": archived}
    put_state(manager, project_id, index=stage_index, status="error", inputs=inputs, error={"message": "평가 검사 실패"})
    directory = Path(original["project"]).parent / "reports/studio_evaluation/_evaluation_work"
    directory.mkdir(parents=True)
    checkpoint = directory / "checkpoint.json"
    checkpoint.write_bytes(b"existing GPU checkpoint bytes")

    state = manager._load(project_id)
    view = manager.describe(state)
    assert view["evaluation_backend"] == expected and "evaluation_backend_editable" not in view
    headers = {"X-Koww-Token": manager.token}
    route = f"/api/projects/{project_id}"
    before = manager._path(project_id).read_bytes()
    status, body, _ = http_server(route + "/input", "POST", {"evaluation_backend": archived}, headers=headers)
    assert status == 400 and "NVIDIA GPU" in json.loads(body)["error"]
    status, body, _ = http_server(route + "/resume", "POST", {"expected_evaluation_backend": archived}, headers=headers)
    assert status == 400 and "선택이나 현재 단계가 바뀌었습니다" in json.loads(body)["error"]
    assert manager._path(project_id).read_bytes() == before
    assert not manager.workers.items
    status, body, _ = http_server(route + "/resume", "POST", {"expected_evaluation_backend": expected}, headers=headers)
    assert status == 200 and json.loads(body)["evaluation_backend"] == expected
    request = read_json(manager.workers.items[0].request_path)
    assert request["context"]["inputs"] == inputs
    assert request["settings"] == original["settings"]
    assert checkpoint.read_bytes() == b"existing GPU checkpoint bytes"


@pytest.mark.parametrize("checkpoint", ["navigation_checkpoints", "download_checkpoint"])
def test_deferred_dependency_choice_waits_for_download_start_even_after_retry(manager, checkpoint):
    original = create(manager, **{checkpoint: True})
    project_id = original["id"]
    manager.start(project_id)
    backend = "cu128"
    for worker_count in (1, 2):
        manager.workers.items[-1].finish({"state": "waiting_input", "input_kind": "dependency_setup",
                                         "recommended_backend": "cu128"})
        manager.tick()
        waiting_state = manager._load(project_id)
        waiting = manager.describe(waiting_state)
        assert waiting["input"]["recommended_backend"] == "cu128"
        assert waiting["dependency_setup"]["recommended_backend"] == "cu128"
        assert waiting["dependency_setup"]["packages"][backend]
        assert not waiting["dependency_install_pending"]
        checkpoint_key = "navigation_checkpoint" if checkpoint == "navigation_checkpoints" else checkpoint
        assert waiting[checkpoint_key]["state"] == "running"

        saved = manager.submit_input(project_id, {"dependency_backend": backend, "defer_dependency_install": True})
        saved_state = manager._load(project_id)
        assert saved["status"] == "paused"
        assert saved["dependency_backend"] == backend and saved["dependency_setup_selected"]
        assert saved["dependency_install_pending"] and "input" not in saved
        assert saved[checkpoint_key] == waiting[checkpoint_key]
        assert saved_state["history"] == waiting_state["history"]
        assert saved_state["input_submitted"] and not saved_state["auto_continue"]
        manager.tick()
        assert len(manager.workers.items) == worker_count

        launched = manager.start(project_id)
        assert launched["status"] == "running" and not launched["dependency_install_pending"]
        assert len(manager.workers.items) == worker_count + 1
        request = read_json(manager.workers.items[-1].request_path)
        assert request["stage"] == "frontend"
        assert request["context"]["inputs"] == {"dependency_backend": backend}


@pytest.mark.parametrize("input_kind,backend,flag", [
    ("generation_policy", "cu128", True), ("dependency_setup", "gpu", True), ("dependency_setup", "cu128", "true"),
])
def test_invalid_deferred_dependency_input_leaves_project_unchanged(manager, input_kind, backend, flag):
    original = create(manager, navigation_checkpoints=True)
    project_id = original["id"]
    manager.start(project_id)
    manager.workers.items[-1].finish({"state": "waiting_input", "input_kind": input_kind})
    manager.tick()
    path = manager._path(project_id)
    before = path.read_bytes()
    with pytest.raises(ValueError, match="학습 도구|NVIDIA GPU"):
        manager.submit_input(project_id, {"dependency_backend": backend, "defer_dependency_install": flag})
    assert path.read_bytes() == before
    assert len(manager.workers.items) == 1


@pytest.mark.parametrize("backend", [None, True, 5, [], "cuda", "cpu", "CPU", ""])
def test_invalid_dependency_backend_does_not_create_project(manager, backend):
    with pytest.raises(ValueError, match="NVIDIA GPU"):
        create(manager, dependency_backend=backend)
    assert not manager.registry["projects"]
    assert not (manager.workspace / "models").exists()
    assert manager.workers.calls == []


@pytest.mark.parametrize("version", [1, 2, 3, 4])
def test_new_common_benchmark_is_separate_and_saved_protocol_remains_readable(manager, version):
    from korean_openwakeword.studio_steps import common_evaluation_policy
    view = create(manager)
    state = manager._load(view["id"])
    old_policy = common_evaluation_policy(version)
    state["settings"]["evaluation_policy"] = old_policy
    for key in ("validation_originals", "validation_references", "noise_sections"):
        state["settings"][key] = old_policy[key]
    config = read_json(state["project"])
    config["targets"]["validation_originals"] = old_policy["validation_originals"]
    write_json(state["project"], config)
    state["config_sha256"] = digest(state["project"])
    manager._save(state)
    path = manager._path(view["id"])
    original = path.read_bytes()
    configuration = Path(state["project"]).read_bytes()
    new_run = create(manager)
    assert new_run["id"] != view["id"]
    assert new_run["directory"] != view["directory"]
    assert manager._load(new_run["id"])["settings"]["evaluation_policy"] == common_evaluation_policy(5)
    assert manager.describe(manager._load(view["id"]))["id"] == view["id"]
    assert manager._load(view["id"])["settings"]["evaluation_policy"] == old_policy
    assert path.read_bytes() == original
    assert Path(state["project"]).read_bytes() == configuration
    assert manager.workers.calls == []


def test_shared_evaluation_scope_reports_real_negative_hours_and_final_pending(manager):
    project = create(manager)
    state = manager._load(project["id"])
    state.update(status="completed", index=len(state["plan"]), results={
        "evaluation": {"state": "completed", "result": {"report": {"models": [
            {"id": "mean", "negative": {"hours": .25}}]}}}})
    view = manager.describe(state)
    assert view["evaluation_policy_sha256"] == identity(state["settings"]["evaluation_policy"])
    assert view["results"]["negative_hours"] == .25
    assert "0.25시간" in view["results"]["scope"] and "미완료" in view["results"]["scope"]
    assert view["results"]["independent_Final_completed"] is False
    assert "공통 개발 평가" in view["results"]["scope"]


@pytest.mark.parametrize("payload", [
    {"wakeword": None}, {"wakeword": 123}, {"preset": ["check"]},
    {"advanced": 123}, {"directory": 123}])
def test_invalid_create_types_are_actionable_validation_errors(manager, payload):
    with pytest.raises(ValueError):
        create(manager, **payload)
    assert manager.registry["projects"] == {}


def test_invalid_rounds_never_leave_an_unregistered_partial_project(manager, tmp_path):
    target = manager.workspace / "models" / "model_0001"
    with pytest.raises(ValueError):
        create(manager, advanced={"augmentation_rounds": 2})
    assert not (target / "project.json").exists()
    assert manager.registry["projects"] == {}


@pytest.mark.parametrize("path", [".codex/models", ".git/models", "custom-models"])
def test_creation_rejects_caller_storage_paths(manager, tmp_path, path):
    target = tmp_path / path
    with pytest.raises(ValueError, match="자동"):
        create(manager, directory=str(target))
    assert not target.exists()


def test_registered_project_never_silently_accepts_conflicting_word(manager):
    first = create(manager)
    project = Path(manager._load(first["id"])["project"])
    before = digest(project)
    second = create(manager, wakeword="다른호출어")
    assert first["id"] != second["id"]
    assert Path(second["directory"]).name == "model_0002"
    assert digest(project) == before


def test_conflicting_unregistered_or_nonempty_directory_is_not_overwritten(manager):
    target = manager.workspace / "models" / "보라야"
    project = create_project(target, "춘식아", "other")
    before = digest(project)
    created = create(manager)
    assert Path(created["directory"]) != target
    assert digest(project) == before
    unrelated = manager.workspace / "models" / "다음아"
    unrelated.mkdir()
    (unrelated / "important.txt").write_text("keep", encoding="utf-8")
    created = create(manager, wakeword="다음아")
    assert Path(created["directory"]) != unrelated
    assert (unrelated / "important.txt").read_text() == "keep"


def test_final_locked_unregistered_project_is_preserved_without_adoption(manager):
    target = manager.workspace / "models" / "보라야"
    project = create_project(target, "보라야", "standalone", positive_originals=1000,
                             augmentation_rounds=1, updates=10000)
    write_json(target / "final_lock.json", {"state": "frozen"})
    before = digest(project)
    view = create(manager)
    assert Path(view["directory"]) != target
    assert digest(project) == before


def test_duplicate_start_and_single_active_project_guard(manager):
    first = create(manager)
    manager.start(first["id"])
    manager.start(first["id"])
    assert len(manager.workers.items) == 1
    second = create(manager, wakeword="다음아")
    with pytest.raises(ValueError, match="다른 모델 학습"):
        manager.start(second["id"])
    assert len(manager.workers.items) == 1


def test_automatic_order_cooperative_pause_and_resume(manager):
    project = create(manager)
    plan = [{"id": sid, "label": sid, "kind": "task"} for sid in ("frontend", "features", "results")]
    put_state(manager, project["id"], plan=plan)
    manager.start(project["id"])
    manager.workers.items[0].finish()
    manager.tick()
    assert read_json(manager.workers.items[1].request_path)["stage"] == "features"
    assert manager.pause(project["id"])["status"] == "pausing"
    manager.workers.items[1].finish()
    manager.tick()
    assert manager._load(project["id"])["status"] == "paused"
    assert len(manager.workers.items) == 2
    manager.start(project["id"])
    manager.workers.items[2].finish()
    manager.tick()
    assert manager._load(project["id"])["status"] == "completed"
    assert [entry["stage"] for entry in manager._load(project["id"])["history"]] == ["frontend", "features", "results"]


def test_completed_legacy_project_never_blocks_next_project_or_rewrites_history(manager):
    first = create(manager)
    state = put_state(manager, first["id"], status="completed", index=19,
                      auto_continue=True, implementation_id="historical-version")
    path = manager._path(first["id"])
    preserved = path.read_bytes()
    second = create(manager, wakeword="다음아")
    assert manager.start(second["id"])["status"] == "running"
    assert len(manager.workers.items) == 1
    assert path.read_bytes() == preserved
    assert manager.start(first["id"])["status"] == "completed"
    assert path.read_bytes() == preserved


def test_last_stage_clears_automatic_schedule_and_fixes_completion_time(manager):
    view = create(manager)
    put_state(manager, view["id"], plan=[{"id": "frontend", "label": "one", "kind": "task"}])
    manager.start(view["id"])
    finished = manager.workers.items[-1].finish(completed_at="2026-10-23T03:00:00+00:00")
    manager.tick()
    state = manager._load(view["id"])
    assert state["status"] == "completed" and state["auto_continue"] is False
    assert state["completed_at"] == read_json(finished)["completed_at"]


def _paused_after_first_stage(manager):
    view = create(manager)
    manager.start(view["id"])
    manager.pause(view["id"])
    manager.workers.items[-1].finish()
    manager.tick()
    assert manager._load(view["id"])["status"] == "paused"
    return view


def refactor_previous_state(manager, revision):
    fixtures = Path(__file__).parent / "fixtures"
    previous = read_json(fixtures / "refactor_previous_contracts.json")[revision]
    # The receipt for this archived workflow binds the whole source snapshot
    # to SHA-256 ba671aa5ae76d95e57aff9928e59963c025a530a2c7c7a07de58c715ca8576c3.
    # Pin its audited destination so newer releases do not broaden migration.
    target = read_json(fixtures / "refactor_target_contract.json")
    manager._implementation_id = target["implementation_id"]
    manager._execution_contract = target["execution_contract"]
    project_id = create(manager)["id"]
    state = manager._load(project_id)
    state.update(status="paused", implementation_id=previous["implementation_id"])
    state["execution_contract"] = {
        **previous["execution_contract"], "settings_sha256": identity(state["settings"]),
        "plan_sha256": identity(state["plan"]),
    }
    manager._save(state)
    return state


@pytest.mark.parametrize("revision,scope", [("6b33b72", "stable_workflow"), ("df33394", "frontend_only")])
def test_refactor_migration_only_rebinds_verified_previous_workflow(manager, revision, scope):
    state = refactor_previous_state(manager, revision)
    root = Path(state["project"]).parent
    setup = root / "reports" / "setup_summary.json"
    write_json(setup, {"frontend": "preserved"})
    protected = {path: digest(path) for path in (setup, root / "project.json", root / "approval.json", root / "voices.json")}
    previous = manager._path(state["id"]).read_bytes()

    view = manager._migration_view(state)
    assert view["audited_refactor_update"]["scope"] == scope
    outcome = manager.migrate(state["id"])
    assert outcome["status"] == "paused" and not manager.workers.items
    saved = manager._load(state["id"])
    receipt = read_json(saved["migrations"][-1]["path"])
    assert receipt["audited_refactor_update"] == view["audited_refactor_update"]
    assert Path(receipt["previous_workflow"]["path"]).read_bytes() == previous
    assert saved["execution_contract"]["computation_sha256"] == manager._execution_contract["computation_sha256"]
    assert all(digest(path) == sha for path, sha in protected.items())


@pytest.mark.parametrize("change", ["source_stage", "newer_frontend_output", "nonempty_manifest", "final_lock"])
def test_refactor_migration_rejects_scope_or_contract_changes(manager, change):
    revision = "6b33b72" if change == "final_lock" else "df33394"
    state = refactor_previous_state(manager, revision)
    assert manager._migration_view(state)["state"] == "available"
    root = Path(state["project"]).parent
    if change == "source_stage":
        state["execution_contract"]["stages"]["frontend"] = "0" * 64
        manager._save(state)
    elif change == "newer_frontend_output":
        write_json(root / "runs" / "new_stage.json", {"protected": True})
    elif change == "nonempty_manifest":
        (root / "data" / "positive" / "train.jsonl").write_text('{}\n', encoding="utf-8")
    else:
        write_json(root / "final_lock.json", {"protected": True})
    before = manager._path(state["id"]).read_bytes()
    assert manager._migration_view(state)["state"] == "blocked"
    with pytest.raises(ValueError):
        manager.migrate(state["id"])
    assert manager._path(state["id"]).read_bytes() == before


@pytest.mark.parametrize("tamper", [False, True])
def test_optional_hard_migration_preserves_existing_workload_and_completed_receipts(manager, tamper):
    from korean_openwakeword.project import BATCH

    contracts = read_json(Path(__file__).parent / "fixtures/optional_hard_main_contracts.json")
    view = _paused_after_first_stage(manager)
    state = manager._load(view["id"])
    manager._execution_contract = contracts["current"]
    previous = contracts["previous"]
    if tamper:
        previous["stages"]["training"] = "0" * 64
    state["implementation_id"] = "previous-public-main"
    state["execution_contract"] = {**previous, "settings_sha256": identity(state["settings"]),
                                   "plan_sha256": identity(state["plan"])}
    manager._save(state)
    project = Path(state["project"])
    prior_config = project.read_bytes()
    prior_workflow = manager._path(view["id"]).read_bytes()
    if tamper:
        assert manager._migration_view(state)["state"] == "blocked"
        with pytest.raises(ValueError):
            manager.migrate(view["id"])
        assert manager._path(view["id"]).read_bytes() == prior_workflow
    else:
        update = manager._migration_view(state)
        assert update["audited_refactor_update"]["scope"] == "stable_workflow"
        manager.migrate(view["id"])
        saved = manager._load(view["id"])
        assert saved["settings"] == state["settings"]
        assert saved["plan"] == state["plan"]
        assert saved["history"] == state["history"]
        receipt = read_json(saved["migrations"][-1]["path"])
        assert Path(receipt["previous_workflow"]["path"]).read_bytes() == prior_workflow
    assert project.read_bytes() == prior_config
    assert load_project(project)[1]["batch"] == BATCH


def test_compatible_update_is_explicit_hash_verified_and_preserves_existing_outputs(manager, monkeypatch):
    view = _paused_after_first_stage(manager)
    state = manager._load(view["id"])
    before = manager._path(view["id"]).read_bytes()
    project_before = Path(state["project"]).read_bytes()
    history_before, inputs_before = state["history"], state["inputs"]
    manager._implementation_id = "compatible-ui-patch"
    monkeypatch.setattr(studio, "_implementation", lambda: manager._implementation_id)  # Simulate a freshly restarted runtime.
    assert manager.describe(state)["migration"]["state"] == "available"
    with pytest.raises(ValueError, match="업데이트 적용 후 이어가기"):
        manager.start(view["id"])
    assert manager._path(view["id"]).read_bytes() == before
    migrated = manager.migrate(view["id"])
    after = manager._load(view["id"])
    assert migrated["migration"] is None and len(manager.workers.items) == 1
    assert Path(after["project"]).read_bytes() == project_before
    assert after["history"] == history_before and after["inputs"] == inputs_before
    evidence = read_json(after["migrations"][-1]["path"])
    assert digest(after["migrations"][-1]["path"]) == after["migrations"][-1]["sha256"]
    assert Path(evidence["previous_workflow"]["path"]).read_bytes() == before
    assert evidence["history_sha256"] == identity(history_before)
    manager.start(view["id"])
    assert len(manager.workers.items) == 2


def test_compatibility_blocks_changed_future_computation_but_ignores_completed_stage(manager):
    view = _paused_after_first_stage(manager)
    state = manager._load(view["id"])
    manager._execution_contract = json.loads(json.dumps(manager._execution_contract))
    manager._implementation_id = "changed-code"
    manager._execution_contract["stages"]["frontend"] = "changed-only-finished-stage"
    assert manager.describe(state)["migration"]["state"] == "available"
    manager._execution_contract["stages"]["training"] = "changed-training"
    assert manager.describe(state)["migration"]["state"] == "blocked"
    original = manager._path(view["id"]).read_bytes()
    with pytest.raises(ValueError, match="남은 단계"):
        manager.migrate(view["id"])
    assert manager._path(view["id"]).read_bytes() == original


@pytest.mark.parametrize("saved_format", [None, "flac"])
def test_development_format_update_only_rebinds_legacy_wav_projects(manager, monkeypatch, saved_format):
    from korean_openwakeword import studio

    view = _paused_after_first_stage(manager)
    project_id = view["id"]
    state = manager._load(project_id)
    current = manager._execution_contract["stages"]["development"]
    monkeypatch.setattr(studio, "_DEVELOPMENT_LEGACY_WAV_STAGES", {current: "verified-wav-predecessor"})
    state["implementation_id"] = "wav-predecessor"
    if saved_format is None:
        state["settings"].pop("development_audio_format")
    else:
        state["settings"]["development_audio_format"] = saved_format
    state["execution_contract"]["settings_sha256"] = identity(state["settings"])
    state["execution_contract"]["stages"]["development"] = "verified-wav-predecessor"
    write_json(manager._path(project_id), state)
    expected = state["settings"].copy()

    if saved_format is None:
        assert manager.describe(manager._load(project_id))["migration"]["state"] == "available"
        manager.migrate(project_id)
        migrated = manager._load(project_id)
        assert migrated["settings"] == expected
        assert migrated["history"] == state["history"]
        assert migrated["execution_contract"]["stages"]["development"] == current
    else:
        assert manager.describe(manager._load(project_id))["migration"]["state"] == "blocked"


@pytest.mark.parametrize("tamper", ["settings", "plan", "history", "project"])
def test_compatibility_migration_rejects_changed_inputs_or_history(manager, tamper):
    view = _paused_after_first_stage(manager)
    state = manager._load(view["id"])
    manager._implementation_id = "ui-patch"
    if tamper == "settings":
        state["settings"]["updates"] += 1
    elif tamper == "plan":
        state["plan"][1]["id"] = "another-stage"
    elif tamper == "history":
        Path(state["history"][0]["result"]).write_text("{}", encoding="utf-8")
    else:
        config = read_json(state["project"])
        config["training"]["updates"] += 1
        write_json(state["project"], config)
    write_json(manager._path(view["id"]), state)
    before = manager._path(view["id"]).read_bytes()
    with pytest.raises(ValueError):
        manager.migrate(view["id"])
    assert manager._path(view["id"]).read_bytes() == before


def test_compatibility_migration_never_runs_while_worker_is_alive(manager):
    view = create(manager)
    manager.start(view["id"])
    before = manager._path(view["id"]).read_bytes()
    manager._implementation_id = "ui-patch"
    assert manager.describe(manager._load(view["id"]))["migration"]["state"] == "blocked"
    with pytest.raises(ValueError, match="현재 작업"):
        manager.migrate(view["id"])
    assert manager._path(view["id"]).read_bytes() == before


def test_snapshotless_legacy_update_requires_exact_audited_fingerprint(manager, monkeypatch):
    view = _paused_after_first_stage(manager)
    state = manager._load(view["id"])
    state.pop("execution_contract")
    state["implementation_id"] = "known-audited-release"
    write_json(manager._path(view["id"]), state)
    manager._implementation_id = "current-release"
    assert manager.describe(state)["migration"]["state"] == "blocked"
    monkeypatch.setattr(studio, "_LEGACY_COMPATIBLE_CONTRACTS", {
        "known-audited-release": manager._execution_contract["computation_sha256"]})
    assert manager.describe(state)["migration"]["state"] == "available"
    assert manager.migrate(view["id"])["migration"] is None


def test_completed_time_is_stable_and_legacy_offline_time_is_unclassified(manager, monkeypatch):
    view = create(manager)
    state = manager._load(view["id"])
    result_path = Path(state["project"]).parent / "historical_result.json"
    write_json(result_path, {"started_at": "2026-10-23T01:00:00+00:00", "completed_at": "2026-10-23T01:10:00+00:00"})
    state.update(started_at="2026-10-23T00:00:00+00:00", status="completed", index=19,
                 history=[{"result": str(result_path), "sha256": digest(result_path),
                           "completed_at": "2026-10-23T02:00:00+00:00"}])
    state.pop("timing_observations", None)
    write_json(manager._path(view["id"]), state)
    preserved = manager._path(view["id"]).read_bytes()
    monkeypatch.setattr(studio.time, "time", lambda: studio._timestamp("2026-10-24T00:00:00+00:00"))
    first = manager.describe(state)["timing"]
    monkeypatch.setattr(studio.time, "time", lambda: studio._timestamp("2026-10-25T00:00:00+00:00"))
    assert manager.describe(state)["timing"] == first
    assert first["total_seconds"] == 7200 and first["active_seconds"] == 600
    assert first["unclassified_seconds"] == 6600 and first["legacy_estimate"] is True
    assert manager._path(view["id"]).read_bytes() == preserved


def test_dead_worker_offline_interval_is_not_counted_as_active(manager, monkeypatch):
    view = create(manager)
    state = manager._load(view["id"])
    state.update(started_at="2026-10-23T00:00:00+00:00", status="running",
                 job={"started_at": "2026-10-23T00:00:00+00:00", "pid": 99999, "creation_identity": "gone"})
    state.pop("timing_observations", None)
    monkeypatch.setattr(studio.time, "time", lambda: studio._timestamp("2026-10-23T02:00:00+00:00"))
    timing = manager._timing(state)
    assert timing["active_seconds"] == 0 and timing["unclassified_seconds"] == 7200


def test_time_breakdown_distinguishes_review_pause_and_verified_work(manager, monkeypatch):
    view = create(manager)
    state = manager._load(view["id"])
    result_path = Path(state["project"]).parent / "recorded_work.json"
    write_json(result_path, {"started_at": "2026-10-23T00:00:00+00:00", "completed_at": "2026-10-23T00:10:00+00:00"})
    state.update(started_at="2026-10-23T00:00:00+00:00", status="paused", history=[{
        "result": str(result_path), "sha256": digest(result_path)}], timing_observations={"segments": [
            {"status": "running", "start": "2026-10-23T00:00:00+00:00", "end": "2026-10-23T00:10:00+00:00"},
            {"status": "waiting_review", "start": "2026-10-23T00:10:00+00:00", "end": "2026-10-23T00:30:00+00:00"},
            {"status": "paused", "start": "2026-10-23T00:30:00+00:00"}]})
    monkeypatch.setattr(studio.time, "time", lambda: studio._timestamp("2026-10-23T01:00:00+00:00"))
    timing = manager._timing(state)
    assert timing["active_seconds"] == 600 and timing["review_wait_seconds"] == 1200
    assert timing["paused_seconds"] == 1800 and timing["unclassified_seconds"] == 0


@pytest.mark.parametrize("field", ["task_id", "request_sha256", "config_sha256", "result_config_sha256"])
def test_mismatched_completion_is_an_error_and_does_not_advance(manager, field):
    project = create(manager)
    manager.start(project["id"])
    result = manager.workers.items[0].finish(**{field: "mismatched"})
    before = digest(result)
    manager.tick()
    state = manager._load(project["id"])
    assert state["status"] == "error" and state["index"] == 0
    assert len(manager.workers.items) == 1 and digest(result) == before


def test_saved_running_label_is_not_process_liveness_or_completion(manager):
    project = create(manager)
    manager.start(project["id"])
    child = manager.workers.items[0]
    child.returncode = 9
    manager.workers.identities.pop(child.pid)
    snapshot = manager.snapshot()["projects"][0]
    assert snapshot["process_alive"] is False
    assert snapshot["progress"]["done"] == 0
    manager.tick()
    state = manager._load(project["id"])
    assert state["status"] == "interrupted" and state["index"] == 0


def test_restart_tracks_creation_identity_and_does_not_duplicate_live_worker(manager):
    project = create(manager)
    manager.start(project["id"])
    restarted = studio.StudioManager(manager.workspace, popen=manager.workers)
    assert restarted._load(project["id"])["status"] == "running"
    restarted.start(project["id"])
    assert len(manager.workers.items) == 1
    manager.workers.identities[manager.workers.items[0].pid] = "a-recycled-pid"
    recycled = studio.StudioManager(manager.workspace, popen=manager.workers)
    assert recycled._load(project["id"])["status"] == "interrupted"
    restarted.close()
    recycled.close()


def test_dead_worker_lock_is_archived_but_live_or_recycled_pid_lock_is_preserved(manager):
    project = create(manager)
    manager.start(project["id"])
    state = manager._load(project["id"])
    root = Path(state["project"]).parent
    lock = root / "features" / ".writer.lock"
    write_json(lock, {"pid": state["job"]["pid"], "marker": "actual-worker"})
    manager.workers.items[0].returncode = 9
    manager.workers.identities[state["job"]["pid"]] = "recycled"
    with pytest.raises(ValueError, match="살아|재사용"):
        manager._recover_dead_locks(state)
    assert lock.exists()
    manager.workers.identities.clear()
    manager._recover_dead_locks(state)
    assert not lock.exists()
    records = list((root / ".studio" / "recovered_locks").glob("*.json"))
    assert len(records) == 1 and read_json(records[0])["record"]["marker"] == "actual-worker"


def test_reference_review_requires_real_bound_bytes_and_listened_answer(manager):
    project = create(manager)
    audio, _ = reference_queue(manager, project["id"])
    with pytest.raises(ValueError, match="모든 항목"):
        manager.save_review(project["id"], "fixture", {"fixture-1": {"decision": "keep", "listened": False}})
    assert manager._load(project["id"])["status"] == "waiting_review"
    audio.write_bytes(b"changed audio")
    with pytest.raises(ValueError, match="changed"):
        manager.save_review(project["id"], "fixture", {"fixture-1": {"decision": "keep", "listened": True}})
    assert manager._load(project["id"])["status"] == "waiting_review"


def test_saved_review_is_explicit_hash_bound_human_disposition_not_blanket_listening(manager):
    project = create(manager)
    audio, queue = reference_queue(manager, project["id"])
    decisions = {"fixture-1": {"decision": "keep", "listened": True}}
    result = manager.save_review(project["id"], "fixture", decisions)
    assert result["kept"] == 1
    state = manager._load(project["id"])
    evidence = state["inputs"]["review_answers"]["fixture"]
    answer = read_json(evidence["path"])
    assert digest(evidence["path"]) == evidence["sha256"]
    assert answer["source_scope"] == "Human dispositions entered through the local review screen"
    assert answer["queued_audio_sha256"] == {"fixture-1": digest(audio)}
    assert answer["queue_sha256"] == digest(queue)
    assert answer["whole_pool_policy_approved"] is False
    assert state["status"] == "paused" and not manager.workers.items
    with pytest.raises(ValueError, match="현재 검수 목록"):
        manager.save_review(project["id"], "fixture", decisions)


def test_review_hold_and_pilot_rejection_never_start_bulk_generation(manager):
    project = create(manager)
    # Preserve the legacy review/discard API's approval gate; current PREPOST
    # autosave and selective retry behavior have their own preflight tests.
    state = manager._load(project["id"])
    state["settings"]["pilot_review_policy"] = "one_per_training_voice_v1"
    manager._save(state)
    reference_queue(manager, project["id"])
    result = manager.save_review(project["id"], "fixture", {"fixture-1": {"decision": "review", "listened": True}})
    assert result["kept"] == 0 and manager._load(project["id"])["status"] == "waiting_review"
    reference_queue(manager, project["id"], kind="pilot")
    manager.save_review(project["id"], "fixture", {"fixture-1": {"decision": "discard", "listened": True}})
    state = manager._load(project["id"])
    assert state["status"] == "waiting_review" and not manager.workers.items
    assert read_json(Path(state["project"]).parent / "approval.json")["generation_policy_approved"] is False


@pytest.fixture
def http_server(manager):
    server = studio.make_studio_server(manager, port=0)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
    thread.start()

    def request(path, method="GET", payload=None, *, headers=None, raw=None, timeout=5):
        connection = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=timeout)
        actual_headers = {"Host": f"127.0.0.1:{server.server_port}"}
        if payload is not None:
            raw = json.dumps(payload, ensure_ascii=False).encode()
            actual_headers["Content-Type"] = "application/json"
        actual_headers.update(headers or {})
        connection.request(method, path, body=raw, headers=actual_headers)
        response = connection.getresponse()
        content, response_headers, status = response.read(), dict(response.getheaders()), response.status
        connection.close()
        return status, content, response_headers

    request.server = server
    yield request
    server.shutdown()
    server.server_close()
    thread.join(timeout=3)


def test_http_static_ui_state_and_bound_random_port_are_usable(manager, http_server):
    assert http_server.server.server_address[0] == "127.0.0.1"
    for route, marker in (("/", "한국어 호출어 학습"), ("/studio.js", "KowwStudio"), ("/studio.css", ".project-switch")):
        status, content, headers = http_server(route)
        assert status == 200 and marker in content.decode()
        assert headers["X-Frame-Options"] == "SAMEORIGIN" and headers["Cache-Control"] == "no-store"
    status, content, _ = http_server("/api/state")
    assert status == 200 and json.loads(content)["token"] == manager.token


def test_http_retry_generation_requires_a_failed_pilot_and_runs_only_on_explicit_request(manager, http_server):
    project = create(manager, navigation_checkpoints=True)
    state = manager._load(project["id"])
    state["index"] = next(i for i, stage in enumerate(state["plan"]) if stage["id"] == "pilot")
    state["navigation_checkpoint"].update(step="call-pilot-generation", state="running")
    state["status"] = "waiting_input"
    failure = {"state": "waiting_input", "input_kind": "generation_policy", "message": "음성 길이 기준 이탈",
               "result": {"full_target_reached": False, "target": 50, "technical_pass": 19,
                          "exhausted_slots": [{"split": "train", "slot": 9}]}}
    state["results"]["pilot"] = failure
    manager._save(state)
    headers = {"X-Koww-Token": manager.token}
    prefix = f"/api/projects/{project['id']}"
    assert manager.describe(state)["input"] == {
        "kind": "generation_policy", "description": "음성 길이 기준 이탈", "suggestions": [],
        "retry_action": "retry_generation", "accepted_count": 19, "target_count": 50, "failed_count": 1,
    }
    assert http_server(prefix + "/resume", "POST", {}, headers=headers)[0] == 200
    assert not manager.workers.items

    status, content, _ = http_server(prefix + "/retry_generation", "POST", {}, headers=headers)
    assert status == 200 and json.loads(content)["status"] == "running"
    assert len(manager.workers.items) == 1
    request = read_json(manager.workers.items[0].request_path)
    assert request["stage"] == "pilot"
    assert request["context"]["inputs"]["call_pilot_quality_retry"] == {"review_round": 0, "rounds": 1}
    assert request["context"]["results"]["pilot"] == failure
    assert http_server(prefix + "/retry_generation", "POST", {}, headers=headers)[0] == 400
    assert len(manager.workers.items) == 1

    manager.workers.items[0].finish(failure)
    manager.tick()
    assert manager._load(project["id"])["status"] == "waiting_input"
    assert len(manager.workers.items) == 1
    assert http_server(prefix + "/retry_generation", "POST", {}, headers=headers)[0] == 200
    request = read_json(manager.workers.items[1].request_path)
    assert request["context"]["inputs"]["call_pilot_quality_retry"] == {"review_round": 0, "rounds": 2}


def test_hard_length_recovery_uses_existing_generation_stage(manager, monkeypatch, http_server):
    from korean_openwakeword import hard_tts

    project = create(manager)
    state = manager._load(project["id"])
    state["index"] = next(i for i, stage in enumerate(state["plan"]) if stage["id"] == "hard_generation")
    state["status"] = "waiting_input"
    state["inputs"]["hard_phrases"] = ["충성"]
    state["results"]["hard_generation"] = {"state": "waiting_input", "input_kind": "generation_policy",
        "result": {"full_target_reached": False, "technical_pass": 19}}
    manager._save(state)
    journal, target = manager._hard_generation_progress(state, Path(state["project"]).parent / "data", "hard_generation")
    monkeypatch.setattr(hard_tts, "hard_generation_recovery_available",
                        lambda path, *, pilot: path == journal.parent and not pilot)
    monkeypatch.setattr(manager, "_journal_counts", lambda path: {"passed": target - 1, "attempts": target + 2})
    assert manager.describe(state)["input"]["failed_count"] == 1
    headers = {"X-Koww-Token": manager.token}
    prefix = f"/api/projects/{project['id']}"
    assert http_server(prefix + "/resume", "POST", {}, headers=headers)[0] == 200
    assert not manager.workers.items
    assert http_server(prefix + "/retry_generation", "POST", {}, headers=headers)[0] == 200
    request = read_json(manager.workers.items[0].request_path)
    assert request["stage"] == "hard_generation"
    assert "call_pilot_quality_retry" not in request["context"]["inputs"]


def test_http_studio_state_reads_only_selected_workflow_and_preserves_full_state_api(manager, http_server, monkeypatch):
    def get(path):
        status, content, _ = http_server(path)
        assert status == 200
        return json.loads(content)

    empty = get("/api/state?view=studio")
    assert empty["selected_project_id"] is None and empty["projects"] == []
    assert empty["token"] == manager.token
    older = create(manager, wakeword="보라야")
    current = create(manager, wakeword="소라야")
    loaded = []
    original_load = manager._load

    def track_load(project_id):
        loaded.append(project_id)
        return original_load(project_id)

    monkeypatch.setattr(manager, "_load", track_load)
    view = get("/api/state?view=studio")
    assert loaded == [current["id"]]
    assert view["selected_project_id"] == view["active_project_id"] == current["id"]
    assert view["projects"][0] == {key: older[key] for key in ("id", "wakeword", "directory")}
    assert view["projects"][1]["stages"] == current["stages"]

    loaded.clear()
    view = get(f"/api/state?view=studio&project={older['id']}")
    assert loaded == [older["id"]]
    assert view["selected_project_id"] == older["id"] and view["active_project_id"] == current["id"]
    assert view["projects"][0]["stages"] == older["stages"]
    assert view["projects"][1] == {key: current[key] for key in ("id", "wakeword", "directory")}
    assert get("/api/state?view=studio&project=missing")["selected_project_id"] == current["id"]

    loaded.clear()
    full = get("/api/state")
    assert loaded == [older["id"], current["id"]]
    assert "selected_project_id" not in full
    assert [project["stages"] for project in full["projects"]] == [older["stages"], current["stages"]]


def test_studio_import_leaves_runtime_lazy_and_package_exports_still_work():
    source = """
import sys
import korean_openwakeword as package
from korean_openwakeword import studio

assert 'korean_openwakeword.runtime' not in sys.modules
assert 'scipy.stats' not in sys.modules
assert {'WakeWordDetector', 'sample_bundle'} <= set(dir(package))
from korean_openwakeword import WakeWordDetector, sample_bundle
from korean_openwakeword import runtime
assert WakeWordDetector is runtime.WakeWordDetector is package.WakeWordDetector
assert sample_bundle is runtime.sample_bundle is package.sample_bundle
"""
    subprocess.run([sys.executable, "-c", source], check=True, timeout=120)


@pytest.mark.parametrize("name,kind", [
    ("studio_story.js", "text/javascript; charset=utf-8"),
    ("studio_story.css", "text/css; charset=utf-8"),
    ("studio_background_grain.svg", "image/svg+xml"),
    ("studio_background_atmosphere.svg", "image/svg+xml"),
])
def test_http_story_assets_are_served_with_their_real_type(http_server, name, kind):
    status, content, headers = http_server('/' + name)
    source = Path(studio.__file__).parent / 'resources' / name
    assert status == 200 and content == source.read_bytes()
    assert headers['Content-Type'] == kind
    assert headers['X-Content-Type-Options'] == 'nosniff'
    assert headers['Cache-Control'] == 'no-store'


def test_story_settings_describe_recorded_budget_without_changing_it(manager):
    view = create(manager)
    state = manager._load(view['id'])
    state['settings'].update(originals=37, rounds=2, updates=12, generic_hours=111, korean_hours=3)
    state['settings']['private_fixture_token'] = 'not-for-display'
    original = json.dumps(state['settings'], sort_keys=True)
    described = manager.describe(state)
    assert {key: described['settings'][key] for key in ('originals', 'rounds', 'updates', 'generic_hours', 'korean_hours')} == {
        'originals': 37, 'rounds': 2, 'updates': 12, 'generic_hours': 111, 'korean_hours': 3}
    assert 'private_fixture_token' not in described['settings']
    described['settings']['originals'] = 99
    assert json.dumps(state['settings'], sort_keys=True) == original


def live_progress_record(manager, kind):
    """A live fake worker and its real files; no download or pipeline runs."""
    view = create(manager)
    manager.start(view["id"])
    state = manager._load(view["id"])
    stage = {"task": "frontend", "material": "data_download", "member": "training"}[kind]
    state["index"] = next(index for index, entry in enumerate(state["plan"]) if entry["id"] == stage)
    state["job"]["stage"] = stage
    manager._save(state)
    root = Path(state["project"]).parent
    record = {"task_id": state["job"]["task_id"], "done": 7, "total": 100,
              "unit": "bytes", "label": "실시간 시험 진행"}
    if kind == "task":
        path = root / ".studio" / "task_progress.json"
    elif kind == "material":
        path = root / ".studio" / "progress.json"
        record.update(stage=stage, updated_at=now())
    else:
        path = root / "runs" / "studio_run" / "member1_seed20260928" / "progress.json"
        record = {"completed_updates": 7}
    write_json(path, record)
    partial = root / "data" / "materials" / "download.part"
    partial.write_bytes(b"preserve the ongoing download bytes")
    protected = (Path(state["project"]), manager._path(view["id"]), manager.registry_path,
                 manager.workers.items[-1].request_path, path, partial)
    return view["id"], path, {item: item.read_bytes() for item in protected}


@pytest.mark.parametrize("kind", ["task", "material", "member"])
def test_http_live_progress_access_denial_defers_then_recovers_without_changing_work(manager, http_server, monkeypatch, kind):
    project_id, progress, protected = live_progress_record(manager, kind)
    original = studio.read_json
    denied = True
    def read(path):
        if Path(path) == progress and denied:
            # read_json already owns bounded sharing retries; simulate their
            # final exception here. Its retry contract has dedicated I/O tests.
            raise PermissionError(errno.EACCES, "fixture progress access denied")
        return original(path)
    monkeypatch.setattr(studio, "read_json", read)
    for _ in range(2):
        status, content, _ = http_server("/api/state")
        body = json.loads(content)
        assert status == 200
        active = next(row for row in body["projects"] if row["id"] == project_id)
        assert active["progress_pending"] is True and active["error"] is None
        assert manager._load(project_id)["status"] == "running"
        assert manager._load(project_id)["error"] is None
        assert len(manager.workers.items) == 1
        assert all(path.read_bytes() == before for path, before in protected.items())
    denied = False
    status, content, _ = http_server("/api/state")
    assert status == 200
    active = next(row for row in json.loads(content)["projects"] if row["id"] == project_id)
    assert active["status"] == "running" and active["error"] is None
    assert active["progress"]["done"] == 7 and not active.get("progress_pending")
    # Once a valid sample exists, a subsequent sharing denial keeps that exact
    # progress visible instead of blanking the screen or failing the request.
    denied = True
    status, content, _ = http_server("/api/state")
    active = next(row for row in json.loads(content)["projects"] if row["id"] == project_id)
    assert status == 200 and active["progress_pending"] is True
    assert active["progress"]["done"] == 7 and active["error"] is None
    denied = False
    status, content, _ = http_server("/api/state")
    active = next(row for row in json.loads(content)["projects"] if row["id"] == project_id)
    assert status == 200 and not active.get("progress_pending")
    assert active["progress"]["done"] == 7 and active["status"] == "running"
    assert len(manager.workers.items) == 1
    assert all(path.read_bytes() == before for path, before in protected.items())


@pytest.mark.parametrize("kind", ["task", "material", "member"])
def test_http_live_progress_disappearance_after_exists_is_optional(manager, http_server, monkeypatch, kind):
    project_id, progress, protected = live_progress_record(manager, kind)
    original = studio.read_json
    def read(path):
        if Path(path) == progress:
            raise FileNotFoundError(errno.ENOENT, "fixture progress disappeared")
        return original(path)
    monkeypatch.setattr(studio, "read_json", read)
    status, content, _ = http_server("/api/state")
    assert status == 200
    active = next(row for row in json.loads(content)["projects"] if row["id"] == project_id)
    assert active["status"] == "running" and active["error"] is None
    assert len(manager.workers.items) == 1
    assert all(path.read_bytes() == before for path, before in protected.items())


@pytest.mark.parametrize("failure", [OSError(errno.EIO, "fixture unexpected I/O"),
    json.JSONDecodeError("fixture damaged JSON", "{", 1)])
def test_http_live_progress_discards_unreadable_optional_snapshot(manager, http_server, monkeypatch, failure):
    project_id, progress, protected = live_progress_record(manager, "material")
    status, content, _ = http_server("/api/state")
    assert status == 200
    active = next(row for row in json.loads(content)["projects"] if row["id"] == project_id)
    assert active["progress"]["done"] == 7 and active["progress"]["unit"] == "bytes"

    original = studio.read_json
    def read(path):
        if Path(path) == progress:
            raise failure
        return original(path)
    monkeypatch.setattr(studio, "read_json", read)
    status, content, _ = http_server("/api/state")
    assert status == 200
    active = next(row for row in json.loads(content)["projects"] if row["id"] == project_id)
    assert active["status"] == "running" and active["error"] is None
    assert not active.get("progress_pending")
    assert active["progress"]["unit"] == active["stage_progress"]["unit"]
    assert len(manager.workers.items) == 1
    assert all(path.read_bytes() == before for path, before in protected.items())


def test_http_workflow_access_denial_remains_a_failure_not_optional_progress(manager, http_server, monkeypatch):
    project_id, _, protected = live_progress_record(manager, "material")
    workflow = manager._path(project_id)
    original = studio.read_json
    def read(path):
        if Path(path) == workflow:
            raise PermissionError(errno.EACCES, "fixture workflow access denied")
        return original(path)
    monkeypatch.setattr(studio, "read_json", read)
    status, content, _ = http_server("/api/state")
    assert status == 403 and "workflow" in json.loads(content)["error"]
    assert "code" not in json.loads(content)
    assert len(manager.workers.items) == 1
    assert all(path.read_bytes() == before for path, before in protected.items())


def test_http_csrf_origin_host_guards_and_valid_create(manager, http_server):
    payload = {"wakeword": "보라야", "preset": "check"}
    assert http_server("/api/projects", "POST", payload)[0] == 403
    headers = {"X-Koww-Token": manager.token, "Origin": "https://evil.invalid"}
    assert http_server("/api/projects", "POST", payload, headers=headers)[0] == 403
    assert http_server("/api/state", headers={"Host": "evil.invalid"})[0] == 403
    headers = {"X-Koww-Token": manager.token, "Origin": f"http://127.0.0.1:{http_server.server.server_port}"}
    status, content, _ = http_server("/api/projects", "POST", payload, headers=headers)
    assert status == 200 and json.loads(content)["wakeword"] == "보라야"
    assert len(manager.registry["projects"]) == 1


def test_http_model_location_is_guarded_read_only_and_matches_creation(manager, http_server):
    payload = {"wakeword": "보라야", "preset": "check"}
    assert http_server("/api/model-location", "POST", payload)[0] == 403
    assert http_server("/api/model-location", "POST", payload,
        headers={"X-Koww-Token": manager.token, "Origin": "https://evil.invalid"})[0] == 403
    headers = {"X-Koww-Token": manager.token}
    for _ in range(3):
        status, content, _ = http_server("/api/model-location", "POST", payload, headers=headers)
        assert status == 200
        preview = json.loads(content)
        assert preview == {"directory": str(manager.workspace / "models" / "model_0001")}
        assert manager.registry == {"projects": {}, "active_project_id": None}
        assert not (manager.workspace / "models").exists()
    status, content, _ = http_server("/api/projects", "POST", payload, headers=headers)
    assert status == 200 and json.loads(content)["directory"] == preview["directory"]
    status, content, _ = http_server("/api/model-location", "POST",
        {**payload, "directory": str(manager.workspace / "custom")}, headers=headers)
    assert status == 400 and "자동" in json.loads(content)["error"]


def test_http_compatible_update_requires_token_and_does_not_start_worker(manager, http_server):
    view = _paused_after_first_stage(manager)
    manager._implementation_id = "compatible-ui-update"
    route = f"/api/projects/{view['id']}/migrate"
    assert http_server(route, "POST", {})[0] == 403
    status, content, _ = http_server(route, "POST", {}, headers={"X-Koww-Token": manager.token})
    assert status == 200 and json.loads(content)["migration"] is None
    assert len(manager.workers.items) == 1


def test_studio_preview_and_creation_bind_long_wake_word_context(manager, http_server):
    from korean_openwakeword.training_context import DEFAULT_FEATURE_FRAMES, feature_frames, frames_for_call

    headers = {"X-Koww-Token": manager.token}
    payload = {"wakeword": "보라야보라야", "preset": "check"}
    extended = {**payload, "advanced": {"call_duration_s": 3}}
    status, preview, _ = http_server("/api/model-location", "POST", extended, headers=headers)
    assert status == 200
    status, content, _ = http_server("/api/projects", "POST", extended, headers=headers, timeout=30)
    assert status == 200
    long_project = json.loads(content)
    assert long_project["directory"] == json.loads(preview)["directory"]
    assert long_project["settings"]["call_duration_s"] == 3
    state = manager._load(long_project["id"])
    _, config = load_project(state["project"])
    assert feature_frames(config["runtime"]) == frames_for_call(3) > DEFAULT_FEATURE_FRAMES
    status, content, _ = http_server("/api/projects", "POST", payload, headers=headers, timeout=30)
    assert status == 200
    regular = json.loads(content)
    assert regular["id"] != long_project["id"]
    _, config = load_project(manager._load(regular["id"])["project"])
    assert feature_frames(config["runtime"]) == DEFAULT_FEATURE_FRAMES


@pytest.mark.parametrize("failure", ["legacy", "other", "unverified", "current"])
def test_evaluation_update_only_reclassifies_verified_legacy_cuda_failure(manager, http_server, failure):
    project_id = create(manager, dependency_backend="cu128")["id"]
    state = manager._load(project_id)
    index = next(i for i, stage in enumerate(state["plan"]) if stage["id"] == "evaluation")
    put_state(manager, project_id, index=index)
    manager.start(project_id)
    first = manager.workers.items[-1]
    message = ("GPU 평가를 시작하지 못했습니다: GPU 실행에 필요한 구성 요소를 사용할 수 없습니다. "
               "CUDAExecutionProvider is unavailable; GPU evaluation cannot silently become CPU evaluation "
               "CPU로 자동 전환하지 않습니다. 문제를 해결한 뒤 다시 진행하세요.")
    error = {"message": message if failure != "other" else "GPU 작업 중 음원 검증 실패",
             "type": "RuntimeError", "stage": "evaluation"}
    result = first.finish(error=error)
    manager.tick()
    failed = manager._load(project_id)
    assert failed["status"] == "error"
    original_hash = digest(result)
    if failure == "unverified":
        first.request_path.write_bytes(first.request_path.read_bytes() + b"\n")
    if failure != "current":
        manager._implementation_id = "compatible-loader-update"

    headers = {"X-Koww-Token": manager.token}
    status, body, _ = http_server(f"/api/projects/{project_id}/migrate", "POST", {}, headers=headers)
    assert status == 200
    view = json.loads(body)
    migrated = manager._load(project_id)
    assert migrated["history"] == failed["history"] and digest(result) == original_hash
    assert migrated["last_job"] == failed["last_job"] and len(manager.workers.items) == 1
    if failure != "legacy":
        assert view["status"] == "error" and view["error"] == error and not view["evaluation_retry_pending"]
        return
    assert view["status"] == "paused" and view["error"] is None and view["evaluation_retry_pending"]
    assert view["evaluation_backend"] == "cuda" and "evaluation_backend_editable" not in view
    receipt = read_json(migrated["migrations"][-1]["path"])
    assert receipt["previous_cuda_loader_failure"]["result"] == {"path": str(result), "sha256": original_hash}
    manager.tick()
    assert len(manager.workers.items) == 1

    manager._implementation_id = studio._implementation()
    put_state(manager, project_id, implementation_id=manager._implementation_id)
    status, body, _ = http_server(f"/api/projects/{project_id}/resume", "POST",
        {"expected_evaluation_backend": "cuda"}, headers=headers)
    assert status == 200 and json.loads(body)["status"] == "running"
    assert not json.loads(body)["evaluation_retry_pending"]
    second = manager.workers.items[-1]
    assert second != first and read_json(second.request_path)["stage"] == "evaluation"
    second.finish(error={"message": "현재 CUDA 실행 오류", "type": "RuntimeError", "stage": "evaluation"})
    manager.tick()
    view = manager.describe(manager._load(project_id))
    assert view["status"] == "error" and view["error"]["message"] == "현재 CUDA 실행 오류"
    assert not view["evaluation_retry_pending"]


def test_evaluation_resume_reconciles_an_already_failed_worker_in_one_request(manager, http_server):
    project_id = create(manager, dependency_backend="cu128")["id"]
    state = manager._load(project_id)
    index = next(i for i, stage in enumerate(state["plan"]) if stage["id"] == "evaluation")
    put_state(manager, project_id, index=index, status="paused")
    manager.start(project_id)
    first = manager.workers.items[-1]
    first.finish(error={"message": "방금 실패한 평가"})
    headers = {"X-Koww-Token": manager.token}
    status, body, _ = http_server(f"/api/projects/{project_id}/resume", "POST",
        {"expected_evaluation_backend": "cuda"}, headers=headers)
    assert status == 200 and json.loads(body)["status"] == "running"
    assert len(manager.workers.items) == 2
    assert manager._load(project_id)["history"][-1]["stage"] == "evaluation"


@pytest.mark.parametrize("headers,body", [
    ({"Content-Type": "application/json", "Content-Length": "1000001"}, b""),
    ({"Content-Type": "application/json", "Content-Length": "-1"}, b""),
    ({"Content-Type": "text/plain"}, b"{}"),
    ({"Content-Type": "application/json"}, b"[]"),
    ({"Content-Type": "application/json"}, b"broken json"),
    ({"Content-Type": "application/json", "Transfer-Encoding": "chunked"}, b"")])
def test_http_request_size_type_and_json_shape_are_bounded(manager, http_server, headers, body):
    status, _, _ = http_server("/api/projects", "POST", raw=body, headers={"X-Koww-Token": manager.token, **headers})
    assert status == 400 and manager.registry["projects"] == {}


def test_http_review_audio_guard_and_integrated_fetch_save_endpoints(manager, http_server):
    project = create(manager)
    audio, _ = reference_queue(manager, project["id"])
    query = f"?project={project['id']}&queue=fixture"
    status, content, _ = http_server("/review/" + query)
    assert status == 200
    page = content.decode()
    assert page_config(page) == {"queue_url": "/review/queue" + query,
        "save_url": "/review/save" + query, "token": manager.token,
        "saved_message": "저장 완료 · 다음 단계를 준비합니다."}
    status, content, _ = http_server("/review/queue" + query)
    queue = json.loads(content)
    status, original, _ = http_server(queue["items"][0]["audio"])
    assert status == 200 and original == audio.read_bytes()
    assert http_server("/review/audio/-1" + query)[0] == 400
    audio.write_bytes(b"changed")
    assert http_server(queue["items"][0]["audio"])[0] == 400
    audio.write_bytes(original)
    answers = {"fixture-1": {"decision": "keep", "listened": True}}
    assert http_server("/review/save" + query, "POST", answers)[0] == 403
    assert http_server("/review/save" + query, "POST", answers,
        headers={"X-Koww-Token": manager.token, "Origin": "https://foreign.invalid"})[0] == 403
    status, body, _ = http_server("/review/save" + query, "POST", answers,
        headers={"X-Koww-Token": manager.token})
    assert status == 200 and json.loads(body)["kept"] == 1
    assert read_json(audio.parent.parent / "review/references_results.json")["decisions"] == answers


def test_http_result_traversal_is_rejected_and_regular_report_is_served(manager, http_server):
    project = create(manager)
    root = Path(manager._load(project["id"])["project"]).parent
    site = root / "reports" / "studio_site"
    site.mkdir()
    (site / "index.html").write_text("fixture report", encoding="utf-8")
    (root / "reports" / "secret.txt").write_text("do not serve", encoding="utf-8")
    put_state(manager, project["id"], results={"results": {"result": {"site": str(site / "index.html")}}})
    assert http_server(f"/results/{project['id']}/")[0] == 200
    status, content, _ = http_server(f"/results/{project['id']}/%2e%2e/secret.txt")
    assert status == 403 and b"do not serve" not in content


def test_http_mic_assets_use_integrated_prefix_and_their_own_token(manager, http_server, monkeypatch):
    project = create(manager)
    prefix = f"/mic/{project['id']}"

    class Microphone:
        token = "fixture-mic-token"
        def info(self): return {"token": self.token, "wakeword": "보라야"}
        def start(self, settings=None): return {"session_id": "fixture-session", "settings": settings}
        def stop(self, session): return {"stopped": session}
        def process_frame(self, session, sequence, payload): return {"session": session, "sequence": sequence, "bytes": len(payload)}

    microphone = Microphone()
    monkeypatch.setattr(manager, "microphone", lambda project_id: microphone)
    status, content, headers = http_server(prefix)
    assert status == 308 and content == b"" and headers["Location"] == prefix + "/"
    status, content, _ = http_server(prefix + "/")
    page = content.decode()
    assert status == 200 and 'src="microphone.js"' in page and 'href="microphone.css"' in page
    assert page_config(page) == {"api_base": prefix, "worklet_url": prefix + "/microphone_worklet.js"}
    for asset in ("microphone.js", "microphone.css"):
        assert http_server(urljoin(headers["Location"], asset))[0] == 200
    status, content, _ = http_server(prefix + "/microphone.js")
    from importlib.resources import files
    assert status == 200 and content == (files("korean_openwakeword") / "resources/microphone.js").read_bytes()
    assert http_server(prefix + "/microphone_worklet.js")[0] == 200
    assert http_server(prefix + "/api/info")[0] == 200
    assert http_server(prefix + "/api/start", "POST", {}, headers={"X-Koww-Token": manager.token})[0] == 403
    assert http_server(prefix + "/api/start", "POST", {},
        headers={"X-Koww-Token": microphone.token, "Origin": "https://foreign.invalid"})[0] == 403
    assert http_server(prefix + "/api/start", "POST", {}, headers={"X-Koww-Token": microphone.token})[0] == 200
    status, content, _ = http_server(prefix + "/api/start", "POST", {"threshold": .75, "consecutive_frames": 1},
        headers={"X-Koww-Token": microphone.token})
    assert status == 200 and json.loads(content)["settings"] == {"threshold": .75, "consecutive_frames": 1}
    status, content, _ = http_server(prefix + "/api/frame", "POST", raw=b"\x00" * 2560,
        headers={"Content-Type": "application/octet-stream", "X-Koww-Token": microphone.token,
                 "X-Koww-Session": "fixture-session", "X-Koww-Sequence": "0"})
    assert status == 200 and json.loads(content)["bytes"] == 2560
    status, content, _ = http_server(prefix + "/api/stop", "POST", {"session_id": "fixture-session"},
        headers={"X-Koww-Token": microphone.token})
    assert status == 200 and json.loads(content)["stopped"] == "fixture-session"


def test_http_mic_initialization_failure_returns_recoverable_json(manager, http_server, monkeypatch):
    project = create(manager)
    def unavailable(project_id):
        raise RuntimeError("Model initialization failed")
    monkeypatch.setattr(manager, "microphone", unavailable)
    status, content, _ = http_server(f"/mic/{project['id']}/api/info")
    assert status == 400
    assert json.loads(content) == {"error": "Model initialization failed"}


def test_studio_microphone_compares_original_bundle_and_preserves_old_selection(manager, monkeypatch):
    from types import SimpleNamespace
    from test_korean_library_microphone import FakeDetector
    project = create(manager)
    root = Path(manager._load(project["id"])["project"]).parent
    original = root / "models/original"
    write_json(original / "manifest.json", {"members": [{"path": f"{key}.onnx"} for key in FakeDetector.keys]})
    old_selection = root / ".studio/analysis/active.json"
    write_json(old_selection, {"bundle": "preserved-selected-single-model"})
    before = old_selection.read_bytes()
    put_state(manager, project["id"], results={"package": {"result": {"bundle": str(original)}}})
    loaded = []
    monkeypatch.setattr("korean_openwakeword.runtime.WakeWordDetector", lambda bundle: loaded.append(bundle) or FakeDetector())
    def unexpected_selection(project_id):
        raise AssertionError("The comparison microphone must ignore old per-model selection")
    manager._analysis_service = SimpleNamespace(active_bundle=unexpected_selection)
    service = manager.microphone(project["id"])
    assert loaded == [str(original)]
    assert [model["label"] for model in service.info()["models"]] == ["모델 1", "모델 2", "모델 3", "3개 평균 앙상블"]
    assert old_selection.read_bytes() == before
    assert manager.microphone(project["id"]) is service


def worker_request(tmp_path, stage="frontend"):
    project = create_project(tmp_path / "project", "보라야", "worker")
    request = {"task_id": "fixture-task", "project": str(project), "workspace": str(tmp_path),
               "settings": {}, "stage": stage, "config_sha256": digest(project),
               "result_path": str(tmp_path / "result.json")}
    path = tmp_path / "request.json"
    write_json(path, request)
    return path, request


@pytest.mark.parametrize("stage,settings,inputs,expected,prepare_gpu", [
    ("frontend", {"evaluation_backend": "auto"}, {"dependency_backend": "cpu"}, "cpu", False),
    ("frontend", {"evaluation_backend": "auto"}, {"dependency_backend": "cu128"}, "auto", False),
    ("evaluation", {"evaluation_backend": "auto"}, {"dependency_backend": "cpu"}, "cpu", False),
    ("evaluation", {"evaluation_backend": "cpu"}, {"dependency_backend": "cu128"}, "auto", True),
    ("evaluation", {"evaluation_backend": "auto"}, {"dependency_backend": "cu128", "evaluation_backend": "cpu"}, "auto", True),
    ("evaluation", {"evaluation_backend": "auto"}, {"dependency_backend": "cpu", "evaluation_backend": "cuda"}, "cpu", False),
    ("evaluation", {"evaluation_backend": "cuda"}, {"evaluation_backend": "cpu"}, "cuda", True),
    ("evaluation", {}, {}, "cpu", False),
])
def test_worker_applies_last_compute_choice_without_mutating_frozen_request(
        tmp_path, monkeypatch, stage, settings, inputs, expected, prepare_gpu):
    from korean_openwakeword import gpu_runtime_install, studio_steps, studio_worker

    path, request = worker_request(tmp_path, stage)
    request.update(settings={**settings, "gpu_cpu_prefix_import": "fixture-only"}, context={"inputs": inputs})
    write_json(path, request)
    frozen = path.read_bytes()
    chosen, provisioned = [], []
    monkeypatch.delenv("KOWW_GPU_RUNTIME_PATH", raising=False)
    monkeypatch.setattr(gpu_runtime_install, "_managed_reason", lambda: None)
    monkeypatch.setattr(gpu_runtime_install, "gpu_runtime_environment", lambda root: {})
    monkeypatch.setattr(studio_steps, "_prepare_evaluation_runtime", provisioned.append)

    def run(project, workspace, effective, active_stage, context, *, pause_requested=None):
        assert active_stage == stage and context["inputs"] == inputs
        if stage == "evaluation":
            assert callable(pause_requested) and not pause_requested()
        else:
            assert pause_requested is None
        chosen.append(effective)
        return {"state": "completed"}

    monkeypatch.setattr(studio_steps, "run_stage", run)
    assert studio_worker.execute(path) == 0 and path.read_bytes() == frozen
    assert len(chosen) == 1 and chosen[0]["evaluation_backend"] == expected
    assert ("gpu_cpu_prefix_import" in chosen[0]) is (expected != "cpu")
    assert provisioned == ([Path(request["project"]).parent] if prepare_gpu else [])


@pytest.mark.parametrize("stage", ["hard_pilot", "hard_generation"])
def test_worker_uses_only_its_own_hard_generation_pause_request(tmp_path, monkeypatch, stage):
    from korean_openwakeword import studio_steps, studio_worker
    from korean_openwakeword.hard_tts import check_generation_pause

    path, request = worker_request(tmp_path, stage)
    marker = path.with_name("pause.json")
    write_json(marker, {"task_id": "stale-task"})
    calls = []

    def generate(*args, pause_requested):
        assert not pause_requested()
        calls.append(args[3])
        write_json(marker, {"task_id": request["task_id"]})
        check_generation_pause(pause_requested)
        pytest.fail("A matching pause request must exit before another attempt")

    monkeypatch.setattr(studio_steps, "run_stage", generate)
    assert studio_worker.execute(path) == 0 and calls == [stage]
    assert read_json(request["result_path"])["result"] == {"state": "paused"}


def test_worker_rejects_changed_configuration_before_running(tmp_path, monkeypatch):
    from korean_openwakeword import studio_steps, studio_worker
    path, request = worker_request(tmp_path)
    config = read_json(request["project"])
    config["wakeword"] = "새호출어"
    write_json(request["project"], config)
    called = []
    monkeypatch.setattr(studio_steps, "run_stage", lambda *args: called.append(args))
    assert studio_worker.execute(path) == 1 and not called
    result = read_json(request["result_path"])
    assert result["task_id"] == request["task_id"] and result["request_sha256"] == digest(path)
    assert "changed before" in result["error"]["message"]


def test_worker_records_errors_and_refuses_training_setting_mutation(tmp_path, monkeypatch):
    from korean_openwakeword import studio_steps, studio_worker
    path, request = worker_request(tmp_path)
    def mutate(project, *args):
        config = read_json(project)
        config["wakeword"] = "다른호출어"
        write_json(project, config)
        return {"state": "completed"}
    monkeypatch.setattr(studio_steps, "run_stage", mutate)
    assert studio_worker.execute(path) == 1
    result = read_json(request["result_path"])
    assert "frozen project configuration" in result["error"]["message"]


def test_worker_conflicting_existing_result_is_never_overwritten(tmp_path, monkeypatch):
    from korean_openwakeword import studio_steps, studio_worker
    path, request = worker_request(tmp_path)
    write_json(request["result_path"], {"task_id": "unrelated-prior-task", "valuable": "preserve"})
    before = Path(request["result_path"]).read_bytes()
    called = []
    monkeypatch.setattr(studio_steps, "run_stage", lambda *args: called.append(args) or {"state": "completed"})
    try:
        status = studio_worker.execute(path)
    except ValueError:
        status = 1
    assert status == 1 and not called
    assert Path(request["result_path"]).read_bytes() == before


def test_worker_matching_existing_result_is_reused_without_work_or_overwrite(tmp_path, monkeypatch):
    from korean_openwakeword import studio_steps, studio_worker
    path, request = worker_request(tmp_path)
    write_json(request["result_path"], {"task_id": request["task_id"], "request_sha256": digest(path),
                                      "result": {"state": "completed"}})
    before = Path(request["result_path"]).read_bytes()
    called = []
    monkeypatch.setattr(studio_steps, "run_stage", lambda *args: called.append(args))
    assert studio_worker.execute(path) == 0 and not called
    assert Path(request["result_path"]).read_bytes() == before


def test_worker_result_cannot_escape_its_request_directory(tmp_path, monkeypatch):
    from korean_openwakeword import studio_steps, studio_worker
    path, request = worker_request(tmp_path)
    request["result_path"] = str(tmp_path / "elsewhere" / "result.json")
    write_json(path, request)
    called = []
    monkeypatch.setattr(studio_steps, "run_stage", lambda *args: called.append(args))
    with pytest.raises(ValueError, match="beside"):
        studio_worker.execute(path)
    assert not called and not Path(request["result_path"]).exists()


def test_changed_worker_artifact_prevents_advance(manager):
    project = create(manager)
    manager.start(project["id"])
    artifact = Path(manager._load(project["id"])["project"]).parent / "reports" / "fixture.json"
    write_json(artifact, {"state": "original"})
    manager.workers.items[0].finish(artifact_bindings=[{"path": str(artifact), "sha256": digest(artifact)}])
    write_json(artifact, {"state": "tampered"})
    manager.tick()
    state = manager._load(project["id"])
    assert state["status"] == "error" and state["index"] == 0


def test_restart_accepts_completed_bound_receipt_then_launches_only_next_stage(manager):
    project = create(manager)
    manager.start(project["id"])
    manager.workers.items[0].finish()
    restarted = studio.StudioManager(manager.workspace, popen=manager.workers)
    assert restarted._load(project["id"])["index"] == 1
    restarted.start(project["id"])
    assert len(manager.workers.items) == 2
    assert read_json(manager.workers.items[1].request_path)["stage"] == "data_download"
    restarted.close()


def test_queue_changed_after_stage_result_is_not_accepted(manager):
    project = create(manager)
    _, queue = reference_queue(manager, project["id"])
    queue.write_text(queue.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="변경"):
        manager.review_queue(project["id"], "fixture")


def test_workspace_lease_rejects_second_live_owner_and_cleans_its_own_record(tmp_path, monkeypatch):
    monkeypatch.setattr(studio, "process_identity", lambda pid: "current-birth" if pid == os.getpid() else None)
    workspace = tmp_path / "workspace"
    lease = workspace / ".koww-studio" / "server.json"
    with studio.workspace_lease(workspace):
        owner = lease.read_bytes()
        with pytest.raises(RuntimeError, match="이미 실행"):
            with studio.workspace_lease(workspace):
                pytest.fail("a second live server acquired the same workspace")
        assert lease.read_bytes() == owner
    assert not lease.exists()


@pytest.mark.parametrize("previous_identity", [None, "new-recycled-identity"])
def test_workspace_lease_archives_stale_or_recycled_previous_owner(tmp_path, monkeypatch, previous_identity):
    workspace = tmp_path / "workspace"
    lease = workspace / ".koww-studio" / "server.json"
    previous = {"pid": 12345, "creation_identity": "old-birth", "lease_id": "previous"}
    write_json(lease, previous)
    monkeypatch.setattr(studio, "process_identity", lambda pid: "current-birth" if pid == os.getpid() else previous_identity)
    with studio.workspace_lease(workspace):
        assert read_json(lease)["lease_id"] != "previous"
        archives = list((lease.parent / "previous_servers").glob("*.json"))
        assert len(archives) == 1 and read_json(archives[0]) == previous
    assert not lease.exists()


def test_prepared_pool_discard_is_saved_for_worker_and_never_blanket_approved(manager, monkeypatch):
    from korean_openwakeword import review
    from korean_openwakeword.studio_steps import _saved_review
    project = create(manager)
    first_audio, queue = reference_queue(manager, project["id"])
    state = manager._load(project["id"])
    root = Path(state["project"]).parent
    first = json.loads(queue.read_text(encoding="utf-8"))
    first.update(provenance="public_dataset", source_url="https://example.invalid/public-fixture", license="CC0-1.0")
    second_audio = first_audio.with_name("discard-fixture.wav")
    with wave.open(str(second_audio), "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x01\x00" * 1600)
    second = {**first, "sample_id": "fixture-2", "path": str(second_audio.relative_to(root)), "sha256": digest(second_audio)}
    body = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in [first, second])
    queue.write_text(body, encoding="utf-8")
    pool = root / "review" / "public_pool.jsonl"
    pool.write_text(body, encoding="utf-8")
    descriptor = {"id": "fixture", "kind": "content", "queue": str(queue), "queue_sha256": digest(queue),
                  "pool_manifest": str(pool), "pool_sha256": digest(pool)}
    state["results"]["fixture_review"]["reviews"] = [descriptor]
    manager._save(state)
    decisions = {"fixture-1": {"decision": "keep", "listened": True},
                 "fixture-2": {"decision": "discard", "listened": False}}
    with pytest.raises(ValueError, match="동의"):
        manager.save_review(project["id"], "fixture", {"decisions": decisions, "policy_approved": False})
    def unexpected_review(*args, **kwargs):
        pytest.fail("pool preview saving must not perform full-source admission in the HTTP thread")
    monkeypatch.setattr(review, "apply_review", unexpected_review)
    result = manager.save_review(project["id"], "fixture", {"decisions": decisions, "policy_approved": True})
    assert result["state"] == "review_saved" and result["admission_pending"] is True
    assert "admission" not in result and result["kept"] == 1
    pending = manager._load(project["id"])
    assert pending["inputs"]["review_results"]["fixture"]["admission_pending"] is True
    answer = read_json(pending["inputs"]["review_answers"]["fixture"]["path"])
    assert answer["decisions"]["fixture-2"]["decision"] == "discard"
    assert _saved_review(root, descriptor, {"inputs": pending["inputs"]}) is True
    assert not (root / "review" / "content_admission.json").exists()
    assert not manager.workers.items


def test_public_pool_preview_without_provenance_saves_only_bound_listening_evidence(manager, monkeypatch):
    from korean_openwakeword import review
    project = create(manager)
    _, queue = reference_queue(manager, project["id"])
    state = manager._load(project["id"])
    root = Path(state["project"]).parent
    row = json.loads(queue.read_text(encoding="utf-8"))
    # Real prepared previews carry the selected source binding; the source
    # manifest, rather than every preview, carries its complete provenance.
    for key in ("voice_family_id", "generation_method", "tts_settings_id", "provenance", "source_url", "license"):
        row.pop(key, None)
    row["reviewed_source"] = {"path": row["path"], "sha256": row["sha256"]}
    queue.write_text(json.dumps(row) + "\n", encoding="utf-8")
    pool = root / "review" / "public_sources.jsonl"
    pool.write_text(json.dumps({**row, "provenance": "public_dataset", "source_url": "https://example.invalid/source", "license": "CC0-1.0"}) + "\n", encoding="utf-8")
    descriptor = {"id": "fixture", "kind": "content", "queue": str(queue), "queue_sha256": digest(queue),
                  "pool_manifest": str(pool), "pool_sha256": digest(pool)}
    state["results"]["fixture_review"]["reviews"] = [descriptor]
    manager._save(state)
    monkeypatch.setattr(review, "apply_review", lambda *args, **kwargs: pytest.fail("preview saving must defer source admission"))
    result = manager.save_review(project["id"], "fixture", {
        "decisions": {"fixture-1": {"decision": "keep", "listened": True}}, "policy_approved": True})
    assert result["state"] == "review_saved" and result["admission_pending"] is True
    assert "admission" not in result
    saved = manager._load(project["id"])
    answer = read_json(saved["inputs"]["review_answers"]["fixture"]["path"])
    assert answer["source_manifest_sha256"] == digest(pool)
    assert answer["queued_audio_sha256"] == {"fixture-1": row["sha256"]}
    assert not (root / "review" / "content_admission.json").exists()


def test_foreign_mic_origin_is_rejected_before_model_initialization(manager, http_server, monkeypatch):
    project = create(manager)
    calls = []
    monkeypatch.setattr(manager, "microphone", lambda project_id: calls.append(project_id))
    status, _, _ = http_server(f"/mic/{project['id']}/api/start", "POST", {},
        headers={"Origin": "https://evil.invalid", "X-Koww-Token": manager.token})
    assert status == 403 and not calls


def publish_actual_owner(manager, project_id, *, actual_pid=42123, **overrides):
    job = manager._load(project_id)["job"]
    owner = {"task_id": job["task_id"], "request_sha256": job["request_sha256"],
             "pid": actual_pid, "creation_identity": "actual-python-birth",
             "parent_pid": job["pid"], "started_at": now(), **overrides}
    path = Path(job["directory"]) / "owner.json"
    write_json(path, owner)
    return path, owner


def test_actual_python_owner_keeps_job_live_after_venv_launcher_exits(manager):
    project = create(manager)
    manager.start(project["id"])
    launcher = manager.workers.items[0]
    launcher.returncode = 0
    manager.workers.identities.pop(launcher.pid)
    _, owner = publish_actual_owner(manager, project["id"])
    manager.workers.identities[owner["pid"]] = owner["creation_identity"]
    assert manager.snapshot()["projects"][0]["process_alive"] is True
    manager.tick()
    assert manager._load(project["id"])["status"] == "running"
    manager.start(project["id"])
    assert len(manager.workers.items) == 1
    restarted = studio.StudioManager(manager.workspace, popen=manager.workers)
    assert restarted._load(project["id"])["status"] == "running"
    restarted.start(project["id"])
    assert len(manager.workers.items) == 1
    restarted.close()


@pytest.mark.parametrize("field", ["task_id", "request_sha256"])
def test_actual_owner_from_another_request_is_rejected_without_relaunch(manager, field):
    project = create(manager)
    manager.start(project["id"])
    launcher = manager.workers.items[0]
    launcher.returncode = 0
    manager.workers.identities.pop(launcher.pid)
    path, owner = publish_actual_owner(manager, project["id"], **{field: "wrong-binding"})
    manager.workers.identities[owner["pid"]] = owner["creation_identity"]
    before = digest(path)
    with pytest.raises(ValueError, match="소유 기록|실행 요청"):
        manager.start(project["id"])
    assert digest(path) == before and len(manager.workers.items) == 1


def test_dead_actual_python_lock_is_recovered_only_for_bound_owner_pid(manager):
    project = create(manager)
    manager.start(project["id"])
    launcher = manager.workers.items[0]
    launcher.returncode = 9
    manager.workers.identities.pop(launcher.pid)
    _, owner = publish_actual_owner(manager, project["id"])
    state = manager._load(project["id"])
    root = Path(state["project"]).parent
    lock = root / "features" / ".writer.lock"
    write_json(lock, {"pid": owner["pid"], "fixture": "actual-python-owner"})
    # The actual PID has since been recycled: preserve its lock until the live
    # process is gone even though it is not the original worker anymore.
    manager.workers.identities[owner["pid"]] = "recycled-process-birth"
    with pytest.raises(ValueError, match="살아|재사용"):
        manager._recover_dead_locks(state)
    assert lock.exists()
    manager.workers.identities.pop(owner["pid"])
    manager._recover_dead_locks(state)
    assert not lock.exists()
    archived = list((root / ".studio" / "recovered_locks").glob("*.json"))
    assert len(archived) == 1 and read_json(archived[0])["record"]["pid"] == owner["pid"]
    write_json(lock, {"pid": owner["pid"] + 1, "fixture": "unrelated-dead-process"})
    with pytest.raises(ValueError, match="다른 작업"):
        manager._recover_dead_locks(state)
    assert lock.exists()


@pytest.mark.parametrize("suffix", [".writer.lock", ".canonical_lock/.writer.lock"])
def test_canonical_shared_locks_recover_bound_dead_worker_without_recursive_audio_scan(manager, monkeypatch, suffix):
    project = create(manager)
    manager.start(project["id"])
    launcher = manager.workers.items[0]
    launcher.returncode = 9
    manager.workers.identities.pop(launcher.pid)
    _, owner = publish_actual_owner(manager, project["id"])
    state = manager._load(project["id"])
    root = Path(state["project"]).parent
    shared = Path(state["storage_workspace"]) / "shared"
    lock = shared / "automatic_sources_v3/parts/fixture" / suffix
    record = {"pid": owner["pid"], "fixture": "canonical-actual-worker"}
    write_json(lock, record)
    # A future namespace or arbitrary deep audio folder is outside the exact
    # recovery patterns. Neither is recursively searched or changed.
    unrelated = shared / "automatic_sources_v4/parts/fixture" / suffix
    write_json(unrelated, {"pid": owner["pid"], "fixture": "future-namespace"})
    monkeypatch.setattr(Path, "rglob", lambda *args, **kwargs: pytest.fail("Recovery must not scan corpus audio recursively"))
    manager._recover_dead_locks(state)
    assert not lock.exists() and unrelated.exists()
    archived = [read_json(path) for path in (root / ".studio/recovered_locks").glob("*.json")]
    assert len(archived) == 1
    assert archived[0]["original"] == str(lock)
    assert archived[0]["record"] == record
    assert archived[0]["job"]["request_sha256"] == state["job"]["request_sha256"]


@pytest.mark.parametrize("suffix", [".writer.lock", ".canonical_lock/.writer.lock"])
def test_canonical_shared_locks_preserve_live_recycled_and_other_worker_owners(manager, suffix):
    project = create(manager)
    manager.start(project["id"])
    state = manager._load(project["id"])
    pid = state["job"]["pid"]
    lock = Path(state["storage_workspace"]) / "shared/automatic_sources_v3/parts/fixture" / suffix
    write_json(lock, {"pid": pid, "fixture": "actual-launcher"})
    before = lock.read_bytes()
    manager._recover_dead_locks(state)
    assert lock.read_bytes() == before  # Identified original worker is live.
    manager.workers.items[0].returncode = 9
    manager.workers.identities[pid] = "recycled-birth-identity"
    with pytest.raises(ValueError, match="살아|재사용"):
        manager._recover_dead_locks(state)
    assert lock.read_bytes() == before
    manager.workers.identities.pop(pid)
    write_json(lock, {"pid": pid + 99, "fixture": "another-dead-worker"})
    before = lock.read_bytes()
    with pytest.raises(ValueError, match="다른 작업"):
        manager._recover_dead_locks(state)
    assert lock.read_bytes() == before
    root = Path(state["project"]).parent
    assert not (root / ".studio/recovered_locks").exists()


def test_real_worker_subprocess_records_actual_python_identity_and_error_receipt(tmp_path):
    from korean_openwakeword.studio_steps import preset_settings
    path, request = worker_request(tmp_path, stage="fixture-unknown-no-download")
    request["settings"] = preset_settings("check")
    write_json(path, request)
    environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    source = str(Path(studio.__file__).resolve().parent.parent)
    environment["PYTHONPATH"] = source + os.pathsep + environment.get("PYTHONPATH", "")
    executable = studio._stage_worker_python(environment)
    process = subprocess.Popen([executable, "-m", "korean_openwakeword.studio_worker", "--request", str(path)],
        cwd=tmp_path, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        _, error = process.communicate(timeout=30)
    except subprocess.TimeoutExpired:
        process.kill()
        process.communicate(timeout=5)
        pytest.fail("fixture worker did not finish its bounded unknown-stage check")
    assert process.returncode == 1, error.decode("utf-8", errors="replace")
    owner = read_json(path.parent / "owner.json")
    assert owner["task_id"] == request["task_id"] and owner["request_sha256"] == digest(path)
    assert type(owner["pid"]) is int and owner["pid"] != os.getpid()
    assert owner["creation_identity"] and type(owner["parent_pid"]) is int
    if executable != sys.executable:
        assert owner["pid"] == process.pid
    if owner["pid"] != process.pid:
        # Windows venv python.exe is a launcher; its real child owns the work.
        assert owner["parent_pid"] == process.pid
    else:
        assert owner["parent_pid"] == os.getpid()
    result = read_json(request["result_path"])
    assert result["task_id"] == request["task_id"] and result["request_sha256"] == digest(path)
    assert "Unknown studio stage" in result["error"]["message"]


def test_evaluation_catalog_changes_are_part_of_worker_implementation_identity(tmp_path, monkeypatch):
    package = tmp_path / "fixture_package"
    package.mkdir()
    source = package / "studio.py"
    source.write_text("# isolated fingerprint fixture\n", encoding="utf-8")
    resources = package / "resources"
    resources.mkdir()
    catalog = resources / "evaluation_noise_v2.json"
    catalog.write_text('{"recipe_version":2,"assets":[]}', encoding="utf-8")
    monkeypatch.setattr(studio, "__file__", str(source))
    before = studio._implementation()
    catalog.write_text('{"recipe_version":2,"assets":["different held-out source"]}', encoding="utf-8")
    assert studio._implementation() != before


def test_unstarted_workflow_update_preserves_sources_and_records_exact_prior_state(manager, monkeypatch):
    project = create(manager)
    workflow = manager._path(project["id"])
    state = manager._load(project["id"])
    previous_implementation = state["implementation_id"]
    original_workflow = workflow.read_bytes()
    root = Path(state["project"]).parent
    original = root / "data" / "existing-public-material.bin"
    original.write_bytes(b"previously downloaded material is preserved")
    protected = {path: digest(path) for path in root.rglob("*") if path.is_file() and path != workflow}
    manager._implementation_id = "new-tested-implementation"
    monkeypatch.setattr(studio, "_implementation", lambda: manager._implementation_id)  # Simulate a freshly restarted runtime.
    manager.start(project["id"])
    migrated = manager._load(project["id"])
    assert migrated["implementation_id"] == "new-tested-implementation"
    migration = migrated["migrations"][0]
    assert digest(migration["path"]) == migration["sha256"]
    audit = read_json(migration["path"])
    assert audit["old_implementation_id"] == previous_implementation
    assert audit["new_implementation_id"] == manager._implementation_id
    assert audit["config_sha256"] == state["config_sha256"]
    assert "No workflow execution" in audit["reason"]
    assert Path(audit["previous_workflow"]["path"]).read_bytes() == original_workflow
    assert digest(audit["previous_workflow"]["path"]) == audit["previous_workflow"]["sha256"]
    assert all(digest(path) == checksum for path, checksum in protected.items())
    request = read_json(manager.workers.items[0].request_path)
    assert request["implementation_id"] == manager._implementation_id
    # Starting the already live worker again must not create another migration.
    manager.start(project["id"])
    assert len(manager._load(project["id"])["migrations"]) == 1


@pytest.mark.parametrize("changes", [
    {"results": {"frontend": {"state": "completed"}}},
    {"inputs": {"dependency_backend": "cpu"}},
    {"history": [{"stage": "frontend", "sha256": "old"}]},
    {"last_job": {"task_id": "previous-worker"}}, {"job": {"task_id": "active-worker"}},
    {"status": "running"}, {"status": "paused"}, {"index": 1}])
def test_started_or_decided_workflow_is_never_silently_rebound(manager, changes, monkeypatch):
    project = create(manager)
    state = put_state(manager, project["id"], **changes)
    workflow = manager._path(project["id"])
    original = workflow.read_bytes()
    project_hash = digest(state["project"])
    manager._implementation_id = "new-tested-implementation"
    monkeypatch.setattr(studio, "_implementation", lambda: manager._implementation_id)  # Simulate a freshly restarted runtime.
    with pytest.raises(ValueError, match="라이브러리 코드가 변경"):
        manager._guard_config(state)
    assert workflow.read_bytes() == original and digest(state["project"]) == project_hash
    assert not (Path(state["project"]).parent / ".studio" / "migrations").exists()
    assert not manager.workers.items


@pytest.mark.parametrize("obstruction", ["lock", "old_job", "config"])
def test_unstarted_update_refuses_locks_old_job_files_or_changed_config(manager, obstruction, monkeypatch):
    project = create(manager)
    state = manager._load(project["id"])
    root = Path(state["project"]).parent
    if obstruction == "lock":
        path = root / "features" / ".writer.lock"
        write_json(path, {"pid": 12345})
    elif obstruction == "old_job":
        path = root / ".studio" / "jobs" / "previous" / "request.json"
        write_json(path, {"task_id": "old-attempt"})
    else:
        path = Path(state["project"])
        config = read_json(path)
        config["wakeword"] = "다른호출어"
        write_json(path, config)
    before = path.read_bytes()
    workflow = manager._path(project["id"])
    previous = workflow.read_bytes()
    manager._implementation_id = "new-tested-implementation"
    monkeypatch.setattr(studio, "_implementation", lambda: manager._implementation_id)  # Simulate a freshly restarted runtime.
    with pytest.raises(ValueError):
        manager._guard_config(state)
    assert path.read_bytes() == before and workflow.read_bytes() == previous
    assert not (root / ".studio" / "migrations").exists()
    assert not manager.workers.items


def evaluation_only_queue(manager, project_id):
    _, queue = reference_queue(manager, project_id)
    state = manager._load(project_id)
    root = Path(state["project"]).parent
    row = json.loads(queue.read_text(encoding="utf-8"))
    pool = root / "review" / "held_out_sources.jsonl"
    pool.write_text(json.dumps({**row, "provenance": "public_dataset", "split": "validation", "category": "environment"}) + "\n", encoding="utf-8")
    descriptor = {"id": "fixture", "kind": "content", "queue": str(queue), "queue_sha256": digest(queue),
                  "pool_manifest": str(pool), "pool_sha256": digest(pool), "evaluation_only": True, "pools": []}
    state["results"]["fixture_review"]["reviews"] = [descriptor]
    manager._save(state)
    return root, descriptor


def test_evaluation_only_review_consent_and_saved_evidence_never_approve_training(manager, http_server):
    project = create(manager)
    root, _ = evaluation_only_queue(manager, project["id"])
    approval_hash = digest(root / "approval.json")
    status, content, _ = http_server(f"/review/queue?project={project['id']}&queue=fixture")
    assert status == 200
    payload = json.loads(content)
    assert "학습에는 사용하지 않고" in payload["policy_text"]
    assert "소음 평가에만" in payload["policy_text"]
    assert payload["evaluation_only"] is True and payload["pools"] == []
    result = manager.save_review(project["id"], "fixture", {
        "decisions": {"fixture-1": {"decision": "keep", "listened": True}}, "policy_approved": True})
    assert result["evaluation_only"] is True and result["pools"] == []
    assert result["intended_use"] == "held_out_development_noise" and "admission" not in result
    state = manager._load(project["id"])
    evidence = read_json(state["inputs"]["review_answers"]["fixture"]["path"])
    assert evidence["source_scope"] == "Human dispositions entered through the local review screen"
    assert evidence["evaluation_only"] is True and evidence["pools"] == []
    assert evidence["intended_use"] == "held_out_development_noise"
    assert evidence["consent_scope"] == "Held-out Development noise evaluation only; not for training"
    assert digest(root / "approval.json") == approval_hash
    assert not (root / "review" / "content_admission.json").exists()


def test_evaluation_only_descriptor_cannot_request_training_pool_admission(manager):
    project = create(manager)
    _, descriptor = evaluation_only_queue(manager, project["id"])
    state = manager._load(project["id"])
    descriptor["pools"] = ["noise"]
    state["results"]["fixture_review"]["reviews"] = [descriptor]
    manager._save(state)
    before = manager._path(project["id"]).read_bytes()
    with pytest.raises(ValueError, match="평가 전용"):
        manager.save_review(project["id"], "fixture", {
            "decisions": {"fixture-1": {"decision": "keep", "listened": True}}, "policy_approved": True})
    assert manager._path(project["id"]).read_bytes() == before


def test_reference_budget_update_preserves_bank_answers_and_pauses_before_supplement(manager, monkeypatch):
    view = create(manager)
    state = manager._load(view["id"])
    root = Path(state["project"]).parent
    state["settings"]["train_references"] = 4
    state["index"] = next(i for i, s in enumerate(state["plan"]) if s["id"] == "references_review")
    state.update(status="waiting_review", auto_continue=True,
                 results={"references": {"state": "completed", "result": {"generated": 34}},
                          "references_review": {"state": "waiting_review", "reviews": []}},
                 inputs={"review_answers": {"references": {"fixture": "existing saved answer"}}})
    state["execution_contract"]["settings_sha256"] = identity(state["settings"])
    manager._save(state)
    inputs = json.loads(json.dumps(state["inputs"]))
    preserved = {name: digest(root / name) for name in ("project.json", "voices.json", "approval.json")}
    manager._implementation_id = "reference-budget-release"
    manager._execution_contract = json.loads(json.dumps(manager._execution_contract))
    manager._execution_contract["stages"]["references"] = "expanded-reference-stage"
    manager._execution_contract["stages"]["references_review"] = "versioned-review-stage"
    monkeypatch.setattr(studio, "_audited_reference_update", lambda old, new: {"kind": "fixture_audit"})
    compatibility = manager.describe(state)["migration"]
    assert compatibility["reference_budget_change"]["train_references"] == 20
    migrated = manager.migrate(view["id"])
    after = manager._load(view["id"])
    assert migrated["reference_counts"] == {"train": 20, "validation": 30}
    assert after["plan"][after["index"]]["id"] == "references"
    assert after["status"] == "paused" and after["auto_continue"] is False
    assert after["inputs"] == inputs and after["results"] == state["results"]
    assert len(manager.workers.items) == 0
    assert all(digest(root / name) == sha for name, sha in preserved.items())
    receipt = read_json(after["migrations"][-1]["path"])
    assert receipt["reference_budget_change"]["old_train_references"] == 4
    assert receipt["reference_budget_change"]["validation_references"] == 30
    assert manager.migrate(view["id"])["reference_counts"]["train"] == 20
    assert len(manager._load(view["id"])["migrations"]) == 1


@pytest.mark.parametrize("freeze", ["past_references", "generated_call", "approved_policy"])
def test_reference_budget_never_reinterprets_started_call_generation(manager, freeze):
    view = create(manager)
    state = manager._load(view["id"])
    root = Path(state["project"]).parent
    state["settings"]["train_references"] = 4
    if freeze == "past_references":
        state["index"] = next(i for i, s in enumerate(state["plan"]) if s["id"] == "pilot")
    elif freeze == "generated_call":
        path = root / "data/generated/train/candidates.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture", encoding="utf-8")
    else:
        approval = read_json(root / "approval.json")
        approval["generation_policy_approved"] = True
        write_json(root / "approval.json", approval)
    assert manager._reference_budget_change(state) is None


def test_reference_update_audit_requires_exact_code_and_stage_fingerprints(monkeypatch):
    previous = {"files": {"project.py": "old", "studio_steps.py": "old", "tts.py": "unchanged"},
                "stages": {"references": "old_stage"}}
    current = {"files": {"project.py": "new", "studio_steps.py": "new", "tts.py": "unchanged"},
               "stages": {"references": "new_stage"}}
    for contract in (previous, current):
        contract["computation_sha256"] = identity(contract["files"])
    audit = {"target_computation_sha256": current["computation_sha256"],
             "source_stages_sha256": identity(previous["stages"]),
             "target_stages_sha256": identity(current["stages"]), "evidence_sha256": "a" * 64}
    monkeypatch.setattr(studio, "_AUDITED_REFERENCE_UPDATES", {previous["computation_sha256"]: audit})
    assert studio._audited_reference_update(previous, current)["changed_files"] == ["project.py", "studio_steps.py"]
    current["files"]["tts.py"] = "unreviewed generation change"
    current["computation_sha256"] = identity(current["files"])
    audit["target_computation_sha256"] = current["computation_sha256"]
    assert studio._audited_reference_update(previous, current) is None


def test_new_voice_design_creates_separate_model_instead_of_reusing_legacy_bank(manager):
    view = create(manager)
    state = manager._load(view["id"])
    state["settings"].pop("voice_design_policy")
    manager._save(state)
    before = manager._path(view["id"]).read_bytes()
    revised = create(manager)
    assert revised["id"] != view["id"]
    assert Path(revised["directory"]).name == "model_0002"
    assert manager._path(view["id"]).read_bytes() == before
    assert revised["reference_design"]["policy"] == "balanced_v1"


def test_recipes_and_model_show_actual_balanced_voice_requests(manager):
    for recipe in manager.recipes()["presets"]:
        counts = recipe["reference_design"]["counts"]
        assert counts["train"]["count"] == recipe["train_references"]
        assert counts["validation"]["age"] == {"child": 6, "teenager": 6, "middle-aged": 6, "older adult": 6, "young adult": 6}
        assert counts["validation"]["vocal_effort"] == {"soft": 10, "normal": 10, "strong": 10}
    view = create(manager)
    design = view["reference_design"]
    assert design["counts"]["train"]["gender"] == {"man": 10, "woman": 10}
    assert sorted(design["counts"]["train"]["age"].values()) == [4, 4, 4, 4, 4]
    state = manager._load(view["id"])
    from korean_openwakeword.project import voice_candidates
    write_json(Path(state["project"]).parent / "voices.json", voice_candidates(30))
    legacy = manager.describe(state)["reference_design"]
    assert legacy["policy"] == "legacy"
    assert legacy["counts"]["train"]["age"] == {"young adult": 20}


@pytest.mark.parametrize("index,expected_hours", [(1, 500), (2, 2000 / 3)])
def test_trial_material_budget_updates_only_before_download_completion(manager, index, expected_hours):
    view = create(manager, preset="trial")
    state = manager._load(view["id"])
    project = Path(state["project"])
    config = read_json(project)
    config["targets"]["korean_hours"] = state["settings"]["korean_hours"] = 2000 / 3
    write_json(project, config)
    previous_sha256 = digest(project)
    automatic = project.parent / ".studio/materials/automatic_sources_v3/request.json"
    write_json(automatic, {"policy": {"component_targets": {"yodas2": 2000 / 3}}})
    request_sha256 = digest(automatic)
    state["execution_contract"]["settings_sha256"] = identity(state["settings"])
    state.update(index=index, status="paused", implementation_id="previous", config_sha256=previous_sha256)
    manager._save(state)

    manager.migrate(view["id"])
    migrated = manager._load(view["id"])
    assert migrated["settings"]["korean_hours"] == expected_hours
    assert read_json(project)["targets"]["korean_hours"] == expected_hours
    assert migrated["config_sha256"] == digest(project)
    assert digest(automatic) == request_sha256
    assert "pending_trial_material_budget_change" not in migrated
    evidence = read_json(migrated["migrations"][-1]["path"])
    if index == 1:
        change = evidence["trial_material_budget_change"]
        assert digest(change["previous_config"]["path"]) == previous_sha256
        assert digest(change["updated_config"]["path"]) == digest(project)
    else:
        assert "trial_material_budget_change" not in evidence and digest(project) == previous_sha256


@pytest.mark.parametrize("obstruction", [None, "recycled_pid", "foreign_workspace", "lock_after_recovery"])
def test_automatic_source_resume_recovers_nested_locks_from_original_attempt(manager, monkeypatch, obstruction):
    from korean_openwakeword.commercial_sources import _PROVIDERS, _resolve_url

    project = create(manager, preset="trial")
    manager.start(project["id"])
    manager.workers.items[-1].finish()
    manager.tick()
    state = manager._load(project["id"])
    assert state["job"]["stage"] == "data_download"
    worker = manager.workers.items[-1]
    if obstruction == "foreign_workspace":
        request = read_json(worker.request_path)
        request["workspace"] = str(manager.workspace.parent / "other_workspace")
        write_json(worker.request_path, request)
        state["job"]["request_sha256"] = digest(worker.request_path)
        manager._save(state)
    _, owner = publish_actual_owner(manager, project["id"])
    root = Path(state["project"]).parent
    part = manager.workspace / "shared/automatic_sources_v3/parts/example_yodas_part"
    archive = "data/ko102/audio/00000128.tar.gz"
    provider = _PROVIDERS["yodas2"]
    resolved = {"kind": "commercial_source_resolution_v1", "source_id": "yodas2", "provider": provider,
                "assets": [{"path": archive, "source_url": _resolve_url(provider, archive),
                            "upstream_revision": provider["revision"], "size_bytes": 1040,
                            "checksum_algorithm": "sha256", "sha256": "a" * 64}],
                "metadata_assets": [], "total_bytes": 1040}
    resolved["resolution_sha256"] = identity(resolved)
    write_json(part / "originals/source_resolution.json", resolved)
    write_json(part / ".canonical_lock/.writer.lock", {"pid": owner["pid"], "started_at": now()})
    download_lock = part / "originals/data/ko102/audio/.00000128.tar.gz.download/.writer.lock"
    extraction_lock = part / "audio/part_0000/.writer.lock"
    unrelated_lock = download_lock.parent.with_name(".unlisted.tar.gz.download") / ".writer.lock"
    for lock in (download_lock, extraction_lock, unrelated_lock):
        write_json(lock, {"pid": owner["pid"], "started_at": now()})
    partial = download_lock.parent.parent / "00000128.tar.gz.part"
    partial.write_bytes(b"already downloaded")
    worker.returncode = 9
    manager.workers.identities.pop(worker.pid)
    manager.tick()

    # The previous release recovered the outer shard lock but missed the nested locks.
    with monkeypatch.context() as old_release:
        old_release.setattr(manager, "_automatic_download_locks", lambda shared: {})
        manager.start(project["id"])
    manager.workers.items[-1].finish(error={"type": "RuntimeError", "message": "Writer lock exists"})
    manager.tick()
    assert manager._load(project["id"])["status"] == "error"
    if obstruction == "recycled_pid":
        manager.workers.identities[owner["pid"]] = "recycled-process-birth"
    if obstruction == "lock_after_recovery":
        write_json(download_lock, {"pid": owner["pid"], "started_at": "2099-01-01T00:00:00+00:00"})

    if obstruction:
        with pytest.raises(ValueError, match="다른 작업|재사용"):
            manager.start(project["id"])
        assert len(manager.workers.items) == 3
        assert download_lock.is_file() and extraction_lock.is_file()
    else:
        resumed = manager.start(project["id"])
        assert resumed["status"] == "running" and len(manager.workers.items) == 4
        assert not download_lock.exists() and not extraction_lock.exists()
        records = [read_json(path) for path in (root / ".studio/recovered_locks").glob("*.json")]
        recovered = {row["original"]: row["job"]["task_id"] for row in records}
        assert recovered[str(download_lock)] == recovered[str(extraction_lock)] == state["job"]["task_id"]
    assert unrelated_lock.is_file()
    assert partial.read_bytes() == b"already downloaded"

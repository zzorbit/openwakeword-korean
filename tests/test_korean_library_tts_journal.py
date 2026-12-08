"""Bulk TTS bookkeeping preserves accepted PCM and deterministic retries."""
from collections import Counter
import json
import os
from pathlib import Path
import random
import shutil

import numpy as np
import pytest
import soundfile as sf

from korean_openwakeword import tts
from korean_openwakeword.common import append_row, digest, identity, read_json, read_rows, write_json
from korean_openwakeword.project import create_project


def test_pronunciation_context_binds_call_and_hard_writer_fingerprints(monkeypatch):
    from korean_openwakeword import hard_pilot, hard_tts, studio

    def compatible(name, sha256, *, context_frames=16):
        return "fixed-" + name if context_frames == 16 else sha256

    monkeypatch.setattr(studio, "_compute_dispatch_compatible_digest", compatible)
    fixed = {"wakeword": "보라야", "tts": {}}
    extended = {**fixed, "runtime": {"feature_frames": 31}}
    old_call = tts.call_generation_contract(fixed, "train", [], False, "design")
    new_call = tts.call_generation_contract(extended, "train", [], False, "design")
    assert old_call["implementation_sha256"] == "fixed-tts.py"
    assert "pronunciation_limits" not in old_call
    assert new_call["implementation_sha256"] == digest(tts.__file__)
    limits = new_call["pronunciation_limits"]
    assert limits == {"max_length": 3.04}

    old_hard = hard_tts._current_hard_contract({}, pilot=False)
    new_hard = hard_tts._current_hard_contract({"pronunciation_limits": limits}, pilot=False)
    assert old_hard["implementation"]["sha256"] == "fixed-hard_tts.py"
    assert new_hard["implementation"]["sha256"] == digest(hard_tts.__file__)
    assert new_hard["technical_qc_implementation"]["sha256"] == digest(tts.__file__)

    old_pilot = hard_tts._current_hard_contract({}, pilot=True)
    new_pilot = hard_tts._current_hard_contract({"pronunciation_limits": limits}, pilot=True)
    assert old_pilot["implementation_sha256"] == "fixed-hard_pilot.py"
    assert new_pilot["implementation_sha256"] == digest(hard_pilot.__file__)
    assert new_pilot["technical_qc_sha256"] == digest(tts.__file__)


@pytest.mark.parametrize("preflight", [True, False])
def test_saved_wide_cuda_rows_keep_their_exact_policy_geometry_and_seed(preflight, tmp_path):
    reference_count = 12
    if preflight:
        scope = {"kind": "preflight", "batch_policy": tts.PREFLIGHT_BATCH_POLICY}
        policy = tts.PREFLIGHT_WIDE_BATCH_POLICY
        slots = list(range(10))
    else:
        scope = {"kind": "production", "batch_policy": tts.EAGER_VOICE_FILL_POLICY,
                 "schedule": tts.VOICE_FILL_SCHEDULE}
        policy = tts.PRODUCTION_WIDE_BATCH_POLICY
        slots = [2 + index * reference_count for index in range(8)]
    config, split = {"tts": {"seed": 17}}, "train"
    scope_id, contract_id = identity(scope)[:16], identity({"scope": scope})
    batch = tts._batch_identity(config, split, slots, scope_id, contract_id, policy)
    row = {"slot": slots[-1], "attempt": 0, "cuda_batch": batch,
           "short_clone_policy": tts.SHORT_CLONE_POLICY, "generation_token_limit": 24,
           "ending_boundary_qc": {"policy": tts.CALL_BOUNDARY_POLICY, "token_limit": 24,
                                  "generated_tokens": 20, "termination": "eos"}}
    tts._validate_batch_entry(config, split, row, reference_count, scope, scope_id, contract_id)
    for rejected in ({**batch, "seed": batch["seed"] + 1}, {**batch, "slots": slots[::-1]}):
        with pytest.raises(ValueError, match="CUDA clone batch identity changed"):
            tts._validate_batch_entry(config, split, {**row, "cuda_batch": rejected},
                                      reference_count, scope, scope_id, contract_id)

    settings = {"scope": scope}
    output = tmp_path / "output"
    write_json(output / "contract.json", settings)
    rows = [{**row, "slot": slot} for slot in slots]
    prefix = b'{"previous":true}\r\n'
    payload = "".join(json.dumps(saved, ensure_ascii=False, allow_nan=False) + os.linesep for saved in rows).encode("utf-8")
    journal = output / "candidates.jsonl"
    journal.write_bytes(prefix + payload[:40])
    intent = output / "pending_cuda_batch.json"
    write_json(intent, {"contract_id": contract_id, "rows": rows, "offset": len(prefix)})
    with pytest.raises(ValueError, match="does not belong to this generation contract"):
        tts._recover_call_batch(tmp_path, output, config, split, [None] * reference_count, scope, scope_id, {})
    assert intent.exists() and journal.read_bytes() == prefix + payload[:40]
    tts._recover_call_batch(tmp_path, output, config, split, [None] * reference_count, scope, scope_id, settings)
    assert not intent.exists() and journal.read_bytes() == prefix + payload


def approved_project(path, method, count=6):
    project = create_project(path, "보라야", "bora", positive_originals=count)
    config = read_json(project)
    approval = read_json(path / "approval.json")
    approval.update(state="accepted", generation_policy_approved=True,
                    generation_method=method, tts_settings_id=identity(config["tts"]),
                    accepted_reference_families=["voice_0", "voice_1"])
    write_json(path / "approval.json", approval)
    if method == "clone":
        directory = path / "data" / "references" / "train"
        directory.mkdir(parents=True)
        for number in range(2):
            audio = directory / f"voice_{number}.wav"
            sf.write(audio, np.sin(np.arange(8000) / (20 + number)) * .1, 16000, subtype="FLOAT")
            append_row(directory / "references.jsonl", {
                "voice_family_id": f"voice_{number}", "path": str(audio.relative_to(path)),
                "sha256": digest(audio), "text": "합성 참조 음성입니다.",
                "provenance": "qwen_synthetic_reference", "human_reference_used": False,
                "split": "train", "status": "accepted",
            })
    return project


class SeededQwen:
    """Deterministic Qwen stand-in with one bad duration and one duplicate."""
    def __init__(self, config, interrupt_at=None):
        self.config = config
        self.interrupt_at = interrupt_at
        self.seeds = []
        self.prompts = []

    def seed(self, slot, attempt):
        return int(identity([self.config["tts"]["seed"], "train", slot, attempt])[:8], 16)

    def create_voice_clone_prompt(self, **kwargs):
        self.prompts.append(kwargs)
        return [object()]

    @staticmethod
    def waveform(seed, frames=9600):
        rng = np.random.RandomState(seed)
        return .15 * np.sin(np.arange(frames) / 20) + rng.normal(0, .002, frames)

    def generate_voice_design(self, text, language, **kwargs):
        assert text == "보라야" and language == "Korean"
        seed = int(np.random.get_state()[1][0])
        self.seeds.append(seed)
        if len(self.seeds) == self.interrupt_at:
            raise RuntimeError("simulated interruption before candidate persistence")
        frames = 144000 if seed == self.seed(0, 0) else 9600
        wave = .15 * np.sin(np.arange(frames) / 20) + np.random.normal(0, .002, frames)
        if seed == self.seed(1, 0):
            wave = self.waveform(self.seed(0, 1))
        return [wave], 16000

    generate_voice_clone = generate_voice_design


def cpu_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def stable_rows(path):
    rows = read_rows(path)
    return [{key: value for key, value in row.items() if key not in ("created_at", "generation_seconds")}
            for row in rows]


@pytest.mark.parametrize("method", ["clone", "design"])
def test_interrupted_retries_match_uninterrupted_pcm_manifest_and_rng(tmp_path, monkeypatch, method):
    monkeypatch.setattr(tts, "_seed", cpu_seed)
    projects = [approved_project(tmp_path / name, method) for name in ("full", "resumed")]
    if method == "clone":
        # FLOAT WAVs include a PEAK timestamp. Reuse the same bound reference
        # bytes so this compares interrupted work with identical inputs.
        queue = "data/references/train/references.jsonl"
        for reference in read_rows(projects[0].parent / queue):
            source = projects[0].parent / reference["path"]
            target = projects[1].parent / reference["path"]
            shutil.copyfile(source, target)
            assert digest(source) == digest(target) == reference["sha256"]
        shutil.copyfile(projects[0].parent / queue, projects[1].parent / queue)
    config = read_json(projects[0])
    full = SeededQwen(config)
    expected = tts.generate(projects[0], method=method, model=full)
    full_rng = np.random.get_state()
    interrupted = SeededQwen(config, interrupt_at=5)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        tts.generate(projects[1], method=method, model=interrupted)
    retry = SeededQwen(config)
    actual = tts.generate(projects[1], method=method, model=retry)
    resumed_rng = np.random.get_state()
    assert full.seeds == interrupted.seeds[:4] + retry.seeds
    assert interrupted.seeds[-1] == retry.seeds[0]
    assert full_rng[0] == resumed_rng[0] and np.array_equal(full_rng[1], resumed_rng[1])
    assert full_rng[2:] == resumed_rng[2:]
    queues = [project.parent / "data/generated/train/candidates.jsonl" for project in projects]
    rows = stable_rows(queues[0])
    assert rows == stable_rows(queues[1])
    assert rows[0]["qc"]["reasons"] == ["duration_outlier"]
    assert rows[2]["qc"]["reasons"] == ["exact_duplicate"]
    assert [r["sample_id"] for r in rows[:4]] == ["train_000000_attempt0", "train_000000_attempt1",
                                                "train_000001_attempt0", "train_000001_attempt1"]
    for row in rows:
        pcm = [sf.read(project.parent / row["path"], dtype="int16")[0] for project in projects]
        assert np.array_equal(*pcm)
    manifest = config["manifests"]["positive_train"]
    assert stable_rows(projects[0].parent / manifest) == stable_rows(projects[1].parent / manifest)
    assert {k: v for k, v in expected.items() if k != "review_queue"} == {
        k: v for k, v in actual.items() if k != "review_queue"}
    assert expected["attempts"] == 8 and expected["technical_pass"] == 6
    assert expected["policy_admitted"] == 6 and expected["human_listened"] == 0
    assert expected["independent_STT_runs"] == 0
    if method == "clone":
        assert len(full.prompts) == 2 and len(interrupted.prompts) == 2 and len(retry.prompts) == 2


def test_bulk_hashes_immutable_settings_once_without_changing_contract_ids(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "_seed", cpu_seed)
    project = approved_project(tmp_path / "word", "design", count=20)
    model = SeededQwen(read_json(project))
    calls = Counter()
    original_identity = tts.identity

    def measured_identity(value):
        if isinstance(value, dict):
            calls["contract" if "references" in value else "tts_settings"] += 1
        return original_identity(value)

    monkeypatch.setattr(tts, "identity", measured_identity)
    tts.generate(project, method="design", model=model)
    queue = project.parent / "data/generated/train/candidates.jsonl"
    rows = read_rows(queue)
    assert len(rows) == 22
    assert calls == {"tts_settings": 1, "contract": 1}
    contract = read_json(queue.parent / "contract.json")
    assert all(r["generation_contract_id"] == identity(contract) for r in rows)
    assert all(r["tts_settings_id"] == identity(read_json(project)["tts"]) for r in rows)


def test_completed_candidates_are_reused_and_changed_contract_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "_seed", cpu_seed)
    project = approved_project(tmp_path / "word", "design", count=2)
    model = SeededQwen(read_json(project))
    first = tts.generate(project, method="design", model=model)
    queue = project.parent / "data/generated/train/candidates.jsonl"
    before = queue.read_bytes()

    def forbidden(*args, **kwargs):
        pytest.fail("Completed candidates must not load or rerun TTS")

    monkeypatch.setattr(tts, "_load_model", forbidden)
    monkeypatch.setattr(tts, "_seed", forbidden)
    again = tts.generate(project, method="design")
    assert again == first and queue.read_bytes() == before
    contract = read_json(queue.parent / "contract.json")
    contract["tts"]["seed"] += 1
    write_json(queue.parent / "contract.json", contract)
    with pytest.raises(ValueError, match="settings changed"):
        tts.generate(project, method="design")
    assert queue.read_bytes() == before


def test_positive_journal_cannot_be_rebound_after_contract_is_lost(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "_seed", cpu_seed)
    project = approved_project(tmp_path / "word", "design", count=2)
    tts.generate(project, method="design", model=SeededQwen(read_json(project)))
    directory = project.parent / "data/generated/train"
    queue = directory / "candidates.jsonl"
    before = queue.read_bytes()
    (directory / "contract.json").unlink()
    monkeypatch.setattr(tts, "_load_model", lambda *args: pytest.fail("No TTS before contract verification"))
    with pytest.raises(ValueError, match="journal exists without its frozen contract"):
        tts.generate(project, method="design")
    assert queue.read_bytes() == before
    assert not (directory / "contract.json").exists()


def test_completed_positive_resume_preserves_existing_contract(tmp_path, monkeypatch):
    monkeypatch.setattr(tts, "_seed", cpu_seed)
    project = approved_project(tmp_path / "word", "design", count=2)
    tts.generate(project, method="design", model=SeededQwen(read_json(project)))
    contract = project.parent / "data/generated/train/contract.json"
    original_write = tts.write_json

    def preserve_contract(path, value):
        assert path != contract, "An existing frozen generation contract must not be rewritten"
        return original_write(path, value)

    monkeypatch.setattr(tts, "write_json", preserve_contract)
    assert tts.generate(project, method="design")["full_target_reached"]


def test_reference_journal_also_requires_its_original_contract(tmp_path, monkeypatch):
    class ReferenceFixture:
        def generate_voice_design(self, **kwargs):
            return [.1 * np.sin(np.arange(8000) / 20)], 16000

    monkeypatch.setattr(tts, "_seed", cpu_seed)
    project = create_project(tmp_path / "word", "보라야", "bora")
    tts.generate_references(project, limit=1, model=ReferenceFixture())
    directory = project.parent / "data/references/train"
    queue = directory / "references.jsonl"
    before = queue.read_bytes()
    (directory / "contract.json").unlink()
    monkeypatch.setattr(tts, "_load_model", lambda *args: pytest.fail("No TTS before reference contract verification"))
    with pytest.raises(ValueError, match="journal exists without its frozen contract"):
        tts.generate_references(project, limit=1)
    assert queue.read_bytes() == before
    assert not (directory / "contract.json").exists()


@pytest.mark.parametrize("method", ["clone", "design"])
def test_smaller_limit_reports_completion_without_replacing_larger_run(tmp_path, monkeypatch, method):
    project = approved_project(tmp_path / "word", method)
    config = read_json(project)
    monkeypatch.setattr(tts, "_seed", cpu_seed)
    model = SeededQwen(config)
    first = tts.generate(project, limit=2, method=method, model=model)
    output = project.parent / "data/generated/train"
    manifest = project.parent / config["manifests"]["positive_train"]
    protected = [output / "summary.json", output / "candidates.jsonl", manifest]
    before = [path.read_bytes() for path in protected]
    completed = list(model.seeds)
    second = tts.generate(project, limit=1, method=method, model=model)
    assert first["technical_pass"] == first["target"] == 2
    assert second["technical_pass"] == second["target"] == 1 and second["full_target_reached"]
    assert model.seeds == completed and [path.read_bytes() for path in protected] == before


def test_positive_retries_an_attempt_that_only_fails_after_pcm16_quantization(tmp_path, monkeypatch):
    project = approved_project(tmp_path / "word", "clone")
    config = read_json(project)
    monkeypatch.setattr(tts, "_seed", cpu_seed)
    quiet = np.tile([.0009917, .001020, -.0009917, -.001020], 2400)

    class Model(SeededQwen):
        def generate_voice_clone(self, **options):
            seed = int(np.random.get_state()[1][0])
            return [quiet if seed == self.seed(0, 0) else self.waveform(seed)], 16000

    result = tts.generate(project, limit=1, model=Model(config))
    failed, passed = read_rows(result["review_queue"])
    assert tts.technical_qc(quiet, 16000)[0]["passed"]
    assert failed["qc"]["reasons"] == ["near_silence"] and not failed["qc"]["passed"]
    assert failed["candidate_pcm_qc"] == passed["candidate_pcm_qc"] == tts.CANDIDATE_PCM_QC
    assert passed["qc"]["passed"] and result["full_target_reached"]


@pytest.mark.parametrize("choice", ["default", "custom", "legacy"])
def test_reference_sentence_matches_generation_contract_and_review_without_rewriting_config(tmp_path, monkeypatch, choice):
    from korean_openwakeword.project import DEFAULT_VOICE_SAMPLE_TEXT, load_project
    monkeypatch.setattr(tts, "_seed", cpu_seed)
    project = create_project(tmp_path / "word", "보라야", "bora")
    config = read_json(project)
    if choice == "legacy":
        config["tts"].pop("reference_text")
        expected = tts.REFERENCE_TEXT
    elif choice == "custom":
        config["tts"]["reference_text"] = expected = "반갑습니다. 오늘도 좋은 하루 보내세요."
    else:
        expected = DEFAULT_VOICE_SAMPLE_TEXT
        assert config["tts"]["reference_text"] == "오늘은 창밖으로 따뜻한 햇살이 들어옵니다."
    write_json(project, config)
    before = project.read_bytes()
    calls = []

    class ReferenceFixture:
        def generate_voice_design(self, **kwargs):
            calls.append(kwargs["text"])
            return [.1 * np.sin(np.arange(8000) / 20)], 16000

    result = tts.generate_references(project, limit=1, model=ReferenceFixture())
    row = read_rows(result["review_queue"])[0]
    contract = read_json(project.parent / "data/references/train/contract.json")
    assert calls == [expected] and row["text"] == contract["text"] == expected
    assert project.read_bytes() == before
    assert ("reference_text" in load_project(project)[1]["tts"]) == (choice != "legacy")
    queue_before = Path(result["review_queue"]).read_bytes()
    tts.generate_references(project, limit=1, model=ReferenceFixture())
    assert calls == [expected] and Path(result["review_queue"]).read_bytes() == queue_before


@pytest.mark.parametrize("text", [None, False, 123, "", " \n "])
def test_reference_sentence_rejects_empty_or_nontext_settings(tmp_path, text):
    from korean_openwakeword.project import load_project
    project = create_project(tmp_path / "word", "보라야", "bora")
    config = read_json(project)
    config["tts"]["reference_text"] = text
    write_json(project, config)
    with pytest.raises(ValueError, match="reference_text"):
        load_project(project)

"""Candidate generation must stay reproducible, gated and separate from admission."""
from collections import Counter
from pathlib import Path
import json

import numpy as np
import pytest
import soundfile as sf

from korean_openwakeword import hard_tts
from korean_openwakeword.common import append_row, digest, identity, read_json, read_rows, write_json
from korean_openwakeword.data import validate_hard_negative
from korean_openwakeword.hard_phrase_policy import protected_call_terms, validate_noncall_text
from korean_openwakeword.project import create_project


PHRASES = ["보리", "보리야", "보람아", "돌아와"]


def approved_project(tmp_path):
    project = create_project(tmp_path / "bora", "보라야", "bora", positive_originals=1000)
    root = project.parent
    config = read_json(project)
    references = []
    for number in range(4):
        path = root / "data" / "references" / "train" / f"voice{number}.wav"
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, .1 * np.sin(np.arange(16000) * (.04 + number * .01)), 16000, subtype="PCM_16")
        row = {"voice_family_id": f"voice{number}", "split": "train", "path": path.relative_to(root).as_posix(),
            "sha256": digest(path), "text": "합성 참조 문장", "status": "accepted",
            "human_reference_used": False, "provenance": "qwen_synthetic_reference"}
        append_row(path.parent / "references.jsonl", row)
        references.append(row)
    write_json(root / "approval.json", {"state": "accepted", "wakeword": "보라야", "human_reference_used": False,
        "generation_policy_approved": True, "generation_method": "clone", "tts_settings_id": identity(config["tts"]),
        "accepted_reference_families": [r["voice_family_id"] for r in references]})
    return project


class FakeModel:
    def __init__(self, fail_at=None, duplicate=False, long_first=False):
        self.calls = 0
        self.prompts = 0
        self.fail_at = fail_at
        self.duplicate = duplicate
        self.long_first = long_first

    def create_voice_clone_prompt(self, **kwargs):
        self.prompts += 1
        return kwargs["ref_audio"]

    def generate_voice_clone(self, **kwargs):
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("simulated interruption")
        count = 40000 if self.long_first and self.calls == 1 else 16000
        frequency = .045 if self.duplicate else .025 + self.calls * .002
        return [.1 * np.sin(np.arange(count) * frequency)], 16000


@pytest.fixture(autouse=True)
def no_seed_gpu(monkeypatch):
    monkeypatch.setattr(hard_tts.tts, "_seed", lambda seed: None)


def freeze_before_short_clone(root, directory, *, pilot=False, previous_source=None):
    """Convert fixture rows to the exact journal shape written before short limits."""
    contract_path = directory / "contract.json"
    contract = read_json(contract_path)
    contract.pop("short_clone_policy")
    previous_qc = "25d0243343bda89d78c29bc4df61b79d6b4855fde88a76ec63358b78cabd4e8b"
    if pilot:
        contract.update(implementation_sha256="79dbf0a72191c7bc2372d149e002490f17cec935dcd49dfa6b83476e323c39fb",
                        technical_qc_sha256=previous_qc)
    else:
        contract["implementation"]["sha256"] = previous_source or "53d3bb6a2d9c346cfab015caa962499ac7f0a5564c200cf55609c12f4285836c"
        contract["technical_qc_implementation"]["sha256"] = previous_qc
    write_json(contract_path, contract)
    binding = {"path": contract_path.relative_to(root).as_posix(), "sha256": digest(contract_path)}
    journal = directory / "candidates.jsonl"
    rows = read_rows(journal)
    for row in rows:
        for key in ("short_clone_policy", "short_clone_update", "generation_token_limit", "clone_reference_preparation"):
            row.pop(key)
        row.pop("candidate_pcm_qc", None)
        row["generation_contract"] = binding
        if not pilot:
            row["generation_contract_id"] = identity(contract)
    journal.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    return rows


def use_short_clone_release_fingerprints(patch, *, pilot, windows):
    from korean_openwakeword import hard_pilot
    from korean_openwakeword.studio import _COMPUTE_DISPATCH_COMPATIBLE_DIGESTS

    implementation = hard_pilot if pilot else hard_tts
    name = "hard_pilot.py" if pilot else "hard_tts.py"
    variant = int(windows)
    source_hashes = {
        "hard_pilot.py": ("4ffa5d27c2ce746846c15e6eeb96767d786b3d533ba892a458c1269b45f25d77",
                          "4168622e399f62b22ba95783731e57b10776c3498ea83059be8a16f8db66b4be"),
        "hard_tts.py": ("63fffbc8ebee268c1cc70e64f80fb0c2c49a563668f2c52af462ad855caba105",
                        "a68cfa27a8c5fd55d707c8bf2b718177c81f3b5010624c7af3e7bc8bb8d0d1ef"),
        "tts.py": ("cf3359d89b53bf21531381658f3dabc0c5599d53170150fb0b61e2479c061d08",
                   "5714cd590420168112fec8540dc6c854b2ff94728dcabd449f94ed5a9018ac3f"),
    }
    hard_hash = _COMPUTE_DISPATCH_COMPATIBLE_DIGESTS[name][source_hashes[name][variant]]
    qc_hash = _COMPUTE_DISPATCH_COMPATIBLE_DIGESTS["tts.py"][source_hashes["tts.py"][variant]]
    patch.setattr(implementation, "_implementation_sha256", lambda: hard_hash)
    patch.setattr(hard_tts.tts, "_technical_qc_sha256", lambda: qc_hash)


def test_short_clone_compatibility_requires_exact_release_pair_and_settings():
    from korean_openwakeword.call_generation_history import compatible_hard_contract

    expected = {"short_clone_policy": hard_tts.tts.SHORT_CLONE_POLICY,
                "implementation_sha256": "current", "technical_qc_sha256": "current-qc",
                "phrases": ["보리"], "samples_per_phrase": 2}
    archived = {**expected,
                "implementation_sha256": "4acf18a929dd6c6243b06fe67b9136125bb4e879558579588054cec28a534334",
                "technical_qc_sha256": "4b80f8a5561ba98454b8e6fd8b0449301b6bf3852d6eb78b8f3af043b52bb488"}
    assert compatible_hard_contract(archived, expected, pilot=True)
    assert not compatible_hard_contract({**archived, "samples_per_phrase": 3}, expected, pilot=True)
    mixed = {**archived, "technical_qc_sha256": "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf"}
    assert not compatible_hard_contract(mixed, expected, pilot=True)


@pytest.mark.parametrize("pilot", [False, True])
@pytest.mark.parametrize("windows", [False, True])
@pytest.mark.parametrize("legacy", [False, True])
def test_resume_healthy_short_clone_release_without_rewriting_provenance(tmp_path, monkeypatch, pilot, windows, legacy):
    from korean_openwakeword.hard_pilot import generate_hard_pilot

    project = approved_project(tmp_path)
    root = project.parent
    output = root / "data/generated" / ("hard_pilot" if pilot else "hard")
    model = FakeModel()
    phrases = PHRASES[:3]

    def generate(pause_requested=None):
        if pilot:
            return generate_hard_pilot(project, phrases, 1, model, pause_requested=pause_requested)[0]
        return hard_tts.generate_hard(project, phrases, model=model, samples_per_phrase=1, pause_requested=pause_requested)

    with monkeypatch.context() as patch:
        use_short_clone_release_fingerprints(patch, pilot=pilot, windows=windows)
        with pytest.raises(hard_tts.HardGenerationPaused):
            generate(lambda: model.calls >= 1)
        if legacy:
            freeze_before_short_clone(root, output, pilot=pilot)
            with pytest.raises(hard_tts.HardGenerationPaused):
                generate(lambda: model.calls >= 2)

    journal = output / "candidates.jsonl"
    contract_path = output / "contract.json"
    update_receipt = output / "short_clone_update.json"
    before = read_rows(journal)
    before[-1].pop("candidate_pcm_qc")
    journal.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in before), encoding="utf-8")
    original_journal, original_contract = journal.read_bytes(), contract_path.read_bytes()
    original_update = update_receipt.read_bytes() if legacy else None

    assert generate()["full_target_reached"] and model.calls == 3
    assert journal.read_bytes().startswith(original_journal)
    assert contract_path.read_bytes() == original_contract
    assert all(digest(root / row["path"]) == row["sha256"] for row in before)
    assert (update_receipt.read_bytes() if update_receipt.exists() else None) == original_update
    completed = read_rows(journal)
    assert completed[:len(before)] == before
    assert all(row["candidate_pcm_qc"] == hard_tts.tts.CANDIDATE_PCM_QC for row in completed[len(before):])

    contract = read_json(contract_path)
    context = hard_tts.short_clone_admission_context(root, output, contract, pilot=pilot)
    references = {entry["voice_family_id"]: entry for entry in contract["references"]}
    for row in completed:
        assert hard_tts.verify_short_clone_admission(root, row, references[row["voice_family_id"]], contract, context) == 3
    after = journal.read_bytes()
    assert generate()["full_target_reached"] and model.calls == 3
    assert journal.read_bytes() == after


@pytest.mark.parametrize("pilot", [False, True])
def test_resume_refuses_pre_pcm_qc_acceptance_when_saved_audio_fails(tmp_path, monkeypatch, pilot):
    from korean_openwakeword.audio import pcm16
    from korean_openwakeword.hard_pilot import generate_hard_pilot

    class BorderlineModel(FakeModel):
        def generate_voice_clone(self, **kwargs):
            self.calls += 1
            samples = np.tile(np.array([32.49, -33.49, -32.49, 33.49]) / 32768, 4000)
            assert hard_tts.tts.technical_qc(samples, 16000)[0]["passed"]
            return [samples], 16000

    project = approved_project(tmp_path)
    root = project.parent
    output = root / "data/generated" / ("hard_pilot" if pilot else "hard")
    model = BorderlineModel()

    def generate(pause_requested=None):
        if pilot:
            return generate_hard_pilot(project, PHRASES[:2], 1, model, pause_requested=pause_requested)[0]
        return hard_tts.generate_hard(project, PHRASES[:2], 2, model, pause_requested=pause_requested)

    with monkeypatch.context() as patch:
        use_short_clone_release_fingerprints(patch, pilot=pilot, windows=False)
        patch.setattr(hard_tts.tts, "encode_candidate_pcm16", lambda converted, qc: (pcm16(converted[0]), converted[1]))
        with pytest.raises(hard_tts.HardGenerationPaused):
            generate(lambda: model.calls == 1)
    journal = output / "candidates.jsonl"
    row, = read_rows(journal)
    assert row["technical_pass"]
    row.pop("candidate_pcm_qc")
    journal.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    protected = {path: digest(path) for path in (output / "contract.json", journal, root / row["path"])}

    with pytest.raises(ValueError, match="Stored Hard candidate no longer passes technical QC"):
        generate()
    assert model.calls == 1
    assert all(digest(path) == sha256 for path, sha256 in protected.items())


@pytest.mark.parametrize("pilot", [False, True])
@pytest.mark.parametrize("technical_failure", [False, True])
def test_pause_saves_current_attempt_then_resumes_without_regenerating_it(tmp_path, pilot, technical_failure):
    from korean_openwakeword.hard_pilot import generate_hard_pilot

    project = approved_project(tmp_path)
    model = FakeModel(long_first=technical_failure)
    phrases = PHRASES[:2]
    revision = "c" * 32
    if pilot:
        generate = lambda **options: generate_hard_pilot(project, phrases, 4, model, revision=revision, **options)[0]
    else:
        generate = lambda **options: hard_tts.generate_hard(project, phrases, 2, model, revision=revision, **options)
    directory = project.parent / "data/generated/hard_phrase_revisions" / revision / ("hard_pilot" if pilot else "hard")
    with pytest.raises(hard_tts.HardGenerationPaused):
        generate(pause_requested=lambda: model.calls >= 1)
    journal = directory / "candidates.jsonl"
    before = read_rows(journal)
    assert len(before) == model.calls == 1 and before[0]["technical_pass"] is not technical_failure
    assert digest(project.parent / before[0]["path"]) == before[0]["sha256"]
    assert not (directory / ".writer.lock").exists()
    result = generate()
    assert result["full_target_reached"] and model.calls == (3 if technical_failure else 2)
    resumed = read_rows(journal)
    assert resumed[0] == before[0]
    assert [(row["slot"], row["attempt"]) for row in resumed] == (
        [(0, 0), (1, 0), (0, 1)] if technical_failure else [(0, 0), (1, 0)])
    assert digest(project.parent / before[0]["path"]) == before[0]["sha256"]


def test_pause_update_resumes_the_previous_frozen_hard_contract(tmp_path):
    project = approved_project(tmp_path)
    model = FakeModel()
    previous_source = "91fc1bcfb0ef14e2f563416a7ebe562061cfe217c83b979e9a9a011c767c85e9"
    with pytest.raises(hard_tts.HardGenerationPaused):
        hard_tts.generate_hard(project, PHRASES, 2, model, pause_requested=lambda: model.calls >= 1)
    output = project.parent / "data/generated/hard"
    contract = output / "contract.json"
    first, = freeze_before_short_clone(project.parent, output, previous_source=previous_source)
    original = digest(contract)
    assert read_json(contract)["implementation"]["sha256"] == previous_source
    result = hard_tts.generate_hard(project, PHRASES, 2, model)
    assert result["technical_pass"] == model.calls == 2
    assert digest(contract) == original
    assert read_rows(output / "candidates.jsonl")[0] == first


@pytest.mark.parametrize("pilot", [False, True])
def test_recover_exhausted_legacy_length_failure_and_verify_for_admission(tmp_path, pilot):
    from korean_openwakeword.hard_pilot import generate_hard_pilot

    project = approved_project(tmp_path)
    root = project.parent
    revision = "d" * 32
    phrases = PHRASES[:2]
    output = root / "data/generated/hard_phrase_revisions" / revision / ("hard_pilot" if pilot else "hard")

    def generate(model):
        if pilot:
            return generate_hard_pilot(project, phrases, 1, model, revision=revision)[0]
        return hard_tts.generate_hard(project, phrases, model=model, samples_per_phrase=1, revision=revision)

    class LongFirstPhrase(FakeModel):
        def generate_voice_clone(self, **kwargs):
            self.calls += 1
            frames = 40000 if kwargs["text"] == phrases[0] else 16000
            return [.1 * np.sin(np.arange(frames) * (.08 + self.calls * .002))], 16000

    initial = generate(LongFirstPhrase())
    assert initial["technical_pass"] == 1 and initial["exhausted_slots"] == [0]
    assert initial["exhausted_slot_details"][0]["text"] == phrases[0]
    assert not hard_tts.hard_generation_recovery_available(output, pilot=pilot)
    before = freeze_before_short_clone(root, output, pilot=pilot)
    journal, contract_path = output / "candidates.jsonl", output / "contract.json"
    original_journal, original_contract = journal.read_bytes(), contract_path.read_bytes()
    assert hard_tts.hard_generation_recovery_available(output, pilot=pilot)
    model = FakeModel()
    assert generate(model)["full_target_reached"] and model.calls == 1
    assert not hard_tts.hard_generation_recovery_available(output, pilot=pilot)
    assert journal.read_bytes().startswith(original_journal) and contract_path.read_bytes() == original_contract
    assert all(digest(root / row["path"]) == row["sha256"] for row in before)
    row = read_rows(journal)[-1]
    assert (row["slot"], row["attempt"], row["technical_pass"]) == (0, 3, True)
    contract = read_json(contract_path)
    reference = contract["references"][0]
    context = hard_tts.short_clone_admission_context(root, output, contract, pilot=pilot)
    assert hard_tts.verify_short_clone_admission(root, row, reference, contract, context) == 6
    with pytest.raises(ValueError, match="bound synthesis update journal"):
        hard_tts.verify_short_clone_admission(root, {**row, "seed": 0}, reference, contract, context)
    journal.write_bytes(b"\n" + journal.read_bytes())
    with pytest.raises(ValueError, match="journal prefix changed"):
        hard_tts.short_clone_admission_context(root, output, contract, pilot=pilot)


@pytest.mark.parametrize("pilot", [False, True])
def test_reject_audio_at_length_cap_even_if_speech_itself_passes_qc(tmp_path, monkeypatch, pilot):
    from korean_openwakeword.hard_pilot import generate_hard_pilot

    project = approved_project(tmp_path)
    calls = []

    def generate_short_clone(model, *, retry, expected_reuses, **kwargs):
        calls.append((kwargs["text"], retry))
        if len(calls) == 1:
            waveform = np.pad(.1 * np.sin(np.arange(19200) * .06), (0, 23040))
            assert hard_tts.tts.technical_qc(waveform, 24000)[0]["passed"]
            return [waveform], 24000, 23
        return (*model.generate_voice_clone(**kwargs), None)

    monkeypatch.setattr(hard_tts.tts, "generate_short_clone", generate_short_clone)
    phrases = PHRASES[:2]
    if pilot:
        result, _ = generate_hard_pilot(project, phrases, 1, FakeModel())
    else:
        result = hard_tts.generate_hard(project, phrases, model=FakeModel(), samples_per_phrase=1)
    output = project.parent / "data/generated" / ("hard_pilot" if pilot else "hard")
    rows = read_rows(output / "candidates.jsonl")
    assert result["full_target_reached"] and calls == [(phrases[0], False), (phrases[1], False), (phrases[0], True)]
    assert rows[0]["qc"]["reasons"] == ["generation_length_limit"] and rows[0]["technical_pass"] is False
    assert rows[0]["generation_token_limit"] == 23


@pytest.mark.parametrize("pilot", [False, True])
def test_reject_audio_below_rms_threshold_after_pcm_quantization(tmp_path, pilot):
    from korean_openwakeword.hard_pilot import generate_hard_pilot

    class BorderlineThenValid(FakeModel):
        def generate_voice_clone(self, **kwargs):
            if not self.calls:
                self.calls += 1
                # Both levels round down in PCM16. Their float RMS passes the
                # threshold, but their stored PCM16 RMS is below it.
                cycle = np.array([32.49, -33.49, -32.49, 33.49]) / 32768
                samples = np.tile(cycle, 4000)
                assert hard_tts.tts.technical_qc(samples, 16000)[0]["passed"]
                return [samples], 16000
            return super().generate_voice_clone(**kwargs)

    project = approved_project(tmp_path)
    model = BorderlineThenValid()
    if pilot:
        def generate():
            return generate_hard_pilot(project, PHRASES[:1], 1, model)[0]
    else:
        def generate():
            return hard_tts.generate_hard(project, PHRASES[:1], 1, model)
    output = project.parent / "data/generated" / ("hard_pilot" if pilot else "hard")
    assert generate()["full_target_reached"]
    journal = output / "candidates.jsonl"
    rejected, accepted = read_rows(journal)
    assert rejected["candidate_pcm_qc"] == accepted["candidate_pcm_qc"] == "stored_pcm16_v1"
    assert not rejected["technical_pass"] and rejected["qc"]["reasons"] == ["near_silence"]
    assert rejected["start_s"] is None and rejected["end_s"] is None
    assert accepted["technical_pass"] and model.calls == 2
    before = journal.read_bytes()
    assert generate()["full_target_reached"] and model.calls == 2
    assert journal.read_bytes() == before


def test_revised_phrase_sample_review_bulk_generation_and_admission_use_the_same_scope(tmp_path, monkeypatch):
    from korean_openwakeword import studio_steps, tts_runtime
    from korean_openwakeword.hard_pilot import HARD_SAMPLE_REVIEW_POLICY

    project = approved_project(tmp_path)
    root = project.parent
    model = FakeModel()
    monkeypatch.setattr(tts_runtime, "CloneRuntime", lambda *args, **kwargs: model)
    settings = studio_steps.preset_settings("check")
    config = read_json(project)
    settings.update(hard_review_policy=HARD_SAMPLE_REVIEW_POLICY,
                    rounds=config["augmentation_rounds"], updates=config["training"]["updates"],
                    generic_hours=config["targets"]["generic_hours"], korean_hours=config["targets"]["korean_hours"])
    revision, phrases = "a" * 32, PHRASES[:2]
    context = {"inputs": {"hard_phrases": phrases, "hard_phrases_approved": True, "hard_phrase_revision": revision},
               "results": {}}
    review_path = root / ".studio/hard_phrase_revisions" / revision
    audio_path = root / "data/generated/hard_phrase_revisions" / revision

    def complete(stage):
        outcome = studio_steps.run_stage(project, tmp_path, settings, stage, context)
        assert outcome["state"] == "completed"
        context["results"][stage] = outcome
        return outcome["result"]

    complete("hard_phrases")
    pilot = complete("hard_pilot")
    descriptor = pilot["review"]
    queue = Path(descriptor["queue"])
    assert queue.parent == review_path
    previews = read_rows(queue)
    assert [row["text"] for row in previews] == phrases
    assert all((root / row["path"]).parent == audio_path / "hard_pilot" for row in previews)
    answer = review_path / "test_answers.json"
    write_json(answer, {"kind": "content_listening_review", "wakeword": "보라야", "saved_at": "fixture",
                "source_scope": "Human dispositions entered through the local review screen",
                "source_manifest_sha256": descriptor["pool_sha256"], "queue_sha256": descriptor["queue_sha256"],
                "representative_queue_sha256": descriptor["queue_sha256"], "whole_pool_policy_approved": True,
                "synthetic_review_policy": descriptor["synthetic_review_policy"],
                "representative_selection_sha256": descriptor["representative_selection"]["sha256"],
                "queued_audio_sha256": {row["sample_id"]: row["sha256"] for row in previews},
                "decisions": {row["sample_id"]: {"decision": "keep", "listened": True} for row in previews}})
    context["inputs"].update(review_answers={"hard": {"path": str(answer), "sha256": digest(answer)}},
                             review_results={"hard": {"state": "review_saved", "admission_pending": True}})
    complete("hard_review")
    bulk = complete("hard_generation")
    assert Path(bulk["candidates"]).parent == audio_path / "hard"
    assert Path(bulk["review"]["pool_manifest"]).parent == review_path
    connected = complete("hard_connect")
    assert connected["originals"] == len(phrases) * settings["hard_samples_per_phrase"]
    assert (root / connected["admission"]["path"]).parent == review_path
    assert not (root / "data/generated/hard").exists()
    assert not (root / ".studio/hard_pilot_review.jsonl").exists()


def test_balanced_100_candidate_contract_and_resume_never_loads_model(tmp_path, monkeypatch):
    project = approved_project(tmp_path)
    model = FakeModel()
    result = hard_tts.generate_hard(project, PHRASES, 100, model)
    assert result["full_target_reached"] and result["technical_pass"] == result["attempts"] == 100
    assert set(result["phrase_distribution"].values()) == {25}
    assert set(result["voice_distribution"].values()) == {25}
    assert len(result["combination_distribution"]) == 16
    assert set(result["combination_distribution"].values()) == {6, 7}
    assert result["policy_admitted"] == result["individual_human_listened"] == result["independent_STT_runs"] == 0
    assert not result["actual_training_manifest_published"]
    assert model.prompts == 4
    root = project.parent
    contract = read_json(root / "data/generated/hard/contract.json")
    assert contract["kind"] == "qwen_hard_negative_generation_contract_v1"
    assert contract["human_reference_used"] is False
    assert contract["phrase_policy"] == {
        "kind": "exclude_complete_call_and_vocative_base_v1", "protected_terms": ["보라야", "보라"]}
    from korean_openwakeword.studio import _compute_dispatch_compatible_digest

    implementation = contract["implementation"]
    assert Path(implementation["path"]).resolve() == Path(hard_tts.__file__).resolve()
    assert implementation["sha256"] == _compute_dispatch_compatible_digest("hard_tts.py", digest(implementation["path"]))
    rows = read_rows(root / "data/generated/hard/candidates.jsonl")
    assert all(r["generation_contract_id"] == identity(contract) and "admission" not in r for r in rows)
    assert all(r["technical_pass"] and r["end_s"] - r["start_s"] <= 1.84 for r in rows)
    assert len({r["seed"] for r in rows}) == 100
    assert not read_rows(root / read_json(project)["manifests"]["hard_negative"])
    monkeypatch.setattr(hard_tts.tts, "_load_model", lambda *args: pytest.fail("Completed resume loaded a model"))
    resumed = hard_tts.generate_hard(project, PHRASES, 100)
    assert resumed["attempts"] == 100
    assert not (root / "data/generated/hard/.writer.lock").exists()


def test_approval_and_phrase_limits_are_checked_before_model_loading(tmp_path, monkeypatch):
    project = create_project(tmp_path / "unapproved", "보라야", "bora")
    monkeypatch.setattr(hard_tts.tts, "_load_model", lambda *args: pytest.fail("Weights loaded before validation"))
    with pytest.raises(ValueError, match="Approve"):
        hard_tts.generate_hard(project, PHRASES)
    for count in (0, True, 1.5, hard_tts.MAX_ORIGINALS + 1):
        with pytest.raises(ValueError, match="count"):
            hard_tts.generate_hard(project, PHRASES, count)
    for phrases in (["보라야"], ["보라야켜줘"], ["보라", "보라"], ["보라 야"], []):
        with pytest.raises(ValueError, match="phrase|Hangul"):
            hard_tts.generate_hard(project, phrases)


def test_qc_failure_retries_same_phrase_voice_then_accepts(tmp_path):
    project = approved_project(tmp_path)
    model = FakeModel(long_first=True)
    result = hard_tts.generate_hard(project, PHRASES, 1, model)
    assert result["attempts"] == 2 and result["technical_pass"] == 1
    rows = read_rows(project.parent / "data/generated/hard/candidates.jsonl")
    assert rows[0]["text"] == rows[1]["text"] == "보리"
    assert rows[0]["voice_family_id"] == rows[1]["voice_family_id"]
    assert rows[0]["technical_pass"] is False and rows[1]["technical_pass"] is True
    assert "does_not_fit_full_call_feature_window" in rows[0]["qc"]["reasons"]
    assert rows[0]["seed"] != rows[1]["seed"]


def test_duplicate_outputs_are_quarantined_and_exhaustion_is_not_completion(tmp_path):
    project = approved_project(tmp_path)
    result = hard_tts.generate_hard(project, PHRASES, 2, FakeModel(duplicate=True))
    assert result["technical_pass"] == 1 and result["attempts"] == 4
    assert result["exhausted_slots"] == [1] and not result["full_target_reached"]
    rows = read_rows(project.parent / "data/generated/hard/candidates.jsonl")
    assert all("exact_duplicate" in r["qc"]["reasons"] for r in rows[1:])
    assert result["policy_admitted"] == 0


def test_interrupted_resume_preserves_accepted_files_and_contract(tmp_path):
    project = approved_project(tmp_path)
    with pytest.raises(RuntimeError, match="interruption"):
        hard_tts.generate_hard(project, PHRASES, 4, FakeModel(fail_at=3))
    path = project.parent / "data/generated/hard/candidates.jsonl"
    before = read_rows(path)
    hashes = {r["path"]: r["sha256"] for r in before}
    resumed_model = FakeModel()
    resumed_model.calls = 2
    result = hard_tts.generate_hard(project, PHRASES, 4, resumed_model)
    assert result["technical_pass"] == result["attempts"] == 4
    assert read_rows(path)[:2] == before
    assert all(digest(project.parent / p) == h for p, h in hashes.items())


@pytest.mark.parametrize("phrases", [PHRASES, PHRASES[:3]])
def test_per_phrase_budget_covers_every_phrase_and_train_voice(tmp_path, monkeypatch, phrases):
    project = approved_project(tmp_path)
    result = hard_tts.generate_hard(project, phrases, model=FakeModel(), samples_per_phrase=4)
    assert result["target_originals"] == result["technical_pass"] == len(phrases) * 4
    assert result["samples_per_phrase"] == 4
    assert result["phrase_count"] == len(phrases)
    assert result["generation_mode"] == "per_phrase"
    assert result["phrase_distribution"] == dict.fromkeys(phrases, 4)
    assert result["voice_distribution"] == dict.fromkeys([f"voice{i}" for i in range(4)], len(phrases))
    assert len(result["combination_distribution"]) == len(phrases) * 4
    assert set(result["combination_distribution"].values()) == {1}
    output = project.parent / "data/generated/hard"
    contract = read_json(output / "contract.json")
    assert contract["kind"] == "qwen_hard_negative_generation_contract_v2"
    assert contract["samples_per_phrase"] == 4 and contract["phrase_count"] == len(phrases)
    before = {p: p.read_bytes() for p in output.glob("*.wav")}
    journal = (output / "candidates.jsonl").read_bytes()
    frozen = (output / "contract.json").read_bytes()
    monkeypatch.setattr(hard_tts.tts, "_load_model", lambda *args: pytest.fail("Completed resume loaded a model"))
    resumed = hard_tts.generate_hard(project, phrases, samples_per_phrase=4)
    assert resumed["attempts"] == len(phrases) * 4
    assert (output / "candidates.jsonl").read_bytes() == journal
    assert (output / "contract.json").read_bytes() == frozen
    assert all(p.read_bytes() == contents for p, contents in before.items())
    with pytest.raises(ValueError, match="changed"):
        hard_tts.generate_hard(project, phrases, samples_per_phrase=5)


def test_per_phrase_mode_has_no_arbitrary_phrase_or_aggregate_count_limit(tmp_path, monkeypatch):
    phrases = ["가" + chr(0xAC00 + i) for i in range(40)]
    assert hard_tts._phrases(phrases, "보라야") == phrases
    project = create_project(tmp_path / "unapproved", "보라야", "bora")
    monkeypatch.setattr(hard_tts.tts, "_load_model", lambda *args: pytest.fail("Weights loaded before approval"))
    # The legacy total-budget cap must not limit a user-selected phrase list.
    # This stops at approval and never allocates generation slots or loads TTS.
    with pytest.raises(ValueError, match="Approve"):
        hard_tts.generate_hard(project, phrases, samples_per_phrase=5000)


def test_interrupted_per_phrase_generation_resumes_without_replacing_accepted_audio(tmp_path):
    project = approved_project(tmp_path)
    phrases = PHRASES[:3]
    with pytest.raises(RuntimeError, match="interruption"):
        hard_tts.generate_hard(project, phrases, model=FakeModel(fail_at=3), samples_per_phrase=4)
    output = project.parent / "data/generated/hard"
    previous_rows = read_rows(output / "candidates.jsonl")
    previous_audio = {p: p.read_bytes() for p in output.glob("*.wav")}
    previous_contract = (output / "contract.json").read_bytes()
    resumed_model = FakeModel()
    resumed_model.calls = 2
    result = hard_tts.generate_hard(project, phrases, model=resumed_model, samples_per_phrase=4)
    assert result["technical_pass"] == result["attempts"] == 12
    assert result["phrase_distribution"] == dict.fromkeys(phrases, 4)
    assert read_rows(output / "candidates.jsonl")[:2] == previous_rows
    assert (output / "contract.json").read_bytes() == previous_contract
    assert all(p.read_bytes() == contents for p, contents in previous_audio.items())


@pytest.mark.parametrize("value", [0, -1, True, 1.5])
def test_per_phrase_budget_rejects_invalid_or_conflicting_values(tmp_path, value):
    project = create_project(tmp_path / "unapproved", "보라야", "bora")
    with pytest.raises(ValueError, match="samples_per_phrase"):
        hard_tts.generate_hard(project, PHRASES, samples_per_phrase=value)
    with pytest.raises(ValueError, match="not both"):
        hard_tts.generate_hard(project, PHRASES, count=100, samples_per_phrase=4)


def test_per_phrase_mode_cannot_rewrite_a_historical_total_budget_contract(tmp_path):
    project = approved_project(tmp_path)
    hard_tts.generate_hard(project, PHRASES, 4, FakeModel())
    output = project.parent / "data/generated/hard"
    before = {p: p.read_bytes() for p in output.iterdir() if p.is_file()}
    # Even when totals agree, the two policies have distinct frozen contracts.
    with pytest.raises(ValueError, match="changed"):
        hard_tts.generate_hard(project, PHRASES, model=FakeModel(), samples_per_phrase=1)
    assert all(p.read_bytes() == contents for p, contents in before.items())


def test_changed_audio_reference_or_settings_refuses_resume(tmp_path):
    project = approved_project(tmp_path)
    hard_tts.generate_hard(project, PHRASES, 1, FakeModel())
    with pytest.raises(ValueError, match="changed"):
        hard_tts.generate_hard(project, ["다리", "보리야", "보람아", "돌아와"], 1, FakeModel())
    with pytest.raises(ValueError, match="changed"):
        hard_tts.generate_hard(project, PHRASES, 2, FakeModel())
    row = read_rows(project.parent / "data/generated/hard/candidates.jsonl")[0]
    (project.parent / row["path"]).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed bound file"):
        hard_tts.generate_hard(project, PHRASES, 1, FakeModel())


def test_human_reference_rejected_before_loading(tmp_path, monkeypatch):
    project = approved_project(tmp_path)
    path = project.parent / "data/references/train/references.jsonl"
    rows = read_rows(path)
    rows[0]["human_reference_used"] = True
    import json
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    monkeypatch.setattr(hard_tts.tts, "_load_model", lambda *args: pytest.fail("Human reference loaded"))
    with pytest.raises(ValueError, match="Qwen synthetic"):
        hard_tts.generate_hard(project, PHRASES, 1)


@pytest.mark.parametrize("text", [
    "보라", "보라가", "보라를", "보라는", "보라야", "보라야불켜줘",
    "보라야 불켜줘", "보 라 를", "예쁜보라", "보라색",
])
def test_direct_call_name_rejected_before_initial_or_resume_loading(tmp_path, monkeypatch, text):
    project = approved_project(tmp_path)
    # An existing output must not make a prohibited phrase resumable or be
    # silently overwritten by the new phrase policy.
    output = project.parent / "data/generated/hard"
    output.mkdir(parents=True, exist_ok=True)
    marker = output / "contract.json"
    marker.write_text('{"historical_contract": true}\n', encoding="utf-8")
    before = marker.read_bytes()
    monkeypatch.setattr(hard_tts.tts, "_load_model", lambda *args: pytest.fail("Forbidden call-name loaded Qwen"))
    with pytest.raises(ValueError, match="complete call-name"):
        hard_tts.generate_hard(project, [text], 1)
    assert marker.read_bytes() == before
    assert not (output / "candidates.jsonl").exists()
    assert not (output / ".writer.lock").exists()


@pytest.mark.parametrize("wakeword,text", [
    ("보라야", "보리야"), ("보라야", "보람아"), ("보라야", "돌아와"),
    ("춘식아", "춘천"), ("도아", "도우미"), ("도아", "도착"),
])
def test_shared_syllables_do_not_ban_distinct_noncall_words(wakeword, text):
    assert hard_tts._phrases([text], wakeword) == [text]


@pytest.mark.parametrize("text", ["보라", "보라가", "보라를", "보라는", "보 라 를", "보라야 불켜줘"])
def test_imported_hard_negative_cannot_bypass_direct_name_guard(text):
    row = {"text": text, "speech": True, "provenance": "public_dataset",
           "source_url": "https://example.org/hard", "license": "fixture"}
    with pytest.raises(ValueError, match="complete call-name"):
        validate_hard_negative(row, {"wakeword": "보라야"})


def test_vocative_base_policy_is_explicit_and_does_not_guess_single_syllable_names():
    assert protected_call_terms("춘식아") == ["춘식아", "춘식"]
    assert protected_call_terms("보라야") == ["보라야", "보라"]
    assert protected_call_terms("도아") == ["도아"]
    with pytest.raises(ValueError, match="complete call-name"):
        validate_noncall_text("춘식이를불러", "춘식아")

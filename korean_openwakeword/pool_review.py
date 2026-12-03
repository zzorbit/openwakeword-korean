"""Explicit representative review of a frozen public Train source pool.

This optional path does not change the existing per-source listening review.
It admits exact source hashes under an explicitly accepted pool policy, while
recording which previews were actually heard and which originals were not.
"""
from collections import Counter
import math
from pathlib import Path

import numpy as np
import soundfile as sf

from .common import bound_file, digest, identity, now, read_json, read_rows, resolved, write_json, writer_lock
from .data import CATEGORIES, audit_project, source_key, validate_hard_negative
from .hard_pilot import HARD_SAMPLE_REVIEW_POLICY
from .hard_tts import short_clone_admission_context, verify_short_clone_admission
from .project import load_project


def _binding(root, entry):
    if not isinstance(entry, dict) or set(entry) != {"path", "sha256"}:
        raise ValueError("Evidence needs its frozen path and SHA256")
    path = bound_file(root, entry)
    return path, {"path": str(path), "sha256": entry["sha256"]}


def _bind_hard_implementation(root, implementation, technical_qc=None):
    try:
        _binding(root, implementation)
    except ValueError:
        from .call_generation_history import compatible_short_clone_hard_release
        from .hard_tts import __file__ as current_source
        from .studio import _compute_dispatch_compatible_digest
        from .tts import __file__ as qc_source

        if not (isinstance(implementation, dict) and set(implementation) == {"path", "sha256"}
                and isinstance(implementation["path"], str)
                and isinstance(implementation["sha256"], str)
                and resolved(root, implementation["path"]) == Path(current_source).resolve()):
            raise
        current = _compute_dispatch_compatible_digest("hard_tts.py", digest(current_source))
        if implementation["sha256"] == current:
            return

        # Permit only audited upgrades at the exact frozen source path.
        # Recovery rows also bind their original candidate journal prefix.
        audited_prior = {"409dd788bbfdc68a2564d6b64940ea52099d49ad842f996dc0908e5dbe342e25",
                         "91fc1bcfb0ef14e2f563416a7ebe562061cfe217c83b979e9a9a011c767c85e9",
                         "43d748a34bcc746b69852acfe3dd08269200e6174afcc94fa5a50ac08c9f0713",
                         "53d3bb6a2d9c346cfab015caa962499ac7f0a5564c200cf55609c12f4285836c"}
        audited_current = {"43d748a34bcc746b69852acfe3dd08269200e6174afcc94fa5a50ac08c9f0713",
                           "53d3bb6a2d9c346cfab015caa962499ac7f0a5564c200cf55609c12f4285836c",
                           "43deed598cefa6503d105761ccb9fd7c9c2a5cb56ee700bfea402688c838bcc3",
                           "fa9ef4a2393fcf61f7df80097cceb656339e45588a66e4843c978212e948a061",
                           # Saved-PCM validation on Git and Windows checkout bytes.
                           "bbe435b58a3e21e4f6d5e24d3c6f809c7d0c3d5df02610b4343e35021cc39c37",
                           "bd75d7e028246ac3da21722510b5250691461f968a14776d8511720439109350"}
        short_clone_pair = (isinstance(technical_qc, dict) and set(technical_qc) == {"path", "sha256"}
                            and isinstance(technical_qc["path"], str)
                            and resolved(root, technical_qc["path"]) == Path(qc_source).resolve()
                            and compatible_short_clone_hard_release(implementation["sha256"], technical_qc["sha256"],
                                                                    pilot=False))
        if current not in audited_current or (implementation["sha256"] not in audited_prior and not short_clone_pair):
            raise


def _stratum(row):
    dataset = row.get("dataset_id")
    if not isinstance(dataset, str) or not dataset.strip():
        raise ValueError("Every pool source needs a declared dataset_id")
    category = row.get("category")
    if category not in (*CATEGORIES, "rir"):
        raise ValueError("Every pool source needs a supported category")
    return dataset, category


def _technical_check(path, category, *, start_s=0, end_s=None):
    """Inspect actual decoded samples in bounded blocks, rather than trust a flag."""
    count, energy, peak, clipped, peak_frame = 0, 0.0, 0.0, 0, 0
    with sf.SoundFile(path) as audio:
        if audio.frames < 1 or audio.samplerate < 1 or audio.channels != 1:
            raise ValueError("Pool sources must be nonempty mono audio")
        rate, frames = audio.samplerate, audio.frames
        duration = frames / rate
        end_s = duration if end_s is None else end_s
        if (type(start_s) not in (int, float) or type(end_s) not in (int, float)
                or not math.isfinite(start_s) or not math.isfinite(end_s)
                or not 0 <= start_s < end_s <= duration + 1e-9):
            raise ValueError("Technical source interval must be finite and inside audio")
        begin, finish = round(start_s * rate), min(frames, round(end_s * rate))
        if finish <= begin:
            raise ValueError("Technical source interval contains no samples")
        audio.seek(begin)
        for samples in audio.blocks(blocksize=65536, frames=finish - begin, dtype="float64"):
            if not np.isfinite(samples).all():
                raise ValueError("Nonfinite source audio cannot be policy-admitted")
            local_peak = float(np.max(np.abs(samples)))
            if local_peak > peak:
                peak_frame = begin + count + int(np.argmax(np.abs(samples)))
                peak = local_peak
            count += len(samples)
            energy += float(np.dot(samples, samples))
            clipped += int(np.count_nonzero(np.abs(samples) >= 32760 / 32768))
    rms = math.sqrt(energy / count)
    if not math.isfinite(rms) or rms <= 1e-8 or peak > 1.0:
        raise ValueError("Silent or out-of-range source audio cannot be policy-admitted")
    fraction = clipped / count
    # Impulse responses are filters, not ordinary microphone recordings; their
    # isolated impulse peak is not assessed as speech clipping.
    if category != "rir" and fraction >= .01:
        raise ValueError("Excessively clipped source audio cannot be policy-admitted")
    return {"finite": True, "rms": rms, "peak": peak, "clipped_fraction": fraction,
            "frames": frames, "sample_rate": rate, "channels": 1,
            "inspected_frames": count, "inspected_interval_s": [start_s, min(end_s, duration)],
            "peak_frame": peak_frame,
            "kind": "impulse_response" if category == "rir" else "recording"}


def _synthetic_contract(root, row, config, contracts):
    binding = row.get("generation_contract")
    path, frozen_binding = _binding(root, binding)
    key = (str(path), frozen_binding["sha256"])
    if key not in contracts:
        contract = read_json(path)
        if (contract.get("kind") not in ("qwen_hard_negative_generation_contract_v1", "qwen_hard_negative_generation_contract_v2")
                or contract.get("word") != config["wakeword"]):
            raise ValueError("Synthetic pool needs this word's Hard Negative generation contract")
        if contract.get("split") != "train" or contract.get("human_reference_used") is not False or contract.get("method") != "clone":
            raise ValueError("Synthetic Hard Negative contract must use Train synthetic-only clone references")
        if identity(contract.get("tts")) != identity(config["tts"]):
            raise ValueError("Synthetic generation settings differ from the frozen project settings")
        _bind_hard_implementation(root, contract.get("implementation"), contract.get("technical_qc_implementation"))
        references = contract.get("references")
        if not isinstance(references, list) or not references or not isinstance(contract.get("texts"), list) or not contract["texts"]:
            raise ValueError("Synthetic contract needs actual references and declared phrases")
        train_refs = read_rows(root / "data/references/train/references.jsonl")
        accepted_families = set(read_json(root / "approval.json").get("accepted_reference_families", []))
        # Fresh generation keeps its reference manifest immutable with
        # status=pending_review. apply_review records accepted family IDs in
        # approval.json, which is also the authority used by both generators.
        # Do not require rewriting the original rows to admit their exact
        # reviewed Train bindings. Split/provenance/no-human/hash checks below
        # remain mandatory, including for older status=accepted banks.
        allowed = {(r["voice_family_id"], r["sha256"]): r for r in train_refs
                   if r.get("split") == "train" and r.get("voice_family_id") in accepted_families
                   and r.get("human_reference_used") is False}
        selected = {}
        for reference in references:
            family = reference.get("voice_family_id")
            # Check Train identity before reading any held-out reference audio.
            if reference.get("split") != "train" or reference.get("human_reference_used") is not False or family not in accepted_families:
                raise ValueError("Synthetic reference must be an approved Train family without human reference")
            original = allowed.get((family, reference.get("sha256")))
            if original is None or original.get("provenance") != "qwen_synthetic_reference" or resolved(root, reference["path"]) != resolved(root, original["path"]):
                raise ValueError("Synthetic reference does not bind this project's accepted Train reference")
            bound_file(root, reference)
            selected[(family, reference["sha256"])] = reference
        # A preserved generation contract can include phrases subsequently
        # excluded by the user. Validate its declaration's shape here and the
        # actual selected row against the current non-call policy below.
        if any(not isinstance(text, str) or not text.strip() for text in contract["texts"]):
            raise ValueError("Synthetic contract phrases must be nonempty strings")
        if contract["kind"] == "qwen_hard_negative_generation_contract_v2":
            per_phrase, phrase_count = contract.get("samples_per_phrase"), contract.get("phrase_count")
            if (type(per_phrase) is not int or per_phrase < 1 or type(phrase_count) is not int
                    or phrase_count != len(contract["texts"]) or len(set(contract["texts"])) != phrase_count
                    or type(contract.get("original_count")) is not int
                    or contract["original_count"] != phrase_count * per_phrase
                    or contract.get("allocation") != "every_phrase_cycles_train_references_v1"
                    or type(contract.get("max_attempts_per_slot")) is not int
                    or contract["max_attempts_per_slot"] < 1):
                raise ValueError("Synthetic per-phrase count/allocation does not match the declared phrase list")
        contracts[key] = (contract, selected, frozen_binding, set(), short_clone_admission_context(root, path.parent, contract))
    contract, selected, _, seen_slots, short_clone = contracts[key]
    validate_hard_negative(row, config)
    if row.get("generation_contract_id") != identity(contract) or row.get("tts_settings_id") != identity(contract["tts"]):
        raise ValueError("Synthetic row generation contract/settings identity changed")
    reference = selected.get((row["voice_family_id"], row.get("reference_sha256")))
    if row["text"] not in contract["texts"] or reference is None:
        raise ValueError("Synthetic phrase or reference was not declared in its generation contract")
    limit = verify_short_clone_admission(root, row, reference, contract, short_clone)
    if contract["kind"] == "qwen_hard_negative_generation_contract_v2":
        from .hard_tts import _combination, _seed
        slot, attempt = row.get("slot"), row.get("attempt")
        if row.get("short_clone_update") is None:
            limit = contract["max_attempts_per_slot"]
        if (type(slot) is not int or not 0 <= slot < contract["original_count"]
                or type(attempt) is not int or not 0 <= attempt < limit):
            raise ValueError("Synthetic per-phrase slot/attempt is outside the frozen generation budget")
        text, reference = _combination(slot, contract["texts"], contract["references"])
        if (row["text"] != text or row["voice_family_id"] != reference["voice_family_id"]
                or row.get("reference_sha256") != reference["sha256"]
                or row.get("seed") != _seed(config, slot, attempt, text, reference)):
            raise ValueError("Synthetic per-phrase slot no longer binds its phrase, voice and seed")
        if slot in seen_slots:
            raise ValueError("Synthetic per-phrase pool contains a duplicate accepted slot")
        seen_slots.add(slot)
    return row["dataset_id"], row["text"], row["voice_family_id"]


def _selected_pool(root, sources, previews, result, excluded_hard_phrases):
    """Narrow saved consent without editing its source, queue or dispositions."""
    if (isinstance(excluded_hard_phrases, (str, bytes))
            or not isinstance(excluded_hard_phrases, (list, tuple, set, frozenset))
            or any(not isinstance(text, str) or not text.strip() or text != text.strip()
                   for text in excluded_hard_phrases)):
        raise ValueError("excluded_hard_phrases must contain exact nonempty phrase strings")
    excluded = set(excluded_hard_phrases)
    if len(excluded) != len(excluded_hard_phrases):
        raise ValueError("excluded_hard_phrases must not repeat a phrase")
    decisions = result.get("decisions")
    preview_ids = [row.get("sample_id") for row in previews]
    if (not all(preview_ids) or len(set(preview_ids)) != len(previews)
            or not isinstance(decisions, dict) or set(decisions) != set(preview_ids)
            or any(not isinstance(value, dict) for value in decisions.values())):
        raise ValueError("Every unique queued preview needs its saved human disposition")
    if result.get("queued_audio_sha256") != {row["sample_id"]: row["sha256"] for row in previews}:
        raise ValueError("Saved answers do not bind the exact queued preview audio")
    if not excluded:
        return sources, previews, [], []

    source_by_binding, excluded_sources, selected_sources = {}, [], []
    seen_samples, seen_canonical = set(), set()
    for row in sources:
        sample, canonical = row.get("sample_id"), row.get("canonical_source_id")
        if (not sample or sample in seen_samples or not canonical or canonical != source_key(row)
                or canonical in seen_canonical):
            raise ValueError("Pool sources need unique sample and canonical source IDs")
        seen_samples.add(sample); seen_canonical.add(canonical)
        if row.get("split") != "train":
            raise ValueError("Pool policy only admits Train; Final/Validation stay reserved")
        key = (str(resolved(root, row["path"])), row["sha256"])
        if key in source_by_binding:
            raise ValueError("Pool source bindings must be unique")
        source_by_binding[key] = row
        if row.get("text") in excluded:
            if row.get("provenance") != "qwen_tts" or row.get("category") != "competing_speech":
                raise ValueError("Phrase exclusions only narrow Qwen Hard Negative sources")
            excluded_sources.append(row)
        else:
            selected_sources.append(row)
    if {row["text"] for row in excluded_sources} != excluded:
        raise ValueError("Every excluded Hard Negative phrase must exist in the frozen source pool")
    if not selected_sources:
        raise ValueError("Phrase exclusions cannot leave an empty source pool")

    selected_previews, excluded_previews, evidenced_phrases = [], [], set()
    for preview in previews:
        binding = preview.get("reviewed_source")
        if not isinstance(binding, dict) or set(binding) != {"path", "sha256"}:
            raise ValueError("Evidence needs its frozen path and SHA256")
        source = source_by_binding.get((str(resolved(root, binding["path"])), binding["sha256"]))
        if source is None:
            raise ValueError("Representative does not bind an exact source in the frozen pool")
        if (preview.get("canonical_source_id") != source["canonical_source_id"]
                or _stratum(preview) != _stratum(source)):
            raise ValueError("Representative canonical source or dataset/category identity changed")
        if source.get("text") in excluded:
            decision = decisions[preview["sample_id"]]
            if decision.get("decision") != "discard" or decision.get("listened") is not True:
                raise ValueError("Excluded Hard Negative representatives require actual listened/discard answers")
            evidenced_phrases.add(source["text"])
            excluded_previews.append({
                "sample_id": preview["sample_id"], "sha256": preview["sha256"],
                "reviewed_source_sha256": source["sha256"],
                "canonical_source_id": source["canonical_source_id"],
                "text": source["text"], "voice_family_id": source.get("voice_family_id"),
                "saved_human_disposition": dict(decision),
            })
        else:
            selected_previews.append(preview)
    if evidenced_phrases != excluded:
        raise ValueError("Every excluded phrase needs a saved listened/discard representative")
    return selected_sources, selected_previews, excluded_sources, excluded_previews


def _exclude_public_sources(root, sources, previews, result, excluded_source_ids):
    """Narrow public consent using saved, actually heard discard answers."""
    if (isinstance(excluded_source_ids, (str, bytes))
            or not isinstance(excluded_source_ids, (list, tuple, set, frozenset))
            or any(not isinstance(s, str) or not s.strip() or s != s.strip()
                   for s in excluded_source_ids)):
        raise ValueError("excluded_source_ids needs exact nonempty canonical IDs")
    excluded = set(excluded_source_ids)
    if len(excluded) != len(excluded_source_ids):
        raise ValueError("excluded_source_ids must not repeat an ID")
    if not excluded:
        return sources, previews, [], []
    by_id = {r["canonical_source_id"]: r for r in sources}
    if len(by_id) != len(sources) or not excluded <= set(by_id):
        raise ValueError("Excluded source must exist uniquely in the frozen pool")
    if any(by_id[s].get("provenance") != "public_dataset" for s in excluded):
        raise ValueError("Source exclusions only narrow public dataset sources")
    kept, removed, evidenced = [], [], set()
    for preview in previews:
        source_id = preview.get("canonical_source_id")
        if source_id not in by_id:
            raise ValueError("Representative source identity changed")
        source = by_id[source_id]
        binding = preview.get("reviewed_source", {})
        if (resolved(root, binding.get("path", "")) != resolved(root, source["path"])
                or binding.get("sha256") != source["sha256"]):
            raise ValueError("Representative source binding changed")
        if source_id in excluded:
            answer = result["decisions"][preview["sample_id"]]
            if answer.get("decision") != "discard" or answer.get("listened") is not True:
                raise ValueError("Source exclusions require actually listened/discard answers")
            evidenced.add(source_id)
            removed.append({"sample_id": preview["sample_id"], "sha256": preview["sha256"],
                            "canonical_source_id": source_id,
                            "reviewed_source_sha256": source["sha256"],
                            "saved_human_disposition": dict(answer)})
        else:
            kept.append(preview)
    if evidenced != excluded:
        raise ValueError("Every excluded source needs an actually listened/discard representative")
    selected = [r for r in sources if r["canonical_source_id"] not in excluded]
    if not selected:
        raise ValueError("Source exclusions cannot leave an empty pool")
    return selected, kept, [by_id[s] for s in sorted(excluded)], removed


def _phrase_review_selection(root, selection, manifest, queue, sources, previews, answers, policy="one_per_phrase_v1"):
    """Bind the reduced hearing scope to an explicit, immutable selection."""
    _, binding = _binding(root, selection)
    receipt = read_json(binding["path"])
    if (receipt.get("kind") != "hard_phrase_representative_selection_v1"
            or receipt.get("policy") != policy):
        raise ValueError("Unknown Hard phrase representative selection policy")
    for key, expected in (("source_manifest", manifest), ("representative_queue", queue)):
        _, actual = _binding(root, receipt.get(key))
        if actual != expected:
            raise ValueError("Hard representative selection does not bind the frozen source and queue")
    if (answers.get("synthetic_review_policy") != policy
            or answers.get("representative_selection_sha256") != binding["sha256"]):
        raise ValueError("Human answers must explicitly bind the one-per-phrase selection policy")
    if any(row.get("provenance") != "qwen_tts" or row.get("category") != "competing_speech" for row in sources):
        raise ValueError("One-per-phrase review only admits Qwen Hard Negative sources")
    originals = {(str(resolved(root, row["path"])), row["sha256"]): row for row in sources}
    selected, keys = [], []
    for preview in previews:
        source_path, source_binding = _binding(root, preview.get("reviewed_source"))
        source = originals.get((str(source_path), source_binding["sha256"]))
        if (source is None or preview.get("text") != source.get("text")
                or preview.get("voice_family_id") != source.get("voice_family_id")):
            raise ValueError("Hard representative must bind its exact phrase, voice and source")
        keys.append((source["dataset_id"], source["text"]))
        selected.append({"dataset_id": source["dataset_id"], "text": source["text"],
                         "voice_family_id": source["voice_family_id"], "source_sha256": source["sha256"],
                         "preview_sample_id": preview["sample_id"]})
    if (len(set(keys)) != len(keys) or set(keys) != {(row["dataset_id"], row["text"]) for row in sources}
            or receipt.get("representatives") != selected):
        raise ValueError("Hard selection must cover every distinct phrase exactly once")
    return binding


def hard_sample_consent(root, config, selection, queue, answers):
    """Verify the reviewed sample bank and the exact phrases it authorizes."""
    selection_path, selection_binding = _binding(root, selection)
    receipt = read_json(selection_path)
    manifest_path, manifest_binding = _binding(root, receipt["source_manifest"])
    queue_path, queue_binding = _binding(root, queue)
    if (answers.get("whole_pool_policy_approved") is not True
            or answers.get("kind") != "content_listening_review" or answers.get("wakeword") != config["wakeword"]
            or answers.get("source_scope") != "Human dispositions entered through the local review screen"
            or not answers.get("saved_at") or answers.get("source_manifest_sha256") != manifest_binding["sha256"]
            or answers.get("queue_sha256") != queue_binding["sha256"]
            or answers.get("representative_queue_sha256") != queue_binding["sha256"]):
        raise ValueError("Saved human approval must bind the Hard pilot sources and queue")
    sources, previews = read_rows(manifest_path), read_rows(queue_path)
    contract_path, contract_binding = _binding(root, receipt["generation_contract"])
    contract = read_json(contract_path)
    if (contract.get("kind") != HARD_SAMPLE_REVIEW_POLICY or contract.get("word") != config["wakeword"]
            or contract.get("tts") != config["tts"] or contract.get("samples_per_phrase") != receipt.get("samples_per_phrase")
            or type(contract.get("samples_per_phrase")) is not int or contract["samples_per_phrase"] < 1
            or contract.get("phrases") != [row.get("text") for row in sources]
            or not sources or len(sources) != len(previews)
            or any(row.get("generation_contract") != receipt["generation_contract"] or row.get("split") != "train"
                   or row.get("human_reference_used") is not False or row.get("technical_pass") is not True
                   or row.get("qc", {}).get("passed") is not True or row.get("generation_method") != "clone"
                   or row.get("individual_human_listening") is not False
                   or resolved(root, row["path"]).parent != contract_path.parent for row in sources)):
        raise ValueError("Hard pilot contract no longer binds one checked Train sample per phrase")
    if bound_file(root, contract["positive_policy"]) != root / "approval.json":
        raise ValueError("Hard pilot approval must bind this project's generation policy")
    if "short_clone_policy" in contract or any("short_clone_policy" in row for row in sources):
        short_clone = short_clone_admission_context(root, contract_path.parent, contract, pilot=True)
        references = {(row["voice_family_id"], row["sha256"]): row for row in contract["references"]}
        for row in sources:
            reference = references.get((row.get("voice_family_id"), row.get("reference_sha256")))
            if reference is None:
                raise ValueError("Hard pilot short-clone voice is outside its frozen contract")
            limit = verify_short_clone_admission(root, row, reference, contract, short_clone)
            if type(row.get("attempt")) is not int or not 0 <= row["attempt"] < limit:
                raise ValueError("Hard pilot short-clone attempt is outside its generation budget")
    _phrase_review_selection(root, selection, manifest_binding, queue_binding, sources, previews, answers,
                             policy=HARD_SAMPLE_REVIEW_POLICY)
    decisions = answers.get("decisions")
    if (not isinstance(decisions, dict) or set(decisions) != {row["sample_id"] for row in previews}
            or any(not isinstance(answer, dict) or answer.get("decision") not in ("keep", "discard")
                   or answer.get("listened") is not True for answer in decisions.values())):
        raise ValueError("Every Hard pilot phrase needs a listened keep or discard decision")
    excluded = [row["text"] for row in previews if decisions[row["sample_id"]]["decision"] == "discard"]
    kept_sources, kept_previews, _, excluded_previews = _selected_pool(root, sources, previews, answers, excluded)
    return {"approved_phrases": [row["text"] for row in kept_sources], "excluded_phrases": excluded,
            "samples_per_phrase": contract["samples_per_phrase"], "contract": contract,
            "source_manifest": manifest_binding, "selection": selection_binding, "contract_binding": contract_binding,
            "sources": kept_sources, "previews": kept_previews, "excluded_previews": excluded_previews}


def _prior_phrase_reviews(root, evidence, manifest, sources, previews, answers):
    """A smaller queue must not silently erase an earlier discard or hold."""
    if not isinstance(evidence, (list, tuple)):
        raise ValueError("Prior review evidence must be queue/answers binding pairs")
    if not evidence:
        return [], set(), set()
    if not isinstance(answers.get("decisions"), dict):
        raise ValueError("Every queued preview needs its saved human disposition")
    originals = {(str(resolved(root, row["path"])), row["sha256"]): row for row in sources}
    current = {row["reviewed_source"]["sha256"]: answers["decisions"].get(row["sample_id"], {}) for row in previews}
    preserved, heard, unresolved = [], set(), set()
    for entry in evidence:
        if not isinstance(entry, dict) or set(entry) != {"queue", "answers"}:
            raise ValueError("Prior review evidence must be queue/answers binding pairs")
        queue_path, queue = _binding(root, entry["queue"])
        answers_path, answer_binding = _binding(root, entry["answers"])
        rows, previous = read_rows(queue_path), read_json(answers_path)
        if (previous.get("kind") != "content_listening_review" or previous.get("wakeword") != answers["wakeword"]
                or previous.get("source_scope") != "Human dispositions entered through the local review screen"
                or not previous.get("saved_at") or previous.get("source_manifest_sha256") != manifest["sha256"]
                or previous.get("queue_sha256") != queue["sha256"]
                or previous.get("representative_queue_sha256") != queue["sha256"]
                or previous.get("queued_audio_sha256") != {row["sample_id"]: row["sha256"] for row in rows}
                or set(previous.get("decisions", {})) != {row["sample_id"] for row in rows}):
            raise ValueError("Prior review answers do not bind this exact frozen source pool and queue")
        for row in rows:
            path, original_binding = _binding(root, row.get("reviewed_source"))
            original = originals.get((str(path), original_binding["sha256"]))
            if original is None or row.get("canonical_source_id") != original.get("canonical_source_id"):
                raise ValueError("Prior review must bind an exact source in the frozen pool")
            decision = previous["decisions"][row["sample_id"]]
            if not isinstance(decision, dict) or decision.get("decision") not in ("keep", "discard", "review"):
                raise ValueError("Prior review contains an invalid saved disposition")
            sha = original["sha256"]
            if decision.get("listened") is True:
                heard.add(sha)
            if decision["decision"] in ("discard", "review"):
                latest = current.get(sha, {})
                if latest.get("decision") != "keep" or latest.get("listened") is not True:
                    unresolved.add(sha)
        preserved.append({"queue": queue, "answers": answer_binding})
    return preserved, heard, unresolved


def approve_pool(project, *, source_manifest, representative_queue, answers, output,
                 excluded_hard_phrases=(), excluded_source_ids=(),
                 synthetic_review_policy=None, representative_selection=None, prior_review_evidence=()):
    """Create an immutable admission after explicit, hash-bound human consent.

    ``source_manifest``, ``representative_queue`` and ``answers`` are bindings
    containing ``path`` and ``sha256``; relative paths use the project root.
    Each public source declares dataset_id/category/canonical_source_id,
    Train split, provenance, source_url/license, category_basis and a prior
    technical_pass=True. Actual samples, hashes and cross-split identities are
    verified again here. A RIR also declares canonical_room_id.

    Answers use the existing content_listening_review shape, with additional
    source_manifest_sha256, representative_queue_sha256 and the explicit
    boolean whole_pool_policy_approved=True. A frozen representative queue
    must cover every dataset_id/category stratum. Every queued preview must
    have an actual listened/keep answer, and reviewed_source must bind the
    exact pool original. Unresolved discard/review answers reject admission.
    Explicit excluded_hard_phrases can narrow Qwen Hard Negative admission:
    their existing listened/discard answers remain unchanged, all originals
    of those phrases are excluded, and the full frozen evidence stays bound.

    Qwen-only Hard Negative rows additionally bind the generation contract,
    implementation, exact approved Train references, settings and phrase/family.
    The legacy policy needs a heard representative for every phrase/family.
    Explicit ``one_per_phrase_v1`` consent instead binds a frozen selection
    receipt and one actually heard representative per distinct phrase. It is
    restricted to Qwen-only Hard pools and does not weaken any source checks.

    This function never infers consent from playback or a default checkbox,
    and never claims all originals were heard or wakeword-free.
    """
    root, config = load_project(project)
    if synthetic_review_policy not in (None, "one_per_phrase_v1", HARD_SAMPLE_REVIEW_POLICY):
        raise ValueError("Unsupported synthetic review policy")
    if synthetic_review_policy is None and (representative_selection is not None or prior_review_evidence):
        raise ValueError("Representative selection requires the explicit one-per-phrase policy")
    destination = resolved(root, output)
    if not destination.is_relative_to(root):
        raise ValueError("Admission output must stay inside the project")
    if destination.exists():
        raise ValueError("Pool admission output is immutable; choose a new path")
    manifest_path, manifest_binding = _binding(root, source_manifest)
    queue_path, queue_binding = _binding(root, representative_queue)
    answers_path, answers_binding = _binding(root, answers)
    result = read_json(answers_path)
    sample_first = synthetic_review_policy == HARD_SAMPLE_REVIEW_POLICY
    if result.get("whole_pool_policy_approved") is not True:
        raise ValueError("Explicit whole_pool_policy_approved=True human consent is required")
    if not sample_first and result.get("source_manifest_sha256") != manifest_binding["sha256"]:
        raise ValueError("Human pool consent does not bind this frozen source manifest")
    if result.get("representative_queue_sha256") != queue_binding["sha256"] or result.get("queue_sha256") != queue_binding["sha256"]:
        raise ValueError("Human pool consent does not bind this frozen representative queue")
    if result.get("kind") != "content_listening_review" or result.get("wakeword") != config["wakeword"]:
        raise ValueError("Content listening evidence is not for this project's word")
    if result.get("source_scope") != "Human dispositions entered through the local review screen" or not result.get("saved_at"):
        raise ValueError("Saved human review evidence is required")

    sources, previews = read_rows(manifest_path), read_rows(queue_path)
    if not sources or not previews:
        raise ValueError("Source pool and representative queue must be nonempty")
    selection_binding, prior_bindings, prior_heard, prior_unresolved = None, [], set(), set()
    pilot_scope = None
    if sample_first:
        if prior_review_evidence or excluded_source_ids:
            raise ValueError("Hard pilot approval only applies to the current generated Train pool")
        pilot_scope = hard_sample_consent(root, config, representative_selection, representative_queue, result)
        if (set(excluded_hard_phrases) != set(pilot_scope["excluded_phrases"])
                or Counter(row.get("text") for row in sources) != {
                    phrase: pilot_scope["samples_per_phrase"] for phrase in pilot_scope["approved_phrases"]}
                or any(row.get("provenance") != "qwen_tts" for row in sources)):
            raise ValueError("Generated Hard pool must match the exact reviewed phrases and approved counts")
        selection_binding = pilot_scope["selection"]
    elif synthetic_review_policy == "one_per_phrase_v1":
        # Selection and preserved-answer bindings can refer directly to source
        # WAVs. Audit the full frozen metadata before following those bindings,
        # including phrases later excluded from this admission.
        if any(row.get("split") != "train" for row in sources):
            raise ValueError("Pool policy only admits Train; Final/Validation stay reserved")
        preview_metadata = [{**row, "sample_id": f"__phrase_preview_{index}", "split": "train"}
                            for index, row in enumerate(previews)]
        preflight = audit_project(project, check_files=False, extra_rows=sources + preview_metadata)
        if not preflight["passed"]:
            raise ValueError("Hard phrase source/split audit failed before audio access: " + str(preflight["errors"][:5]))
        selection_binding = _phrase_review_selection(root, representative_selection, manifest_binding,
                                                     queue_binding, sources, previews, result)
        prior_bindings, prior_heard, prior_unresolved = _prior_phrase_reviews(
            root, prior_review_evidence, manifest_binding, sources, previews, result)
    full_source_count, full_preview_count = len(sources), len(previews)
    if sample_first:
        previews = pilot_scope["previews"]
        excluded_sources, excluded_previews = [], pilot_scope["excluded_previews"]
    else:
        sources, previews, excluded_sources, excluded_previews = _selected_pool(
            root, sources, previews, result, excluded_hard_phrases)
    sources, previews, public_exclusions, public_previews = _exclude_public_sources(
        root, sources, previews, result, excluded_source_ids)
    excluded_sources += public_exclusions
    excluded_previews += public_previews
    source_ids, sample_ids, source_hashes, strata = set(), set(), set(), Counter()
    originals, technical, contracts = {}, [], {}
    synthetic_strata = set()
    for row in sources:
        sid = row.get("sample_id")
        canonical = row.get("canonical_source_id")
        if not sid or sid in sample_ids or not canonical or canonical != source_key(row) or canonical in source_ids:
            raise ValueError("Pool sources need unique sample and canonical source IDs")
        sample_ids.add(sid); source_ids.add(canonical)
        if row.get("split") != "train":
            raise ValueError("Pool policy only admits Train; Final/Validation stay reserved")
        if row.get("provenance") not in ("public_dataset", "qwen_tts"):
            raise ValueError("Pool supports public sources or Qwen-only Hard Negative")
        if row["provenance"] == "public_dataset" and (not row.get("source_url") or not row.get("license")):
            raise ValueError("Public pool needs source URL, license and public provenance")
        if row.get("technical_pass") is not True or row["provenance"] == "public_dataset" and not row.get("category_basis"):
            raise ValueError("Declared provider category basis and successful technical checks are required")
        if any(row.get(k) is True for k in ("listened", "human_listened", "individual_human_listening", "human_listening_completed")):
            raise ValueError("Pool policy rows must not claim individual human listening")
        stratum = _stratum(row)
        if stratum[1] == "rir" and not row.get("canonical_room_id"):
            raise ValueError("RIR pool needs its actual canonical room identity")
        if stratum[1] == "competing_speech" and row.get("speech") is not True:
            raise ValueError("Competing speech must be declared speech")
        if row["provenance"] == "qwen_tts":
            if stratum[1] != "competing_speech":
                raise ValueError("Synthetic Hard Negative category is competing_speech")
            validate_hard_negative(row, config)
        strata[stratum] += 1

    # Metadata audit precedes opening any source/preview/reference audio. A
    # held-out source cannot bypass Final locking by relabelling its split.
    preview_audit_rows = [{**r, "sample_id": f"__representative_{i}", "split": "train"}
                          for i, r in enumerate(previews)]
    preflight = audit_project(project, check_files=False, extra_rows=sources + preview_audit_rows)
    if not preflight["passed"]:
        raise ValueError("Pool source/split audit failed before audio access: " + str(preflight["errors"][:5]))
    for row in sources:
        if row["provenance"] == "qwen_tts":
            synthetic_strata.add(_synthetic_contract(root, row, config, contracts))
        stratum = _stratum(row)
        path = bound_file(root, row)
        key = (str(path), row["sha256"])
        if row["sha256"] in source_hashes:
            raise ValueError("Exact duplicate source audio must be deduplicated before pool consent")
        source_hashes.add(row["sha256"])
        originals[key] = row
        checks = _technical_check(path, stratum[1], **({"start_s": row.get("start_s", 0), "end_s": row.get("end_s")}
                                 if row["provenance"] == "public_dataset" else {}))
        if row["provenance"] == "qwen_tts":
            start, end = row.get("start_s"), row.get("end_s")
            duration = checks["frames"] / checks["sample_rate"]
            if (type(start) not in (int, float) or type(end) not in (int, float)
                    or not math.isfinite(start) or not math.isfinite(end)
                    or not 0 <= start < end <= duration or end - start > 1.84 + 1e-9):
                raise ValueError("Synthetic Hard Negative needs a finite complete phrase interval within the original and at most 1.84s")
            checks["phrase_interval_s"] = [start, end]
        technical.append({"canonical_source_id": row["canonical_source_id"], "sha256": row["sha256"], **checks})

    decisions = result["decisions"]
    covered, covered_synthetic, heard_sources, heard_previews = set(), set(), set(), []
    if sample_first:
        if len(contracts) != 1:
            raise ValueError("Hard bulk originals must share a single generation contract")
        bulk_contract = next(iter(contracts.values()))[0]
        if (bulk_contract.get("kind") != "qwen_hard_negative_generation_contract_v2"
                or bulk_contract.get("texts") != pilot_scope["approved_phrases"]
                or bulk_contract.get("samples_per_phrase") != pilot_scope["samples_per_phrase"]
                or any(bulk_contract.get(key) != pilot_scope["contract"][key]
                       for key in ("references", "positive_policy", "tts"))):
            raise ValueError("Hard bulk generation settings or voices changed after sample review")
        originals = {(str(resolved(root, row["path"])), row["sha256"]): row for row in pilot_scope["sources"]}
    for preview in previews:
        decision = decisions[preview["sample_id"]]
        if decision.get("decision") != "keep" or decision.get("listened") is not True:
            raise ValueError("Unheard, discarded or review-held representatives need resolution before pool admission")
        bound_file(root, preview)
        binding = preview.get("reviewed_source")
        source_path, source_binding = _binding(root, binding)
        original = originals.get((str(source_path), source_binding["sha256"]))
        if original is None:
            raise ValueError("Representative does not bind an exact source in the frozen pool")
        if preview.get("canonical_source_id") != original["canonical_source_id"] or _stratum(preview) != _stratum(original):
            raise ValueError("Representative canonical source or dataset/category identity changed")
        covered.add(_stratum(original)); heard_sources.add(original["sha256"])
        if original["provenance"] == "qwen_tts":
            covered_synthetic.add((original["dataset_id"], original["text"], original["voice_family_id"]))
        heard_previews.append({"sample_id": preview["sample_id"], "sha256": preview["sha256"],
                              "reviewed_source_sha256": original["sha256"],
                              "canonical_source_id": original["canonical_source_id"],
                              "dataset_id": original["dataset_id"], "category": original["category"]})
    if covered != set(strata):
        raise ValueError("Actual listened representatives must cover every declared dataset/category stratum")
    if synthetic_review_policy:
        if {(d, text) for d, text, _ in covered_synthetic} != {(d, text) for d, text, _ in synthetic_strata}:
            raise ValueError("Actual listened representatives must cover every synthetic phrase")
        if prior_unresolved & source_hashes:
            raise ValueError("Previously discarded or review-held Hard audio needs explicit resolution before admission")
    elif covered_synthetic != synthetic_strata:
        raise ValueError("Actual listened representatives must cover every synthetic phrase/family combination")

    audit = audit_project(project, extra_rows=sources)
    if not audit["passed"]:
        raise ValueError("Pool source/split audit failed: " + str(audit["errors"][:5]))
    # Recheck frozen evidence before publishing. A completed download alone is
    # never substituted for the representative answers or explicit policy vote.
    for binding in (manifest_binding, queue_binding, answers_binding,
                    *((selection_binding,) if selection_binding else ()),
                    *((pilot_scope["source_manifest"], pilot_scope["contract_binding"]) if sample_first else ()),
                    *(binding for entry in prior_bindings for binding in entry.values())):
        bound_file(root, binding)
    record = {
        "kind": "representative_source_pool_admission_v1", "state": "accepted",
        "content_review": "accepted", "wakeword": config["wakeword"], "created_at": now(),
        "whole_pool_policy_approved": True,
        "source_manifest": manifest_binding, "representative_queue": queue_binding,
        "human_answers": answers_binding, "accepted_source_sha256": sorted(source_hashes),
        "source_count": len(sources), "representative_preview_count": len(previews),
        "full_frozen_source_count": full_source_count, "full_frozen_preview_count": full_preview_count,
        "excluded_hard_phrases": sorted(set(excluded_hard_phrases)),
        "excluded_source_ids": sorted(set(excluded_source_ids)),
        "excluded_source_count": len(excluded_sources),
        "excluded_source_sha256": sorted(row["sha256"] for row in excluded_sources),
        "excluded_sources": [{"sample_id": row["sample_id"], "canonical_source_id": row["canonical_source_id"],
                              "path": row["path"], "sha256": row["sha256"], "text": row.get("text"),
                              "voice_family_id": row.get("voice_family_id"), "training_admitted": False}
                             for row in excluded_sources],
        "excluded_listened_discard_previews": excluded_previews,
        "actual_listened_previews": heard_previews,
        "representative_source_sha256": sorted(heard_sources),
        "unheard_source_policy_admitted_sha256": sorted(source_hashes - heard_sources),
        "individual_source_listening_claimed": False, "whole_sources_heard_claimed": False,
        "wakeword_absence_certified": False, "independent_STT_runs": 0,
        "technical_checks": technical,
        "strata": [{"dataset_id": d, "category": c, "source_count": count}
                   for (d, c), count in sorted(strata.items())],
        "synthetic_generation_contracts": [entry[2] for entry in contracts.values()],
        "synthetic_phrase_family_strata": [{"dataset_id": d, "text": t, "voice_family_id": f}
                                          for d, t, f in sorted(synthetic_strata)],
        "scope": "Explicit approval of accepted hashes from the exact frozen Train pool under public provider-label/provenance/technical/split policy or verified Qwen-only Hard Negative generation policy. Explicitly excluded phrases and their saved discard previews remain excluded; source/queue/answer evidence was not rewritten. Only the listed representative previews were heard; other originals were policy-admitted, not individually heard or certified wakeword-free.",
    }
    if synthetic_review_policy:
        record.update(synthetic_review_policy=synthetic_review_policy,
                      representative_selection=selection_binding,
                      preserved_prior_review_evidence=prior_bindings,
                      prior_listened_sources_retained_sha256=sorted(prior_heard & source_hashes),
                      unheard_source_policy_admitted_sha256=sorted(source_hashes - heard_sources - prior_heard),
                      synthetic_phrase_strata=[{"dataset_id": d, "text": text}
                                               for d, text in sorted({(d, text) for d, text, _ in synthetic_strata})])
        record["scope"] = ("Explicit one-per-phrase approval of the exact frozen Qwen-only Train Hard pool. "
                           "Every distinct phrase has an actually heard representative; all originals retain generation, "
                           "reference, split and automatic technical checks. Other originals are policy-admitted, "
                           "not individually heard or pronunciation-certified. Prior answers and exclusions remain bound.")
    if sample_first:
        record.update(pilot_source_manifest=pilot_scope["source_manifest"],
                      pilot_generation_contract=pilot_scope["contract_binding"],
                      representative_source_sha256=[],
                      unheard_source_policy_admitted_sha256=sorted(source_hashes),
                      scope="Each included Hard phrase had a separately generated representative reviewed before bulk generation. "
                            "Bulk originals are policy-admitted after automatic technical checks.")
    with writer_lock(destination.parent):
        if destination.exists():
            raise ValueError("Pool admission output is immutable; choose a new path")
        write_json(destination, record)
    return {"state": "saved", "source_count": len(sources), "representative_preview_count": len(previews),
            "admission": {"path": destination.relative_to(root).as_posix(), "sha256": digest(destination)},
            "scope": record["scope"]}

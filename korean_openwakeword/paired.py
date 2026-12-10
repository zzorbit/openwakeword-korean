"""Controlled evaluation audio: same word, same noise section, changing SNR."""
from pathlib import Path
from collections import Counter, defaultdict
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import math
import numpy as np
import soundfile as sf

from .audio import active_speech_mask, pcm16, noise_scale, measured_snr, rms, common_headroom_gain, _noise_scale_from_rms
from .checkpoint_io import write_checkpoint_json
from .common import (bound_file, digest, identity, read_json, read_rows, resolved, require_final_lock,
                     write_immutable_rows, write_json, writer_lock)
from .data import audit_project, rows_for, seek_audio, source_key, CATEGORIES
from .project import load_project
from .storage import project_storage
from .source_identity import component_lineage


def _validate_audio_format(split, audio_format):
    if audio_format not in ("wav", "flac"):
        raise ValueError("Audio format must be wav or flac")
    if split == "final" and audio_format != "wav":
        raise ValueError("Final paired evaluation uses WAV")


def evaluation_recipe(project, split="validation", originals=100, noise_sections=5,
                      snrs=(20, 15, 10, 5, 0), noise_selection="legacy", reverb_originals=0,
                      reverb_selection="legacy", *, audio_format="wav"):
    """Hash-bound construction inputs; old outputs never acquire a new policy."""
    _validate_audio_format(split, audio_format)
    if noise_selection not in ("legacy", "balanced_sources"):
        raise ValueError("Noise selection must be legacy or balanced_sources")
    if reverb_selection not in ("legacy", "metadata_axes"):
        raise ValueError("Reverberation selection must be legacy or metadata_axes")
    root, config = load_project(project)
    result = {"kind": "paired_evaluation_recipe_v1", "split": split,
            "noise_selection": "balanced_sources_v1" if noise_selection == "balanced_sources" else "legacy",
            "noise_window_policy": ("bounded_offsets_then_zero_padded_event_joint_reverb_v2" if reverb_originals
                                    else "bounded_offsets_then_zero_padded_event_v1") if noise_selection == "balanced_sources" else "legacy",
            "source_assignment_policy": "seed_sample_id_permutation_v1" if noise_selection == "balanced_sources" else "legacy",
            "requested_originals": originals, "noise_sections": noise_sections, "snrs": list(snrs),
            "seed": config["augmentation"]["seed"],
            "positive_manifest_sha256": digest(resolved(root, config["manifests"]["positive_" + split])),
            "noise_manifest_sha256": digest(resolved(root, config["manifests"]["noise_" + split]))}
    if audio_format == "flac":
        result["audio_format"] = audio_format
    if config["runtime"].get("feature_frames", 16) != 16:
        result["extended_context_lead_s"] = max(2.4, config["runtime"]["warmup_s"] + .4)
    if reverb_originals:
        manifest = config["manifests"].get("rir_" + split)
        if not manifest:
            raise ValueError("A separate held-out RIR manifest is required; training RIRs cannot substitute")
        result["reverberation"] = {"originals": reverb_originals, "groups": ["moderate", "strong"],
            "selection_policy": ("voice_then_declared_axes_stratified_fixed_subset_v2" if reverb_selection == "metadata_axes"
                                 else "voice_then_style_stratified_fixed_subset_v1"),
            "rir_assignment_policy": "declared_group_then_room_then_source_v1",
            "snr_basis": "reverberated_call_active_region_before_background_mixing",
            "background_policy": "same_dry_source_window_and_offset_with_explicit_right_zero_padding",
            "convolution": "full_linear_l2_normalized_no_tail_truncation",
            "rir_manifest_sha256": digest(resolved(root, manifest))}
        if noise_selection == "balanced_sources":
            result["reverberation"]["background_feasibility_policy"] = "one_window_valid_for_dry_and_all_selected_rirs_v2"
    return result


def reverb_subset(positives, count, seed, *, selection="legacy"):
    """Fix a voice-balanced subset while spreading declared style combinations.

    Missing style facts remain missing. IDs or requested TTS descriptions never
    become evidence of distinct actual speakers or acoustic voice diversity.
    """
    if type(count) is not int or not 0 <= count <= len(positives):
        raise ValueError("Reverberation subset must fit the selected original calls")
    if selection not in ("legacy", "metadata_axes"):
        raise ValueError("Reverberation selection must be legacy or metadata_axes")
    strata = defaultdict(lambda: defaultdict(list))
    style_keys = ("style", "speed", "intonation", "vocal_effort", "call_length")
    for row in positives:
        family = row.get("voice_family_id")
        if not family:
            raise ValueError("Reverberation stratification needs declared synthetic voice families")
        axes = row.get("axes", {}) if selection == "metadata_axes" else {}
        if not isinstance(axes, dict):
            raise ValueError("Declared synthetic style axes must be an object")
        style = tuple(str(axes.get(key, row.get(key, "unspecified"))) for key in style_keys)
        strata[family][style].append(row)
    queues = {}
    for family, styles in strata.items():
        keys = sorted(styles, key=lambda key: identity([seed, family, key, "rir_subset_style"]))
        for key in keys:
            styles[key].sort(key=lambda row: identity([seed, row["sample_id"], "rir_subset_sample"]))
        queue = []
        for index in range(max(len(values) for values in styles.values())):
            queue.extend(styles[key][index] for key in keys if index < len(styles[key]))
        queues[family] = queue
    families = sorted(queues, key=lambda key: identity([seed, key, "rir_subset_family"]))
    ordered = []
    for index in range(max((len(values) for values in queues.values()), default=0)):
        ordered.extend(queues[key][index] for key in families if index < len(queues[key]))
    return ordered[:count]


def _reverb_pool(root, rows, split):
    """Use provider room identities and declared acoustic groups, never filenames."""
    pools = {"moderate": defaultdict(list), "strong": defaultdict(list)}
    seen = {}
    for row in rows:
        group, room = row.get("reverb_group"), row.get("canonical_room_id")
        if row.get("split") != split or row.get("category") != "rir":
            raise ValueError("Held-out RIR has the wrong split/category")
        if (not room or group not in pools or not source_key(row) or not row.get("sha256")
                or row.get("provenance") != "public_dataset" or not row.get("source_url") or not row.get("license")):
            raise ValueError("Evaluation RIR needs actual room/source identity, moderate/strong group and public provenance")
        rt60 = row.get("rt60_s")
        if type(rt60) not in (int, float) or not math.isfinite(rt60) or rt60 <= 0:
            raise ValueError("Evaluation RIR needs a declared positive finite rt60_s and its classification basis")
        if not row.get("reverb_group_basis"):
            raise ValueError("Evaluation RIR needs a provider or measured reverb_group_basis")
        previous = seen.get(row["sha256"])
        facts = (source_key(row), room, group)
        if previous and previous != facts:
            raise ValueError("The same RIR audio has conflicting source, room or reverberation labels")
        if previous:
            continue
        bound_file(root, row)
        seen[row["sha256"]] = facts
        pools[group][room].append(row)
    for group, rooms in pools.items():
        if not rooms:
            raise ValueError("Missing held-out " + group + " reverberation RIR sources")
        for values in rooms.values():
            values.sort(key=lambda row: (str(source_key(row)), row["sha256"]))
    return pools


def _reverb_choice(pools, group, slot, seed):
    rooms = sorted(pools[group], key=lambda room: identity([seed, group, room, "rir_room"]))
    room = rooms[slot % len(rooms)]
    candidates = pools[group][room]
    return candidates[(slot // len(rooms)) % len(candidates)]


def _reverberated_call(root, speech, row, calls, cache):
    from scipy.signal import fftconvolve
    key = (row["sha256"], row.get("start_s", 0), row.get("end_s"))
    if key not in cache:
        info = sf.info(resolved(root, row["path"]))
        start, end = float(row.get("start_s", 0)), float(row.get("end_s", info.duration))
        if not 0 < end - start <= 5:
            raise ValueError("Evaluation RIR interval must be nonempty and at most five seconds; no implicit truncation")
        impulse, _ = seek_audio(root, row, end - start)
        norm = float(np.sqrt(np.sum(impulse ** 2)))
        if norm <= 1e-8:
            raise ValueError("Silent evaluation RIR")
        # Earliest -40dB onset is an energy heuristic, not an invented measured
        # propagation distance. Provider direct-path timing may override it.
        onset = float(row.get("direct_path_s", np.flatnonzero(np.abs(impulse) >= np.max(np.abs(impulse)) * .01)[0] / 16000))
        if not math.isfinite(onset) or not 0 <= onset < len(impulse) / 16000:
            raise ValueError("Invalid evaluation RIR direct-path offset")
        cache[key] = (impulse / norm, norm, onset)
    impulse, norm, onset = cache[key]
    wet = fftconvolve(speech, impulse, mode="full")
    shifted_calls = [{**call, "start_s": call["start_s"] + onset,
                      "end_s": call["end_s"] + onset} for call in calls]
    mask = active_speech_mask(wet, shifted_calls[0]["start_s"], shifted_calls[0]["end_s"])
    return wet, mask, shifted_calls, {"rir_l2_norm": norm, "rir_direct_path_s": onset,
        "rir_direct_path_basis": "provider" if "direct_path_s" in row else "earliest_minus40dB_energy_onset",
        "rir_frames": len(impulse), "rir_tail_truncated": False}


def _noise_type(row):
    value = row.get("eval_type", row.get("subtype", row["category"]))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Evaluation noise type must be a nonempty declared string")
    return value.strip()


def _balanced_pool(noises, *, required_categories=CATEGORIES):
    """Deduplicate source aliases before balancing types and source groups.

    A canonical recording (where declared), canonical source, or exact source
    file SHA joins aliases into one group. Multiple intervals do not create
    extra source votes. Labels are declared metadata, never inferred classes.
    """
    parent = list(range(len(noises)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def join(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    seen = {}
    for i, row in enumerate(noises):
        sid, sha = source_key(row), row.get("sha256")
        if not sid or not sha:
            raise ValueError("Evaluation noise needs canonical source identity and exact file hash")
        recording = row.get("canonical_recording_id", row.get("parent_source_id"))
        keys = [("source", sid), ("sha256", sha)]
        if recording:
            keys.append(("recording", recording))
        for key in keys:
            if key in seen:
                join(i, seen[key])
            else:
                seen[key] = i
    aliases = defaultdict(list)
    for i, row in enumerate(noises):
        aliases[find(i)].append(row)
    pools = {category: defaultdict(list) for category in CATEGORIES}
    for rows in aliases.values():
        labels = {(r["category"], _noise_type(r)) for r in rows}
        if len(labels) != 1:
            raise ValueError("The same evaluation source has conflicting category/type labels")
        category, subtype = next(iter(labels))
        if category not in pools:
            raise ValueError("Unsupported evaluation noise category: " + category)
        intervals = {}
        for row in sorted(rows, key=lambda r: (str(source_key(r)), str(r["path"]), str(r.get("sample_id", "")))):
            key = (row["sha256"], row.get("start_s", 0), row.get("end_s"))
            intervals.setdefault(key, row)
        members = sorted(intervals.values(), key=lambda r: (r["sha256"], r.get("start_s", 0),
                          float("inf") if r.get("end_s") is None else r["end_s"]))
        hashes = sorted({r["sha256"] for r in rows})
        canonical = sorted({str(source_key(r)) for r in rows})
        group = {"id": identity(hashes), "category": category, "eval_type": subtype, "members": members,
                 "canonical_source_ids": canonical, "file_sha256": hashes, "input_rows": len(rows)}
        pools[category][subtype].append(group)
    for category in CATEGORIES:
        if not pools[category] and category in required_categories:
            raise ValueError("Missing held-out noise category: " + category)
        for groups in pools[category].values():
            groups.sort(key=lambda g: g["id"])
    return pools


def _balanced_choice(pools, category, slot, seed):
    types = sorted(pools[category])
    shift = int(identity([seed, category, "type_order"])[:8], 16) % len(types)
    subtype = types[(slot + shift) % len(types)]
    groups = pools[category][subtype]
    visit = slot // len(types)
    source_shift = int(identity([seed, category, subtype, "source_order"])[:8], 16) % len(groups)
    group = groups[(visit + source_shift) % len(groups)]
    member = group["members"][(visit // len(groups)) % len(group["members"])]
    return member, group


def _assignment_order(positives, seed):
    shuffled = sorted(positives, key=lambda r: identity([seed, r["sample_id"], "noise_assignment_v1"]))
    return {r["sample_id"]: i for i, r in enumerate(shuffled)}


def _source_peak_time(root, row, cache):
    key = (row["sha256"], row.get("start_s", 0), row.get("end_s"))
    if key in cache:
        return cache[key]
    with sf.SoundFile(resolved(root, row["path"])) as stream:
        lo = round(float(row.get("start_s", 0)) * stream.samplerate)
        hi = min(stream.frames, round(float(row.get("end_s", stream.frames / stream.samplerate)) * stream.samplerate))
        stream.seek(lo)
        position, peak, location = lo, 0.0, lo
        while position < hi:
            values = stream.read(min(65536, hi - position), dtype="float64", always_2d=True).mean(axis=1)
            if not len(values) or not np.isfinite(values).all():
                raise ValueError("Empty/nonfinite evaluation source during bounded event search")
            index = int(np.argmax(np.abs(values)))
            if abs(values[index]) > peak:
                peak, location = float(abs(values[index])), position + index
            position += len(values)
        if peak <= 1e-8:
            raise ValueError("Selected evaluation source is silent; no background may be silently dropped")
        cache[key] = location / stream.samplerate
    return cache[key]


def _placed_noise(values, length, shift=0):
    output = np.zeros(length, dtype=np.float64)
    source_start, destination_start = max(0, -shift), max(0, shift)
    count = max(0, min(len(values) - source_start, length - destination_start))
    output[destination_start:destination_start + count] = values[source_start:source_start + count]
    return output, count, source_start, destination_start


def _balanced_noise_window(root, noise, speech, mask, rng, snrs, peak_cache, *, contexts=None):
    """Keep the chosen source, SNR and call level; never repeat an impact.

    Try at most sixteen original contiguous offsets. If an early/short event
    cannot overlap the call, retain one original excerpt and place it with
    explicit zero padding. No circular join, source replacement, SNR change or
    playback-only gain is allowed. The same construction serves every SNR.
    When reverberated contexts are supplied, accept one window only if it also
    satisfies their unchanged active-region SNR and common headroom constraints.
    """
    seconds = len(speech) / 16000
    contexts = list(contexts or [])
    policy = ("bounded_offsets_then_zero_padded_event_joint_reverb_v2" if contexts
              else "bounded_offsets_then_zero_padded_event_v1")
    all_contexts = [{"id": "dry", "speech": speech, "mask": mask}, *contexts]
    for context in all_contexts:
        if (len(context["speech"]) < len(speech) or context["mask"].shape != context["speech"].shape
                or not np.asarray(context["mask"], dtype=bool).any()):
            raise ValueError("Paired background feasibility needs nonempty masks and explicit right-padding-compatible contexts")
    failed = []
    def usable(samples):
        if not contexts:
            # Preserve the established dry-only calculation and evidence.
            if rms(samples, mask) <= 1e-8:
                return False, "no_noise_energy_in_call_region", []
            scaled = samples * noise_scale(speech, samples, mask, min(snrs))
            gain = common_headroom_gain(speech, [scaled])
            if rms(speech * gain, mask) < 10 ** (-35 / 20):
                return False, "call_below_minus35dB_after_common_headroom", []
            return True, None, []
        diagnostics, reason = [], None
        for context in all_contexts:
            call, active = context["speech"], context["mask"]
            raw = samples if len(call) == len(samples) else np.pad(samples, (0, len(call) - len(samples)))
            noise_rms, call_rms = rms(raw, active), rms(call, active)
            detail = {"context": context["id"], "call_active_rms_db": 20 * math.log10(max(call_rms, 1e-300)),
                      "background_active_rms": noise_rms,
                      "background_peak": float(np.max(np.abs(raw), initial=0)), "snr_db": min(snrs)}
            detail.update({key: context[key] for key in ("rir_source_id", "rir_sha256") if key in context})
            if noise_rms <= 1e-8:
                detail.update(accepted=False, reason="no_noise_energy_in_call_region")
            else:
                # With fixed waveforms, the peak bound is convex in noise
                # amplitude. Clean plus the strongest requested noise bounds
                # every intermediate SNR without changing any of them.
                scaled = raw * _noise_scale_from_rms(call_rms, noise_rms, min(snrs))
                gain = common_headroom_gain(call, [scaled])
                output_rms = rms(call * gain, active)
                accepted = output_rms >= 10 ** (-35 / 20)
                detail.update(accepted=accepted, common_headroom_gain=gain,
                              background_peak_to_active_rms=detail["background_peak"] / noise_rms,
                              scaled_background_peak=float(np.max(np.abs(scaled), initial=0)),
                              mixed_peak=float(np.max(np.abs(call + scaled), initial=0)),
                              output_call_active_rms_db=20 * math.log10(max(output_rms, 1e-300)))
                if not accepted:
                    detail["reason"] = "call_below_minus35dB_after_common_headroom"
            diagnostics.append(detail)
            if not detail["accepted"] and reason is None:
                reason = detail["reason"]
        return reason is None, reason, diagnostics

    def construction_details(diagnostics):
        return {"validated_contexts": diagnostics} if contexts else {}

    def fail(reason, diagnostics=None):
        placement = ("and one zero-padded event placement" if diagnostics is not None
                     else "with no shared active region available for event placement")
        error = ValueError(f"Evaluation source {source_key(noise)} cannot form an audible paired condition after 16 offsets "
                           f"{placement}: {reason}; source, SNR and threshold were not changed")
        if contexts:
            error.construction_diagnostics = {"policy": policy, "rejected_offsets": failed,
                                              "event_placement_attempted": diagnostics is not None,
                                              "event_placement_contexts": diagnostics or [], "reason": reason}
        raise error

    for attempt in range(1, 17):
        values, offset = seek_audio(root, noise, seconds, rng)
        samples, count, source_start, destination_start = _placed_noise(values, len(speech))
        accepted, reason, diagnostics = usable(samples)
        if accepted:
            return samples, offset, {"policy": policy, "offset_attempts": attempt,
                "placement": "original_contiguous" if count == len(speech) else "right_zero_padding",
                "source_read_start_s": offset, "source_read_samples": len(values), "retained_samples": count,
                "destination_start_sample": destination_start, "source_start_sample": source_start,
                "repeat_count": 1, "shift_samples": 0, "rejected_offsets": failed, **construction_details(diagnostics)}
        failed.append({"offset_s": offset, "reason": reason, **construction_details(diagnostics)})
    peak = _source_peak_time(root, noise, peak_cache)
    shared_active = np.asarray(mask, dtype=bool).copy()
    for context in contexts:
        shared_active &= np.asarray(context["mask"][:len(speech)], dtype=bool)
    active_indices = np.flatnonzero(shared_active)
    if not len(active_indices):
        fail("no_common_active_region_for_one_shared_event_placement")
    active_center = int(active_indices[len(active_indices) // 2])
    start = max(float(noise.get("start_s", 0)), peak - active_center / 16000)
    values, offset = seek_audio(root, {**noise, "start_s": start}, seconds)
    shift = active_center - round((peak - offset) * 16000)
    samples, count, source_start, destination_start = _placed_noise(values, len(speech), shift)
    accepted, reason, diagnostics = usable(samples)
    if not accepted:
        fail(reason, diagnostics)
    return samples, offset, {"policy": policy, "offset_attempts": 16,
        "placement": "zero_padded_event_alignment", "source_peak_time_s": peak,
        "source_read_start_s": offset, "source_read_samples": len(values), "retained_samples": count,
        "destination_start_sample": destination_start, "source_start_sample": source_start,
        "repeat_count": 1, "shift_samples": shift, "rejected_offsets": failed, **construction_details(diagnostics)}


def _coverage(pools, selections, entries, recipe, manifest):
    used = Counter((r["category"], r["eval_type"], r["source_group_id"]) for r in selections)
    conditions = Counter((r["category"], str(r.get("snr_db"))) for r in entries)
    result = {"kind": "paired_noise_coverage_v1", "recipe": recipe,
              "manifest": {"path": str(manifest), "sha256": digest(manifest)},
              "originals_used": sum(r["category"] == "clean" and not r.get("rir_applied") for r in entries),
              "condition_counts": [{"category": c, "snr_db": None if s == "None" else float(s), "samples": n}
                                   for (c, s), n in sorted(conditions.items())], "categories": {},
              "scope": "Held-out declared source/type coverage, not proof of real-population performance or independent acoustic diversity",
              "counting": "One source selection is one original/category/section; its SNR variants are not independent source recordings"}
    for category, by_type in pools.items():
        sources, types = [], []
        for subtype, groups in sorted(by_type.items()):
            count = sum(used[category, subtype, g["id"]] for g in groups)
            used_count = sum(used[category, subtype, g["id"]] > 0 for g in groups)
            types.append({"eval_type": subtype, "available_sources": len(groups), "used_sources": used_count,
                          "source_selections": count, "samples_per_snr": {str(s): count for s in recipe["snrs"]}})
            for group in groups:
                count0 = used[category, subtype, group["id"]]
                sources.append({"source_group_id": group["id"], "eval_type": subtype,
                    "canonical_source_ids": group["canonical_source_ids"], "file_sha256": group["file_sha256"],
                    "source_selections": count0, "samples_per_snr": {str(s): count0 for s in recipe["snrs"]}})
        available = sum(len(g) for g in by_type.values())
        used_count = sum(r["source_selections"] > 0 for r in sources)
        result["categories"][category] = {"input_rows": sum(g["input_rows"] for gs in by_type.values() for g in gs),
            "effective_unique_sources": available, "used_sources": used_count, "unused_sources": available - used_count,
            "available_types": len(types), "used_types": sum(t["source_selections"] > 0 for t in types),
            "source_selections": sum(t["source_selections"] for t in types), "types": types, "sources": sources,
            "all_sources_used": available == used_count,
            "limitation": None if available == used_count else "Limited original/section slots and balanced type allocation leave some available sources unused"}
    return result


def _scale_backgrounds(speech, mask, snrs, backgrounds):
    """Reuse the same read and RMS for all SNRs of each selected background."""
    speech_rms = rms(speech, mask)
    variants = []
    for category, section, noise, offset, samples, source_group, construction in backgrounds:
        raw = samples if len(speech) == len(samples) else np.pad(samples, (0, len(speech) - len(samples)))
        noise_rms = rms(raw, mask)
        for snr in snrs:
            scaled = raw * _noise_scale_from_rms(speech_rms, noise_rms, snr)
            variants.append((category, section, snr, noise, offset, scaled, source_group, construction))
    return variants


def _paired_headroom(speech, variants, snrs):
    # Clean and the loudest copy of each background bound every intermediate
    # linear mix. The final measured SNR still uses each actual scaled waveform.
    strongest = min(snrs)
    return common_headroom_gain(speech, [variant[5] for variant in variants if variant[2] == strongest])


def _write_paired_audio(path, samples, options):
    """Encode quantized PCM once and hash the bytes written to disk."""
    with BytesIO() as stream:
        sf.write(stream, pcm16(samples), 16000, **options)
        payload = stream.getvalue()
    if path.write_bytes(payload) != len(payload):
        raise OSError(f"Incomplete paired audio write: {path}")
    return sha256(payload).hexdigest()


class PairedPreparationPaused(RuntimeError):
    """Paired audio can resume from the last complete original."""


def paired_preparation_pending(directory, recipe):
    directory = Path(directory)
    checkpoint = directory / "_preparation" / "binding.json"
    return (checkpoint.is_file() and not (directory / "preparation_complete.json").exists()
            and read_json(checkpoint) == {"schema_version": 1, "recipe_sha256": identity(recipe)})


def _restore_original(checkpoint, audio_dir, suffix, original_id, order, count):
    saved = read_json(checkpoint)
    if saved.pop("checksum", None) != identity(saved):
        raise ValueError("Resumable evaluation audio group checksum changed")
    entries = saved["entries"]
    if (saved["original_id"] != original_id or len(entries) != count
            or len({entry["sample_id"] for entry in entries}) != count):
        raise ValueError("Resumable evaluation audio group does not match the planned original")
    for entry in entries:
        path = audio_dir / (entry["sample_id"] + suffix)
        if (entry["original_id"] != original_id or entry["original_order"] != order
                or not entry["sample_id"].startswith(f"original_{order:04d}_")
                or path.parent != audio_dir or Path(entry["path"]) != path
                or not path.is_file() or digest(path) != entry["sha256"]):
            raise ValueError("Checkpoint evaluation audio or lineage changed: " + str(path))
    return entries, saved["noise_selections"], saved["rir_selections"]


@project_storage
def prepare_evaluation(project, output, split="validation", originals=100, noise_sections=5, snrs=(20, 15, 10, 5, 0),
                       noise_selection="legacy", reverb_originals=0, reverb_selection="legacy", *, audio_format="wav", progress=None,
                       resume=False, pause_requested=None):
    """Prepare paired evaluation audio as WAV or lossless PCM16 FLAC."""
    _validate_audio_format(split, audio_format)
    output = Path(output).resolve()
    with ExitStack() as resources:
        return _prepare_evaluation(project, output, split, originals, noise_sections, snrs, noise_selection,
                                   reverb_originals, reverb_selection, audio_format, progress, resume, pause_requested, resources)


def _prepare_evaluation(project, output, split, originals, noise_sections, snrs, noise_selection,
                        reverb_originals, reverb_selection, audio_format, progress, resume, pause_requested, resources):
    from .task_progress import emit
    if progress is not None and not callable(progress):
        raise ValueError("Evaluation preparation progress must be callable or None")
    def report(phase, label, done=None, total=None, unit="개 음원"):
        record = {"phase": phase, "label": label, "done": done, "total": total,
                  "unit": unit, "eta_eligible": phase == "preparation_generation"}
        if progress is not None:
            progress(record)
        else:
            emit(**record)
    report("preparation_validation", "평가 자료 원본·분리 기준 확인")
    root, config = load_project(project)
    if type(originals) is not int or originals < 1 or type(noise_sections) is not int or noise_sections < 1 or not snrs or any(not math.isfinite(s) for s in snrs):
        raise ValueError("Declare positive counts and finite SNR conditions")
    if split not in ("validation", "final"):
        raise ValueError("Paired evaluation only uses held-out synthetic voices")
    if split == "final" and not (root / "final_lock.json").exists():
        raise ValueError("Final is locked until model/runtime freeze")
    if split == "final":
        require_final_lock(project)
    _, positives = rows_for(root, config, "positive_" + split)
    noise_manifest = resolved(root, config["manifests"]["noise_" + split])
    noises = read_rows(noise_manifest)
    if not positives or not noises:
        raise ValueError("Held-out positive originals and source-separated evaluation noise are required")
    if any(n["split"] != split for n in noises):
        raise ValueError("Evaluation noise has the wrong split")
    def report_audit(check, done, total):
        phase, label, unit = {
            "manifests": ("preparation_audit_manifests", "평가 자료 원본 검증 · 목록 처리량", "bytes"),
            "coverage": ("preparation_audit_coverage", "평가 자료 원본 구간 합산", "sources"),
            "overlap": ("preparation_audit_overlap", "학습·평가 자료 중복 확인", "회"),
        }[check]
        report(phase, label, done, total, unit)

    audit = audit_project(project, include_final_files=split == "final", progress=report_audit)
    if not audit["passed"]:
        raise ValueError("Cross-split audit failed")
    final_audit = None
    if split == "final":
        from .final_integrity import audit_independent_final
        final_audit = audit_independent_final(project)
        if not final_audit["passed"]:
            raise ValueError("Independent Final source audit failed: " + str(final_audit["errors"][:3]))
    if type(reverb_originals) is not int or not 0 <= reverb_originals <= min(originals, len(positives)):
        raise ValueError("Reverberation subset must fit the selected original calls")
    recipe = evaluation_recipe(project, split, originals, noise_sections, snrs, noise_selection,
                               reverb_originals, reverb_selection, audio_format=audio_format)
    pools = _balanced_pool(noises) if noise_selection == "balanced_sources" else None
    selection_order = {}
    if pools is not None:
        positives = sorted(positives, key=lambda r: (str(r["sample_id"]), r["sha256"]))
        # Keep playback order stable while avoiding a periodic correlation
        # between synthetic voice/style slots and background-type cycles.
        selection_order = _assignment_order(positives[:originals], config["augmentation"]["seed"])
    chosen_reverb = reverb_subset(positives[:originals], reverb_originals, config["augmentation"]["seed"], selection=reverb_selection)
    reverb_order = {row["sample_id"]: index for index, row in enumerate(chosen_reverb)}
    reverb_pools = _reverb_pool(root, read_rows(resolved(root, config["manifests"]["rir_" + split])), split) if reverb_originals else None
    resources.enter_context(writer_lock(output))
    checkpoint = output / "_preparation"
    audio_dir = output / "audio"
    suffix = "." + audio_format
    audio_options = {"format": audio_format.upper(), "subtype": "PCM_16"}
    if audio_format == "flac":
        audio_options["compression_level"] = 0.3
    if resume:
        if not paired_preparation_pending(output, recipe) or read_json(output / "recipe.json") != recipe:
            raise ValueError("Evaluation preparation checkpoint does not match the current recipe")
        if (audio_dir.resolve() != audio_dir or not audio_dir.is_dir()
                or any(path.is_symlink() for path in audio_dir.iterdir())):
            raise ValueError("Resumable evaluation audio must stay inside its output directory")
    elif any(path.name != ".writer.lock" for path in output.iterdir()):
        raise ValueError("Evaluation audio versions are immutable")
    else:
        audio_dir.mkdir(parents=True, exist_ok=True)
        write_json(output / "recipe.json", recipe)
        write_json(checkpoint / "binding.json", {"schema_version": 1, "recipe_sha256": identity(recipe)})
    entries, selections, peak_cache, rir_cache, rir_selections = [], [], {}, {}, []
    condition_count = 1 + len(CATEGORIES) * noise_sections * len(snrs)
    expected_files = (min(originals, len(positives)) + 2 * len(chosen_reverb)) * condition_count
    completed_groups = sorted(checkpoint.glob("original_*.json"))
    if (len(completed_groups) > min(originals, len(positives))
            or any(path.name != f"original_{index:06d}.json" for index, path in enumerate(completed_groups, 1))):
        raise ValueError("Resumable evaluation audio requires a contiguous original prefix")
    for order, (row, saved) in enumerate(zip(positives, completed_groups), 1):
        count = condition_count * (3 if row["sample_id"] in reverb_order else 1)
        saved_entries, saved_noise, saved_rirs = _restore_original(
            saved, audio_dir, suffix, row["sample_id"], order, count)
        entries.extend(saved_entries)
        selections.extend(saved_noise)
        rir_selections.extend(saved_rirs)
    report("preparation_generation", "평가 자료 음원 생성", len(entries), expected_files)
    for order, row in enumerate(positives[:originals]):
        if order < len(completed_groups):
            continue
        if pause_requested and pause_requested():
            raise PairedPreparationPaused()
        start, noise_start, rir_start = len(entries), len(selections), len(rir_selections)
        source, _ = seek_audio(root, {**row, "start_s": row["call_start_s"], "end_s": row["call_end_s"]}, row["call_end_s"] - row["call_start_s"])
        # An explicit, recorded test construction gain; the same WAV is listened to and scored.
        mask0 = active_speech_mask(source, 0, len(source) / 16000)
        gain = min(.98 / max(np.max(np.abs(source)), 1e-9), 10 ** (-20 / 20) / max(rms(source, mask0), 1e-9))
        source = source * gain
        lead, tail = recipe.get("extended_context_lead_s", 2.4), 1.0
        speech = np.r_[np.zeros(round(lead * 16000)), source, np.zeros(round(tail * 16000))]
        mask = active_speech_mask(speech, lead, lead + len(source) / 16000)
        common = {"split": split, "kind": "positive", "provenance": "qwen_tts", "text": config["wakeword"],
            "human_reference_used": False, "voice_family_id": row["voice_family_id"], "original_id": row["sample_id"],
            "original_order": order + 1, "calls": [{"start_s": lead, "end_s": lead + len(source) / 16000,
                "call_id": row["sample_id"], "original_utterance_id": row["sample_id"]}],
            "source_id": source_key(row), "source_generation_gain": gain, "language": "Korean"}
        call_lineage = component_lineage(row, "call")
        # Select the RIRs before choosing backgrounds. The same dry recording
        # window must also be feasible under every selected wet active mask;
        # changing its gain cannot repair a high-crest, out-of-mask event.
        wet_conditions = {}
        if pools is not None and row["sample_id"] in reverb_order:
            for group in ("moderate", "strong"):
                rir = _reverb_choice(reverb_pools, group, reverb_order[row["sample_id"]], config["augmentation"]["seed"])
                wet, wet_mask, calls, details = _reverberated_call(root, speech, rir, common["calls"], rir_cache)
                wet_conditions[group] = (rir, wet, wet_mask, calls, details)
        feasibility_contexts = [{"id": "reverb_" + group, "speech": values[1], "mask": values[2],
                                 "rir_source_id": source_key(values[0]), "rir_sha256": values[0]["sha256"]}
                                for group, values in wet_conditions.items()]
        # One shared headroom gain for all the original's paired variants and clean baseline.
        backgrounds = []
        for category in CATEGORIES:
            candidates = [n for n in noises if n["category"] == category]
            if not candidates:
                raise ValueError("Missing held-out noise category: " + category)
            for section in range(noise_sections):
                rng = np.random.default_rng(int(identity([config["augmentation"]["seed"], row["sample_id"], category, section])[:16], 16))
                if pools is None:
                    noise, source_group = candidates[section % len(candidates)], None
                else:
                    noise, source_group = _balanced_choice(pools, category, selection_order[row["sample_id"]] * noise_sections + section, config["augmentation"]["seed"])
                    selections.append({"category": category, "eval_type": source_group["eval_type"], "source_group_id": source_group["id"]})
                construction = None
                if pools is not None:
                    try:
                        feasibility_options = {"contexts": feasibility_contexts} if feasibility_contexts else {}
                        samples, offset, construction = _balanced_noise_window(root, noise, speech, mask, rng, snrs, peak_cache,
                                                                            **feasibility_options)
                    except ValueError as error:
                        write_json(output / "noise_construction_failure.json", {"source_id": source_key(noise),
                            "source_sha256": noise["sha256"], "category": category, "eval_type": _noise_type(noise),
                            "original_id": row["sample_id"], "error": str(error), "recipe": recipe,
                            "construction_diagnostics": getattr(error, "construction_diagnostics", None),
                            "source_dropped": False, "SNR_changed": False, "policy_lowered": False})
                        raise
                else:
                    samples, offset = seek_audio(root, noise, len(speech) / 16000, rng)
                    if len(samples) < len(speech):
                        samples = np.tile(samples, int(np.ceil(len(speech) / len(samples))))
                    samples = samples[:len(speech)]
                backgrounds.append((category, section, noise, offset, samples, source_group, construction))
        variants = _scale_backgrounds(speech, mask, snrs, backgrounds)
        headroom = _paired_headroom(speech, variants, snrs)
        if rms(speech * headroom, mask) < 10 ** (-35 / 20):
            if pools is not None:
                culprit = max(variants, key=lambda v: np.max(np.abs(speech + v[5])))
                write_json(output / "noise_construction_failure.json", {"source_id": source_key(culprit[3]),
                    "source_sha256": culprit[3]["sha256"], "category": culprit[0], "eval_type": _noise_type(culprit[3]),
                    "original_id": row["sample_id"], "error": "Combined common headroom makes the call quieter than -35 dB RMS",
                    "common_headroom_gain": headroom, "construction": culprit[7], "recipe": recipe,
                    "source_dropped": False, "SNR_changed": False, "policy_lowered": False})
            raise ValueError("Paired word becomes too quiet after common headroom; choose another noise section, do not add playback-only gain")
        base = audio_dir / f"original_{order+1:04d}_clean{suffix}"
        checksum = _write_paired_audio(base, speech * headroom, audio_options)
        entries.append({**common, "sample_id": f"original_{order+1:04d}_clean", "category": "clean", "snr_db": None,
            "path": str(base), "sha256": checksum, "common_headroom_gain": headroom,
            "component_source_ids": [source_key(row)], "components": [call_lineage]})
        for category, section, snr, noise, offset, scaled, source_group, construction in variants:
            name = f"original_{order+1:04d}_{category}_section{section+1}_snr{snr}"
            path = audio_dir / (name + suffix)
            checksum = _write_paired_audio(path, (speech + scaled) * headroom, audio_options)
            entries.append({**common, "sample_id": name, "category": category, "snr_db": snr,
                "noise_section": section + 1, "noise_source_id": source_key(noise), "noise_offset_s": offset,
                "measured_snr_db": measured_snr(speech, scaled, mask), "common_headroom_gain": headroom,
                "path": str(path), "sha256": checksum, "component_source_ids": [source_key(row), source_key(noise)],
                "components": [call_lineage, component_lineage(noise, "background")]})
            if source_group is not None:
                entries[-1].update(noise_eval_type=source_group["eval_type"], noise_eval_label=noise.get("eval_type_label"),
                                   noise_source_group_id=source_group["id"],
                                   noise_selection_policy=recipe["noise_selection"], noise_construction=construction)
        if row["sample_id"] in reverb_order:
            for group in ("moderate", "strong"):
                if group in wet_conditions:
                    rir, wet, wet_mask, calls, details = wet_conditions[group]
                else:
                    rir = _reverb_choice(reverb_pools, group, reverb_order[row["sample_id"]], config["augmentation"]["seed"])
                    wet, wet_mask, calls, details = _reverberated_call(root, speech, rir, common["calls"], rir_cache)
                # Reuse the full dry excerpts and pad the RIR tail once per background.
                wet_variants = _scale_backgrounds(wet, wet_mask, snrs, backgrounds)
                wet_headroom = _paired_headroom(wet, wet_variants, snrs)
                if rms(wet * wet_headroom, wet_mask) < 10 ** (-35 / 20):
                    culprit = max(wet_variants, key=lambda variant: max(np.max(np.abs(wet + variant[5])),
                                                                       np.max(np.abs(variant[5]))))
                    write_json(output / "noise_construction_failure.json", {"source_id": source_key(culprit[3]),
                        "source_sha256": culprit[3]["sha256"], "category": culprit[0], "eval_type": _noise_type(culprit[3]),
                        "original_id": row["sample_id"], "reverb_condition": group,
                        "rir_source_id": source_key(rir), "rir_sha256": rir["sha256"],
                        "error": "Combined common headroom makes the reverberant call quieter than -35 dB RMS",
                        "call_active_rms_db": 20 * math.log10(rms(wet, wet_mask)),
                        "output_call_active_rms_db": 20 * math.log10(rms(wet * wet_headroom, wet_mask)),
                        "common_headroom_gain": wet_headroom, "snr_db": culprit[2],
                        "scaled_background_peak": float(np.max(np.abs(culprit[5]))),
                        "mixed_peak": float(np.max(np.abs(wet + culprit[5]))),
                        "construction": culprit[7], "recipe": recipe,
                        "source_dropped": False, "SNR_changed": False, "policy_lowered": False})
                    raise ValueError("Reverberant call becomes quieter than -35 dB RMS; do not drop the RIR or change SNR")
                common_wet = {**common, "calls": calls, "rir_applied": True, "reverb_condition": group,
                    "rir_source_id": source_key(rir), "rir_sha256": rir["sha256"],
                    "canonical_room_id": rir["canonical_room_id"], "rt60_s": rir["rt60_s"],
                    "rir_acoustic_source_type": rir.get("acoustic_source_type", "unspecified"),
                    "snr_basis": "reverberated_call_active_region", **details}
                rir_lineage = component_lineage(rir, "rir")
                name = f"original_{order+1:04d}_reverb_{group}_clean"
                path = audio_dir / (name + suffix)
                checksum = _write_paired_audio(path, wet * wet_headroom, audio_options)
                entries.append({**common_wet, "sample_id": name, "category": "clean", "snr_db": None,
                    "path": str(path), "sha256": checksum, "common_headroom_gain": wet_headroom,
                    "component_source_ids": [source_key(row), source_key(rir)], "components": [call_lineage, rir_lineage]})
                for category, section, snr, noise, offset, scaled, source_group, construction in wet_variants:
                    name = f"original_{order+1:04d}_reverb_{group}_{category}_section{section+1}_snr{snr}"
                    path = audio_dir / (name + suffix)
                    checksum = _write_paired_audio(path, (wet + scaled) * wet_headroom, audio_options)
                    entry = {**common_wet, "sample_id": name, "category": category, "snr_db": snr,
                        "noise_section": section + 1, "noise_source_id": source_key(noise), "noise_offset_s": offset,
                        "measured_snr_db": measured_snr(wet, scaled, wet_mask), "common_headroom_gain": wet_headroom,
                        "background_right_padding_samples": len(wet) - len(speech),
                        "path": str(path), "sha256": checksum,
                        "component_source_ids": [source_key(row), source_key(noise), source_key(rir)],
                        "components": [call_lineage, component_lineage(noise, "background"), rir_lineage]}
                    if source_group is not None:
                        entry.update(noise_eval_type=source_group["eval_type"], noise_eval_label=noise.get("eval_type_label"),
                            noise_source_group_id=source_group["id"], noise_selection_policy=recipe["noise_selection"],
                            noise_construction=construction)
                    entries.append(entry)
                    report("preparation_generation", "평가 자료 음원 생성", len(entries), expected_files)
                rir_selections.append({"original_id": row["sample_id"], "group": group,
                    "source_id": source_key(rir), "sha256": rir["sha256"], "room_id": rir["canonical_room_id"],
                    "acoustic_source_type": rir.get("acoustic_source_type", "unspecified"), "rt60_s": rir["rt60_s"]})
        group = {"original_id": row["sample_id"], "entries": entries[start:],
                 "noise_selections": selections[noise_start:], "rir_selections": rir_selections[rir_start:]}
        write_checkpoint_json(checkpoint / f"original_{order+1:06d}.json", dict(group, checksum=identity(group)))
        report("preparation_generation", "평가 자료 음원 생성", len(entries), expected_files)
    report("preparation_finalizing", "평가 자료 목록·커버리지 확인", len(entries), expected_files)
    manifest = output / "manifest.jsonl"
    write_immutable_rows(manifest, entries)
    result = {"originals": min(originals, len(positives)), "audio_files": len(entries), "manifest": str(manifest),
              "manifest_sha256": digest(manifest), "recipe": {"path": str(output / "recipe.json"), "sha256": digest(output / "recipe.json")},
              "noise_selection_policy": recipe["noise_selection"],
              "next": ("Combine these positive entries with intact held-out Negative recordings and "
                       f"evaluate the exact {audio_format.upper()}s.")}
    if pools is not None:
        coverage = _coverage(pools, selections, entries, recipe, manifest)
        if reverb_originals:
            coverage["reverberation"] = {"originals": reverb_originals,
                "selected_original_ids": [r["sample_id"] for r in chosen_reverb],
                "voice_family_counts": dict(Counter(r["voice_family_id"] for r in chosen_reverb)),
                "used_rir_sources": len({r["sha256"] for r in rir_selections}),
                "used_rooms": len({r["room_id"] for r in rir_selections}), "selections": rir_selections,
                "available_rir_sources": sum(len(rows) for rooms in reverb_pools.values() for rows in rooms.values()),
                "available_rooms": len({room for rooms in reverb_pools.values() for room in rooms}),
                "scope": "Declared provider rooms, including explicitly marked simulated rooms; source counts are not measured real-space counts"}
        write_json(output / "noise_coverage.json", coverage)
        result["noise_coverage"] = {"path": str(output / "noise_coverage.json"), "sha256": digest(output / "noise_coverage.json")}
    if final_audit is not None:
        write_json(output / "independent_source_audit.json", final_audit)
        result["independent_source_audit"] = {"path": str(output / "independent_source_audit.json"),
                                               "sha256": digest(output / "independent_source_audit.json")}
    write_json(output / "preparation_complete.json", {key: result[key] for key in (
        "manifest_sha256", "recipe", "noise_coverage", "independent_source_audit") if key in result})
    for path in checkpoint.iterdir():
        if path.is_file():
            path.unlink()
    checkpoint.rmdir()
    return result

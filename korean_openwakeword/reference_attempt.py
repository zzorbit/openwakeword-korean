"""Prepare and check one generated reference attempt without deciding admission."""

from contextlib import nullcontext
from unicodedata import normalize
from uuid import uuid4

import numpy as np
import soundfile as sf

from .clone_reference import GeneratedReferenceQualityError, RULES, prepare_generated_reference
from .common import bound_file, digest, host_memory_headroom, identity, read_json, windows_job_commit_headroom, write_json
from .task_progress import generation_attempt


MAX_INTERNAL_SILENCE_S = 2.0
_TIMING_POLICY = "reference_candidate_timing_v1"
_MIN_SPAN_LIMIT_S = 8.0
_SPAN_HEADROOM_S = 2.0
_SECONDS_PER_TEXT_CHARACTER = 0.5
_MIN_SECONDS_PER_TEXT_CHARACTER = 0.05
_MAX_REFERENCE_GENERATION_S = 30
_STOP_POLICY = "qwen_reference_termination_v1"
DESIGN_BATCH_POLICY = "cuda_reference_design4_v1"
DESIGN_BATCH_SIZE = 4
ADAPTIVE_DESIGN_BATCH_POLICY = "cuda_reference_design_adaptive_v2"
FULL_DESIGN_BATCH_POLICY = "cuda_reference_design5_v1"
ENGINE_DESIGN_BATCH_POLICY = "cuda_reference_design_engine_adaptive_v3"
PREDICTOR_DESIGN_POLICY = "cuda_reference_design_predictor_graph_v1"
STATIC_DESIGN_POLICY = "cuda_reference_design_static_decoder_v1"
STATIC_DECODER_DISTRIBUTION = "faster-qwen3-tts==0.2.6"
ENGINE_BATCH_POLICIES = (PREDICTOR_DESIGN_POLICY, STATIC_DESIGN_POLICY, FULL_DESIGN_BATCH_POLICY)
_DESIGN_BATCH_SIZES = {DESIGN_BATCH_POLICY: DESIGN_BATCH_SIZE, **dict.fromkeys(ENGINE_BATCH_POLICIES, 5)}
# The five-candidate sample reserved up to 5.08 GiB with the model in memory.
# Leave a conservative increment above the resident model and use the tested
# four-candidate route if the device or host cannot supply this much headroom.
_FULL_GROUP_HEADROOM_BYTES = 1024**3
_STATIC_HEADROOM_BYTES = 256 * 1024**2


def _text_units(text):
    return sum(character.isalnum() for character in normalize("NFC", text))


def _reference_generation_seconds(text):
    # One extra second beyond the audible-span rule leaves room for edge silence.
    return min(_MAX_REFERENCE_GENERATION_S, max(8, 3 + (_text_units(text) + 1) // 2))


def check_reference_timing(path, text):
    """Measure the audible span of the reference sentence after edge cleanup."""
    samples, rate = sf.read(path, dtype="float64")
    frame = max(1, round(rate * RULES["frame_ms"] / 1000))
    starts = np.arange(0, len(samples), frame)
    ends = np.minimum(starts + frame, len(samples))
    powers = np.add.reduceat(np.square(samples), starts) / (ends - starts)
    active = powers >= RULES["activity_rms"] ** 2
    active_starts, active_ends = starts[active], ends[active]
    if not len(active_starts):
        raise GeneratedReferenceQualityError("기준 목소리 후보에서 발화 구간을 찾지 못했습니다.")
    longest_pause = np.max(active_starts[1:] - active_ends[:-1], initial=0)
    if longest_pause >= MAX_INTERNAL_SILENCE_S * rate:
        raise GeneratedReferenceQualityError("기준 목소리 후보의 발화 사이에 긴 무음이 있습니다.")
    # Allow deliberate slow delivery and longer configured sentences.
    text_units = _text_units(text)
    span_limit_s = max(_MIN_SPAN_LIMIT_S, _SPAN_HEADROOM_S + text_units * _SECONDS_PER_TEXT_CHARACTER)
    audible_span_s = float(active_ends[-1] - active_starts[0]) / rate
    if audible_span_s > span_limit_s:
        raise GeneratedReferenceQualityError("기준 목소리 후보의 발화가 예문 길이에 비해 너무 깁니다.")
    return {"policy": _TIMING_POLICY, "audible_span_s": audible_span_s,
            "span_limit_s": span_limit_s, "longest_internal_pause_s": float(longest_pause) / rate}


def raw_receipt_path(path):
    return path.with_name(path.name + ".raw.json")


def _stop_receipt_path(path):
    return path.with_name(path.name + ".stop.json")


def _check_new_reference_stop(raw, generation, source_sha, timing_check):
    path = _stop_receipt_path(raw)
    if not path.exists():
        return  # Legacy raw recordings have no observed stop to revalidate.
    record = read_json(path)
    if (not isinstance(record, dict) or record.get("policy") != _STOP_POLICY
            or record.get("source_sha256") != source_sha or record.get("generation_id") != identity(generation)):
        raise ValueError("기준 목소리 원본의 합성 종료 기록이 다릅니다.")
    termination = record.get("termination")
    token_limit, count = record.get("token_limit"), record.get("generated_tokens")
    observed = termination in ("eos", "token_limit", "without_eos")
    if (not observed and termination not in ("waveform_at_limit", "unobserved")
            or type(token_limit) is not int or token_limit < 3
            or not observed and count is not None
            or observed and (type(count) is not int or not 1 <= count <= token_limit
                or termination == "token_limit" and count != token_limit
                or termination == "without_eos" and count == token_limit)):
        raise ValueError("기준 목소리 원본의 합성 종료 기록이 다릅니다.")
    if termination in ("token_limit", "without_eos", "waveform_at_limit"):
        raise GeneratedReferenceQualityError("기준 목소리 후보가 발화를 정상 종료하기 전에 멈췄습니다.")
    # Reject only implausibly short readings. Timing alone cannot attest a transcript.
    minimum_span = _text_units(generation["text"]) * _MIN_SECONDS_PER_TEXT_CHARACTER
    if timing_check["audible_span_s"] < minimum_span:
        raise GeneratedReferenceQualityError("기준 목소리 후보의 발화가 예문 길이에 비해 너무 짧습니다.")


def reference_raw_path(raw):
    base, recovery = raw, 0
    while raw.exists() and not raw_receipt_path(raw).exists():
        # An interrupted write without a receipt cannot be re-attested.
        recovery += 1
        raw = base.with_name(base.stem + f"_recovery{recovery}.wav")
    return raw


def _write_reference_stop(raw, generation, source_sha, stop):
    write_json(_stop_receipt_path(raw), {**stop, "policy": _STOP_POLICY, "source_sha256": source_sha,
                                        "generation_id": identity(generation)})


def prepare_reference_batch(root, directory, generations, settings, load_model, *, policy=DESIGN_BATCH_POLICY,
                            adaptive=False):
    """Return the batch's first attempts with immutable generation and EOS evidence."""
    from .tts import _qwen_audio_token_limit
    from .tts_runtime import _capture_batch_termination, _cuda_out_of_memory

    size = _DESIGN_BATCH_SIZES.get(policy)
    if len(generations) != size or len({row["text"] for row in generations}) != 1:
        raise ValueError("기준 목소리 동시 생성 계획이 다릅니다.")
    text = generations[0]["text"]
    batch = {"policy": policy, "generation_ids": [identity(row) for row in generations]}
    if policy == STATIC_DESIGN_POLICY:
        batch["candidate_seeds"] = [row["seed"] for row in generations]
    else:
        # Replay the native batched draws with the same seed.
        seed_policy = FULL_DESIGN_BATCH_POLICY if policy == PREDICTOR_DESIGN_POLICY else policy
        batch["seed"] = int(identity({**batch, "policy": seed_policy})[:8], 16)
    journal = directory / "batch.json"
    attempts = [directory / f"{index}.wav" for index in range(size)]

    def failed(reason):
        receipt = {"batch": batch, "rows": []}
        if adaptive:
            receipt["reason"] = reason
        write_json(journal, receipt)
        return {}, None

    if journal.exists():
        receipt = read_json(journal)
        if receipt.get("batch") != batch:
            raise ValueError("기준 목소리 동시 생성 기록이 다릅니다.")
        rows = receipt.get("rows")
        if rows == []:
            return {}, None
        if not isinstance(rows, list) or len(rows) != size:
            raise ValueError("기준 목소리 동시 생성 수량 기록이 다릅니다.")
        for raw, row in zip(attempts, rows, strict=True):
            if row["raw"]["path"] != raw.relative_to(root).as_posix():
                raise ValueError("기준 목소리 동시 생성 경로 기록이 다릅니다.")
            bound_file(root, row["raw"])
            bound_file(root, row["stop"])
        return dict(zip(batch["generation_ids"], attempts, strict=True)), None

    model = load_model()
    limit = _qwen_audio_token_limit(model, settings.get("max_new_tokens"), _reference_generation_seconds(text))
    device = getattr(model, "device", None)
    if limit is None or getattr(device, "type", None) != "cuda":
        return failed("unsupported_model_or_device")

    import torch

    if torch.version.hip is not None:
        return failed("unsupported_cuda_runtime")
    failure = None
    try:
        with generation_attempt() as timing:
            if policy == STATIC_DESIGN_POLICY:
                from .reference_cuda import static_decode
                from .tts import _seed
                waves, endings = [], []
                for row in generations:
                    _seed(row["seed"])
                    audio, rate, stop = static_decode(model, text, row["instruction"], settings, limit)
                    if len(audio) != 1:
                        raise ValueError("기준 목소리 단건 생성 결과의 수량이 다릅니다.")
                    waves.append(audio[0])
                    endings.append(stop)
            else:
                engine = nullcontext()
                if policy == PREDICTOR_DESIGN_POLICY:
                    from .reference_cuda import predictor_engine
                    engine = predictor_engine(model, size)
                with (torch.cuda.device(device), torch.random.fork_rng(devices=[device]), torch.inference_mode(),
                      engine, _capture_batch_termination(model, limit, batch_size=size) as endings):
                    torch.default_generator.manual_seed(batch["seed"])
                    torch.cuda.manual_seed(batch["seed"])
                    waves, rate = model.generate_voice_design(text=[text] * size, language="Korean",
                        instruct=[row["instruction"] for row in generations], **dict(settings, max_new_tokens=limit))
        if len(waves) != size:
            raise ValueError("기준 목소리 동시 생성 결과의 수량이 다릅니다.")
    except (ImportError, RuntimeError, ValueError) as error:
        if isinstance(error, torch.cuda.OutOfMemoryError) or adaptive and _cuda_out_of_memory(torch.cuda, error):
            failure = "cuda_out_of_memory"
        elif policy in (PREDICTOR_DESIGN_POLICY, STATIC_DESIGN_POLICY):
            from .reference_cuda import ReferenceEngineUnavailable
            if isinstance(error, ReferenceEngineUnavailable):
                failure = "cuda_engine_unavailable"
            else:
                raise
        else:
            raise
    if failure:
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        return failed(failure)

    rows = []
    directory.mkdir(parents=True, exist_ok=True)
    for raw, wave, generation, stop in zip(attempts, waves, generations, endings, strict=True):
        temp = raw.with_name(f"{uuid4().hex}.tmp.wav")
        try:
            sf.write(temp, wave, rate, subtype="FLOAT")
            temp.replace(raw)
        finally:
            temp.unlink(missing_ok=True)
        sha = digest(raw)
        _write_reference_stop(raw, generation, sha, stop)
        stop_path = _stop_receipt_path(raw)
        rows.append({"raw": {"path": raw.relative_to(root).as_posix(), "sha256": sha},
                     "stop": {"path": stop_path.relative_to(root).as_posix(), "sha256": digest(stop_path)}})
    write_json(journal, {"batch": batch, "rows": rows})
    return dict(zip(batch["generation_ids"], attempts, strict=True)), timing


def _measure_design_headroom(model):
    import torch
    from .tts_runtime import _cpu_thread_budget, _cuda_memory_headroom

    device = getattr(model, "device", None)
    cuda = getattr(device, "type", None) == "cuda" and torch.version.hip is None
    limits = {**host_memory_headroom(), **windows_job_commit_headroom()}
    if cuda:
        limits.update(_cuda_memory_headroom(torch.cuda, device))
    limiting = min(limits, key=limits.__getitem__) if limits else None
    return {"device": str(device) if device is not None else None, "cuda": cuda,
            "logical_cpus": _cpu_thread_budget(2**31 - 1), "limits_bytes": limits, "limiting_factor": limiting,
            "required_headroom_bytes": _FULL_GROUP_HEADROOM_BYTES}


def prepare_adaptive_reference_batch(root, directory, generations, settings, load_model):
    """Choose once per saved candidate plan and replay the selection on resume."""
    if len(generations) != _DESIGN_BATCH_SIZES[FULL_DESIGN_BATCH_POLICY]:
        raise ValueError("기준 목소리 자원 선택 계획이 다릅니다.")
    plan_sha = generations[0]["plan_binding"]["sha256"]
    dispatch = directory / "dispatch.json"
    if dispatch.exists():
        choice = read_json(dispatch)
        if (choice.get("policy") != ADAPTIVE_DESIGN_BATCH_POLICY or choice.get("plan_sha256") != plan_sha
                or choice.get("selected_policy") not in (DESIGN_BATCH_POLICY, FULL_DESIGN_BATCH_POLICY)):
            raise ValueError("기준 목소리 자원 선택 기록이 다릅니다.")
    else:
        measured = _measure_design_headroom(load_model())
        limiting = measured["limiting_factor"]
        enough = measured["cuda"] and measured["limits_bytes"][limiting] >= _FULL_GROUP_HEADROOM_BYTES
        choice = {"policy": ADAPTIVE_DESIGN_BATCH_POLICY, "plan_sha256": plan_sha, "resources": measured,
                  "selected_policy": FULL_DESIGN_BATCH_POLICY if enough else DESIGN_BATCH_POLICY,
                  "reason": "headroom_available" if enough else "conservative_batch"}
        write_json(dispatch, choice)
    policy = choice["selected_policy"]
    batch = directory / policy
    raws, timing = prepare_reference_batch(root, batch, generations[:_DESIGN_BATCH_SIZES[policy]], settings,
                                           load_model, policy=policy, adaptive=True)
    if not raws and policy == FULL_DESIGN_BATCH_POLICY:
        policy = DESIGN_BATCH_POLICY
        batch = directory / policy
        raws, timing = prepare_reference_batch(root, batch, generations[:DESIGN_BATCH_SIZE], settings, load_model,
                                               adaptive=True)
    actual = policy if raws else "scalar"
    if choice.get("actual_policy", actual) != actual:
        raise ValueError("기준 목소리의 이전 합성 경로와 다릅니다.")
    if "actual_policy" not in choice:
        write_json(dispatch, {**choice, "actual_policy": actual})
    return raws, timing, batch / "batch.json", dispatch


def _reference_engine_order(model, measured):
    from .reference_cuda import reference_cuda_supported, static_decoder_available

    limits = measured["limits_bytes"]
    available = min(limits.values(), default=0)
    supported = reference_cuda_supported(model)
    static = supported and available >= _STATIC_HEADROOM_BYTES and static_decoder_available()
    routes = []
    if measured["cuda"] and available >= _FULL_GROUP_HEADROOM_BYTES:
        if supported:
            routes.append(PREDICTOR_DESIGN_POLICY)
        routes.append(FULL_DESIGN_BATCH_POLICY)
    if static:
        # The independent static decoder uses less working memory and can
        # recover a failed graph when the standard full group will not fit.
        routes.insert(1 if PREDICTOR_DESIGN_POLICY in routes else len(routes), STATIC_DESIGN_POLICY)
    reason = ("cuda_replay_headroom" if routes and routes[0] == PREDICTOR_DESIGN_POLICY
              else "lower_memory_decoder" if routes and routes[0] == STATIC_DESIGN_POLICY
              else "native_cuda_with_headroom" if routes else "minimal_cuda_working_set")
    return [*routes, "scalar"], reason


def prepare_engine_reference_batch(root, directory, generations, settings, load_model):
    """Bind the measured CUDA engine and every fallback to a candidate plan."""
    if len(generations) != _DESIGN_BATCH_SIZES[FULL_DESIGN_BATCH_POLICY]:
        raise ValueError("기준 목소리 자원 선택 계획이 다릅니다.")
    dispatch = directory / "dispatch.json"
    plan_sha = generations[0]["plan_binding"]["sha256"]
    if dispatch.exists():
        choice = read_json(dispatch)
        order = choice.get("ordered_policies")
        if (choice.get("policy") != ENGINE_DESIGN_BATCH_POLICY or choice.get("plan_sha256") != plan_sha
                or not isinstance(order, list) or not order or order[-1] != "scalar"
                or any(entry not in ENGINE_BATCH_POLICIES for entry in order[:-1])
                or len(set(order)) != len(order) or choice.get("selected_policy") != order[0]):
            raise ValueError("기준 목소리 자원 선택 기록이 다릅니다.")
        actual = choice.get("actual_policy")
        if actual is not None:
            if actual not in order:
                raise ValueError("기준 목소리의 이전 합성 경로와 다릅니다.")
            for failure in choice["failed_attempts"]:
                bound_file(root, failure["receipt"])
            if actual == "scalar":
                return {}, None, None, dispatch
            batch = directory / actual
            record = bound_file(root, choice["batch_receipt"])
            if not record.samefile(batch / "batch.json"):
                raise ValueError("기준 목소리의 합성 기록 위치가 다릅니다.")
            raws, timing = prepare_reference_batch(root, batch, generations, settings, load_model, policy=actual, adaptive=True)
            if not raws:
                raise ValueError("기준 목소리의 이전 합성 경로와 다릅니다.")
            return raws, timing, record, dispatch
    else:
        model = load_model()
        measured = _measure_design_headroom(model)
        order, reason = _reference_engine_order(model, measured)
        choice = {"policy": ENGINE_DESIGN_BATCH_POLICY, "plan_sha256": plan_sha, "resources": measured,
                  "ordered_policies": order, "selected_policy": order[0], "reason": reason}
        write_json(dispatch, choice)
    failures = []
    for policy in order[:-1]:
        directory_for_engine = directory / policy
        record = directory_for_engine / "batch.json"
        raws, timing = prepare_reference_batch(root, directory_for_engine, generations, settings, load_model,
                                               policy=policy, adaptive=True)
        binding = {"path": record.relative_to(root).as_posix(), "sha256": digest(record)}
        if raws:
            write_json(dispatch, {**choice, "actual_policy": policy, "failed_attempts": failures, "batch_receipt": binding})
            return raws, timing, record, dispatch
        failures.append({"policy": policy, "reason": read_json(record)["reason"], "receipt": binding})
    write_json(dispatch, {**choice, "actual_policy": "scalar", "failed_attempts": failures})
    return {}, None, None, dispatch


def prepare_reference_attempt(root, raw, prepared, generation, settings, load_model, *, batch_raw=None):
    """Retain raw evidence and reject invalid attempts before they are published."""
    from .tts import _capture_qwen_termination, _qwen_audio_token_limit, _seed, short_clone_hit_limit

    raw = batch_raw if batch_raw is not None else reference_raw_path(raw)
    timing = stop = None
    if not raw.exists():
        if raw_receipt_path(raw).exists() or _stop_receipt_path(raw).exists():
            raise ValueError("기준 목소리 원본의 생성 기록은 있지만 음원이 없습니다.")
        model = load_model()
        limit = _qwen_audio_token_limit(model, settings.get("max_new_tokens"),
                                      _reference_generation_seconds(generation["text"]))
        options = dict(settings, max_new_tokens=limit) if limit is not None else settings
        _seed(generation["seed"])
        with generation_attempt() as timing:
            with _capture_qwen_termination(model, limit) as stop:
                waves, rate = model.generate_voice_design(text=generation["text"], language="Korean",
                    instruct=generation["instruction"], **options)
        if len(waves) != 1:
            raise ValueError("목소리 후보 생성 결과의 수량이 다릅니다.")
        raw.parent.mkdir(parents=True, exist_ok=True)
        sf.write(raw, waves[0], rate, subtype="FLOAT")
        if limit is None:
            stop = None
        elif stop["termination"] == "unobserved" and short_clone_hit_limit(waves[0], rate, limit):
            stop["termination"] = "waveform_at_limit"
    source_sha = digest(raw)
    if stop is not None:
        _write_reference_stop(raw, generation, source_sha, stop)
    try:
        preparation = prepare_generated_reference(root,
            {"path": raw.relative_to(root).as_posix(), "sha256": source_sha, "generation": generation}, prepared)
        timing_check = check_reference_timing(prepared, generation["text"])
        _check_new_reference_stop(raw, generation, source_sha, timing_check)
    except GeneratedReferenceQualityError:
        if timing is not None:
            timing.committed(False)
        raise
    return preparation, timing_check, timing


def publish_reference_attempt(root, target, preparation):
    """Publish a checked attempt with a receipt bound to its final review path."""
    return prepare_generated_reference(root, {**preparation["source"], "generation": preparation["generation"]}, target)

"""Bounded whole-session CPU workers; never split a stateful audio stream.

Every worker owns a reference detector. Frame order, reset history, gates and
ordered float64 ensemble arithmetic are identical to the sequential path.
"""
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import ctypes
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
from tempfile import SpooledTemporaryFile

import numpy as np
import soundfile as sf

from .data import source_key
from .events import EventDetector, PositiveTracker
from .runtime import WakeWordDetector
from .common import identity, read_json, write_json
from .task_progress import activity as report_activity

_DETECTOR = None
_MODEL_IDS = None


def available_memory_bytes():
    """Best-effort available physical RAM, without an optional dependency."""
    try:
        if os.name == "nt":
            class MemoryStatus(ctypes.Structure):
                _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong),
                            ("total", ctypes.c_ulonglong), ("available", ctypes.c_ulonglong),
                            ("page_total", ctypes.c_ulonglong), ("page_available", ctypes.c_ulonglong),
                            ("virtual_total", ctypes.c_ulonglong), ("virtual_available", ctypes.c_ulonglong),
                            ("extended_available", ctypes.c_ulonglong)]
            state = MemoryStatus()
            state.length = ctypes.sizeof(state)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
                return int(state.available)
        elif hasattr(os, "sysconf"):
            return int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        pass
    return None


def worker_plan(requested, sessions, *, logical_cpus=None, available_bytes=None):
    """Use measured-safe CPU concurrency, capped by cores and free RAM.

    Auto avoids spawn overhead for fewer than 64 sessions and uses at most
    eight workers, bounded by half the logical cores and available RAM.
    One GiB per worker
    and two GiB left for the caller are conservative allocation limits, not a
    promise about arbitrary third-party model peak memory.
    """
    if requested != "auto" and (isinstance(requested, bool) or not str(requested).isdigit()
                                 or not 1 <= int(requested) <= 16):
        raise ValueError("Evaluation workers must be auto or an integer from 1 to 16")
    cpus = max(1, logical_cpus if logical_cpus is not None else (os.cpu_count() or 1))
    available = available_memory_bytes() if available_bytes is None else available_bytes
    memory_limit = max(1, (available - 2 * 1024 ** 3) // 1024 ** 3) if available is not None else 1
    wanted = min(8, max(1, cpus // 2)) if requested == "auto" else int(requested)
    if requested == "auto" and sessions < 64:
        wanted = 1
    selected = min(wanted, cpus, memory_limit, max(1, sessions))
    return {"requested_workers": requested, "workers": int(selected), "logical_cpus": cpus,
            "available_memory_bytes": available, "memory_budget_per_worker_bytes": 1024 ** 3,
            "backend": "reference_cpu_onnx", "parallel_unit": "whole_audio_session",
            "pending_sessions_limit": int(selected * 2), "onnx_threads_per_session": 1,
            "scope": "CPU arithmetic unchanged; GPU equivalence is not assumed"}


@contextmanager
def _score_audio(path, expected_sha256):
    if expected_sha256 is None:
        with sf.SoundFile(path) as audio:
            yield audio
        return

    # Hash the bytes that libsndfile will read. An in-place edit with restored
    # timestamps cannot change the snapshot once its hash has been checked.
    sha256 = hashlib.sha256()
    with SpooledTemporaryFile(max_size=8 * 1024 ** 2, prefix="koww-evaluation-") as snapshot:
        with Path(path).open("rb") as source:
            for chunk in iter(lambda: source.read(1024 ** 2), b""):
                sha256.update(chunk)
                snapshot.write(chunk)
        if sha256.hexdigest() != expected_sha256:
            raise ValueError(f"Evaluation audio changed before CPU scoring: {path}")
        snapshot.seek(0)
        with sf.SoundFile(snapshot) as audio:
            yield audio


def replay_session_scores(row, path, model_ids, runtime, audio_samples, scores):
    """Interpret the same ordered score rows for CPU scoring and GPU replay."""
    row = {**row, "calls": deepcopy(row.get("calls", []))}
    gates = {key: EventDetector(runtime["threshold"], runtime["consecutive_frames"], runtime["cooldown_s"])
             for key in model_ids}
    session = {"session_id": row["sample_id"], "source_id": source_key(row), "calls": row["calls"],
               "provenance": row.get("provenance", "qwen_tts" if row["kind"] == "positive" else "public_dataset"),
               "voice_family_id": row.get("voice_family_id"), "category": row["category"],
               "speaker_id": row.get("speaker_id")}
    session.update({key: row[key] for key in ("distance_m", "direction", "microphone") if key in row})
    for index, call in enumerate(session["calls"]):
        call.setdefault("call_id", row["sample_id"] + f":call{index}")
        call.setdefault("original_utterance_id", row.get("original_id", row["sample_id"]))
    trackers = {key: PositiveTracker(session, runtime["call_postroll_s"]) for key in model_ids}
    events = {key: [] for key in model_ids}
    max_scores = dict.fromkeys(model_ids, 0.0)
    total_frames = audio_samples // 1280
    long_audio = total_frames >= 750
    if long_audio:
        report_activity("session_frames", "긴 음원 프레임·이벤트 확인 중", 0, total_frames,
                        audio_seconds=0, batch_audio_seconds=total_frames * .08, batch_files=1)
    for call in session["calls"]:
        if not 0 <= call["start_s"] < call["end_s"] <= audio_samples / 16000:
            raise ValueError("Call boundary exceeds evaluation file")
        if call["start_s"] < runtime["warmup_s"]:
            raise ValueError("Positive call starts during excluded warmup; fix the test audio")
    frames = 0
    positive = row["kind"] == "positive"
    warmup = runtime["warmup_s"]
    for values in scores:
        timestamp = (frames + 1) * .08
        eligible = frames * .08 + 1e-9 >= warmup
        for key, value in zip(model_ids, values):
            score = float(value)
            decision = gates[key].update(score, timestamp, eligible)
            max_scores[key] = max(max_scores[key], score)
            if decision["event"]:
                events[key].append(timestamp)
            if eligible and positive:
                trackers[key].update(timestamp, score, decision)
        frames += 1
        if long_audio and (frames % 256 == 0 or frames == total_frames):
            report_activity("session_frames", "긴 음원 프레임·이벤트 확인 중", frames, total_frames,
                audio_seconds=frames * .08, batch_audio_seconds=total_frames * .08, batch_files=1)
    if frames != total_frames:
        raise ValueError("Evaluation audio frame count changed during scoring")
    results = {}
    for key in model_ids:
        calls = trackers[key].rows
        results[key] = {"calls": calls, "success": all(call["success"] for call in calls) if calls else None,
                        "events_s": events[key],
                        "false_activations": len(events[key]) if row["kind"] == "negative" else trackers[key].outside_call_events,
                        "max_score": max((call["max_wake_score"] or 0 for call in calls), default=max_scores[key]),
                        "latency_s": calls[0]["latency_s"] if len(calls) == 1 else None,
                        "activity": gates[key].activity_statistics()}
    clip = {**row, "path": str(path), "duration_s": total_frames * .08,
            "eligible_seconds": max(0, total_frames * .08 - runtime["warmup_s"]), "results": results}
    return clip


def score_session(detector, row, path, model_ids, *, expected_sha256=None):
    """Score exactly one reset session with the original 80 ms reference path."""
    detector.reset()
    frame_scores = []
    with _score_audio(path, expected_sha256) as audio:
        if audio.samplerate != 16000 or audio.channels != 1 or audio.subtype != "PCM_16":
            raise ValueError("Scored WAV must already be mono16kHz PCM16; no playback-only gain")

        def score_rows():
            for _ in range(audio.frames // 1280):
                samples = audio.read(1280, dtype="int16")
                if len(samples) != 1280:
                    break
                scores = detector.score_members(samples)
                if len(scores) == 3:
                    scores = np.r_[scores, np.float32((np.float64(scores[0]) + np.float64(scores[1])
                                                       + np.float64(scores[2])) / 3)]
                frame_scores.append(scores)
                yield scores

        clip = replay_session_scores(row, path, model_ids, detector.runtime, audio.frames, score_rows())
    return clip, np.asarray(frame_scores, dtype=np.float32).reshape(-1, len(model_ids))


def _initialize_worker(bundle, model_ids):
    global _DETECTOR, _MODEL_IDS
    _DETECTOR = WakeWordDetector(bundle)
    _MODEL_IDS = model_ids
    frontend = _DETECTOR.model.preprocessor
    sessions = list(_DETECTOR.model.models.values()) + [frontend.melspec_model, frontend.embedding_model]
    for session in sessions:
        options = session.get_session_options()
        if session.get_providers() != ["CPUExecutionProvider"] or options.intra_op_num_threads != 1 or options.inter_op_num_threads != 1:
            raise ValueError("Parallel evaluation requires the reference CPU ONNX path with one thread per session")


def _score_cpu_item(detector, model_ids, item):
    index, row, path = item
    return index, *score_session(detector, row, path, model_ids, expected_sha256=row["sha256"])


def _score_worker(item):
    return _score_cpu_item(_DETECTOR, _MODEL_IDS, item)


def score_sessions(bundle, model_ids, items, workers, detector_factory=WakeWordDetector):
    """Yield in input order with at most 2×workers submitted sessions."""
    if workers == 1:
        detector = detector_factory(bundle)
        for item in items:
            yield _score_cpu_item(detector, model_ids, item)
        return
    context = multiprocessing.get_context("spawn")
    pending = deque()
    iterator = iter(items)
    with ProcessPoolExecutor(max_workers=workers, mp_context=context,
                             initializer=_initialize_worker, initargs=(str(bundle), model_ids)) as pool:
        for _ in range(workers * 2):
            item = next(iterator, None)
            if item is None:
                break
            pending.append(pool.submit(_score_worker, item))
        while pending:
            yield pending.popleft().result()
            item = next(iterator, None)
            if item is not None:
                pending.append(pool.submit(_score_worker, item))


def _restore_gpu_dispatch(state, count, offsets):
    """Verify the optional decision record against the committed sessions."""
    if "gpu_dispatch" not in state and "gpu_dispatch_sha256" not in state:
        return None
    dispatch = state.get("gpu_dispatch")
    error = "Invalid CUDA dispatch audit in evaluation checkpoint"
    if not isinstance(dispatch, dict):
        raise ValueError(error)
    if "gpu_dispatch_sha256" in state and identity(dispatch) != state["gpu_dispatch_sha256"]:
        raise ValueError(error + " digest")
    cursor, groups = dispatch.get("previous_unrecorded_sessions"), dispatch.get("groups")
    if type(cursor) is not int or not 0 <= cursor < count or not isinstance(groups, list) or not groups:
        raise ValueError(error + " ranges")
    for row in groups:
        if not isinstance(row, dict):
            raise ValueError(error + " group")
        start, end, groups_in_row = (row.get(key) for key in ("session_start", "session_end", "group_count"))
        if (type(start) is not int or type(end) is not int or type(groups_in_row) is not int
                or start != cursor or not cursor < end <= count or not 1 <= groups_in_row <= end - start
                or any(not isinstance(row.get(key), str) or not row[key] for key in ("method", "reason"))):
            raise ValueError(error + " ranges")
        scored_start = row.get("scored_group_start", start)
        scored_end = row.get("scored_group_end", end)
        if (type(scored_start) is not int or type(scored_end) is not int
                or not 0 <= scored_start <= start or scored_end != end):
            raise ValueError(error + " scored group bounds")
        tail_keys = ("survivor_group_index", "survivor_session_index", "tail_start_frame", "tail_frame_count")
        if any(key in row for key in tail_keys):
            local, survivor, first, length = (row.get(key) for key in tail_keys)
            if (any(type(value) is not int for value in (local, survivor, first, length))
                    or groups_in_row != 1 or not scored_start <= survivor < scored_end
                    or survivor != scored_start + local or first < 0 or length < 1
                    or first + length != offsets[survivor + 1] - offsets[survivor]):
                raise ValueError(error + " surviving session bounds")
        cursor = end
    if cursor != count:
        raise ValueError(error + " committed boundary")
    return dispatch


class EvaluationJournal:
    """Disk-backed scores with hash-checked ordered checkpoints.

    CPU callers checkpoint every 32 clips by default. A caller that owns
    scoring-group boundaries can disable that interval and commit explicitly.
    Successful scores.npz keeps the existing portable format.
    """
    def __init__(self, output, binding, offsets, model_ids, resume=False, *, checkpoint_every=32):
        self.output = Path(output)
        self.work = self.output / "_evaluation_work"
        self.state_path = self.work / "checkpoint.json"
        self.journal_path = self.work / "clips.jsonl"
        self.scores_path = self.work / "frames.npy"
        self.binding = binding
        self.offsets = offsets
        self.model_ids = model_ids
        self.checkpoint_every = checkpoint_every
        self.shape = (int(offsets[-1]), len(model_ids))
        self.clips = []
        self.frame_hash = hashlib.sha256()
        self.clip_hash = hashlib.sha256()
        self.journal_bytes = 0
        self.pending_lines = []
        self.gpu_dispatch = None
        payload_bytes = self.shape[0] * self.shape[1] * 4
        if shutil.disk_usage(self.output).free < payload_bytes * 2 + 64 * 1024 ** 2:
            raise ValueError("Insufficient project disk space for evaluation score cache and publication")
        if resume:
            if not self.state_path.is_file():
                raise ValueError("No resumable evaluation checkpoint; choose a new output directory")
            try:
                state = read_json(self.state_path)
                if state.get("schema_version") != 1 or state.get("binding") != binding or state.get("shape") != list(self.shape):
                    raise ValueError("Evaluation resume inputs/model/runtime changed; choose a new output directory")
                self.scores = np.load(self.scores_path, mmap_mode="r+")
                if self.scores.dtype != np.float32 or self.scores.shape != self.shape:
                    raise ValueError("Evaluation resume score cache shape or precision changed")
                count = state["committed_sessions"]
                if not isinstance(count, int) or not 0 <= count < len(offsets):
                    raise ValueError("Invalid evaluation checkpoint session count")
                self.gpu_dispatch = _restore_gpu_dispatch(state, count, offsets)
                for start in range(0, int(offsets[count]), 65536):
                    self.frame_hash.update(self.scores[start:min(start + 65536, int(offsets[count]))].tobytes())
                if self.frame_hash.hexdigest() != state["frame_prefix_sha256"]:
                    raise ValueError("Evaluation resume score prefix changed")
                self.journal_bytes = state["journal_bytes"]
                with self.journal_path.open("r+b") as stream:
                    raw = stream.read(self.journal_bytes)
                    self.clip_hash.update(raw)
                    if self.clip_hash.hexdigest() != state["journal_prefix_sha256"]:
                        raise ValueError("Evaluation resume clip journal changed")
                    self.clips = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
                    if len(self.clips) != count:
                        raise ValueError("Evaluation resume clip journal count changed")
                    stream.truncate(self.journal_bytes)
                self.committed_sessions = count
            except BaseException:
                self.close()
                raise
        else:
            self.work.mkdir()
            self.scores = np.lib.format.open_memmap(self.scores_path, mode="w+", dtype=np.float32, shape=self.shape)
            self.journal_path.touch()
            self.commit()
        self.resumed_sessions = len(self.clips)

    def add(self, index, clip, scores):
        if index != len(self.clips) or scores.shape != (self.offsets[index + 1] - self.offsets[index], len(self.model_ids)):
            raise ValueError("Evaluation worker session order or frame count changed")
        if scores.dtype != np.float32 or not np.isfinite(scores).all():
            raise ValueError("Invalid evaluation worker score precision or values")
        self.scores[self.offsets[index]:self.offsets[index + 1]] = scores
        self.frame_hash.update(scores.tobytes())
        self.clips.append(clip)
        encoded = (json.dumps(clip, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        self.pending_lines.append(encoded)
        self.clip_hash.update(encoded)
        self.journal_bytes += len(encoded)
        if self.checkpoint_every and len(self.pending_lines) >= self.checkpoint_every:
            self.commit()

    def commit(self):
        self.scores.flush()
        with self.journal_path.open("ab") as stream:
            stream.writelines(self.pending_lines)
            stream.flush()
            os.fsync(stream.fileno())
        self.pending_lines.clear()
        checkpoint = {"schema_version": 1, "binding": self.binding, "shape": list(self.shape),
                      "committed_sessions": len(self.clips), "journal_bytes": self.journal_bytes,
                      "frame_prefix_sha256": self.frame_hash.hexdigest(),
                      "journal_prefix_sha256": self.clip_hash.hexdigest()}
        if self.gpu_dispatch is not None:
            checkpoint["gpu_dispatch"] = self.gpu_dispatch
            checkpoint["gpu_dispatch_sha256"] = identity(self.gpu_dispatch)
        write_json(self.state_path, checkpoint)
        self.committed_sessions = len(self.clips)

    def record_gpu_dispatch(self, decision):
        """Keep the selected group strategies alongside the committed prefix."""
        if self.committed_sessions == len(self.clips):
            return
        if self.gpu_dispatch is None:
            self.gpu_dispatch = {"previous_unrecorded_sessions": self.committed_sessions, "groups": []}
        groups = self.gpu_dispatch["groups"]
        if (groups and "qualification" not in decision and "qualification" not in groups[-1]
                and groups[-1]["method"] == decision["method"] and groups[-1]["reason"] == decision["reason"]
                and groups[-1]["session_end"] == self.committed_sessions
                and ("scored_group_start" in groups[-1]) == ("scored_group_start" in decision)
                and decision.get("scored_group_start", self.committed_sessions) == self.committed_sessions):
            groups[-1]["session_end"] = len(self.clips)
            groups[-1]["group_count"] += 1
            if "scored_group_end" in decision:
                groups[-1]["scored_group_end"] = decision["scored_group_end"]
        else:
            groups.append({**decision, "session_start": self.committed_sessions, "session_end": len(self.clips),
                           "group_count": 1})

    def publish_scores(self):
        if self.committed_sessions != len(self.clips):
            self.commit()
        temporary = self.work / "publishing_scores.npz"
        np.savez_compressed(temporary, scores=self.scores, offsets=np.asarray(self.offsets, dtype=np.int64),
                            model_ids=np.asarray(self.model_ids))
        os.replace(temporary, self.output / "scores.npz")

    def publish_clips(self):
        """Keep portable JSON without constructing a second huge JSON string."""
        temporary = self.work / "publishing_clips.json"
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write("[\n")
            for index, row in enumerate(self.clips):
                if index:
                    stream.write(",\n")
                encoded = json.dumps(row, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("  " + encoded.replace("\n", "\n  "))
            stream.write("\n]\n")
        os.replace(temporary, self.output / "clips.json")

    def close(self):
        if getattr(self, "scores", None) is not None:
            self.scores._mmap.close()
            self.scores = None

    def discard_completed_work(self):
        """Delete only this run's known scratch files after a completion receipt."""
        self.close()
        if not (self.output / "receipt.json").is_file():
            raise ValueError("Preserve evaluation checkpoint until a completion receipt exists")
        for path in (self.scores_path, self.journal_path, self.state_path,
                     self.work / "publishing_scores.npz", self.work / "publishing_clips.json"):
            path.unlink(missing_ok=True)
        self.work.rmdir()

"""CUDA FP32 evaluation with one score path for every audio session.

The portable bundle and its original frontend remain unchanged. A derived mel
graph prevents independent sessions from sharing the original global dB floor.
CUDA FP32 is a separately qualified backend, not bitwise CPU arithmetic.
"""
from contextlib import ExitStack, contextmanager
from copy import deepcopy
import hashlib
import os
from pathlib import Path
import sys
import threading
import time

import numpy as np
import soundfile as sf

from .common import digest
from .evaluation_backend import CUDA_SCORING_PROTOCOL
from .evaluation_workers import replay_session_scores
from .frontend import PINNED_ASSETS
from .gpu_evaluation_embedding import (EMBEDDING_TILE, MINIMUM_TIMELINE_FRAMES, identical_embeddings,
    qualify_headroom, qualify_runtime, singleton_embeddings)
from .resource_limits import available_host_bytes
from .runtime import bundle_candidates, verify_bundle
from .task_progress import activity as report_activity
from .training_context import DEFAULT_FEATURE_FRAMES, feature_frames

_RUNTIME_ENVIRONMENT_LOCK = threading.RLock()
GPU_MAX_PCM_BYTES = 512 * 1024 ** 2
_PCM_FRAME_BYTES = 1280 * 2
_HOST_PCM_RESERVE = 2 * 1024 ** 3
_STREAM_BUFFER_RESERVE = 64 * 1024 ** 2
_STREAM_BUFFER_LIMIT = 8 * 1024 ** 2
_STREAM_BUFFER_MAX_FRAMES = 32
_STREAM_BUFFER_MIN_FRAMES = 4


@contextmanager
def evaluation_runtime_environment(environment):
    """Scope managed GPU DLL/runtime settings to one evaluation consumer.

    Loaded native libraries cannot be swapped or unloaded safely; the resolver
    checks compatibility before this context is entered. Studio uses a fresh
    worker for each stage, and Python callers must do the same after importing
    a different ONNX Runtime build.
    """
    environment = dict(environment or {})
    allowed = {"KOWW_GPU_RUNTIME_PATH", "KOWW_GPU_DLL_PATHS"}
    if any(key not in allowed or not isinstance(value, str) or not value for key, value in environment.items()):
        raise ValueError("GPU runtime environment must contain only nonempty runtime and DLL paths")
    with _RUNTIME_ENVIRONMENT_LOCK:
        previous = {key: os.environ.get(key) for key in allowed | {"PATH", "PYTHONDONTWRITEBYTECODE"}}
        previous_bytecode = sys.dont_write_bytecode
        try:
            os.environ.update(environment)
            # The managed runtime inventory is immutable after installation.
            # Keep bytecode out of the verified runtime package directory.
            sys.dont_write_bytecode = True
            os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
            yield
        finally:
            sys.dont_write_bytecode = previous_bytecode
            for key, value in previous.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value


def _cuda_runtime():
    """Load only the explicitly selected GPU package in this worker process."""
    target = os.environ.get("KOWW_GPU_RUNTIME_PATH")
    if target:
        target = Path(target).resolve()
        if not (target / "onnxruntime" / "__init__.py").is_file():
            raise ValueError("KOWW_GPU_RUNTIME_PATH must contain the GPU onnxruntime package")
        existing = sys.modules.get("onnxruntime")
        if existing is not None and not Path(existing.__file__).resolve().is_relative_to(target):
            raise RuntimeError("A different ONNX Runtime is already loaded; start a separate GPU worker with its package path first")
        # A Python -m subprocess can put its working directory before
        # PYTHONPATH. Move the selected runtime ahead of that CPU installation
        # even when the runtime path was already supplied by the launcher.
        location = str(target)
        if location in sys.path:
            sys.path.remove(location)
        sys.path.insert(0, location)
    directories = []
    explicit = os.environ.get("KOWW_GPU_DLL_PATHS")
    if explicit:
        directories.extend(Path(value).resolve() for value in explicit.split(os.pathsep) if value)
    elif target:
        dependency_root = target.parent / "cuda13" / "nvidia"
        if dependency_root.is_dir():
            directories.extend(sorted({path.parent for path in dependency_root.rglob("*.dll")}))
    handles = []
    for directory in dict.fromkeys(directories):
        if not directory.is_dir():
            raise ValueError("GPU DLL directory does not exist: " + str(directory))
        if os.name == "nt":
            handles.append(os.add_dll_directory(str(directory)))
    if directories:
        os.environ["PATH"] = os.pathsep.join(map(str, directories)) + os.pathsep + os.environ.get("PATH", "")
    import onnxruntime as ort
    if target and not Path(ort.__file__).resolve().is_relative_to(target):
        raise RuntimeError("선택한 GPU용 ONNX Runtime 경로에서 라이브러리를 불러오지 못했습니다.")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("불러온 ONNX Runtime에서 CUDA 실행 공급자를 사용할 수 없습니다.")
    # CUDA's DEFAULT convolution algorithm can emit a warning at every new
    # batch shape even while the native CUDA kernel works correctly. Keep
    # errors visible and validate actual providers instead of flooding logs.
    if hasattr(ort, "set_default_logger_severity"):
        ort.set_default_logger_severity(3)
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls()
    return ort, handles


def _per_session_mel_model(path):
    """Preserve the pinned single-stream function while exposing safe batches."""
    import onnx
    from onnx import helper, numpy_helper

    original = Path(path).read_bytes()
    source_hash = hashlib.sha256(original).hexdigest()
    if source_hash != PINNED_ASSETS["melspectrogram.onnx"]:
        raise ValueError("CUDA batching requires the audited pinned mel frontend")
    model = onnx.load_model_from_string(original)
    if {entry.domain: entry.version for entry in model.opset_import} != {"": 13}:
        raise ValueError("Pinned mel graph opset changed")
    reductions = [node for node in model.graph.node if node.name == "ReduceMax_24" and node.op_type == "ReduceMax"]
    clips = [node for node in model.graph.node if node.name == "Clip_28" and node.op_type == "Clip"]
    if len(reductions) != 1 or len(clips) != 1:
        raise ValueError("Pinned mel graph dynamic-range nodes changed")
    reduction, clip = reductions[0], clips[0]
    attributes = {entry.name: helper.get_attribute_value(entry) for entry in reduction.attribute}
    if attributes != {"keepdims": 0} or len(clip.input) != 3:
        raise ValueError("Pinned mel graph dynamic-range semantics changed")
    constants = {entry.name: numpy_helper.to_array(entry) for entry in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant":
            for entry in node.attribute:
                if entry.name == "value":
                    constants[node.output[0]] = numpy_helper.to_array(entry.t)
    upper = constants.get(clip.input[2])
    if upper is None or np.asarray(upper).size != 1 or not np.isposinf(upper).all():
        raise ValueError("Replacing the mel floor requires the original positive-infinite upper bound")
    reduction.attribute[0].i = 1
    reduction.attribute.extend([helper.make_attribute("axes", [1, 2, 3])])
    clip.CopyFrom(helper.make_node("Max", list(clip.input[:2]), list(clip.output),
                                  name="KOWW_Probe_PerSessionFloor_Max"))
    onnx.checker.check_model(model)
    derived = model.SerializeToString()
    return derived, {"policy": "pinned_mel_independent_session_dynamic_range_v1",
        "source_sha256": source_hash, "derived_sha256": hashlib.sha256(derived).hexdigest(),
        "changed_nodes": ["ReduceMax_24 axes=[1,2,3], keepdims=1", "Clip_28 to broadcast Max; original upper bound +inf"],
        "source_model_modified": False, "derived_storage": "worker memory only"}


class _GpuBatchScorer:
    context_frames = DEFAULT_FEATURE_FRAMES

    def __init__(self, bundle, model_ids, stats):
        self.ort, self.dll_handles = _cuda_runtime()
        self.bundle = Path(bundle).resolve()
        manifest = verify_bundle(self.bundle)
        self.runtime = manifest["runtime"]
        self.context_frames = feature_frames(self.runtime)
        expected_ids = [row["id"] for row in bundle_candidates(manifest)]
        if list(model_ids) != expected_ids or len(manifest["members"]) != 3:
            raise ValueError("Qualified CUDA evaluation requires the original ordered three heads and their mean")
        options = self.ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        self.provider_options = {"use_tf32": "0", "cudnn_conv_algo_search": "DEFAULT",
            "gpu_mem_limit": str(2 * 1024 ** 3), "do_copy_in_default_stream": "1"}

        def session(source):
            result = self.ort.InferenceSession(source, sess_options=options,
                providers=[("CUDAExecutionProvider", self.provider_options)])
            if result.get_providers()[0] != "CUDAExecutionProvider":
                raise RuntimeError("CUDA session initialization fell back to CPU")
            if result.get_provider_options().get("CUDAExecutionProvider", {}).get("use_tf32") != "0":
                raise RuntimeError("CUDA FP32 evaluation requires TF32 to be explicitly disabled")
            result.disable_fallback()
            return result

        original_mel = next(self.bundle / entry["path"] for entry in manifest["frontend"]
                            if Path(entry["path"]).name == "melspectrogram.onnx")
        embedding_entry = next(entry for entry in manifest["frontend"] if Path(entry["path"]).name == "embedding_model.onnx")
        self.embedding_sha256 = embedding_entry.get("sha256")
        derived, lineage = _per_session_mel_model(original_mel)
        self.mel = session(derived)
        self.embedding = session(str(self.bundle / embedding_entry["path"]))
        self.heads = [session(str(self.bundle / entry["path"])) for entry in manifest["members"]]
        self.initial_features = self._initial_history()
        self.embedding_qualification = None
        stats.update({"backend": CUDA_SCORING_PROTOCOL,
            "onnxruntime_version": self.ort.__version__, "onnxruntime_module": str(Path(self.ort.__file__).resolve()),
            "providers": self.mel.get_providers(), "provider_options": self.mel.get_provider_options(),
            "mel_derivation": lineage, "bundle_manifest_sha256": digest(self.bundle / "manifest.json"),
            "initial_history": "seeded CUDA reset history copied independently into every session",
            "precision": "FP32; TF32 disabled; no AMP or model quantization"})

    def _initial_history(self):
        seed = np.random.RandomState(20260928).randint(-1000, 1000, 16000 * 4).astype(np.float32)
        mel = self.mel.run(None, {self.mel.get_inputs()[0].name: seed[None, :]})[0]
        mel = np.asarray(mel).reshape(-1, 32) / 10 + 2
        windows = np.stack([mel[start:start + 76] for start in range(0, len(mel) - 75, 8)])
        embedded = self.embedding.run(None, {self.embedding.get_inputs()[0].name: windows[:, :, :, None]})[0]
        return np.asarray(embedded).reshape(len(windows), 96)

    def score_batch(self, pcms):
        if self.context_frames != DEFAULT_FEATURE_FRAMES:
            self.last_group_dispatch = {"method": "framewise_cuda", "reason": "extended_feature_context"}
            return self._score_framewise(pcms)
        self.last_group_dispatch = {"method": "framewise_cuda", "reason": "multiple_sessions"}
        if len(pcms) == 1:
            self.last_group_dispatch["reason"] = "short_session"
        return self._score_framewise(pcms, optimize_tail=True)

    def _score_single_timeline(self, pcm, start, count, mels, features, scores, progress):
        # Consume the accumulated histories without mutating them. When a
        # preflight or later tile fails, the framewise loop resumes at start.
        if self.embedding_qualification is None:
            self.embedding_qualification = qualify_runtime(self.ort, self.embedding, self.embedding_sha256)
        reason, stack = self.embedding_qualification
        evidence = {"runtime": stack}
        if reason == "runtime_matched":
            reason, resources = qualify_headroom()
            evidence["resources"] = resources
        self.last_group_dispatch.update(reason=reason, qualification=evidence)
        if reason != "resources_matched":
            return False

        mel_name = self.mel.get_inputs()[0].name
        embedding_name = self.embedding.get_inputs()[0].name
        head_names = [head.get_inputs()[0].name for head in self.heads]

        def embed(windows):
            return np.asarray(self.embedding.run(None, {embedding_name: windows})[0])

        features = features[-16:]
        windows = np.empty((EMBEDDING_TILE, 76, 32, 1), dtype=np.float32)
        for first in range(start, count, EMBEDDING_TILE):
            stop = min(first + EMBEDDING_TILE, count)
            for slot, index in enumerate(range(first, stop)):
                end = (index + 1) * 1280
                raw = pcm[max(0, end - 1760):end][None, :].astype(np.float32)
                generated = self.mel.run(None, {mel_name: raw})[0]
                mel = np.asarray(generated).reshape(-1, 32) / 10 + 2
                mels = np.vstack((mels, mel))[-76:]
                windows[slot, :, :, 0] = mels

            tile = windows[:stop - first]
            if len(tile) == EMBEDDING_TILE:
                try:
                    embedded = embed(tile)
                except Exception as error:
                    # A larger tile can fail while one-row calls still fit.
                    self.last_group_dispatch.update(method="framewise_cuda", reason="embedding_tile_execution_failed")
                    evidence["error_type"] = type(error).__name__
                    return False
                if (embedded.dtype != np.float32 or embedded.ndim < 2 or embedded.shape[0] != EMBEDDING_TILE
                        or embedded.size != EMBEDDING_TILE * 96 or not np.isfinite(embedded).all()):
                    self.last_group_dispatch.update(method="framewise_cuda", reason="embedding_tile_invalid_output")
                    return False
                if first == start:
                    reference = singleton_embeddings(embed, tile)
                    agreed = identical_embeddings(reference, embedded)
                    evidence["first_input_tile"] = {"matched_fp32_bits": agreed,
                        "windows_sha256": hashlib.sha256(tile.tobytes()).hexdigest()}
                    if not agreed:
                        self.last_group_dispatch["reason"] = "embedding_tile_bit_mismatch"
                        return False
                    embedded = reference
            else:
                # Preserve singleton arithmetic for the unqualified tail size.
                embedded = singleton_embeddings(embed, tile)
            for index, vector in enumerate(embedded.reshape(-1, 96), start=first):
                features = np.vstack((features, vector))[-16:]
                inputs = features[None, :, :].astype(np.float32)
                members = scores[index - start, :3]
                for slot, (head, name) in enumerate(zip(self.heads, head_names, strict=True)):
                    members[slot] = head.run(None, {name: inputs})[0].reshape(-1)[0]
                if index < 5:
                    members.fill(0)
                scores[index - start, 3] = (np.float64(members[0]) + np.float64(members[1]) + np.float64(members[2])) / 3
            progress(stop - start)
        return True

    def _score_framewise(self, pcms, *, optimize_tail=False):
        frames = self.context_frames
        mels = [np.ones((76, 32)) for _ in pcms]
        features = [self.initial_features.copy() for _ in pcms]
        lengths = [len(pcm) // 1280 for pcm in pcms]
        results = [np.empty((length, 4), dtype=np.float32) for length in lengths]
        longest = max(lengths, default=0)
        survivor, tail_start = None, None
        if optimize_tail and longest:
            longest_index = lengths.index(longest)
            last_neighbor_end = max((n for index, n in enumerate(lengths) if index != longest_index), default=0)
            if longest - last_neighbor_end >= MINIMUM_TIMELINE_FRAMES:
                survivor, tail_start = longest_index, last_neighbor_end
        total_frames, completed_frames = sum(lengths), 0
        long_batch = longest >= 750
        if long_batch:
            report_activity("gpu_frames", "긴 음원 GPU 묶음 계산 중", 0, total_frames,
                            audio_seconds=0, batch_audio_seconds=total_frames * .08, batch_files=len(pcms))
        last_reported = 0

        def progress(count, text):
            nonlocal last_reported
            if long_batch and count > last_reported:
                last_reported = count
                report_activity("gpu_frames", text, count, total_frames,
                    audio_seconds=count * .08, batch_audio_seconds=total_frames * .08, batch_files=len(pcms))

        for t in range(longest):
            if t == tail_start:
                self.last_group_dispatch.update(tail_start_frame=t, tail_frame_count=longest - t,
                                                survivor_group_index=survivor)
                if self._score_single_timeline(pcms[survivor], t, longest, mels[survivor], features[survivor],
                        results[survivor][t:],
                        lambda done: progress(completed_frames + done, "긴 음원 GPU 시간 창 연산 중")):
                    reason = "qualified_single_timeline" if len(pcms) == 1 else "qualified_single_timeline_tail"
                    self.last_group_dispatch.update(method="time_batched_embedding_cuda", reason=reason)
                    return results
            end = (t + 1) * 1280
            active = [index for index, length in enumerate(lengths) if t < length]
            raw = np.stack([pcms[index][max(0, end - 1760):end] for index in active]).astype(np.float32)
            mel = self.mel.run(None, {self.mel.get_inputs()[0].name: raw})[0]
            mel = np.asarray(mel).reshape(len(active), -1, 32) / 10 + 2
            for slot, index in enumerate(active):
                # Each independent stream only feeds its latest model window.
                mels[index] = np.vstack((mels[index], mel[slot]))[-76:]
            windows = np.stack([mels[index][-76:].astype(np.float32) for index in active])[:, :, :, None]
            embedded = self.embedding.run(None, {self.embedding.get_inputs()[0].name: windows})[0]
            embedded = np.asarray(embedded).reshape(len(active), 96)
            for slot, index in enumerate(active):
                features[index] = np.vstack((features[index], embedded[slot]))[-frames:]
            if frames != DEFAULT_FEATURE_FRAMES and len(self.initial_features) + t < frames:
                values = np.zeros((len(active), len(self.heads)), dtype=np.float32)
            else:
                inputs = np.stack([features[index][-frames:].astype(np.float32) for index in active])
                values = np.column_stack([head.run(None, {head.get_inputs()[0].name: inputs})[0].reshape(-1)
                                          for head in self.heads]).astype(np.float32)
            if t < 5:
                values.fill(0)
            mean = ((values[:, 0].astype(np.float64) + values[:, 1].astype(np.float64)
                     + values[:, 2].astype(np.float64)) / 3).astype(np.float32)
            values = np.column_stack((values, mean))
            for slot, index in enumerate(active):
                results[index][t] = values[slot]
            completed_frames += len(active)
            if long_batch and (t % 32 == 31 or completed_frames == total_frames):
                progress(completed_frames, "긴 음원 GPU 묶음 계산 중")
        return results


def _fits_group(count, cached_bytes, pcm_bytes, batch_size, max_audio_bytes):
    return count < batch_size and cached_bytes + pcm_bytes <= max_audio_bytes


def gpu_scoring_group_start(offsets, start, batch_size, max_audio_bytes=GPU_MAX_PCM_BYTES):
    """Recover the uninterrupted batch boundary for a legacy partial checkpoint."""
    if start in (0, len(offsets) - 1):
        return start
    group_start = count = cached_bytes = 0
    for index in range(start + 1):
        pcm_bytes = (offsets[index + 1] - offsets[index]) * _PCM_FRAME_BYTES
        if pcm_bytes > max_audio_bytes:
            # Over-limit files always score alone, including when preceded by a cached group.
            group_start, count, cached_bytes = index, 0, 0
            continue
        if not count or not _fits_group(count, cached_bytes, pcm_bytes, batch_size, max_audio_bytes):
            group_start, count, cached_bytes = index, 0, 0
        count += 1
        cached_bytes += pcm_bytes
    return group_start


class _StreamPcm:
    """Serve GPU frame windows from a bounded decoded block of a verified WAV."""
    def __init__(self, audio, frames, *, buffer_samples=0, stats=None):
        self.audio, self.samples = audio, frames * 1280
        self.buffer_samples, self.stats = buffer_samples, stats
        self._block, self._start = None, 0

    def __len__(self):
        return self.samples

    def _read(self, start, stop):
        began = time.perf_counter()
        self.audio.seek(start)
        samples = self.audio.read(stop - start, dtype="int16")
        if len(samples) != stop - start:
            raise ValueError("GPU evaluation audio changed during streaming")
        if self.stats is not None:
            self.stats["stream_read_calls"] += 1
            self.stats["stream_read_wall_seconds"] += time.perf_counter() - began
        return samples

    def __getitem__(self, span):
        start, stop = span.start, span.stop
        if not self.buffer_samples or stop - start > self.buffer_samples:
            return self._read(start, stop)
        if self._block is None or start < self._start or stop > self._start + len(self._block):
            self._block = None
            self._start = start
            self._block = self._read(start, min(self.samples, start + self.buffer_samples))
            self._block.flags.writeable = False
        return self._block[start - self._start:stop - self._start]


def _file_identity(stat):
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def _open_stream_pcm(path, sha256, samples, *, buffer_samples=0, stats=None):
    path = Path(path)
    path_before = _file_identity(path.stat())
    with path.open("rb") as source:
        source_before = _file_identity(os.fstat(source.fileno()))
        if hashlib.file_digest(source, "sha256").hexdigest() != sha256:
            raise ValueError(f"GPU evaluation streamed input changed before scoring: {path}")
        source.seek(0)
        # Read the same opened file that was verified, even if its path is replaced.
        with sf.SoundFile(source) as audio:
            if (audio.samplerate, audio.channels, audio.subtype, audio.frames) != (16000, 1, "PCM_16", samples):
                raise ValueError(f"GPU evaluation streamed input format changed: {path}")
            yield _StreamPcm(audio, samples // 1280, buffer_samples=buffer_samples, stats=stats)
        if (_file_identity(os.fstat(source.fileno())) != source_before
                or _file_identity(path.stat()) != path_before):
            raise ValueError(f"GPU evaluation streamed input changed during scoring: {path}")


def _pcm_storage_budget(group_limit):
    available = available_host_bytes()
    # Leave space for the caller and the CUDA runtime's host allocations.
    budget = min(group_limit, GPU_MAX_PCM_BYTES, max(0, ((available or 0) - _HOST_PCM_RESERVE) // 4))
    stream_buffer_limit = min(group_limit, _STREAM_BUFFER_LIMIT,
                              max(0, ((available or 0) - _STREAM_BUFFER_RESERVE) // 4))
    return {"available_host_bytes": available, "reserved_host_bytes": _HOST_PCM_RESERVE,
            "cache_limit_bytes": budget, "stream_buffer_limit_bytes": stream_buffer_limit,
            "reason": ("host_headroom_unavailable" if available is None else
                       "host_headroom" if budget < min(group_limit, GPU_MAX_PCM_BYTES) else "group_limit")}


def score_gpu_sessions(bundle, model_ids, items, *, batch_size=128, qualification=None,
                       stats=None, max_audio_bytes=GPU_MAX_PCM_BYTES, emit_from=0, on_group_complete=None):
    """Yield ordered CUDA scores, calling the checkpoint hook after each group."""
    if type(batch_size) is not int or not 1 <= batch_size <= 128:
        raise ValueError("GPU evaluation batch_size must be an integer from 1 to 128")
    if type(max_audio_bytes) is not int or max_audio_bytes < 1:
        raise ValueError("GPU max_audio_bytes must be a positive integer")
    if not isinstance(qualification, dict) or qualification.get("user_approved_numerical_differences") is not True:
        raise ValueError("GPU evaluation requires recorded qualification and explicit approval of numerical differences")
    stats = {} if stats is None else stats
    began = time.perf_counter()
    stats.update({"qualification": deepcopy(qualification), "batch_size": batch_size,
        "max_audio_bytes": max_audio_bytes, "gpu_sessions": 0, "gpu_frames": 0,
        "gpu_streamed_sessions": 0, "gpu_batches": 0, "maximum_cached_pcm_bytes": 0,
        "maximum_stream_buffer_bytes": 0, "stream_read_calls": 0, "stream_read_wall_seconds": 0.0,
        "gpu_scoring_wall_seconds": 0.0, "pcm_read_wall_seconds": 0.0, "metric_replay_wall_seconds": 0.0})
    scorer = _GpuBatchScorer(bundle, model_ids, stats)
    pcm_storage = _pcm_storage_budget(max_audio_bytes)
    stats["pcm_storage"] = pcm_storage

    def flush(batch):
        streamed = sum(pcm is None for _, _, _, pcm, _ in batch)
        buffer_frames = min(_STREAM_BUFFER_MAX_FRAMES,
                            pcm_storage["stream_buffer_limit_bytes"] // (max(1, streamed) * _PCM_FRAME_BYTES))
        buffer_samples = buffer_frames * 1280 if buffer_frames >= _STREAM_BUFFER_MIN_FRAMES else 0
        buffered_bytes = sum(min(buffer_samples, samples // 1280 * 1280) * 2
                             for _, _, _, pcm, samples in batch if pcm is None)
        stats["maximum_stream_buffer_bytes"] = max(stats["maximum_stream_buffer_bytes"], buffered_bytes)
        with ExitStack() as stack:
            pcms = []
            for _, row, path, pcm, samples in batch:
                if pcm is None:
                    before = time.perf_counter()
                    pcm = stack.enter_context(_open_stream_pcm(path, row["sha256"], samples,
                                                              buffer_samples=buffer_samples, stats=stats))
                    stats["pcm_read_wall_seconds"] += time.perf_counter() - before
                pcms.append(pcm)
            before = time.perf_counter()
            values = scorer.score_batch(pcms)
            stats["gpu_scoring_wall_seconds"] += time.perf_counter() - before
        # All streamed inputs are checked again before publishing any group score.
        stats["gpu_streamed_sessions"] += streamed
        if len(values) != len(batch):
            raise ValueError("GPU batch returned a different number of sessions")
        stats["gpu_batches"] += 1
        decision = {**getattr(scorer, "last_group_dispatch", {
            "method": "framewise_cuda", "reason": "dispatch_unavailable"}),
            "scored_group_start": batch[0][0], "scored_group_end": batch[-1][0] + 1}
        if "survivor_group_index" in decision:
            decision["survivor_session_index"] = batch[decision["survivor_group_index"]][0]
        stats["last_group_dispatch"] = decision
        for (index, row, path, _, audio_samples), scores in zip(batch, values):
            if (scores.dtype != np.float32 or scores.shape != (audio_samples // 1280, len(model_ids))
                    or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any()):
                raise ValueError("GPU evaluation scores have invalid shape, precision or values")
            if index < emit_from:
                continue
            before = time.perf_counter()
            mean = ((scores[:, 0].astype(np.float64) + scores[:, 1].astype(np.float64)
                     + scores[:, 2].astype(np.float64)) / 3).astype(np.float32)
            if not np.array_equal(mean.view("u4"), scores[:, 3].view("u4")):
                raise ValueError("GPU ordered mean differs from reference score replay")
            # Only complete frames are scored. Call boundaries use the complete WAV duration.
            clip = replay_session_scores(row, path, model_ids, scorer.runtime, audio_samples, scores)
            stats["metric_replay_wall_seconds"] += time.perf_counter() - before
            clip["evaluation_compute"] = {"backend": "cuda_batch_fp32"}
            stats["gpu_sessions"] += 1
            stats["gpu_frames"] += len(scores)
            stats["elapsed_wall_seconds"] = time.perf_counter() - began
            yield index, clip, scores

    batch, group_bytes, cached_bytes = [], 0, 0
    previous_index = None
    try:
        for index, row, path in items:
            if type(index) is not int or previous_index is not None and index != previous_index + 1:
                raise ValueError("GPU evaluation requires contiguous ordered session indices")
            previous_index = index
            info = sf.info(path)
            if info.samplerate != 16000 or info.channels != 1 or info.subtype != "PCM_16":
                raise ValueError("GPU evaluation inputs must already be mono16kHz PCM16")
            frames = info.frames // 1280
            pcm_bytes = frames * _PCM_FRAME_BYTES
            if batch and not _fits_group(len(batch), group_bytes, pcm_bytes, batch_size, max_audio_bytes):
                yield from flush(batch)
                if on_group_complete is not None:
                    on_group_complete()
                batch, group_bytes, cached_bytes = [], 0, 0
            if pcm_bytes > max_audio_bytes:
                yield from flush([(index, row, Path(path).resolve(), None, info.frames)])
                if on_group_complete is not None:
                    on_group_complete()
                continue
            pcm = None
            if cached_bytes + pcm_bytes <= pcm_storage["cache_limit_bytes"]:
                before = time.perf_counter()
                pcm, rate = sf.read(path, frames=frames * 1280, dtype="int16")
                stats["pcm_read_wall_seconds"] += time.perf_counter() - before
                if rate != 16000 or pcm.ndim != 1 or len(pcm) != frames * 1280:
                    raise ValueError("GPU evaluation input changed during PCM caching")
                cached_bytes += pcm.nbytes
                stats["maximum_cached_pcm_bytes"] = max(stats["maximum_cached_pcm_bytes"], cached_bytes)
            batch.append((index, row, path, pcm, info.frames))
            group_bytes += pcm_bytes
        if batch:
            yield from flush(batch)
            if on_group_complete is not None:
                on_group_complete()
    finally:
        stats["elapsed_wall_seconds"] = time.perf_counter() - began

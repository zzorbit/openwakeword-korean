"""Qualification of time-batched embeddings for the CUDA evaluation scorer."""

import csv
import os
from pathlib import Path
import subprocess

import numpy as np

from .common import host_memory_headroom, read_json, windows_job_commit_headroom
from .frontend import PINNED_ASSETS
from .gpu_runtime_install import PINS, _managed_reason, _versions


EMBEDDING_TILE = 128
MINIMUM_TIMELINE_FRAMES = 750
_MIB = 1024 ** 2
_QUALIFIED_DEVICE = ("NVIDIA GeForce RTX 4090", "610.62", "8.9")
_PROVIDER_OPTIONS = {"device_id": "0", "use_tf32": "0", "cudnn_conv_algo_search": "DEFAULT",
                     "gpu_mem_limit": str(2 * 1024 ** 3), "do_copy_in_default_stream": "1", "prefer_nhwc": "0",
                     "cudnn_conv1d_pad_to_nc1d": "0", "cudnn_conv_use_max_workspace": "1",
                     "tunable_op_enable": "0", "enable_cuda_graph": "0", "has_user_compute_stream": "0",
                     "gpu_external_alloc": "0"}
_NATIVE_MODULES = ("onnxruntime_pybind11_state.pyd", "onnxruntime_providers_cuda.dll", "cublas64_13.dll",
                   "cublaslt64_13.dll", "cudnn64_9.dll", "cudart64_13.dll")


def _loaded_native_in(runtime):
    """Identify the loaded Windows libraries, including DLL search overrides."""
    import ctypes
    from ctypes.wintypes import DWORD, HMODULE, LPCWSTR, LPWSTR

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    handle_for = kernel.GetModuleHandleW
    handle_for.argtypes = [LPCWSTR]
    handle_for.restype = HMODULE
    path_for = kernel.GetModuleFileNameW
    path_for.argtypes = [HMODULE, LPWSTR, DWORD]
    path_for.restype = DWORD
    location = ctypes.create_unicode_buffer(32768)
    for name in _NATIVE_MODULES:
        handle = handle_for(name)
        if not handle or not 0 < path_for(handle, location, len(location)) < len(location):
            return False
        if not Path(location.value).resolve().is_relative_to(runtime):
            return False
    return True


def qualify_runtime(ort, embedding, embedding_sha256):
    """Check the actual worker stack against the measured embedding setup."""
    evidence = {"embedding_sha256": embedding_sha256, "onnxruntime_version": ort.__version__,
                "batch_shape": [EMBEDDING_TILE, 76, 32, 1], "reference_shape": [1, 76, 32, 1]}
    if embedding_sha256 != PINNED_ASSETS["embedding_model.onnx"]:
        return "embedding_model_unrecognized", evidence
    if _managed_reason() is not None or ort.__version__ != PINS["onnxruntime-gpu"]:
        return "onnxruntime_unrecognized", evidence
    provider = embedding.get_provider_options().get("CUDAExecutionProvider", {})
    evidence["provider_options"] = {key: provider.get(key) for key in _PROVIDER_OPTIONS}
    if embedding.get_providers()[0] != "CUDAExecutionProvider" or evidence["provider_options"] != _PROVIDER_OPTIONS:
        return "provider_options_unrecognized", evidence
    configured = os.environ.get("KOWW_GPU_RUNTIME_PATH")
    if not configured:
        return "runtime_layout_unrecognized", evidence
    try:
        runtime = Path(configured).resolve()
        receipt = read_json(runtime / "receipt.json")
        if (Path(ort.__file__).resolve() != runtime / "onnxruntime/__init__.py"
                or receipt.get("kind") != "project_isolated_cuda_runtime_v1"
                or receipt.get("state") != "completed" or receipt.get("versions") != PINS
                or _versions(runtime) != PINS or not _loaded_native_in(runtime)):
            return "runtime_layout_unrecognized", evidence
    except (AttributeError, OSError, ValueError):
        return "runtime_layout_unrecognized", evidence
    evidence["runtime_versions"] = PINS.copy()
    evidence["onnxruntime_build"] = ort.get_build_info()
    return "runtime_matched", evidence


def qualify_headroom():
    """Read current memory headroom and identify CUDA device 0 conservatively."""
    host = {**host_memory_headroom(), **windows_job_commit_headroom()}
    evidence = {"host_available_bytes": host}
    # The explicit window tile is about 1.2 MiB. Keep additional room for the
    # worker and native temporaries and leave the established provider arena cap.
    if not host or min(host.values()) < 64 * _MIB:
        return "host_memory_headroom", evidence
    try:
        result = subprocess.run(["nvidia-smi", "--query-gpu=uuid,name,driver_version,memory.free,compute_cap",
            "--format=csv,noheader,nounits"], capture_output=True, encoding="utf-8", errors="replace", timeout=3,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=True)
        [(gpu_uuid, name, driver, free_mib, capability)] = csv.reader(result.stdout.splitlines(), skipinitialspace=True)
        available = int(free_mib) * _MIB
    except (OSError, ValueError, subprocess.SubprocessError):
        return "cuda_device_unrecognized", evidence
    evidence.update(gpu=name, driver_version=driver, compute_capability=capability, available_vram_bytes=available)
    if ((name, driver, capability) != _QUALIFIED_DEVICE
            or os.environ.get("CUDA_VISIBLE_DEVICES") not in (None, "0", gpu_uuid)):
        return "cuda_device_unrecognized", evidence
    if available < 512 * _MIB:
        return "vram_headroom", evidence
    return "resources_matched", evidence


def singleton_embeddings(run, windows):
    return np.concatenate([run(window[None, :]) for window in windows], axis=0)


def identical_embeddings(reference, actual):
    return (reference.dtype == actual.dtype == np.float32 and reference.shape == actual.shape
            and np.isfinite(reference).all() and np.array_equal(reference.view("u4"), actual.view("u4")))

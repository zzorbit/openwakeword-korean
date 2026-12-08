"""Optional, project-owned CUDA runtime; never replace the base CPU wheel.

The managed payload is qualified on Windows x64 / CPython 3.12. Other systems
can use a separately supplied CUDA provider; this installer does not guess their
native dependencies. Native validation runs in a fresh subprocess, so an already
imported CPU onnxruntime in the caller stays intact.
"""
import base64
from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata
import importlib.util
import json
import marshal
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import sysconfig
from types import CodeType
import uuid

from .common import now, read_json, write_json
from .storage import storage_environment, storage_paths


PINS = {"onnxruntime-gpu": "1.31.0", "nvidia-cublas": "13.8.0.4",
        "nvidia-cuda-runtime": "13.4.92", "nvidia-cudnn-cu13": "9.27.0.42"}
RUNTIME_NAME = "onnxruntime_1_31_cuda13"
# Measured unpacked qualified Windows payload: ORT 242,971,855 + NVIDIA
# 1,186,284,164 bytes. One additional payload covers sequential pip temporary
# work or Windows publication copying; free space is rechecked before copying.
# This is not a claim about every pip version's cache/temporary peak.
REFERENCE_PAYLOAD_BYTES = 1429256019
MINIMUM_FREE_BYTES = REFERENCE_PAYLOAD_BYTES * 2
_FILE_BUFFER_BYTES = 256 * 1024
_REQUIRED_NATIVE = {"onnxruntime_pybind11_state.pyd", "onnxruntime_providers_cuda.dll",
                    "cublas64_13.dll", "cublaslt64_13.dll", "cudart64_13.dll", "cudnn64_9.dll"}
_PROBE = r'''
import base64, json, os, sys
sys.path.insert(0, sys.argv[1])
paths = [p for p in sys.argv[2].split(os.pathsep) if p]
handles = [os.add_dll_directory(p) for p in paths] if os.name == 'nt' else []
os.environ['PATH'] = os.pathsep.join(paths) + os.pathsep + os.environ.get('PATH', '')
if 'onnxruntime' in sys.modules:
    raise RuntimeError('CPU onnxruntime was imported before the isolated runtime')
import numpy as np
import onnxruntime as ort
if ort.__version__ != '1.31.0':
    raise RuntimeError('Unexpected isolated ONNX Runtime version')
ort.preload_dlls(cuda=False, cudnn=False, msvc=True)
options = ort.SessionOptions()
options.intra_op_num_threads = 1
options.inter_op_num_threads = 1
options.log_severity_level = 3
options.add_session_config_entry('session.disable_cpu_ep_fallback', '1')
model = base64.b64decode('CAg68gEKEgoBeAoBdxICbW0iBk1hdE11bAobCgVpbWFnZQoGa2VybmVsEgRjb252IgRDb252EhxxdWFsaWZpZWRfY3VkYV9ydW50aW1lX3Byb2JlKhsIAggCEAEiEAAAgD8AAIA/AACAPwAAgD9CAXcqGAgBCAEIAQgBEAEiBAAAgD9CBmtlcm5lbFoTCgF4Eg4KDAgBEggKAggCCgIIAlofCgVpbWFnZRIWChQIARIQCgIIAQoCCAEKAggDCgIIA2IUCgJtbRIOCgwIARIICgIIAgoCCAJiHgoEY29udhIWChQIARIQCgIIAQoCCAEKAggDCgIIA0IECgAQDQ==')
session = ort.InferenceSession(model, sess_options=options,
    providers=[('CUDAExecutionProvider', {'use_tf32': '0', 'cudnn_conv_algo_search': 'DEFAULT'})])
if session.get_providers()[0] != 'CUDAExecutionProvider':
    raise RuntimeError('Isolated CUDA probe fell back to CPU')
result = session.run(None, {'x': np.ones((2,2), np.float32), 'image': np.ones((1,1,3,3), np.float32)})
if not (np.array_equal(result[0], np.full((2,2), 2, np.float32)) and np.array_equal(result[1], np.ones((1,1,3,3), np.float32))):
    raise RuntimeError('Isolated CUDA MatMul/Conv probe produced unexpected output')
print(json.dumps({'version': ort.__version__, 'module': ort.__file__, 'providers': session.get_providers(),
    'cuda_session_validated': True, 'cpu_fallback_disabled': True, 'operators': ['MatMul','Conv']}), flush=True)
'''


def _managed_reason():
    if sys.platform != "win32":
        return "Managed CUDA 13 libraries are qualified on Windows x64 only; use an existing, separately installed CUDA provider on this platform."
    if platform.machine().lower() not in ("amd64", "x86_64") or sys.version_info[:2] != (3, 12):
        return "The managed CUDA 13 payload is qualified for CPython 3.12 on Windows x64; configure a separate compatible CUDA runtime for this interpreter."
    return None


def _target(project_root):
    root = Path(project_root).resolve()
    if any(part.lower() in (".codex", ".git") for part in root.parts):
        raise ValueError("GPU runtime storage must stay in the selected project/cache")
    target = storage_paths(root)["root"] / "gpu_runtime" / RUNTIME_NAME
    if any(part.lower() == ".git" for part in target.parts):
        raise ValueError("GPU runtime storage must not be inside Git metadata")
    for name in ("purelib", "platlib"):
        library = sysconfig.get_paths().get(name)
        if library and target.is_relative_to(Path(library).resolve()):
            raise ValueError("GPU runtime must use a separate project cache, not Python site-packages")
    return target


def _versions(target):
    return {dist.metadata["Name"].lower().replace("_", "-"): dist.version
            for dist in importlib.metadata.distributions(path=[str(target)]) if dist.metadata.get("Name")}


def _dll_paths(target):
    return sorted({str(path.parent.resolve()) for path in (target / "nvidia").rglob("*.dll")})


def _validate_layout(target):
    versions = _versions(target)
    if versions != PINS:
        raise ValueError("The isolated GPU runtime package versions differ or contain a CPU-wheel collision")
    if not (target / "onnxruntime/__init__.py").is_file():
        raise ValueError("The isolated GPU runtime package is missing")
    native = {path.name.lower() for path in target.rglob("*") if path.is_file() and path.suffix.lower() in (".dll", ".pyd")}
    if not _REQUIRED_NATIVE <= native:
        raise ValueError("The isolated GPU runtime is missing required CUDA/cuDNN/provider libraries")
    return versions


def _environment(target):
    return {"KOWW_GPU_RUNTIME_PATH": str(target.resolve()), "KOWW_GPU_DLL_PATHS": os.pathsep.join(_dll_paths(target))}


def gpu_runtime_environment(project_root):
    """Locate a completed managed runtime without importing native modules.

    This is a locator, not a certification of the GPU or current native bytes;
    setup verifies recorded hashes and the resolver probes actual CUDA sessions.
    """
    if _managed_reason() is not None:
        return {}
    target = _target(project_root)
    receipt = target / "receipt.json"
    if not receipt.is_file():
        return {}
    try:
        record = read_json(receipt)
    except (OSError, ValueError):
        return {}
    if not isinstance(record, dict):
        return {}
    if record.get("kind") != "project_isolated_cuda_runtime_v1" or record.get("state") != "completed" or record.get("versions") != PINS:
        return {}
    return _environment(target) if (target / "onnxruntime/__init__.py").is_file() else {}


@contextmanager
def _install_lock(path):
    """OS releases this lock after a crash; no stale PID lock to steal."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.seek(0, 2) == 0:
            handle.write(b"0"); handle.flush()
        handle.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _probe_runtime(target, environment):
    command = [sys.executable, "-I", "-B", "-c", _PROBE, str(target), environment["KOWW_GPU_DLL_PATHS"]]
    try:
        result = subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8", timeout=120,
            env=dict(os.environ, **environment))
    except subprocess.CalledProcessError as error:
        detail = ((error.stderr or "") + "\n" + (error.stdout or "")).strip()[-8000:]
        raise ValueError("The separate GPU runtime failed its CUDA session probe: " + detail) from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("The separate GPU runtime CUDA session probe exceeded 120 seconds") from error
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    probe = json.loads(lines[-1]) if lines else {}
    module = Path(probe.get("module", "")).resolve()
    if (probe.get("version") != PINS["onnxruntime-gpu"] or probe.get("cuda_session_validated") is not True
            or probe.get("cpu_fallback_disabled") is not True or probe.get("providers", [])[:1] != ["CUDAExecutionProvider"]
            or not module.is_relative_to((target / "onnxruntime").resolve())):
        raise ValueError("The separate GPU runtime did not pass its CUDA session probe")
    return probe


def _file_buffer():
    return memoryview(bytearray(_FILE_BUFFER_BYTES))


def _file_digest(path, buffer):
    checksum = hashlib.sha256()
    with path.open("rb", buffering=0) as stream:
        while size := stream.readinto(buffer):
            checksum.update(buffer[:size])
    return checksum.hexdigest()


def _copy_payload_file(source, destination, buffer):
    with source.open("rb", buffering=0) as stream, destination.open("xb") as output:
        while size := stream.readinto(buffer):
            output.write(buffer[:size])


def _payload_files(root):
    """Inventory only ordinary files without traversing Windows reparse points."""
    pending = [root]
    files = {}
    while pending:
        path = pending.pop()
        info = path.lstat()
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError("GPU runtime staging contains a linked path")
        if stat.S_ISDIR(info.st_mode):
            pending.extend(path.iterdir())
        elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and path != root:
            files[path.relative_to(root).as_posix()] = (path, info.st_size)
        else:
            raise ValueError("GPU runtime staging contains an unexpected file type")
    return files


def _artifacts(target):
    buffer = _file_buffer()
    return [{"path": relative, "sha256": _file_digest(path, buffer), "bytes": size}
            for relative, (path, size) in sorted(_payload_files(target).items()) if relative != "receipt.json"]


def _staging_candidates(target, kind):
    prefix = target.name + f".{kind}_"
    return sorted(path for path in target.parent.glob(prefix + "*")
                  if re.fullmatch(r"[0-9a-f]{32}", path.name[len(prefix):]))


def _verified_staging_artifacts(staging):
    """Recover only complete pinned wheels with their original pip inventories."""
    files = _payload_files(staging)
    _validate_layout(staging)
    expected = {}
    for name, version in PINS.items():
        record = f"{name.replace('-', '_')}-{version}.dist-info/RECORD"
        with (staging / record).open(encoding="utf-8", newline="") as stream:
            for relative, checksum, size in csv.reader(stream, strict=True):
                # pip --target moves wheel scripts from its install scheme
                # into the staging root without rewriting their RECORD path.
                if name == "onnxruntime-gpu" and relative == "../../bin/onnxruntime_test.exe":
                    relative = "bin/onnxruntime_test.exe"
                if relative not in files or relative in expected:
                    raise ValueError("GPU runtime staging has an inconsistent wheel inventory")
                if relative == record and not checksum and not size:
                    expected[relative] = None
                elif not checksum.startswith("sha256=") or int(size) != files[relative][1]:
                    raise ValueError("GPU runtime staging has an invalid wheel record")
                else:
                    expected[relative] = checksum.removeprefix("sha256=")
    if expected.keys() != files.keys():
        raise ValueError("GPU runtime staging has files outside the pinned wheel inventories")
    buffer = _file_buffer()
    artifacts = []
    for relative, (path, size) in sorted(files.items()):
        checksum = _file_digest(path, buffer)
        wheel_checksum = base64.urlsafe_b64encode(bytes.fromhex(checksum)).decode("ascii").rstrip("=")
        if expected[relative] is not None and expected[relative] != wheel_checksum:
            raise ValueError("GPU runtime staging differs from the wheel record")
        artifacts.append({"path": relative, "sha256": checksum, "bytes": size})
    return artifacts


def _recover_staging(target):
    for candidate in _staging_candidates(target, "installing"):
        try:
            return candidate, _verified_staging_artifacts(candidate)
        except (OSError, ValueError, csv.Error):
            # Preserve invalid or interrupted pip installs for diagnosis.
            continue
    return None, None


def _recover_publication(target, expected, buffer):
    for candidate in _staging_candidates(target, "publishing"):
        try:
            files = _payload_files(candidate)
            if files and files.keys() <= expected.keys() and all(
                size == expected[relative]["bytes"] and _file_digest(path, buffer) == expected[relative]["sha256"]
                for relative, (path, size) in files.items()
            ):
                return candidate, files.keys()
        except (OSError, ValueError):
            continue
    return None, set()


def _publication_copy(incoming, target, artifacts, *, resume=False):
    """Fresh Windows files inherit the project cache ACL, not pip's Temp ACL.

    pip can move private temporary directories into --target. Renaming that
    tree again retains their access rules, including an elevated-only owner.
    Copy content into freshly created siblings without copying file metadata.
    """
    expected = {}
    for entry in artifacts:
        relative = Path(entry["path"])
        if relative.is_absolute() or relative.drive or ".." in relative.parts:
            raise ValueError("GPU runtime publication has an unsafe payload path")
        expected[relative.as_posix()] = entry
    buffer = _file_buffer()
    publication, present = _recover_publication(target, expected, buffer) if resume else (None, set())
    missing = [name for name in expected if name not in present]
    required = sum(expected[name]["bytes"] for name in missing)
    if shutil.disk_usage(target.parent).free < required:
        raise ValueError("Insufficient project-cache space for the verified GPU publication copy; the installation was preserved")
    if publication is None:
        publication = target.with_name(target.name + ".publishing_" + uuid.uuid4().hex)
        publication.mkdir(exist_ok=False)
    for relative in missing:
        entry = expected[relative]
        source, destination = incoming / relative, publication / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        _copy_payload_file(source, destination, buffer)
        if destination.stat().st_size != entry["bytes"] or _file_digest(destination, buffer) != entry["sha256"]:
            raise ValueError("GPU runtime publication copy differs from its verified installation; both copies were preserved")
    if _payload_files(publication).keys() != expected.keys():
        raise ValueError("GPU runtime publication inventory differs; both copies were preserved")
    return publication


def _remove_new_staging(incoming, target):
    """Best-effort cleanup of this successful install's own temporary copy."""
    expected_parent = target.parent.resolve()
    if (incoming.parent.resolve() != expected_parent
            or incoming.resolve() != expected_parent / incoming.name
            or not incoming.name.startswith(target.name + ".installing_")
            or incoming.is_symlink() or getattr(incoming, "is_junction", lambda: False)()):
        raise ValueError("GPU staging cleanup target is outside this installation")
    shutil.rmtree(incoming)


def _source_code(code):
    # Moving the staged package changes filenames, not executable bytecode.
    return code.replace(co_filename="", co_consts=tuple(_source_code(value) if isinstance(value, CodeType) else value
                                                        for value in code.co_consts))


def _generated_bytecode(target, relative, recorded_files):
    """Allow only a standard import cache matching an already bound source."""
    path = target / relative
    if path.parent.name != "__pycache__" or path.suffix != ".pyc":
        return False
    try:
        source = Path(importlib.util.source_from_cache(str(path)))
        if source.relative_to(target).as_posix() not in recorded_files:
            return False
        candidates = {Path(importlib.util.cache_from_source(str(source), optimization=level)): level
                      for level in ("", "1", "2")}
        if path not in candidates:
            return False
        data = path.read_bytes()
        if data[:4] != importlib.util.MAGIC_NUMBER or int.from_bytes(data[4:8], "little") not in (0, 1, 3):
            return False
        code = marshal.loads(data[16:])
        expected = compile(source.read_bytes(), str(source), "exec", dont_inherit=True,
                           optimize=int(candidates[path] or "0"))
        return isinstance(code, CodeType) and _source_code(code) == _source_code(expected)
    except (OSError, ValueError, EOFError, TypeError, SyntaxError):
        return False


def _verify_receipt(target):
    try:
        receipt = read_json(target / "receipt.json")
    except (OSError, ValueError) as error:
        raise ValueError("Existing isolated GPU runtime has no readable receipt; it was preserved") from error
    if not isinstance(receipt, dict):
        raise ValueError("Existing isolated GPU runtime has an invalid receipt; it was preserved")
    if receipt.get("kind") != "project_isolated_cuda_runtime_v1" or receipt.get("state") != "completed" or receipt.get("versions") != PINS:
        raise ValueError("Existing isolated GPU runtime is unverified; it was preserved")
    if _validate_layout(target) != PINS:
        raise ValueError("Existing isolated GPU runtime metadata changed; it was preserved")
    artifacts = receipt.get("artifacts")
    if (not isinstance(artifacts, list) or not artifacts or any(not isinstance(entry, dict) or not isinstance(entry.get("path"), str)
            or not isinstance(entry.get("bytes"), int) or not isinstance(entry.get("sha256"), str) for entry in artifacts)
            or len({entry["path"] for entry in artifacts}) != len(artifacts)):
        raise ValueError("Existing GPU runtime has no complete integrity receipt")
    actual_files = {path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file() and path != target / "receipt.json"}
    recorded_files = {entry["path"] for entry in artifacts}
    if not recorded_files <= actual_files:
        raise ValueError("Existing isolated GPU runtime inventory changed; it was preserved")
    buffer = _file_buffer()
    for entry in artifacts:
        path = (target / entry["path"]).resolve()
        if not path.is_relative_to(target.resolve()) or not path.is_file() or path.stat().st_size != entry["bytes"] or _file_digest(path, buffer) != entry["sha256"]:
            raise ValueError("Existing isolated GPU runtime bytes changed; it was preserved")
    if any(not _generated_bytecode(target, relative, recorded_files) for relative in actual_files - recorded_files):
        raise ValueError("Existing isolated GPU runtime has unverified extra files; it was preserved")
    return receipt


def setup_gpu_runtime(project_root):
    """Install only into a fresh project-cache target; leave CPU ORT untouched.

    Failed staging directories remain for diagnosis. The successful canonical
    target is never overwritten, including when its verification fails.
    """
    root = Path(project_root).resolve()
    target = _target(root)
    reason = _managed_reason()
    if reason:
        return {"state": "unsupported", "path": str(target), "managed": False, "reason": reason,
                "scope": "Existing CUDA provider environments remain supported by the runtime resolver; no packages were installed."}
    if sys.prefix == sys.base_prefix:
        raise ValueError("GPU runtime automatic setup requires the library's virtual environment")
    target.parent.mkdir(parents=True, exist_ok=True)
    with _install_lock(target.parent / (RUNTIME_NAME + ".install.lock")), storage_environment(root):
        if target.exists():
            receipt = _verify_receipt(target)
            probe = _probe_runtime(target, _environment(target))
            return {**receipt, "reused": True, "current_probe": probe}
        staging, artifacts = _recover_staging(target) if sys.platform == "win32" else (None, None)
        recovered = staging is not None
        commands = []
        if recovered:
            print("검증한 GPU 실행 환경의 이전 임시 설치를 이어서 마무리합니다.", flush=True)
        else:
            free = shutil.disk_usage(target.parent).free
            if free < MINIMUM_FREE_BYTES:
                raise ValueError(f"Insufficient selected-cache space for isolated GPU runtime setup: {free} free, {MINIMUM_FREE_BYTES} bytes required by the measured payload plus pip temporary allowance")
            staging = target.with_name(target.name + ".installing_" + uuid.uuid4().hex)
            staging.mkdir(exist_ok=False)
            command = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input",
                       "--only-binary=:all:", "--no-deps", "--no-compile", "--target", str(staging),
                       "--index-url", "https://pypi.org/simple", *[name + "==" + version for name, version in PINS.items()]]
            print("별도 GPU 실행 환경을 프로젝트 캐시에 설치합니다. 기본 CPU onnxruntime은 유지합니다.", flush=True)
            subprocess.run(command, cwd=str(root), check=True)
            commands.append(command)
        versions = dict(PINS) if recovered else _validate_layout(staging)
        probe = _probe_runtime(staging, _environment(staging))
        if artifacts is None:
            artifacts = _artifacts(staging)
        incoming = staging
        if sys.platform == "win32":
            staging = _publication_copy(incoming, target, artifacts, resume=recovered)
        # Staging can work while publication changes the effective path or
        # access. A completed receipt must describe a successful final-path
        # probe, not only the temporary installation directory.
        receipt = {"kind": "project_isolated_cuda_runtime_v1", "state": "publishing", "created_at": now(),
                   "path": str(target), "versions": versions, "commands": commands, "reused": False,
            "platform": "win_amd64_cp312", "cuda_session_probe": probe, "artifacts": artifacts,
            "publication_policy": "fresh_files_inherit_project_cache_acl" if incoming != staging else "atomic_staging_rename",
            "probe_path_scope": "Staging has passed its session probe; the published path still requires validation before completion.",
            "storage_reference_installed_bytes": REFERENCE_PAYLOAD_BYTES, "setup_minimum_free_bytes": MINIMUM_FREE_BYTES,
            "scope": "Separate project/cache native payload; no base Python package, parent sys.path or machine-wide environment changed. CUDA MatMul/Conv probe is not a full model-performance qualification.",
            "native_payload_scope": "Pinned libraries from the qualified precompiled CUDA path; optional NVRTC runtime compilation libraries are not installed. Unsupported native configurations fail the actual session probe."}
        write_json(staging / "receipt.json", receipt)
        if target.exists():
            raise RuntimeError("GPU target appeared during setup; both targets were preserved")
        staging.rename(target)
        try:
            _validate_layout(target)
            published_probe = _probe_runtime(target, _environment(target))
        except (OSError, ValueError, RuntimeError) as error:
            raise RuntimeError("Published GPU runtime validation failed at " + str(target)
                               + "; the incomplete payload was preserved: " + str(error)) from error
        receipt.update(state="completed", cuda_session_probe=published_probe,
                       staging_cuda_session_probe=probe,
                       probe_path_scope="CUDA session verified at the final published path; artifact hashes bind the same staged payload.")
        if incoming != staging and not recovered:
            try:
                _remove_new_staging(incoming, target)
            except (OSError, ValueError) as error:
                receipt["staging_cleanup_warning"] = str(error)
                print("GPU 환경 설치는 완료됐지만 이번 임시 설치 폴더를 정리하지 못했습니다: " + str(incoming), flush=True)
        write_json(target / "receipt.json", receipt)
        return receipt

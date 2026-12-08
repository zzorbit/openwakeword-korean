"""Hash-bound artifacts, atomic publication, and single-writer ownership."""
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


def host_memory_headroom():
    """Report current physical memory and, on Windows, additional commit."""
    if os.name == "nt":
        import ctypes
        from ctypes.wintypes import DWORD

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("length", DWORD), ("load", DWORD)] + [
                (name, ctypes.c_uint64) for name in ("physical_total", "physical_available", "commit_total",
                    "commit_available", "virtual_total", "virtual_available", "virtual_extended_available")
            ]

        state = MemoryStatus(length=ctypes.sizeof(MemoryStatus))
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)):
            return {"available_ram": state.physical_available, "windows_host_commit": state.commit_available}
    elif hasattr(os, "sysconf"):
        try:
            return {"available_ram": int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))}
        except (OSError, ValueError):
            pass
    return {}


def windows_job_commit_headroom():
    """Bound additional commit by the usage peaks in the immediate Windows Job."""
    if os.name != "nt":
        return {}
    import ctypes
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    size_t = ctypes.c_size_t

    class BasicLimits(ctypes.Structure):
        _fields_ = [("process_time", ctypes.c_int64), ("job_time", ctypes.c_int64), ("flags", DWORD),
                    ("working_set_min", size_t), ("working_set_max", size_t), ("active_processes", DWORD),
                    ("affinity", size_t), ("priority_class", DWORD), ("scheduling_class", DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("basic", BasicLimits), ("io_counters", ctypes.c_uint64 * 6),
                    ("process_limit", size_t), ("job_limit", size_t),
                    ("process_peak", size_t), ("job_peak", size_t)]

    query = ctypes.windll.kernel32.QueryInformationJobObject
    query.argtypes = [HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD, ctypes.POINTER(DWORD)]
    query.restype = BOOL
    limits = ExtendedLimits()
    if not query(None, 9, ctypes.byref(limits), ctypes.sizeof(limits), None):
        return {}
    headroom = {}
    # A process can be subject to either limit or both. The peaks may be higher
    # than current use, so the resulting cache budget is deliberately conservative.
    if limits.basic.flags & 0x200:  # JOB_OBJECT_LIMIT_JOB_MEMORY
        headroom["windows_job_commit"] = max(0, limits.job_limit - limits.job_peak)
    if limits.basic.flags & 0x100:  # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        headroom["windows_process_commit"] = max(0, limits.process_limit - limits.process_peak)
    return headroom


def _retry_windows_sharing(operation, *, read_access=False):
    """Bound brief Windows file-access races without masking persistent errors."""
    for attempt in range(8):
        try:
            return operation()
        except OSError as error:
            # CPython file reads can report a Windows sharing race as EACCES
            # without winerror. Permanent denial still fails after the bound.
            transient = (getattr(error, "winerror", None) in (5, 32, 33)
                         or read_access and os.name == "nt" and isinstance(error, PermissionError)
                         and error.errno == errno.EACCES)
            if not transient or attempt == 7:
                raise
            time.sleep(min(0.01 * 2**attempt, 0.25))


def read_json(path):
    text = _retry_windows_sharing(lambda: Path(path).read_text(encoding="utf-8-sig"), read_access=True)
    return json.loads(text)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    # Windows readers/scanners can briefly deny replacement of an open file.
    # Retry the same atomic publish; never truncate the destination or relax
    # non-sharing failures. A final failure preserves both files for recovery.
    _retry_windows_sharing(lambda: os.replace(temp, path))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                  separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def iter_rows(path, *, on_bytes=None):
    """Stream JSONL, optionally reporting byte lengths after rows are consumed."""
    path = Path(path)
    if not path.exists():
        return
    if on_bytes is None:
        with path.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
        return
    with path.open(encoding="utf-8", newline="") as stream:
        done = 0
        for number, raw in enumerate(stream, 1):
            done += len(raw.encode("utf-8"))
            line = raw.removeprefix("\ufeff") if number == 1 else raw
            if line.strip():
                yield json.loads(line)
            if number % 256 == 0:
                on_bytes(done)
        on_bytes(done)


def read_rows(path):
    return list(iter_rows(path))


def write_immutable_rows(path, rows, *, replace_empty=False, exact_bytes=False):
    """Stream JSONL, preserving existing row bytes and caller newline rules.

    Ordinary manifests compare universal-newline text as before. FMA uses LF
    and exact bytes. Callers own concurrent access and may replace an empty
    placeholder only when their existing contract explicitly permits it.
    """
    path = Path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n" if exact_bytes else None) as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        if path.exists() and not (replace_empty and path.stat().st_size == 0):
            options = {} if exact_bytes else {"encoding": "utf-8"}
            with path.open("rb" if exact_bytes else "r", **options) as existing, temporary.open(
                    "rb" if exact_bytes else "r", **options) as candidate:
                while True:
                    block = existing.read(1024**2)
                    if block != candidate.read(1024**2):
                        raise FileExistsError("Existing immutable rows differ")
                    if not block:
                        return
        _retry_windows_sharing(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)


def append_row(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def resolved(root, path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (Path(root) / p).resolve()


def bound_file(root, entry):
    path = resolved(root, entry["path"])
    if not path.is_file() or digest(path) != entry["sha256"]:
        raise ValueError(f"Missing or changed bound file: {path}")
    return path


def snapshot_json(root, value, prefix):
    """Keep reusable admission evidence independent of mutable UI summaries."""
    root = Path(root).resolve()
    path = root / "review" / "evidence" / f"{prefix}_{identity(value)}.json"
    if path.exists():
        if read_json(path) != value:
            raise ValueError("Immutable evidence snapshot changed")
    else:
        write_json(path, value)
    return {"path": path.relative_to(root).as_posix(), "sha256": digest(path)}


def require_final_lock(project):
    """Check the actual frozen configuration before opening Final generation."""
    project = Path(project).resolve()
    path = project.parent / "final_lock.json"
    if not path.is_file():
        raise ValueError("Final stays locked/reserved until model/runtime freeze")
    lock = read_json(path)
    if lock.get("project_config_sha256") != digest(project):
        raise ValueError("Final project configuration changed after freeze")
    bundle = resolved(project.parent, lock["bundle"])
    if digest(bundle / "manifest.json") != lock["bundle_manifest_sha256"]:
        raise ValueError("Final bundle changed after freeze")
    from .runtime import verify_bundle, deployment_candidate
    package = verify_bundle(bundle)
    if lock.get("runtime", package["runtime"]) != package["runtime"]:
        raise ValueError("Final runtime changed after freeze")
    if lock.get("selected_candidate", deployment_candidate(package)) != deployment_candidate(package):
        raise ValueError("Final deployed candidate changed after freeze")
    for name, entry in lock.get("input_bindings", {}).items():
        try:
            bound_file(project.parent, entry)
        except ValueError as exc:
            raise ValueError(f"Frozen Train/common/Final input changed after freeze: {name}") from exc
    return lock


@contextmanager
def writer_lock(directory):
    """Release the lock on normal exit or exception; a killed process leaves owner evidence."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".writer.lock"
    try:
        with path.open("x", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "started_at": now()}, f)
    except FileExistsError:
        raise RuntimeError(f"Writer lock exists: {path}. Check its actual PID before recovery.")
    try:
        yield
    finally:
        path.unlink(missing_ok=True)

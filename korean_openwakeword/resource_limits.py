"""Discover resource ceilings for CUDA work and its host-side preparation."""

import os
from pathlib import Path

from .common import host_memory_headroom, windows_job_commit_headroom


def _windows_cpu_limits():
    import ctypes
    from ctypes.wintypes import BOOL, DWORD, HANDLE

    kernel = ctypes.windll.kernel32
    get_process = kernel.GetCurrentProcess
    get_process.restype = HANDLE
    get_affinity = kernel.GetProcessAffinityMask
    mask_type = ctypes.c_size_t
    get_affinity.argtypes = [HANDLE, ctypes.POINTER(mask_type), ctypes.POINTER(mask_type)]
    get_affinity.restype = BOOL
    process, system = mask_type(), mask_type()
    limits = []
    if get_affinity(get_process(), ctypes.byref(process), ctypes.byref(system)) and process.value:
        limits.append(process.value.bit_count())

    class CpuRate(ctypes.Structure):
        _fields_ = [("flags", DWORD), ("rate", DWORD)]

    query = kernel.QueryInformationJobObject
    query.argtypes = [HANDLE, ctypes.c_int, ctypes.c_void_p, DWORD, ctypes.POINTER(DWORD)]
    query.restype = BOOL
    rate = CpuRate()
    if query(None, 15, ctypes.byref(rate), ctypes.sizeof(rate), None) and rate.flags & 1:
        if rate.flags & 4:  # JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
            limits.append((os.cpu_count() or 1) * rate.rate // 10_000)
        elif rate.flags & 16:  # JOB_OBJECT_CPU_RATE_CONTROL_MIN_MAX_RATE
            limits.append((os.cpu_count() or 1) * (rate.rate >> 16) // 10_000)
    return limits


def _linux_cgroups():
    """Yield the visible v2 cgroup and its ancestors inside the cgroup mount."""
    try:
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
        path = next(Path(line.split(":", 2)[2]) for line in Path("/proc/self/cgroup").read_text().splitlines()
                    if line.startswith("0::"))
    except (OSError, StopIteration):
        return
    for record in mounts:
        mount, separator, fs = record.partition(" - ")
        if not separator or not fs.startswith("cgroup2 "):
            continue
        root, location = (Path(field.replace(r"\040", " ")) for field in mount.split()[3:5])
        if ".." in path.parts:
            continue
        if path.is_relative_to(root):
            directory = location / path.relative_to(root)
        elif path == Path("/"):
            directory = location
        else:
            continue
        yield directory
        yield from (parent for parent in directory.parents if parent.is_relative_to(location))


def _cgroup_values(directory, filename, fields):
    try:
        tokens = (directory / filename).read_text().split()
        return [int(token) for token in tokens] if len(tokens) == fields else ()
    except (OSError, ValueError):
        return ()


def available_cpu_count():
    """Return the smallest observable allocation, including affinity and quota."""
    detect = getattr(os, "process_cpu_count", os.cpu_count)
    limits = [detect() or 1]
    if os.name == "nt":
        limits.extend(_windows_cpu_limits())
    elif hasattr(os, "sched_getaffinity"):
        try:
            limits.append(len(os.sched_getaffinity(0)))
        except OSError:
            pass
        for directory in _linux_cgroups():
            quota = _cgroup_values(directory, "cpu.max", 2)
            if quota and quota[1] > 0:
                limits.append(quota[0] // quota[1])
    return max(1, min(limits))


def available_host_bytes():
    """Smallest observed physical or commit headroom, including container limits."""
    limits = {**host_memory_headroom(), **windows_job_commit_headroom()}
    remaining = list(limits.values())
    if os.name != "nt":
        for directory in _linux_cgroups():
            maximum = _cgroup_values(directory, "memory.max", 1)
            used = _cgroup_values(directory, "memory.current", 1)
            if maximum and used:
                remaining.append(max(0, maximum[0] - used[0]))
    return min(remaining, default=None)


def native_cpu_threads(requested):
    """Honor the native thread limits set by the caller or launcher."""
    caps = (os.environ.get(name, "").partition(",")[0].strip()
            for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"))
    return min(requested, available_cpu_count(), *(int(cap) for cap in caps
               if cap.isascii() and cap.isdecimal() and int(cap)))

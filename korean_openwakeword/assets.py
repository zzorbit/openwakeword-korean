"""Pinned upstream downloads; sample inference needs no model download."""
import hashlib
import os
from pathlib import Path
import shutil
import time
import requests

from .common import digest, now, write_json
from .frontend import PINNED_ASSETS
from .runtime import sample_bundle, verify_bundle


def prepare_frontend(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, sha in PINNED_ASSETS.items():
        path = output / name
        if path.is_file() and digest(path) == sha:
            continue
        # Bundled bytes are the exact upstream pinned assets; avoid a redundant download.
        bundled = sample_bundle() / "frontend" / name
        if bundled.is_file() and digest(bundled) == sha:
            shutil.copyfile(bundled, path)
        else:
            url = f"https://github.com/dscripka/openWakeWord/releases/download/v0.5.1/{name}"
            temporary = path.with_suffix(".part")
            with requests.get(url, stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                with temporary.open("wb") as f:
                    for chunk in response.iter_content(1024 * 1024):
                        f.write(chunk)
            if digest(temporary) != sha:
                raise ValueError("Upstream model checksum mismatch")
            temporary.replace(path)
    receipt = {"completed_at": now(), "sha256": PINNED_ASSETS, "release": "v0.5.1"}
    write_json(output / "receipt.json", receipt)
    return receipt


def export_sample(output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Sample destination must be empty")
    shutil.copytree(sample_bundle(), output, dirs_exist_ok=True)
    return verify_bundle(output)


GENERIC_SHA = "721a66d0682c65a1b5c1da0aa109409cede1d20e28b15235c344b000cbb7654f"
GENERIC_REVISION = "985bf1b47e7f19c07741af82bfe32d5a9dc56096"
GENERIC_FILE = "openwakeword_features_ACAV100M_2000_hrs_16bit.npy"
GENERIC_URL = f"https://huggingface.co/datasets/davidscripka/openwakeword_features/resolve/{GENERIC_REVISION}/{GENERIC_FILE}"
_GENERIC_ROWS = 5_625_000
_GENERIC_SCAN_ROWS = 4096
_GENERIC_ROW_ERROR = "Nonfinite/degenerate Generic feature row"


def _generic_rows_valid(values):
    import numpy as np

    if not np.isfinite(values).all():
        return False
    if not values.flags.c_contiguous:
        return bool(np.all(np.ptp(values.astype(np.float32), axis=(1, 2)) != 0))
    # Finite FP16 encodings are unique except for signed zero. Compare
    # full rows without allocating the former float32 copy and extrema.
    bits = values.reshape(len(values), -1).view(np.uint16)
    varies = np.any(bits[:, 1:] != bits[:, :1], axis=1)
    zero = np.flatnonzero(varies & ((bits[:, 0] & 0x7FFF) == 0))
    if zero.size:
        varies[zero] = np.any((bits[zero, 1:] & 0x7FFF) != 0, axis=1)
    return bool(varies.all())


def _scan_generic_sha_and_rows(path, array, before, verification_cache, progress):
    """Validate every original byte while checking complete C-order rows."""
    import numpy as np
    from .downloads import _file_identity, _stat_identity

    checksum = hashlib.sha256()
    total, done = before[2], 0
    started, emitted = time.monotonic(), -1.0

    def consume(encoded):
        nonlocal done, emitted
        checksum.update(encoded)
        done += len(encoded)
        if progress:
            elapsed = time.monotonic() - started
            if elapsed - emitted >= .5 or done == total:
                emitted = elapsed
                progress({"phase": "hash", "done": done, "total": total, "unit": "bytes",
                          "bytes_per_second": done / elapsed if elapsed > 0 else None,
                          "eta_seconds": max(0, (total - done) * elapsed / done) if done else None,
                          "includes_quality_scan": True})

    if progress:
        progress({"phase": "hash", "done": 0, "total": total, "unit": "bytes", "includes_quality_scan": True})
    with path.open("rb") as stream:
        opened = _stat_identity(os.fstat(stream.fileno()))
        if opened[:3] != before[:3]:
            raise ValueError("File changed during checksum verification")
        header = stream.read(array.offset)
        consume(header)
        valid = len(header) == array.offset
        row_bytes = array.strides[0]
        for start in range(0, len(array), _GENERIC_SCAN_ROWS):
            count = min(_GENERIC_SCAN_ROWS, len(array) - start)
            encoded = stream.read(count * row_bytes)
            consume(encoded)
            if len(encoded) != count * row_bytes:
                valid = False
                break
            if valid:
                values = np.frombuffer(encoded, dtype=array.dtype).reshape(count, *array.shape[1:])
                valid = _generic_rows_valid(values)
                del values
        # The .npy loader permits trailing bytes. They are still pinned by
        # the publisher checksum and are never interpreted as feature rows.
        for tail in iter(lambda: stream.read(8 * 1024**2), b""):
            consume(tail)
        if _stat_identity(os.fstat(stream.fileno())) != opened:
            raise ValueError("File changed during checksum verification")
    if _file_identity(path) != before:
        raise ValueError("File changed during checksum verification")
    if checksum.hexdigest() != GENERIC_SHA:
        raise ValueError("Incomplete/altered asset checksum; preserve file for diagnosis or resume")
    if verification_cache is not None:
        verification_cache.record(path, "sha256", GENERIC_SHA, before)
    return valid


def import_generic(path, output, frontend_identity, *, verification_cache=None, progress=None):
    """Import only the publisher's pinned precomputed Generic feature file.

    All rows are scanned; only the pinned full file is supported. No fabricated
    source IDs, waveform augmentation or train/Final disjointness are asserted.
    """
    import numpy as np
    from .downloads import _file_identity, verify_checksum

    path, output = Path(path).resolve(), Path(output).resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new Generic metadata/cache namespace")
    before = _file_identity(path)
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.shape != (_GENERIC_ROWS, 16, 96) or array.dtype != np.float16:
        raise ValueError("Legacy bridge only supports the complete checksum-pinned publisher array")
    digest_reusable = verification_cache is not None and verification_cache.matches(path, "sha256", GENERIC_SHA)
    fused = array.flags.c_contiguous and not digest_reusable
    if fused:
        valid = _scan_generic_sha_and_rows(path, array, before, verification_cache, progress)
    else:
        verify_checksum(path, "sha256", GENERIC_SHA, verification_cache=verification_cache, progress=progress)
    started, last_update = time.monotonic(), 0.0
    if progress:
        progress({"phase": "quality", "done": 0, "total": len(array), "unit": "rows"})
    if fused:
        if not valid:
            raise ValueError(_GENERIC_ROW_ERROR)
        if progress:
            progress({"phase": "quality", "done": len(array), "total": len(array), "unit": "rows",
                      "eta_seconds": 0})
    else:
        for start in range(0, len(array), _GENERIC_SCAN_ROWS):
            done = min(start + _GENERIC_SCAN_ROWS, len(array))
            if not _generic_rows_valid(array[start:done]):
                raise ValueError(_GENERIC_ROW_ERROR)
            elapsed = time.monotonic() - started
            if progress and (elapsed - last_update >= .5 or done == len(array)):
                progress({"phase": "quality", "done": done, "total": len(array), "unit": "rows",
                          "eta_seconds": max(0, (len(array) - done) * elapsed / done)})
                last_update = elapsed
    if _file_identity(path) != before:
        raise ValueError("File changed during checksum verification")
    output.mkdir(parents=True, exist_ok=True)
    meta = {"schema_version": 1, "role": "generic_negative", "split": "train", "feature_path": str(path),
        "feature_rows": len(array), "original_count": None, "rounds": 1, "imported_precomputed": True,
        "feature_sha256": GENERIC_SHA, "frontend_id": "publisher_legacy_speech_embedding_1",
        "legacy_generic_bridge": True, "canonical_frontend_assets": frontend_identity["model_sha256"],
        "publisher_declared_hours": 2000, "unique_source_hours": None, "waveform_augmentation_applied": False,
        "split_audit_passed": True, "split_audit_scope": "publisher train partition; row source IDs unavailable",
        "quality_review": "accepted", "smoke_test_only": False,
        "provenance": "publisher_supported_legacy_embedding_space",
        "source_url": GENERIC_URL, "scanned_rows": len(array), "created_at": now(),
        "limitations": ["Historical extractor and coordinate identity not proven.",
                         "Complete train/evaluation overlap cannot be audited without row sources.",
                         "2000h is publisher nominal, not verified unique source duration."]}
    write_json(output / "metadata.json", meta)
    return meta

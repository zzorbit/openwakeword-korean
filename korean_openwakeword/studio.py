"""Local training workspace: persistent orchestration around the public library.

The HTTP process never runs TTS/training itself. A single identified subprocess
executes one stage, publishes its result atomically, and can outlive the page.
Human answers remain real, hash-bound review evidence, never a job status flag.
"""
from datetime import datetime
from array import array
from collections import Counter
from contextlib import contextmanager
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from urllib.parse import parse_qs, quote, unquote, urlsplit
import ast
import hashlib
import hmac
import json
import math
import mimetypes
import os
import re
import secrets
import shutil
import subprocess
import sys
from sysconfig import get_platform
import threading
import time
import uuid

from . import studio_reviews
from .common import bound_file, digest, identity, now, read_json, read_rows, resolved, snapshot_json, write_json
from .hard_pilot import HARD_SAMPLE_REVIEW_POLICY
from .pilot import COMBINED_PILOT_POLICY, POSTGEN_PILOT_POLICY, PREPOST_PILOT_POLICY, TRAIN_PILOT_POLICY
from .project import create_project, load_project
from .studio_jobs import STAGE_PAUSE_MESSAGES, process_identity, request_stage_pause, worker_lock_paths as _lock_paths
from .studio_progress import estimate_progress_eta, prepared_download_groups, read_optional_progress
from .web_page import DESKTOP_LAYOUT_ASSETS, RESULTS_VIEW_ASSETS, render_page_config, render_results_page


_NAVIGATION_START = (
    ("downloads", ("frontend", "data_download", "data_review", "data_connect")),
    ("voices", ("references", "references_review")),
)
_NAVIGATION_END = (
    ("features", ("features",)),
    ("training", ("training", "package")),
    ("evaluation", ("development", "evaluation", "results")),
)
_MANUAL_CHAPTER_STARTS = {"references", "pilot", "positives", "hard_pilot", "hard_generation",
                          "features", "training", "development"}
_LEGACY_TRAINING_PREPARATION_PHASES = {
    "feature_validation", "device_selection", "model_initialization", "gpu_cache_loading",
}
_TRAINING_PREPARATION_PHASES = _LEGACY_TRAINING_PREPARATION_PHASES | {
    "feature_cache_verification", "training_finalizing",
}

_REFERENCE_PREVIEW_TRAIT_LABELS = {
    "gender": {"man": "남성", "woman": "여성"},
    "age_group": {"child": "어린이", "teenager": "청소년", "young adult": "청년",
                  "middle-aged": "중년", "older adult": "노년", "adult": "성인(연령 미지정)"},
    "timbre": {"clear light": "맑고 가벼운", "warm rounded": "따뜻하고 둥근", "low resonant": "낮고 울림 있는",
               "bright nasal": "밝고 비음 섞인", "slightly husky": "약간 허스키한", "soft airy": "부드럽고 공기 섞인",
               "crisp focused": "또렷하고 선명한", "deep mellow": "깊고 부드러운", "smooth balanced": "매끄럽고 균형 잡힌",
               "rich textured": "질감이 풍부한", "gentle thin": "온화하고 얇은", "firm dry": "단단하고 건조한",
               "light breathy": "가볍고 숨결 섞인", "dense midrange": "중음이 촘촘한", "clear ringing": "맑고 울림 있는"},
    "style": {"neutral": "담담하게", "friendly": "친근하게", "urgent": "다급하게", "projected": "또렷하게"},
    "vocal_effort": {"soft": "부드럽게", "normal": "보통", "strong": "강하게"},
    "speed": {"slow": "느리게", "natural": "자연스럽게", "quick": "빠르게"},
    "intonation": {"level": "평탄하게", "rising": "올리는 억양", "falling": "내리는 억양", "natural": "자연스러운 억양"},
}


def _safe_root(path):
    path = Path(path).expanduser().resolve()
    if any(part.lower() in (".codex", ".git") for part in path.parts):
        raise ValueError("학습 저장 폴더로 .codex 또는 .git 내부를 사용할 수 없습니다.")
    return path


def _model_choice(word, preset, settings):
    """Match runs using the same evaluation and pronunciation review policies."""
    return {"wakeword": word, "preset": preset,
            "evaluation_policy": (settings.get("evaluation_policy") or {}).get("id"),
            "voice_design_policy": settings.get("voice_design_policy"),
            "pilot_review_policy": settings.get("pilot_review_policy"),
            "hard_review_policy": settings.get("hard_review_policy"),
            **({"call_duration_s": settings["call_duration_s"]} if "call_duration_s" in settings else {}),
            **{key: settings[key] for key in ("originals", "rounds", "updates")},
            **{key: float(settings[key]) for key in ("generic_hours", "korean_hours")}}


def _dependency_package_requirements():
    """Use the worker's package requirements without probing installed packages."""
    from .gpu_runtime_install import PINS
    from .reference_attempt import STATIC_DECODER_DISTRIBUTION
    from .studio_steps import _dependency_plan

    evaluation_runtime = [f"{name}=={version}" for name, version in PINS.items()]
    packages = {
        backend: [argument for command in _dependency_plan({}, backend) for argument in _dependency_specs(command)]
        for backend in ("cpu", "cu128")
    }
    packages["cu128"].extend([STATIC_DECODER_DISTRIBUTION, *evaluation_runtime])
    return packages, evaluation_runtime


def _dependency_specs(arguments):
    return [argument for argument in arguments if re.match(r"^[\w.-]+(?:==|>=)", argument)]


_STUDIO_GPU_BACKEND = "cu128"


def _studio_evaluation_backend(settings, inputs):
    backend = inputs.get("dependency_backend")
    if backend == "cpu":
        return "cpu"
    if backend == "cu128":
        return "auto"
    return settings.get("evaluation_backend", "cpu")


def _download_setup_rows(backend, evaluation_runtime, phase, *, complete=False, log=""):
    """Project the install plan using worker phases and its existing pip log.

    Packages in a pip invocation become complete when the worker reaches the
    next invocation or phase. Wheel names refine the active item within the
    invocation, without treating pip's console output as a completion receipt.
    """
    from .studio_steps import _dependency_plan

    def row(identifier, label):
        return {"id": identifier, "label": label, "state": "waiting"}

    def package_rows(specs):
        return [row(re.split(r"==|>=", spec, maxsplit=1)[0], spec) for spec in specs]

    commands = _dependency_plan({}, backend) if backend in ("cpu", "cu128") else []
    packages = [("environment_install", package_rows(_dependency_specs(command))) for command in commands]
    runtime = []
    if evaluation_runtime:
        runtime_rows = ([row("evaluation-runtime", "GPU 평가 실행 환경 확인")]
                        if os.environ.get("KOWW_GPU_RUNTIME_PATH") else package_rows(evaluation_runtime))
        runtime = [("evaluation_environment", runtime_rows)]
    batches = [("environment_check", [row("environment-check", "학습·평가 실행 환경 확인")]), *packages]
    if backend == "cu128":
        batches.extend(runtime)
    batches.append(("environment_onnx", [row("environment-onnx", "모델 내보내기 환경 확인")]))
    if backend != "cu128":
        batches.extend(runtime)
    batches.append(("frontend_assets", [row("frontend-assets", "음성 특징 추출 모델")]))

    # The GPU installer runs inside environment_install when training uses CUDA.
    # Later worker phases identify their item directly.
    active_phase, required, wheel, filename = phase, set(), "", ""
    if phase in ("environment_install", "evaluation_environment"):
        for line in log.splitlines():
            if line.startswith("필요한 학습 패키지 설치: "):
                if phase == "environment_install":
                    active_phase = "environment_install"
                    required = set(_dependency_specs(line.partition(": ")[2].split()))
                wheel = filename = ""
            elif line.startswith("별도 GPU 실행 환경을 프로젝트 캐시에 설치합니다."):
                active_phase, required = "evaluation_environment", set()
                wheel = filename = ""
            elif line.startswith(("Installing collected packages:", "Successfully installed ")):
                wheel = filename = ""
            elif match := re.match(r"^\s*(?:Downloading|Using cached) (\S+)", line):
                name = unquote(match[1].partition("?")[0].rsplit("/", 1)[-1])
                if name.lower().endswith(".whl"):
                    wheel = name.split("-", 1)[0].lower().replace("_", "-")
                    filename = name

    active = next((index for index, (batch_phase, rows) in enumerate(batches)
                   if batch_phase == active_phase and (not required or any(r["label"] in required for r in rows))), None)
    if active is None and phase == "environment_install":
        active = 0
    for index, (_, rows) in enumerate(batches):
        if complete or active is not None and index < active:
            for item in rows:
                item["state"] = "complete"
        elif index == active:
            tracked_wheel = any(item["id"] == wheel for item in rows)
            for item in rows:
                if required and item["label"] not in required:
                    item["state"] = "complete"
                elif not tracked_wheel or item["id"] == wheel:
                    item["state"] = "installing"
                    if tracked_wheel:
                        item["filename"] = filename
    return [item for _, rows in batches for item in rows]


# Content-Length of the pinned win_amd64 / cp312 wheels from download.pytorch.org.
_WINDOWS_CP312_TORCH_WHEEL_BYTES = {
    "torch==2.8.0+cpu": 619_352_539,
    "torchaudio==2.8.0+cpu": 2_495_725,
    "torch==2.8.0+cu128": 3_461_384_651,
    "torchaudio==2.8.0+cu128": 4_673_203,
}


def _dependency_download_bytes(packages):
    if sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 12) or get_platform() != "win-amd64":
        return None
    specs = [spec for spec in packages if spec.startswith(("torch==", "torchaudio=="))]
    if len(specs) != 2 or any(spec not in _WINDOWS_CP312_TORCH_WHEEL_BYTES for spec in specs):
        return None
    return sum(_WINDOWS_CP312_TORCH_WHEEL_BYTES[spec] for spec in specs)


def _dependency_setup_options(recommended_backend):
    packages, evaluation_runtime = _dependency_package_requirements()
    return {"recommended_backend": _STUDIO_GPU_BACKEND,
            "nvidia_gpu_detected": recommended_backend == _STUDIO_GPU_BACKEND,
            "packages": packages, "evaluation_runtime_packages": evaluation_runtime,
            "download_bytes": {backend: _dependency_download_bytes(specs) for backend, specs in packages.items()}}


def _set_torch_worker_backend(environment, state):
    if state["index"] > 0 and state.get("inputs", {}).get("dependency_backend") == "cpu":
        raise ValueError("이 작업의 중간 기록은 CPU 연산에 묶여 있습니다. GPU에서 계속하려면 새 작업으로 시작하세요.")
    environment["KOWW_STUDIO_TORCH_BACKEND"] = _STUDIO_GPU_BACKEND


def _stage_worker_python(environment):
    """Keep the virtualenv while exposing the Studio process's Windows Job limits."""
    if sys.platform == "win32" and sys.implementation.name == "cpython" and sys.prefix != sys.base_prefix:
        base = getattr(sys, "_base_executable", None)
        if base and base != sys.executable and Path(base).is_file():
            # CPython's Windows venv redirector adds an inner Job without the
            # resource limits inherited from Studio. Reuse its venv marker.
            environment["__PYVENV_LAUNCHER__"] = sys.executable
            return base
    return sys.executable


def _elapsed(start):
    try:
        return max(0, time.time() - datetime.fromisoformat(start).timestamp())
    except (ValueError, TypeError):
        return 0


def _implementation():
    root = Path(__file__).parent
    paths = sorted(root.glob("*.py")) + sorted((root / "resources").glob("*.json"))
    def source_digest(path):
        # These are small source/config files. Keep checking every byte on
        # every call without allocating the artifact hasher's 8 MiB reads.
        value = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(128 * 1024), b""):
                value.update(chunk)
        return value.hexdigest()
    return identity({path.relative_to(root).as_posix(): source_digest(path) for path in paths})


_EXECUTION_CONTRACT_CACHE = {}


def _can_project_pre_reference_review(bindings):
    return (bindings.get("pilot.py"), bindings.get("reference_voice_review.py")) == _REFERENCE_REVIEW_COMPATIBLE_FILES


def _execution_contract(*, legacy_reference_review=False, legacy_reference_dispatch=False,
                        legacy_reference_engines=False):
    """Conservative computation fingerprint, separate from display/orchestration.

    A UI fix may change the worker implementation without changing any input,
    generation, training or scoring code. A changed computational file remains
    incompatible: a maintainer must provide an explicit audited migration.
    """
    root = Path(__file__).parent
    presentation = {"__init__.py", "__main__.py", "cli.py", "demo.py", "microphone.py",
                    "paged_site.py", "site.py", "storage_budget.py", "studio.py", "studio_worker.py", "studio_analysis.py", "studio_jobs.py", "studio_progress.py",
                    "studio_reviews.py", "web_page.py"}
    paths = [p for p in sorted(root.glob("*.py")) if p.name not in presentation]
    paths += sorted((root / "resources").glob("*.json"))
    bindings = {p.relative_to(root).as_posix(): digest(p) for p in paths}
    if bindings.get("resource_limits.py") in _RESOURCE_LIMITS_DIGESTS:
        # The checked host limits change allocation and read order only.
        bindings.pop("resource_limits.py")
        for name, aliases in _RESOURCE_DISPATCH_COMPATIBLE_DIGESTS.items():
            bindings[name] = aliases.get(bindings[name], bindings[name])
    for name, aliases in _UNUSED_CODE_COMPATIBLE_DIGESTS.items():
        if bindings.get(name) in aliases:
            bindings[name] = aliases[bindings[name]]
    # Keep the archived receipt identities of retired modules in the same
    # newline form as the source checkout. No code is loaded from these entries.
    crlf = b"\r\n" in (root / "common.py").read_bytes()
    for name, previous in _RETIRED_CODE_DIGESTS.items():
        if name not in bindings:
            bindings[name] = previous[crlf]
    if all(bindings.get(name) == value for name, value in _EVALUATION_TIME_BATCHED_DIGESTS.items()):
        # The audited CUDA subroute keeps frame words, scoring options and
        # checkpoint binding. Only new runs report its dispatch evidence.
        bindings.pop("gpu_evaluation_embedding.py")
        bindings.update(_EVALUATION_TIME_BATCHED_LEGACY_DIGESTS)
    if bindings.get("reference_voice_review.py") == _REFERENCE_REVIEW_REUSABLE_LOADER_SHA256:
        # This exact version only allows the worker to reuse an already loaded model.
        bindings["reference_voice_review.py"] = _REFERENCE_REVIEW_COMPATIBLE_FILES[1]
    gpu_loader = bindings.get("gpu_evaluation.py")
    if gpu_loader in _GPU_LOADER_COMPATIBLE_DIGESTS:
        # These audited versions preserve the qualified CUDA and CPU scores
        # and their checkpoint identity.
        bindings["gpu_evaluation.py"] = _GPU_LOADER_COMPATIBLE_DIGESTS[gpu_loader]
    for name, aliases in _COMPUTE_DISPATCH_COMPATIBLE_DIGESTS.items():
        bindings[name] = aliases.get(bindings[name], bindings[name])
    bindings["calibration.py"] = _CALIBRATION_REPORT_COMPATIBLE_DIGESTS.get(bindings["calibration.py"], bindings["calibration.py"])
    material_policy = bindings["material_policy.py"]
    bindings["material_policy.py"] = _MATERIAL_ARCHIVE_PATH_COMPATIBLE_DIGESTS.get(material_policy, material_policy)
    evaluation_backend = bindings["evaluation_backend.py"]
    bindings["evaluation_backend.py"] = _EVALUATION_STARTUP_COMPATIBLE_DIGESTS.get(evaluation_backend, evaluation_backend)
    if legacy_reference_engines or legacy_reference_dispatch:
        if not all(bindings.get(name) == value for name, value in _REFERENCE_ENGINE_DIGESTS.items()):
            return None
        bindings.pop("reference_cuda.py")
        bindings.update({name: predecessor for name, (predecessor, _) in _REFERENCE_DISPATCH_LEGACY_DIGESTS.items()})
    if legacy_reference_dispatch:
        bindings.update({name: old for name, (_, old) in _REFERENCE_DISPATCH_LEGACY_DIGESTS.items()})
    if legacy_reference_review:
        # Only project the previous contract for this audited, opt-in change.
        if not _can_project_pre_reference_review(bindings):
            return None
        bindings["pilot.py"] = "5a1bf0206af409b7ec3b81ba4cc8b0865bbb9e49d78dfb909dce44cfa915ea84"
        bindings.pop("reference_voice_review.py")
    # Recheck every source byte, but reuse the expensive AST dependency graph
    # only for this exact source tree. Callers receive independent dictionaries.
    cache_key = (str(root.resolve()), digest(__file__), identity(bindings))
    if cache_key in _EXECUTION_CONTRACT_CACHE:
        return deepcopy(_EXECUTION_CONTRACT_CACHE[cache_key])
    # Stage-only modules cannot affect an already finished stage. Unknown new
    # modules remain shared, so adding a dependency never silently bypasses the
    # compatibility gate.
    groups = {
        "data": {"automatic_sources.py", "canonical_sources.py", "commercial_sources.py", "compact_sources.py",
                 "downloads.py", "download_control.py", "evaluation_materials.py", "fma_download.py", "fma_selection.py", "fma_streaming.py",
                 "material_downloads.py", "material_policy.py", "provider_index.py", "range_zip.py", "source_waveform_index.py",
                 "studio_data.py", "studio_evaluation_data.py", "pool_review.py"},
        "tts": {"reference_bank.py", "reference_qc.py", "reference_voice_review.py", "reference_candidates.py", "reference_attempt.py", "reference_cuda.py", "clone_reference.py", "call_generation_history.py", "pilot.py", "hard_tts.py", "tts.py", "tts_runtime.py", "tts_cuda_graph.py",
                "tts_cuda_predictor.py", "tts_cuda_sampling.py"},
        "hard_pilot": {"hard_pilot.py"},
        "postgeneration_repair": {"postgeneration_repair.py"},
        "features": {"features.py", "gpu_features.py", "preparation.py"},
        "recovery": {"checkpoint_io.py"},
        "evaluation_preparation": {"paired.py"},
        "training": {"train.py"},
        "models": {"bundle.py", "final_integrity.py", "runtime.py", "events.py"},
        "results": {"selection.py", "cache_analysis.py", "calibration.py"},
        "evaluation": {"evaluate.py", "evaluation_backend.py", "evaluation_coverage.py", "evaluation_rir.py",
                       "gpu_evaluation_embedding.py",
                       "evaluation_workers.py", "gpu_evaluation.py", "negative_streams.py", "tune.py", "calibration.py"}}
    stage_groups = {
        "frontend": set(), "data_download": {"data"}, "data_review": {"data"}, "data_connect": {"data"},
        "references": {"tts"}, "references_review": {"tts"}, "pilot": {"tts"}, "pilot_review": {"tts"},
        "positives": {"tts"}, "positive_review": {"tts", "postgeneration_repair"}, "hard_phrases": {"tts"}, "hard_pilot": {"tts", "hard_pilot"},
        "hard_generation": {"tts", "hard_pilot"}, "hard_review": {"tts", "data", "hard_pilot"},
        "hard_connect": {"tts", "data", "hard_pilot"}, "features": {"features"}, "training": {"training"},
        "package": {"models"}, "development": {"data", "evaluation", "evaluation_preparation", "models"},
        "evaluation": {"evaluation", "models"}, "results": {"results", "evaluation", "models"}}
    tree = ast.parse((root / "studio_steps.py").read_text(encoding="utf-8-sig"))
    run = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "run_stage")
    branches = {}
    shared = []
    for node in run.body:
        test = node.test if isinstance(node, ast.If) else None
        if (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "stage_id"
                and len(test.comparators) == 1 and isinstance(test.comparators[0], ast.Constant)
                and isinstance(test.comparators[0].value, str) and isinstance(test.ops[0], ast.Eq)):
            branches[test.comparators[0].value] = node
        else:
            shared.append(node)
    helpers = [node for node in tree.body if isinstance(node, ast.FunctionDef)
               and node.name not in ("run_stage", "preset_settings", "workflow_plan", "common_evaluation_policy")]
    classified = set().union(*groups.values())
    dependencies = {}
    for path in paths:
        if path.suffix != ".py" or path.name == "studio_steps.py":
            continue
        parsed = ast.parse(path.read_text(encoding="utf-8-sig"))
        dependencies[path.name] = {node.module.split(".")[0] + ".py" for node in ast.walk(parsed)
                                   if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module}
    stages = {}
    for stage, needed_groups in stage_groups.items():
        needed = set().union(*(groups[group] for group in needed_groups)) if needed_groups else set()
        stage_files = {name: value for name, value in bindings.items()
                       if name != "studio_steps.py" and (name not in classified or name in needed)}
        pending = list(stage_files)
        while pending:
            for dependency in dependencies.get(pending.pop(), ()):
                if dependency in bindings and dependency not in stage_files and dependency != "studio_steps.py":
                    stage_files[dependency] = bindings[dependency]
                    pending.append(dependency)
        code = ast.dump(ast.Module(body=shared + helpers + [branches[stage]], type_ignores=[]), include_attributes=False)
        signature = identity({"files": stage_files, "stage_code": code})
        if stage == "development":
            signature = _DEVELOPMENT_RESULT_COMPATIBLE_STAGES.get(signature, signature)
        if stage == "evaluation":
            signature = _EVALUATION_RECOVERY_COMPATIBLE_STAGES.get(signature, signature)
        stages[stage] = signature
    result = {"schema_version": 1, "computation_sha256": identity(bindings), "files": bindings, "stages": stages}
    if len(_EXECUTION_CONTRACT_CACHE) >= 4:
        _EXECUTION_CONTRACT_CACHE.clear()
    _EXECUTION_CONTRACT_CACHE[cache_key] = result
    return deepcopy(result)


# The two development result hashes now identify their respective manifests.
# The published scoring manifest and evaluation calculation stay identical.
_DEVELOPMENT_RESULT_COMPATIBLE_STAGES = {
    "3b1e4a80bdff5f21be4ece4f2855d000ec7e17e8e52a901b99128acb330a3516":
        "ab33a2df3144d492266bdeb4138b7c878f5b58c50560dcf0be4876b5d7c07b49",
}

# The new branch writes FLAC only for a preset that recorded that format.
# The checked predecessor still uses the identical WAV recipe and checkpoint.
_DEVELOPMENT_LEGACY_WAV_STAGES = {
    "1a0b87cd7705ab2a6bc258d3a0bb4e1cdcd423c372b14ab4b035ba486bb57e66":
        "0a999d6a940e779d33b6e5c49c2ee6fdedaabb242298f55c49152890389b522e",
    "35f9a4f734c7e4e7ffcf714e819dc7cdf77b20e3cd05fbe3d782d8e15c559490":
        "03e631510bf7c82e9986598f2d0c7ce14172008f409209c37127f7ffbbdf6761",
}

# A corrupt evaluation attempt is preserved and skipped on Studio retry.
# Valid attempts retain the same scoring and checkpoint binding in every policy.
_EVALUATION_RECOVERY_COMPATIBLE_STAGES = {
    # Grouped recommendation progress keeps the same saved results.
    "cb7bbfe5e85f3477bed471704b735ffd5a29641f59929903b76c4f0423e00ff7":
        "717800e1230f0086dba4328fdaa2c2366be1c01c2deb91cf5ab6bb4332ee84b0",
    "62d734874174f19d0b4488a7a9da63067346e9110ffdef1b9cc855cb1613c771":
        "385c0e89f7ed6098067de00ca3aa519ec1d0363f2dc22c19c121981005976e15",
    "dcfd84d2141a373a57671ce5bbf256623342d5ea0327c94f7afe3df94b0f2b1d":
        "5a66acb55d3693375f7bf6b8c389d8de54becd9f9e99f92640181e74ee4ba07c",
    "645b7778c9e386fd3a293005a9fcf4906d90a37604f02646e130c54f5e062e08":
        "717800e1230f0086dba4328fdaa2c2366be1c01c2deb91cf5ab6bb4332ee84b0",
    "48938844b0f869c1c961ea1ba5d16bd0b1c7ca6736a6df17efa0e21dced46f61":
        "385c0e89f7ed6098067de00ca3aa519ec1d0363f2dc22c19c121981005976e15",
    "8e735768292836c4e2d4ace6a2df85f56820a4c011ff93859373cf5b3df402fc":
        "5a66acb55d3693375f7bf6b8c389d8de54becd9f9e99f92640181e74ee4ba07c",
}


# These exact edits remove uncalled code or unused bindings. Restore their
# input fingerprints before applying the existing stage compatibility rules.
_UNUSED_CODE_COMPATIBLE_DIGESTS = {
    "assets.py": {
        "186159763efbacf6a88f56e2050d20fcf7d1a6d02ba433de43fb563af64e35e8":
            "d07b18024bdabab61067da2cabacb9a3852492c6d6b70c8a6271f69a101d0fb4",
    },
    "audio.py": {
        "4891c4974f62ff7f160919990fc0c60160ebc19be186bc8b54d8a787dbbc9aa4":
            "fa9aef8dd14860f8bbfb851908d6692453e8fcb49b48bc81daa59feb4d3f28ad",
    },
    "calibration.py": {
        "96bebc18e80b54b578583a3ca756ff014e410f2fedc58f3fd12c395e3fcd6843":
            "115b06565ac381ca6a38e8defbcc23274b76e0ad8b80dbbe71146ac730cfe57a",
    },
    "evaluate.py": {
        "b787ea2de595170ca8a889f7bf40a05b468ce70002580bd9e864bd4b9034bee6":
            "bea58b3e18cb8a5d392e2879a3137ba87ae8754c2c3f5c74066b16db1c052de3",
    },
    "events.py": {
        "ded1fa9f965fa2d2eb7543227fc429beae126e1ea14c57239726589797bd168e":
            "e3b6ffb6934651654fcd8c5cd5fba70e7573819c50269491eac122ada777b3f0",
    },
    "project.py": {
        "5ed9bd97f21de17267749a954cf0f64d8920f466e4f081ed1dee54ffa094d185":
            "9137623aaa0d92a58b731329f032b96f48fade4d8bc4666e99b689ec38aa6334",
    },
    "reference_candidates.py": {
        "651021cda4cb1e6addbda92fdd6fa0d85a65d7a738cb4673de9cb025f45f91a3":
            "6658a73a718e1decdb9afc655f69cdb90237f3f08d87eb53f9241a35ed855be4",
    },
    "review.py": {
        "d3520a2a1b617af6fd20e7050e58ec6c3cba8331be871e2a070c1622d9a3453f":
            "dab2e227af74ba3cbf43c12caa5c937d1756c91bbcfd84932e904d5335eecef3",
        "8e2cad7717c17c73f33aa8f6d97994e90c9fd7e95d4576d6b9518402c73f37e0":
            "2c434ccbd2b900458e72dff7bc058ba46e6ae2a63f28f5d050d401550648c8b4",
    },
    "storage.py": {
        "61375d3bf0549238160282e25a05fbd8d7d5eeead4118acfca476d9540205dca":
            "f77414af2351dec226fa80a224d7d6a5c26d6e4228371d3ca3e5303213f3620d",
    },
    "studio_data.py": {
        "7b8c28565172b7e4b3cc916ae465af1be95961e9172387cdb37bf3e07a496ac0":
            "e599b676b830bf0794338e663eed2543ee10a9a83bbd69926a4fb75f213ece5a",
    },
    "tts_cuda_sampling.py": {
        "ff656c107c18eb7da8cb76b83482e2ad9bca6f16a23e0dac2015e496c6a71cff":
            "4184ba015571751bd1769a2252c5e3d67ba9d587e9d180ebc141b31c0ba317f3",
        "7aea2cc491014fc952b3b6ef7a50e82301a37690272c3f875792f74ef82a83a0":
            "fb66181a8db91076346adf7b0e6d0f2c06c339365d5c466bf056fcb28ac837ed",
    },
    "tts_runtime.py": {
        "a7df8693a3f6055af951d6bdf89bbbf3926fc3c4e6a7fe50a3629c25735aa685":
            "efd9735f51b7753a4345d32300ce08f167905f3ac66c0f9fda4ed8c6278fd9b0",
        "31ad5149bcf8763cf8ca9f617d2d881e1351982038c34607d3b828d9143dfb47":
            "6056ca01f1d21b0508c6c0026eb3bbb2c11347f441601c87f0296d93c3868fd5",
    },
}

# Archive-only identifiers for the uncalled terminal setup and download controller.
_RETIRED_CODE_DIGESTS = {
    "download_control.py": (
        "a4d2e8c06054c4a7d32c7b7f88015b603fb9a30a2617dbfff206dbf8e22cecb7",
        "b6ef63a0b85b44aabc37b7c16de3da2d9b315cbb327faa6b75d7eb61ead1e981",
    ),
    "setup.py": (
        "6e2e994826f14400d7402d15b9c579c3443bb6877264f0a940abdd445b2b3e5f",
        "782f7f307b9ebd9fd08a722b6025ecd3959485a000327f15e68a6bfba7982eac",
    ),
}


# Existing project JSON has no adaptive reference policy and still generates
# and reads its original plans. New proposals keep the new contract so an old
# release cannot treat their generation policy as compatible.
_REFERENCE_DISPATCH_LEGACY_DIGESTS = {
    "reference_attempt.py": (
        "56a3ccf968c39c42a56352a8efb88c2e1334d141e7e2f9dcda4a161d0df6e59a",
        "97ee52c7d2710f343b4fdfc242572c391d21ef68a875d23aa6835ac8d4dd7bc0"),
    "reference_candidates.py": (
        "dfe73cdbdff2e8d44b058ce8b994701aa6eb0af9d9393299e08b9ba25f59f0ac",
        "968fcec79233839a643bd5568926a98513fe71ed37922fdbc2506a0aa546a4cb"),
}
_REFERENCE_ENGINE_DIGESTS = {
    "reference_attempt.py": "a26de31672a7ce149b249e90f9e4ef946244e92220e074c9d85fd84adeb1db1f",
    "reference_candidates.py": "6658a73a718e1decdb9afc655f69cdb90237f3f08d87eb53f9241a35ed855be4",
    "reference_cuda.py": "7da10fb48b838e29ca9c147488397743650f13622f4ac699d03c663858069554",
}

_EVALUATION_TIME_BATCHED_DIGESTS = {
    "evaluate.py": "bea58b3e18cb8a5d392e2879a3137ba87ae8754c2c3f5c74066b16db1c052de3",
    "evaluation_workers.py": "140197b75447538f98c9334d293daa029102f987f1e695566ff6820c769db809",
    "gpu_evaluation.py": "b6b799ea4c314b7ed46678f15b5368dced20e5ef6b82d20363fe83f0a8957a64",
    "gpu_evaluation_embedding.py": "65c95e2ef7ca9cdb0eab38ddb61cbeccd3372d730f414fac68632a2cbf6db609",
}
_EVALUATION_TIME_BATCHED_LEGACY_DIGESTS = {
    "evaluate.py": "b4176227479c0841805e03ca3a05fab220779b9d11385520a1cadaad731b73ad",
    "evaluation_workers.py": "f4f2606ff6f6d5ac11b7313a7ed94d1065485e0c23ced1347b8efe8843b273f3",
    "gpu_evaluation.py": "192c007cac9e2d7bf067f6eb0d69d0609a0a96ea9f86ec0a71a05cfc62f780a8",
}


_REFERENCE_REVIEW_COMPATIBLE_FILES = (
    "2b982ab0f2728a5af5d7f6d7ca7a897ef62a14be6f715693769d3c2f28b0f804",
    "5b5315240fd0ee91abf6d48a23d592b291c25d9bf475114b57b4aa2db03d4247",
)
_REFERENCE_REVIEW_REUSABLE_LOADER_SHA256 = "ca1554f1a5a797024c83e0d1d98bc2a44d1c363940c4eb954877c4adfc462ab3"
_GPU_LOADER_COMPATIBLE_DIGESTS = {
    "d77af5158d76cbbdf2ab77f407b3d3a5a05eedfa787ca831454c90abbef2b395":
        "6b54b650912ec310c30389ca484f368812e44b4c51980aa1802b3bf8ec738aca",
    "ba8541e8af58375029aebe41912c5ca74eb490f5a82840babbdd2fbe8cd1f05c":
        "8a827b57411055f16d17f6ff9dc08d004e8039c55cb9f53e7bb50a0f9c945009",
    # Retaining only the frames fed to the models leaves CUDA scores and
    # existing evaluation checkpoints bitwise compatible.
    "fd58a37e82dbde87c74b1b5c66def41775d84cf7996170673e169bb2eb25b40b":
        "531e5458bf1736325ad756081e6088daaffcd07710a374e472cde50b5f80085b",
    "afae63f974d2f974988bf35f8ced3c13746ce681d4c70c6d040a388cdabf3038":
        "cfee79b5fca89add1b2e843f56ce867f796c89bbf1679b811499539edd943375",
    # Validate call bounds against the full WAV while scoring the same complete frames.
    "211dc12038b3c7a0eaa89adb86f0eacb5dd4c2a0ef2c453b9529e062902e5d8a":
        "192c007cac9e2d7bf067f6eb0d69d0609a0a96ea9f86ec0a71a05cfc62f780a8",
    "fb75d07cf3618353d895a13e8b88dad3f487387e926b8519ac9deadb8e5586a9":
        "84ac04458ff04d38e97eae1e2bab8c773a2bc1348c288a34758d858c19fdb30e",
}

# Exact device-dispatch updates keep synthesis QC, model math and the
# identity of existing checkpoints. Their stored device/build still match.
# See PLANS.md for the recorded device and CPU equivalence checks.
_COMPUTE_DISPATCH_COMPATIBLE_DIGESTS = {
    "assets.py": {
        # Check the same publisher bytes, finiteness and row variation in one scan.
        "d07b18024bdabab61067da2cabacb9a3852492c6d6b70c8a6271f69a101d0fb4":
            "12d5dfefc62af122b2d3e4758712e730b51100bd9694c2f261682a7304f79503",
    },
    "common.py": {
        # Move the existing Windows memory probes here for shared use.
        "2c55e1e609cc029cb32707e591d554340e2bbed658aa32f14c876598a0b7ca28":
            "fcaefa4c8e96c919627e0c03f9f9cd103a6cb9fd9890b92734250bc9ee6f1d51",
    },
    "reference_candidates.py": {
        # Check published dispatch bindings before preparing more synthesis.
        "ecff865e08f62ad2b39e0f2b09722c7e14b23875a24088304c42cf42c5c2352f":
            "dfe73cdbdff2e8d44b058ce8b994701aa6eb0af9d9393299e08b9ba25f59f0ac",
    },
    "studio_steps.py": {
        # Coalesce progress-file writes without changing any comparison.
        "45d057c9e38626f9df5169f6b5953ef1c29612af98051458ae854b122a9fa2e4":
            "64c467764990919e65438ff3fe5dc7f4e22525a9ecca96da39d6dee1289b6270",
        # The development result now binds the combined manifest and names the
        # paired-positive manifest separately. Both scoring inputs are identical.
        "57a15059f83e8a271e46ee8ad5ac3957c58f420360f3d0519f3ca6463a32217f":
            "64c467764990919e65438ff3fe5dc7f4e22525a9ecca96da39d6dee1289b6270",
        "3aa6e316a1d74e49b740999c1e0b7b305955f2810513aa4f3dea0aef1aa4daee":
            "64c467764990919e65438ff3fe5dc7f4e22525a9ecca96da39d6dee1289b6270",
    },
    "features.py": {
        # Positive rounds can reuse the same decoded source window.
        "3aebba67c3f2a476fd196f64d5ca11f5d8e65a036e2d7ef5f0f367687ddae1bb":
            "aaee1ffdd833a881ee2379e4547b015a0423af5cb34faf72634b23e6e69a5627",
        # Optional delivery of the published Generic bytes during verification
        # uses the same SHA-256, array checks and feature writer as before.
        "ea06c5bba78ebe5916f223e3c2aaa6066a0d4556b1c7f83a08de3bb9e9a5517a":
            "aaee1ffdd833a881ee2379e4547b015a0423af5cb34faf72634b23e6e69a5627",
        # Reuse verified WAV headers during split audits. Admission, feature
        # computation, and the augmentation journal are checked as before.
        "9b8dfb3400c387c5ced2aad5b3bb0dd3d582db67ff8f6c6ea7bd349f5dbd163b":
            "aaee1ffdd833a881ee2379e4547b015a0423af5cb34faf72634b23e6e69a5627",
    },
    "gpu_features.py": {
        "20289d0eadd9a3d5f92b378eb6626ed8762dda69f35b36358881e5566f1ef1c9":
            "daca8435b943e6efad8d877f232b5a0d408276a3e09191dbff03a7d992790eb8",
    },
    "streaming.py": {
        "4a8902113cbe5600add5f04e1139d8f970ddd3c4224527df69ab7285b51be69a":
            "f0058156244e894c2fcbb39369b020b28812b254063afb16d3974fad636a34ba",
    },
    "audio.py": {
        "904cba7543dc1df1d9252b3332b0b1b47e79dc579265a3a7235991bcdb74211d":
            "50c163adaff4a0d0436369144134e15ac48ec94170929d49f91c59ec103c812c",
        "fa9aef8dd14860f8bbfb851908d6692453e8fcb49b48bc81daa59feb4d3f28ad":
            "2b4b7b1a0f188ead63275362310d89c026ec1fa36e320bbdca6351e496e2ac06",
    },
    # Final lock validation and publication tightening does not change model
    # computation or the bytes of any existing lock and receipt.
    "bundle.py": {
        "231154ed606f0ef6d79afbbfb440d92bb0a43402a0eb429f0908efa39d038f5e":
            "08f9d9053d903a6224d8e7d061b5c55141338db0961decb7172746269f0e3180",
        "e71316807b9edf355cb91b5857ea8a87475cfe08afb9992a263ea4ebabea99e2":
            "daaf907bc1f3cf2699ce2a90f8e6e628e32af2505608740e8d83b73b9a7462b5",
    },
    "final_integrity.py": {
        "d7bf48ef06ef05426b17cdb782ff654bda00372e58e8cf185dd62780275935b8":
            "6b8894d458ca73637a11e2a44d22eb98e27fac958c973b85dd9575c2d5f9b2fc",
        "9ef5d19c92e2af4792ebe9cb5c101d6108fdd7045c9641702dfbed74ba644353":
            "12091715b9b34980bca5ae1a7569adae66b26cf9acc991355a73b8fadbc5500d",
    },
    "calibration.py": {
        # The journal commits checked rows together without changing the search.
        "115b06565ac381ca6a38e8defbcc23274b76e0ad8b80dbbe71146ac730cfe57a":
            "b49653edce24a75800fe5a40e9dffd8a9325ae642ea97283f977b8c36ac66123",
        "8de6d96522cb56e1b9985b3134b9ed61ede29aa6b20bb2aa7ab4e8a15d5e846d":
            "b49653edce24a75800fe5a40e9dffd8a9325ae642ea97283f977b8c36ac66123",
        "c341cbb7e0b57cccbe551c7eb0ab819a23cafd71c35be05126581c6a9fe8d6ff":
            "05dcfad0fb4549368bf1748f4764dbe5a2820cfd0c8c2ae9a2a2b4f9acba66dd",
    },
    "clone_reference.py": {
        "2e1e0632e7a4cc47eaee3aba4635eee956a74cc386ccc11047a9f12785cf2caa":
            "6766a71cf7464f113dcf1d2716af4f7ee99e386f62340666d641be34da7d862a",
        "46e292eca09ad4d8d2d5daf9aa96b4376f7f0ed40d5df8a2f54d961480affd81":
            "c26c086ecc6bf0fc72b0d721fe984d867a21ee730a21ee19543c00c97b8c822e",
    },
    "evaluation_coverage.py": {
        "64df851ae7502f33fd1e9feb16f6ef4f9a674b97d87a4db501a8d1e539be1702":
            "6d9e4c9fa69c90ba8faf3f9b4a5a905be9a0b51213c658fdbcc244243773d038",
        "229edc67808e0760376df567a91232bca0f01b246747af9c82d72d9bbe88ed4d":
            "583cd6454cbe778faf2bbd81b6070a8ebde670a0b71526e889dd0608ba593a26",
    },
    "evaluation_materials.py": {
        # Verified archive copies retain their publisher receipt and the same input bytes.
        "558bd3b59abe48a216203e1db6097f0677b93339da7ff8a5950e0a17d62c958d":
            "4119099b16842a4d0d26af9d55ba6e8e4c76732f7fa367d1239a3789404a8e2e",
        "423bd5c182ff72a7722ff2b08d4b94cf9a083f98ff3d6f73866873b33764a213":
            "4119099b16842a4d0d26af9d55ba6e8e4c76732f7fa367d1239a3789404a8e2e",
        # Shared normalization binds the same original interval and PCM.
        # It resumes existing project receipts before using the shared cache.
        "1d6e79071f71f023e12577c2a13c8260828fadd5679d498bd3980d583d1de1d4":
            "4119099b16842a4d0d26af9d55ba6e8e4c76732f7fa367d1239a3789404a8e2e",
    },
    "storage.py": {
        # Cache routing and environment restoration leave admitted inputs,
        # model revisions, and computation identical for accessible caches.
        "5949db5edee6f6846e4573915c5bb642ee52b47cb47529e10b6042c0fb919fd9":
            "5fc926bcd42377914805f1c4a482ff695a9836ee0076cd1feac44c82147405fe",
        "f77414af2351dec226fa80a224d7d6a5c26d6e4228371d3ca3e5303213f3620d":
            "e3cbe1a066aaf90f6448a0cd75b19071f6d196e79165bcc8207ae0e78e571dcf",
    },
    "events.py": {
        "3fc880427ffad0c6008c2ffb96d488d4f1a9503bb89e3d0c246c87e76fdae1af":
            "c018f28abf0c4cf15b255266e38d3b4081e0957f426bb1c661ffb38391377760",
        "e3b6ffb6934651654fcd8c5cd5fba70e7573819c50269491eac122ada777b3f0":
            "95c12d9041f8638c990a04e158038e0122f1d3fa4c14c9c04aebeb29c6caa355",
    },
    "negative_streams.py": {
        "60cc69737c16105266f4fa2c73abf3e674814359bd467681376ccaa509118483":
            "a7f3fccba92dd403a20f9bbbf4eae743597c56dde2a3563b7d05b94e78c6b000",
        "48478aedd2b83ea0015d285b08731de359f813bc2d6a724209c367a4d7b6065d":
            "192b3771755781f5123527134eabc2f01cff1f3f30c761e71cc468460db834e9",
    },
    "paired.py": {
        "86ec50d2d792371cd09c68c275295b73991784c6fccb5f678ae87bed5d3a87cf":
            "cb22209e6d760d8b09f1113adbbb033f31bdbc54e88ea716c27c04852ecb4b5a",
        "e51759e097977b3ac8bb7f612c6139aeb0128ae419dc8fe0a3637f75607e4fcb":
            "88a449f823f5d1e8cb9be5a83466b245990265bcd00aca731dcbd5c72c224906",
    },
    "selection.py": {
        "15daea09f33aa60ca42d0b8bf39b8964ce5a3a1b55001bc0167bd5118f348845":
            "77512ff70f6753dde4f7bf050f53ef38558e6007dfa8b6bce15b88cdfbb6e3c6",
        "e5683720955516ca63ddaaec199bac749f257f495e309c1c03b190fcf582999f":
            "9efe22cdb5c7aa4030517d565f558160238ba595bb95b4c34687c316710e8e94",
    },
    "train.py": {
        # Exact native loss, gradients, RNG and AdamW state were checked
        # through a checkpoint on the qualified CUDA update route.
        "c9a21505627902043161f1c7b1a5340be6ebf85150300922d22c0f467bdad855":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        # Read the same Windows commit values through the shared probes.
        "c1c68f302fb895549c65a5fdc3eb6fad6bff1f533dcbb05a8e6184ce7d559bb7":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        "2da8d20d025a324e63cf9f6eda515084a2f3f391374674c1e5426bb606922aa6":
            "c1ac1c6aa4b6cc37041c1bf800b2fa766a0d950f740b19dd85601976a1e26939",
        "865ca4c5b757cf64bf17fcbd549f91f8d4ebe2fc6adfb9b94bdaebd48a1542c3":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        # Read-ahead keeps each sampler draw and update order. Extra recovery
        # checkpoints bind the identical existing training contract.
        "5c8a8026fc1af36caa468c888cf0c02354761b4a6b8d5f6d2977aabf7ab1834d":
            "c1ac1c6aa4b6cc37041c1bf800b2fa766a0d950f740b19dd85601976a1e26939",
        "f5579368a9f5de4b3913832a736c97196873057765f561e8857c0e9bb0eddee4":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        # Ordered mmap reads restore all sampled rows before each CUDA update.
        # Verified with the pinned Generic pool and exact GPU checkpoint parity.
        "c1c87d330fed72d38ee0ff8e35e03890d57d2ebdd27003bdd1ac449253d06a97":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        # The cache decision and its memory telemetry do not change any tensor
        # delivered to the trainer. Both CUDA routes matched the same 40 updates.
        "6a9e08b3370fb627c5139a92f18b9695ee753942150c870f928d764b382ce8dd":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        "d45654bdfd1ea7d59c3287457d32dc0c8930edf0b380bd00a072751180004373":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        # Direct GPU copies preserve the cached FP16/FP32 bytes and draw order.
        "00f0c1afbd3ce6a544698b9b60b7d0aed74b5c97825bf83ef9cf7a37e068842f":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        # The verified prefix restores every sampled row in its original order.
        "6ca39e627f7261fc6bd5bbc3fd377584e6f1a7d6f4e574d578a18d65b7782d6e":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        # Windows Job headroom changes cache admission without changing batch values.
        "4b84886d1895bd5a6b95e2021f2435dd35bd4c4d8ab48b1c7c6c1dcab3ed239e":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
        # Support-first admission and the short-workload check change storage
        # only. The bounded CUDA trial verified identical inputs and labels.
        "7b3bb99543ead5c2fa340a0acf2996b2584ddd329fce801177ace76f13d26fc7":
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
    },
    "tts.py": {
        # Qualification preserves the mixed-batch waveform, EOS and RNG.
        "841c08f1aa909bc3e555c7a888fe7a11e652f58224afff4fde79c78765052ac7":
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf",
        "6e33adc9398ce01f460a32b98f58e425c4f9569af3747b5c0ecf6cbe64653487":
            "4b80f8a5561ba98454b8e6fd8b0449301b6bf3852d6eb78b8f3af043b52bb488",
        "4599627ef67f2495cbc6498a684291e159c44421b57ffefbfa485234c4c7baed":
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf",
        "cf3359d89b53bf21531381658f3dabc0c5599d53170150fb0b61e2479c061d08":
            "4b80f8a5561ba98454b8e6fd8b0449301b6bf3852d6eb78b8f3af043b52bb488",
        "5714cd590420168112fec8540dc6c854b2ff94728dcabd449f94ed5a9018ac3f":
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf",
        # New attempts declare the saved-PCM check in their row. Bound historical
        # rows, raw-QC rules, seeds and generation settings retain their identity.
        "144aafb8abad5758d81db9e5f34c1f7fb0eebd2f28f85e741583b3a275832ac9":
            "4b80f8a5561ba98454b8e6fd8b0449301b6bf3852d6eb78b8f3af043b52bb488",
        "cc650deb82913457cc38924e2058171a2146578b4325e590a635bd9839c1c182":
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf",
        # Boundary checks are recorded on new attempts. The explicit ending
        # repair scope has its own journal; old accepted audio keeps its binding.
        "bbd7587a87384d38b85043e35d792712b4f428d05907aed288157608453dacb7":
            "4b80f8a5561ba98454b8e6fd8b0449301b6bf3852d6eb78b8f3af043b52bb488",
        "8f933c4d639c91a4035bd24fff79ff1b29a9cdc1faa2ed827e1147497e872950":
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf",
        # New budgets and checks are recorded per attempt. Existing journals
        # keep their immutable settings and do not reprocess accepted audio.
        "cea15c46271a977b6fa54faa0edb9c6e486cba2e9a022f2296489f285b025b36":
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf",
        "cc2afcf3e99ec921a69a0d24479bf6ee3aba6c4b94913ae364dcb744fa846e9e":
            "4b80f8a5561ba98454b8e6fd8b0449301b6bf3852d6eb78b8f3af043b52bb488",
        # The CUDA batch journal binds its own dispatch policy; the existing
        # waveform QC and evidence identities also cover legacy serial runs.
        "b4a7b0e4a6bf2654fa9beccfc551efc7e5537a4398f44a83a5c0328ce3e036cf":
            "4b80f8a5561ba98454b8e6fd8b0449301b6bf3852d6eb78b8f3af043b52bb488",
        "7129dcad56dbbea4222c74e9b82e42c11d74863aea670a21b2c2b020e2d3d983":
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf",
        # New preflight and eager scopes carry their own batch policies.
        "3ab59510ca1b7d375ee29fb96fef4c62de46e99b0ebfea1fc27e44043c40b368":
            "4b80f8a5561ba98454b8e6fd8b0449301b6bf3852d6eb78b8f3af043b52bb488",
        "312eec7018bec5e99ecfc6bce4c4e819c235e1528173c6ab19aa5f2713671148":
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf",
    },
    "hard_pilot.py": {
        "4ffa5d27c2ce746846c15e6eeb96767d786b3d533ba892a458c1269b45f25d77":
            "4acf18a929dd6c6243b06fe67b9136125bb4e879558579588054cec28a534334",
        "4168622e399f62b22ba95783731e57b10776c3498ea83059be8a16f8db66b4be":
            "18ecacbb2cfc82db32c295644175bb7d2f68f2d3a3a664a927b06321535b1164",
    },
    "hard_tts.py": {
        "43cd2339b557c0f050bb61e252d4d169222ce65c80ddc265f2d00fee35f16006":
            "bd75d7e028246ac3da21722510b5250691461f968a14776d8511720439109350",
        # The mixed scheduler is bound only to new Hard contracts.
        "6738dee705b18505bb00b25dd0053d3f41e00157a09a24ebec9c409d704ce44a":
            "bbe435b58a3e21e4f6d5e24d3c6f809c7d0c3d5df02610b4343e35021cc39c37",
        "36a9211815fbc13ff60850f065d1ce2d02681047e6c7ec8bdce097bfd53dffea":
            "bd75d7e028246ac3da21722510b5250691461f968a14776d8511720439109350",
        # Existing Hard contracts retain their four-item or serial policy.
        "73529e64f16f8983e6e0824599155833b569037f9d0ad0dcba15710ebeaa771b":
            "bbe435b58a3e21e4f6d5e24d3c6f809c7d0c3d5df02610b4343e35021cc39c37",
        "925921850594886551b3de42c286cd747f625e067d5d11ef2da41068138d664b":
            "bd75d7e028246ac3da21722510b5250691461f968a14776d8511720439109350",
        "63fffbc8ebee268c1cc70e64f80fb0c2c49a563668f2c52af462ad855caba105":
            "43deed598cefa6503d105761ccb9fd7c9c2a5cb56ee700bfea402688c838bcc3",
        "a68cfa27a8c5fd55d707c8bf2b718177c81f3b5010624c7af3e7bc8bb8d0d1ef":
            "fa9ef4a2393fcf61f7df80097cceb656339e45588a66e4843c978212e948a061",
        "9c1c79731982dbefaf6981dbb6ba9a0cf6a9b9042dfb889629df18fc14a5b031":
            "bd75d7e028246ac3da21722510b5250691461f968a14776d8511720439109350",
        "0f97690140dafdec9286cda15d7c77724e4960f296628deca7e37894b980111e":
            "bbe435b58a3e21e4f6d5e24d3c6f809c7d0c3d5df02610b4343e35021cc39c37",
    },
    # Call preflight and Hard can both use mixed-voice synthesis. Saved scopes
    # bind their batch policy and retain the corresponding receipt checks.
    "tts_runtime.py": {
        # Studio binds separate worker receipts for the same synthesis decisions.
        "bc9338606dd0bdbabbde053c4572550dd06a555fc4000e371d43827c5b7f28e1":
            "0491525772c9e79f0aa31d940b98b7cb56cbe35a4ec158120524cdb69e3de973",
        "1c380a221ea246301991c876df7d1d382917d1de5445a1e864fe6d06f5311bc8":
            "0491525772c9e79f0aa31d940b98b7cb56cbe35a4ec158120524cdb69e3de973",
        # Expose the GPU and allocator limits without changing graph selection.
        "6d31d826d7db0b51ebb8628625e10e7c1c4256a8c2828f489cbb4d5a345fdfa4":
            "0491525772c9e79f0aa31d940b98b7cb56cbe35a4ec158120524cdb69e3de973",
        "e002580fadb9e53131abc270eb19969212b517397d177491e71333394883401e":
            "fb494730e01c6076f5a0875bdd6f3262007e97e2ab072cc77ad42fae4c3df7b4",
        "fefd4627760768112d3e82cddd92caa820c0dd828f1449b8583f8994d41cac2e":
            "0491525772c9e79f0aa31d940b98b7cb56cbe35a4ec158120524cdb69e3de973",
        "bd88eaa63eac7d8aa521ef85ad682474bda5642c75793109cc23ec7bb39861d0":
            "fb494730e01c6076f5a0875bdd6f3262007e97e2ab072cc77ad42fae4c3df7b4",
        "f8c7549f13ba2e20f5d37bec97e22d2b85d91f10ab432c876c641e18019d346c":
            "0491525772c9e79f0aa31d940b98b7cb56cbe35a4ec158120524cdb69e3de973",
        # The first batch graph's memory guard reuses the eager result without
        # changing the inputs, seeds, PCM, technical checks or termination.
        "8781080f23fbeee0a669d781f586fcfe562a2399936ea8759912f4556e047d07":
            "0491525772c9e79f0aa31d940b98b7cb56cbe35a4ec158120524cdb69e3de973",
        # Releasing retained CUDA graphs reuses the same seeded batch. The
        # multi-prompt replay matched the original PCM, QC and termination.
        "beeca4ae20ae6c250f236eae2da658c03d7cef4d7561e2db2f0b4f861eb5d925":
            "0491525772c9e79f0aa31d940b98b7cb56cbe35a4ec158120524cdb69e3de973",
    },
    "call_generation_history.py": {
        "7959ac1243a7bea9286e71b4053ebcdc32afebccf9cc6babcfb049d072d8bd28":
            "5642fa75e3e266db62a49beb670af3284ba6b15dcfe832cb76fb3592aa1a24ed",
        "5026ddf88eaf72be48ddd7bb29275fe55e05cb5f74c02f11809d686ee1f134b5":
            "3327691160f4eaf92224bc66aff4d8c3f79e264524bbdc1aad776de62bd48f42",
        "6125b65d6d83030782315f10e6ea6f76e99e38c8046eade3a65ac6f55e0328e1":
            "5642fa75e3e266db62a49beb670af3284ba6b15dcfe832cb76fb3592aa1a24ed",
        "c3790237e4a76ce5d581c8c07a9e76af89e79e5ca2500e4deca471594ae7283b":
            "3327691160f4eaf92224bc66aff4d8c3f79e264524bbdc1aad776de62bd48f42",
    },
    "pool_review.py": {
        "e1bf5eaff41b907a8d2b3aa0c6bccf55cd03a8be54005fd6db21e1d5eda12a22":
            "2262ef5c984390eb0976ecb44245aaa7f11e54a3efe95c2d01a665894ad4b1be",
        "9b95a05cab54245642a1287c92087bff6c120b3ed699f28a3f4385b6d0f6f020":
            "3f9f5cc654808c8e205dfa6fc5b5f818306d7e7b18701112f2d368c1e6b2d38c",
    },
}

# These changes leave trained models and score caches compatible. The revised
# recommendation search has its own policy-keyed output and resume journal.
_CALIBRATION_REPORT_COMPATIBLE_DIGESTS = {
    "d36f7a00a20040b451df74846254094e993342c316f917cdc9c2741fcde0a8bd":
        "247affb60a241181eab12f8c2932f40444437409550c8e4dc2ae56297f48f2b1",
    "08b9936c561013f6c8afe8ba923e801082b913e163504f273a22648688240155":
        "56dd92a3ecae2347cad0135d49377e80b7533584a9d9a9d59c4c1c5b0ec4fdd2",
    "17b43d547f62ec5946672a880c44948046072c709494b1a138ad941698c45218":
        "247affb60a241181eab12f8c2932f40444437409550c8e4dc2ae56297f48f2b1",
    "64419394ad173ad9722b7740cd256ebb33622c81e9734e8604eb6a8e3dfb89c9":
        "56dd92a3ecae2347cad0135d49377e80b7533584a9d9a9d59c4c1c5b0ec4fdd2",
    "dbc8a7d6e1d2c89c5a23e02372b11709eec3d4034f1140b186a059a8c23385de":
        "247affb60a241181eab12f8c2932f40444437409550c8e4dc2ae56297f48f2b1",
    "dd152678cf6315a50f7a9696b382d81dd33ae595b28e17e17e2722df00a3a084":
        "56dd92a3ecae2347cad0135d49377e80b7533584a9d9a9d59c4c1c5b0ec4fdd2",
}

# These exact versions preserve the catalog, original archive evidence and
# completed stages while recognizing equivalent paths and verified local copies.
_MATERIAL_ARCHIVE_PATH_COMPATIBLE_DIGESTS = {
    "fdb455fc54a6eea22804f184fffd6e732de52d57e5c7351fdfc4e1b55bb8f4c5":
        "b69d1a06bfe0ebcd9bf6c73392cd78a8b6dc4caa6fd10afe91bc90b960d2bbac",
    "560b8938de7899d3a6e2cff1323f411e7252b48324bd9e9450e634f44ea1bae3":
        "fa4bf0d2a4c58f34d2e64e6d20e77dd9a8af7f1388577298cf8049e23ad39362",
    "739ba55934c3cd10d5f91653f7c55cd3788bd3646b9361c50dd16c0d4e187c36":
        "fa4bf0d2a4c58f34d2e64e6d20e77dd9a8af7f1388577298cf8049e23ad39362",
}

# The startup probe budget and diagnostics preserve the score and resume contracts.
_EVALUATION_STARTUP_COMPATIBLE_DIGESTS = {
    "a121275b2689bb8c2dda10a2f2d2c39ba76030546fcff8949942b4d15d83b7de":
        "f71f1b1dee256b3e34f4cc38c7483e192a8afef042a97cada39c11ed96e752f7",
    "f517ff0fed0db00dedd992cfae4c7f7001bec1040b990ca99f2a6ba101deda54":
        "b2fa63f8b53e4c06612a4602987dd63e9608e0003c4c8b0c70d45ddde5e84abf",
}


_CONTEXT_WRITER_COMPATIBLE_DIGESTS = {
    "frontend.py": {
        "f9cb97d014e38c7c4bdc84b1e22faeed28ce3a5cedc378041b98c74796354cd2": (
            "80dbd4e00b3bfc28b33602b97a7013fcf5b1eff8ec8c0e1babda01bca6433835",
            "4a8a52d10e6cadbfdebdeab284cce32ba0b49489bb96031d060eb47fb2c934fb"),
        "21a8224e2b8c006702d5bc9e9549f270ffaadfb21ca52b4a2cbc03f8512fb4b4": (
            "8ea5f7001e97b5a374705409f09d9ce413d156fe056eb1c49d06abec559fe8fb",
            "b2dcc404b1ca8113d892a4de46e40f2d5a4308d6ce5f3c64bcf51ed32f1eb415"),
    },
    "features.py": {
        "211808571b1fd656d2b8b6a5c2e3069402060f0ce99877191c9b63556a1ba4c9": (
            "aaee1ffdd833a881ee2379e4547b015a0423af5cb34faf72634b23e6e69a5627",
            "250875cb96cdacc944d84ade17ebef6db89a71575712c94b5729e5c33b7a5f9d"),
        "2a9cb8afe02032fa0bfc53a13b73febedea342ed4ecee3012be2efbbb92dab20": (
            "ac375b3d7ba60b2fe360440f58a558d604c076f7248d38f883163719cfe3df80",
            "250875cb96cdacc944d84ade17ebef6db89a71575712c94b5729e5c33b7a5f9d"),
    },
    "gpu_features.py": {
        "70a669b2ad5cb86c38f2c7c73fcdea86a08bfd40db31397ff2f3dedd8ae3af81": (
            "daca8435b943e6efad8d877f232b5a0d408276a3e09191dbff03a7d992790eb8",
            "200ca34fc56bc26b172cd49a31575e0198aaddee5b81d37bda22ffb19c1a3479"),
    },
    "train.py": {
        "7015eff22d87265cc3c6f0562978bcebab1294832ad548f670206d09f9c2fb1c": (
            "df61837471a4768378f96cf0c5fcab825292515e10c3aca678ec7510ec2a87da",
            "c1ac1c6aa4b6cc37041c1bf800b2fa766a0d950f740b19dd85601976a1e26939"),
        "bf886a0e6a9ed12b9da83c0e50c517490dd07d0606d0cd28b1f4d9922369dcd8": (
            "3a7e30e8f5965b0a1cc43008bc8be09f3c5007326dcba57ce70955e27621718b",
            "c1ac1c6aa4b6cc37041c1bf800b2fa766a0d950f740b19dd85601976a1e26939"),
    },
    "tts.py": {
        "03b9fd5fef59006faa35b49be5cf0c727eee62a5419bf2ac4abcb3794dd8c2dd": (
            "35e797140ce4bc13235a0d9e259b129d63b7bbd66aac23fe2b1f8f624d9808bf", None),
        "173076c191d44e31e15b450689cf41492c9a7c9da7576ee6fa7a1e69a6810bb7": (
            "b3f039ee460a2d72508ed6f9745530181eb554d19b1b1fb70d9d0ab924e31713", None),
    },
    "hard_tts.py": {
        "1f4bb7854ff3c5fcec71a044f17b279db18244ab6dcd447bd64fdf8f3cb2085b": (
            "bd75d7e028246ac3da21722510b5250691461f968a14776d8511720439109350", None),
        "dd86284a913b9e868b9e9383c3234b37df6f2c77d18b96c2a7d1cd1b90077222": (
            "eda33f2a8bb50505e6927873ee4fc93adb81a531e769db73e7f2e6fdb8c64fad", None),
    },
    "hard_pilot.py": {
        "22099e3cd094063c7a548c05cbca5a286dcb3f3124feb272ff4d020be0f9c47b": (
            "8a0a0f170a8cd2a170d48c8c2a0683430941ebfdc15193cd47392fc6a67db6fe", None),
        "5dc00bcc7e03dfbccdbe3a50fc32578a82ac167e3a7ae680177e68de499519cc": (
            "cf2eb014dcc70277492221d41e99e633aab0a9b8c2ae3960d76444fa41e8ece5", None),
    },
}


_RESOURCE_LIMITS_DIGESTS = {
    "c044cf351f39651ec001b4c437c221f6127df21782e2e78a192024163308c9dc",
    "6b176d42ebdf589284a53a4e8646ef753023f99af753039314218d86183b7a82",
}

# Link reviewed resource dispatch versions to their baseline. Unknown source
# revisions continue to require an audit before reusing calculation receipts.
_RESOURCE_DISPATCH_COMPATIBLE_DIGESTS = {
    "evaluation_workers.py": {
        "8078ad9ee41aee960c612c9d63c5f3a0c3517bc8cb46b6b685c88292346449a6":
            "140197b75447538f98c9334d293daa029102f987f1e695566ff6820c769db809",
        "80f0c9b204cc6acf2b3f62c9103280846249c409d7129247aebb520ae55a8476":
            "78916d1675b70647809925b1dcae4fada54327e5a2c871321709d348247c3bab",
    },
    "features.py": {
        "d76ccf1aa40022baab0e26b77629f092708efa0e9e747b1aa5d162e55d37d751":
            "211808571b1fd656d2b8b6a5c2e3069402060f0ce99877191c9b63556a1ba4c9",
        "82c043b4178cc6180644e15c9a13386d2d66cda7e1696aaf1ae5f68d72fec74e":
            "2a9cb8afe02032fa0bfc53a13b73febedea342ed4ecee3012be2efbbb92dab20",
        "dac77d0543dd96635da7f27d18f176dc58869124996585ae0aefc9bd45f16a68":
            "211808571b1fd656d2b8b6a5c2e3069402060f0ce99877191c9b63556a1ba4c9",
        "6bb9777a6def84ace0dad7a5f846ae591bba0d7b8a9834a76eebabd90b9bca63":
            "2a9cb8afe02032fa0bfc53a13b73febedea342ed4ecee3012be2efbbb92dab20",
    },
    "gpu_evaluation.py": {
        "c3095537146c6abb26f147c438cee1d537e95ef11ee6f38e01152411e912b8d9":
            "107b1c38f7bddb109f6f34b2059050340cfa8d1b7e89417cc518ec1b051f8eb8",
        "eab9cafd759e21e8b2047c66939368bc667d4ee3b95816c73453e0a21d66a1f6":
            "ee5d983484963667909108bc5c529441ee27fb52b5998b3e3eb706d87eea9a5f",
        "3582367c2114a489b013cf4a85cab19241237f7b61e54aee29b8cc44345ea385":
            "107b1c38f7bddb109f6f34b2059050340cfa8d1b7e89417cc518ec1b051f8eb8",
        "2f75720acc2accba0ee4c3b9e3d7eae2ac1ee9604a597eb9ad4df08032c59151":
            "ee5d983484963667909108bc5c529441ee27fb52b5998b3e3eb706d87eea9a5f",
    },
    "train.py": {
        "a4c61d3e176943b9fd7d87801acf240be3d12249b8574460b7244109bc299a4e":
            "7015eff22d87265cc3c6f0562978bcebab1294832ad548f670206d09f9c2fb1c",
        "0b2a7ed575ecf0e4b350a4118cfbfb6bb84946f3b7807fc21509b14aebb9e046":
            "bf886a0e6a9ed12b9da83c0e50c517490dd07d0606d0cd28b1f4d9922369dcd8",
        "7886526c1a00293d12b1d6d4131fa5f677159968685e700e70f1be1cc3cf6e04":
            "7015eff22d87265cc3c6f0562978bcebab1294832ad548f670206d09f9c2fb1c",
        "46a6c63dd6f5588a2510bc0793625dde71beb24da82ca30de2a6005b060c83dc":
            "bf886a0e6a9ed12b9da83c0e50c517490dd07d0606d0cd28b1f4d9922369dcd8",
    },
    "tts_runtime.py": {
        "3772b22e5dd7d04547b9a430f2c1ee82a13a52b25251815a31b0973791ea5cdd":
            "31ad5149bcf8763cf8ca9f617d2d881e1351982038c34607d3b828d9143dfb47",
        "578ab6d0b0bc9e8435dcb7422b9d32ed77289e9104cb940b13b986e8fa0ed883":
            "a7df8693a3f6055af951d6bdf89bbbf3926fc3c4e6a7fe50a3629c25735aa685",
    },
}


def _compute_dispatch_compatible_digest(name, sha256, *, context_frames=16):
    resource_alias = _RESOURCE_DISPATCH_COMPATIBLE_DIGESTS.get(name, {}).get(sha256)
    if resource_alias and digest(Path(__file__).with_name("resource_limits.py")) in _RESOURCE_LIMITS_DIGESTS:
        sha256 = resource_alias
    # Preserve exact on-disk writer formats without projecting the workflow
    # execution fingerprint of a release that changes computation elsewhere.
    aliases = _CONTEXT_WRITER_COMPATIBLE_DIGESTS.get(name, {}).get(sha256)
    if aliases:
        fixed, extended = aliases
        return fixed if context_frames == 16 else (extended or sha256)
    if context_frames == 16:
        return _COMPUTE_DISPATCH_COMPATIBLE_DIGESTS.get(name, {}).get(sha256, sha256)
    return sha256


_REFERENCE_WORKER_IDLE_SECONDS = 120

# Populated only after testing the exact candidate-pool release. This cannot
# authorize a general computational-code rebind or alter a completed model.
_AUDITED_REFERENCE_CANDIDATE_UPDATES = {
    "bc713df47d2af09fa60490aec0b5fcbb489b9a2bbc632b37cdbf05921d645ddb": {
        "source_stages_sha256": "b0ce021ffccfd3465a137b31fb70c1d6c5c00a8bcbf46f259b6c4e3c62bd1138",
        "target_computation_sha256": "026185d1369e2614bf792da0572217cfc69949655ae864f95f011608353026a4",
        "target_stages_sha256": "d7131dabd26a5100f88d140c24d69603160219d594573cc5da189df7ed437240",
        "changed_files": ("reference_candidates.py", "reference_voice_review.py", "resources/voice_design_options.json"),
        "evidence_sha256": "3e1788fc9bc6700d376c8dbe3a99d5c4708d36bee0fbb07e711fe842ac2191f4",
    },
}
_AUDITED_REFERENCE_CANDIDATE_MERGE_UPDATES = {
    "026185d1369e2614bf792da0572217cfc69949655ae864f95f011608353026a4": {
        "source_stages_sha256": "d7131dabd26a5100f88d140c24d69603160219d594573cc5da189df7ed437240",
        "target_computation_sha256": "151d41977e7092dea0fe5f66cec05e3c7d02abfac2503a2b93528a3ad9559fad",
        "target_stages_sha256": "34a433d3e4525d895f7d8b42db11481d2634cf83b5eefd8195fcd631328a7414",
        "changed_files": ("pilot.py", "reference_candidates.py", "reference_voice_review.py", "studio_steps.py"),
        "evidence_sha256": "498d04bdfb1aae793d5402be6578db7127475833420f5f6f84dcc57a1e3e103e",
    },
}

# Exact release pins are added only after the preparation and preservation tests pass.
_AUDITED_REFERENCE_CANDIDATE_PREPARATION_UPDATES = {
    "151d41977e7092dea0fe5f66cec05e3c7d02abfac2503a2b93528a3ad9559fad": {
        "source_stages_sha256": "34a433d3e4525d895f7d8b42db11481d2634cf83b5eefd8195fcd631328a7414",
        "target_computation_sha256": "9badcb7d019ea1d04e7784ea177c82fbd5d613c6283a28ea9cb7985ef2bb9b6b",
        "target_stages_sha256": "26f7efbaaae71b689d10c53a1d4dd9c56919d8b44a43dd0bd17b1802e1301fb9",
        "changed_files": ("reference_candidates.py", "studio_steps.py"),
        "evidence_sha256": "9ae2f67b3bcee1de4286569a91b45647dfacfb044ad33bbd421b258c018c5f94",
    },
}


# Exact optional-listening releases are pinned after selection and compatibility checks.
_AUDITED_REFERENCE_OPTIONAL_LISTENING_UPDATES = {
    "9badcb7d019ea1d04e7784ea177c82fbd5d613c6283a28ea9cb7985ef2bb9b6b": {
        "source_stages_sha256": "26f7efbaaae71b689d10c53a1d4dd9c56919d8b44a43dd0bd17b1802e1301fb9",
        "target_computation_sha256": "37414060bd8360fe99e199d30beede76ab9be863aab56d57ff21f51895c7b44d",
        "target_stages_sha256": "5dd679355fcac55872fa253b63df9337db2fb90acf4d70c281bfbac6296e3810",
        "changed_files": ("reference_candidates.py",),
        "evidence_sha256": "0c160c9c62dca26a848773e4f199b43f98d460f0433185ef0d8c5e3e626831e8",
    },
    # Compose the already audited preparation update with the same review-only change.
    "151d41977e7092dea0fe5f66cec05e3c7d02abfac2503a2b93528a3ad9559fad": {
        "source_stages_sha256": "34a433d3e4525d895f7d8b42db11481d2634cf83b5eefd8195fcd631328a7414",
        "target_computation_sha256": "37414060bd8360fe99e199d30beede76ab9be863aab56d57ff21f51895c7b44d",
        "target_stages_sha256": "5dd679355fcac55872fa253b63df9337db2fb90acf4d70c281bfbac6296e3810",
        "changed_files": ("reference_candidates.py", "studio_steps.py"),
        "evidence_sha256": "0c160c9c62dca26a848773e4f199b43f98d460f0433185ef0d8c5e3e626831e8",
    },
}


def _audited_reference_candidate_update(previous, current):
    source = previous.get("computation_sha256")
    optional_listening = source in _AUDITED_REFERENCE_OPTIONAL_LISTENING_UPDATES
    preparation = source in _AUDITED_REFERENCE_CANDIDATE_PREPARATION_UPDATES
    merged = source in _AUDITED_REFERENCE_CANDIDATE_MERGE_UPDATES
    audit = (_AUDITED_REFERENCE_OPTIONAL_LISTENING_UPDATES if optional_listening else
             _AUDITED_REFERENCE_CANDIDATE_PREPARATION_UPDATES if preparation else
             _AUDITED_REFERENCE_CANDIDATE_MERGE_UPDATES if merged else
             _AUDITED_REFERENCE_CANDIDATE_UPDATES).get(source)
    if not isinstance(audit, dict):
        return None
    old_files, new_files = previous.get("files"), current.get("files")
    if (not isinstance(old_files, dict) or not isinstance(new_files, dict)
            or identity(old_files) != previous.get("computation_sha256")
            or identity(new_files) != current.get("computation_sha256")
            or current.get("computation_sha256") != audit.get("target_computation_sha256")
            or identity(previous.get("stages")) != audit.get("source_stages_sha256")
            or identity(current.get("stages")) != audit.get("target_stages_sha256")
            or not re.fullmatch(r"[0-9a-f]{64}", audit.get("evidence_sha256", ""))):
        return None
    changed = sorted(name for name in old_files.keys() | new_files.keys()
                     if old_files.get(name) != new_files.get(name))
    allowed = ({"reference_candidates.py", "studio_steps.py"} if preparation else
               {"reference_candidates.py"} if optional_listening else
               {"reference_candidates.py", "reference_voice_review.py", "resources/voice_design_options.json"})
    if merged:
        allowed.update({"pilot.py", "studio_steps.py"})
    if (changed != sorted(audit.get("changed_files", [])) or not changed or not set(changed).issubset(allowed)):
        return None
    return {"kind": "audited_reference_candidate_preparation_update" if preparation else
                    "audited_reference_optional_listening_update" if optional_listening else
                    "audited_reference_candidate_merge_update" if merged else "audited_reference_candidate_update", "changed_files": changed,
            "source_computation_sha256": previous["computation_sha256"],
            "target_computation_sha256": current["computation_sha256"],
            "evidence_sha256": audit["evidence_sha256"]}


_PREFLIGHT_QUALITY_RETRY_UPDATE = "audited_preflight_quality_retry_update"
_REFERENCE_GAP_FILTER_UPDATE = "audited_reference_candidate_gap_filter_update"
_PRODUCTION_SPEED_UPDATE = "audited_production_generation_recovery_update"
_TTS_DEVICE_UPDATE = "audited_adaptive_tts_runtime_update"
_HARD_PAUSE_AND_EDIT_UPDATE = "audited_hard_pause_and_phrase_edit_update"
_SHORT_CLONE_UPDATE = "audited_short_clone_duration_update"
_PRESERVED_CALL_UPDATES = {_PREFLIGHT_QUALITY_RETRY_UPDATE, _REFERENCE_GAP_FILTER_UPDATE,
                           _PRODUCTION_SPEED_UPDATE, _TTS_DEVICE_UPDATE, _HARD_PAUSE_AND_EDIT_UPDATE,
                           _SHORT_CLONE_UPDATE}
_TTS_DEVICE_UPDATE_FILES = ("call_generation_history.py", "hard_pilot.py", "hard_tts.py", "pilot.py",
    "reference_candidates.py", "studio_steps.py", "tts.py", "tts_cuda_graph.py", "tts_cuda_predictor.py", "tts_runtime.py")
_TTS_DEVICE_UPDATE_EVIDENCE = "e830e0b8b461e9cb851c891273c0d47b5f2cf3ac980228a46e57431790cfd1fd"
_TTS_DEVICE_UPDATE_REASON = "새 기준 목소리의 발화 길이를 먼저 확인하고, 장치와 생성량에 맞춰 실행 방식을 선택합니다. 저장된 음원과 검수 결과는 유지합니다."
_HARD_PAUSE_AND_EDIT_FILES = ("call_generation_history.py", "hard_pilot.py", "hard_tts.py", "pool_review.py", "studio_steps.py")
_HARD_PAUSE_AND_EDIT_EVIDENCE = "3f7d4f9cfeef96252d7096cafab5d977a0e2225b697187b30902f1eda89d6ddf"
_HARD_PAUSE_AND_EDIT_REASON = "유사어 음성 생성은 현재 음성을 저장한 뒤 멈춥니다. 기존 자료와 판정을 보존하고, 수정한 문구는 별도 생성 기록에서 처리합니다."
_SHORT_CLONE_UPDATE_FILES = ("call_generation_history.py", "hard_pilot.py", "hard_tts.py", "pool_review.py",
                             "studio_steps.py", "tts.py", "tts_runtime.py")
_SHORT_CLONE_UPDATE_REASON = "문구 길이에 맞춰 합성을 제한합니다. 통과한 음원과 검수 기록을 보존하고, 길이 제한에 걸린 유사어는 이어서 다시 생성할 수 있습니다."
_AUDITED_CALL_GENERATION_RECOVERY_UPDATES = {
    "73c276abd64814f55bdbe6ab300671aa4034fef59a78e2d810d3efdc22f0e58c": {
        "kind": _SHORT_CLONE_UPDATE,
        "source_stages_sha256": "dd49117e9e8172eb18e2dbca3923fc4477c5a69986dd9bf517389d4e66d8b908",
        "target_computation_sha256": "8afee598ba889e37c1f674144beefb6df6a3276baa586c51ceae31101d3412c7",
        "target_stages_sha256": "19310659eeb4919ed2a399539def3ee1419b425f5e552106b246a556ae23b187",
        "changed_files": _SHORT_CLONE_UPDATE_FILES,
        "evidence_sha256": "db66e04219bdc23e36dcdc87ff99ee24e2157556c56a388af7f67d64da3fad5d",
        "reason": _SHORT_CLONE_UPDATE_REASON,
    },
    "02af5c377728bd3c48ee90ee4ba1187f8478044078b5b3f95d831af036528996": {
        "kind": _SHORT_CLONE_UPDATE,
        "source_stages_sha256": "19b4d767e708d71736d606fa63af7851fb0203c1b7a03a51a8590406c47b59f6",
        "target_computation_sha256": "45401c91ace913d2339c4fe0986c19939b25a13122287dfd4266460469924a50",
        "target_stages_sha256": "b3e056a7fb306cff1e033801310a19b746dd0e144ea00b4a788088aacc37300b",
        "changed_files": _SHORT_CLONE_UPDATE_FILES,
        "evidence_sha256": "db66e04219bdc23e36dcdc87ff99ee24e2157556c56a388af7f67d64da3fad5d",
        "reason": _SHORT_CLONE_UPDATE_REASON,
    },
    "e3f4a61958b1fb0b54258d20df98bf432b1ed6934f004549798f0ff24fc827fe": {
        "kind": _HARD_PAUSE_AND_EDIT_UPDATE,
        "source_stages_sha256": "b369acf83d014505cfc7cb9b5490ca7e11b5d8183b6d4a206780aed6e5b7c2c9",
        "target_computation_sha256": "73c276abd64814f55bdbe6ab300671aa4034fef59a78e2d810d3efdc22f0e58c",
        "target_stages_sha256": "dd49117e9e8172eb18e2dbca3923fc4477c5a69986dd9bf517389d4e66d8b908",
        "changed_files": _HARD_PAUSE_AND_EDIT_FILES,
        "evidence_sha256": _HARD_PAUSE_AND_EDIT_EVIDENCE,
        "reason": _HARD_PAUSE_AND_EDIT_REASON,
    },
    "7e38de47a3ef2dc51cc683796ba233a4e8333274d1d0c6af3ea0d2ce3ef772e9": {
        "kind": _HARD_PAUSE_AND_EDIT_UPDATE,
        "source_stages_sha256": "b47b0802625e1cae0987b487ec2b649440d10e50083c0d02f505af74c37e1492",
        "target_computation_sha256": "02af5c377728bd3c48ee90ee4ba1187f8478044078b5b3f95d831af036528996",
        "target_stages_sha256": "19b4d767e708d71736d606fa63af7851fb0203c1b7a03a51a8590406c47b59f6",
        "changed_files": _HARD_PAUSE_AND_EDIT_FILES,
        "evidence_sha256": _HARD_PAUSE_AND_EDIT_EVIDENCE,
        "reason": _HARD_PAUSE_AND_EDIT_REASON,
    },
    "b80c403be0bf73b49a69a9ee3e7442833cf5c37adb32e04761cc846907f7e6ea": {
        "kind": _TTS_DEVICE_UPDATE,
        "source_stages_sha256": "30ff20fd0bae8b14c92b6c543e2e88d32659ad757e44369186411452f08de0cf",
        "target_computation_sha256": "e3f4a61958b1fb0b54258d20df98bf432b1ed6934f004549798f0ff24fc827fe",
        "target_stages_sha256": "b369acf83d014505cfc7cb9b5490ca7e11b5d8183b6d4a206780aed6e5b7c2c9",
        "changed_files": _TTS_DEVICE_UPDATE_FILES,
        "evidence_sha256": _TTS_DEVICE_UPDATE_EVIDENCE,
        "reason": _TTS_DEVICE_UPDATE_REASON,
    },
    "813ae94ce15c567568782cd3c7a072016742b821998b6d3bb882c8aa06afaaf7": {
        "kind": _TTS_DEVICE_UPDATE,
        "source_stages_sha256": "e89cbfd3048764f8ac04a647074b7ee71c1d5615f706454e3916cff17b7ce25e",
        "target_computation_sha256": "8eae8e3221ca4ee01f0cb71660e9b4c3ae2488410ff3c32031b4f8ff9bdbd11b",
        "target_stages_sha256": "365e671498a4ec2184449cd7ff4f5cc8dbb15b2dddbe46a2e7ab5aaa441b5c25",
        "changed_files": _TTS_DEVICE_UPDATE_FILES,
        "evidence_sha256": _TTS_DEVICE_UPDATE_EVIDENCE,
        "reason": _TTS_DEVICE_UPDATE_REASON,
    },
    # Exact CRLF/LF releases, covered by clone, generation recovery and CUDA runtime regressions.
    "bf68c3b1e395814d64b9fcaba8551a56648e46ee8852bbd177817fa8015e0fca": {
        "kind": _PRODUCTION_SPEED_UPDATE,
        "source_stages_sha256": "7770196a96718bedcc81d545dd48b378ff8a6d0d2f6fca8af400d2f622dbcff5",
        "target_computation_sha256": "b80c403be0bf73b49a69a9ee3e7442833cf5c37adb32e04761cc846907f7e6ea",
        "target_stages_sha256": "30ff20fd0bae8b14c92b6c543e2e88d32659ad757e44369186411452f08de0cf",
        "changed_files": ("call_generation_history.py", "clone_reference.py", "pilot.py", "tts.py", "tts_runtime.py"),
        "evidence_sha256": "f89e5d91a58325a6e88d44702416f3b064053f2325b4f1a4e6a60bf9bbf71cc5",
        "reason": "통과한 호출어 음원을 재사용하고, 긴 내부 무음 때문에 실패한 복제 입력을 별도 사본으로 정리합니다. 다른 목소리의 GPU 가속을 유지합니다.",
    },
    "ebac0156df82f62724274e0db29fc13ee82e0907392827c37d08b6009acc25a7": {
        "kind": _PRODUCTION_SPEED_UPDATE,
        "source_stages_sha256": "6e7f2df9a3bc96ab2e8a47788c24c98e3e834a2265706f4c9ad646d085fb6f9d",
        "target_computation_sha256": "813ae94ce15c567568782cd3c7a072016742b821998b6d3bb882c8aa06afaaf7",
        "target_stages_sha256": "e89cbfd3048764f8ac04a647074b7ee71c1d5615f706454e3916cff17b7ce25e",
        "changed_files": ("call_generation_history.py", "clone_reference.py", "pilot.py", "tts.py", "tts_runtime.py"),
        "evidence_sha256": "f89e5d91a58325a6e88d44702416f3b064053f2325b4f1a4e6a60bf9bbf71cc5",
        "reason": "통과한 호출어 음원을 재사용하고, 긴 내부 무음 때문에 실패한 복제 입력을 별도 사본으로 정리합니다. 다른 목소리의 GPU 가속을 유지합니다.",
    },
    "2a4c393dad188c1f800a5de8bd949ab9697f9a0ebbb99b751365431d5463682f": {
        "kind": _REFERENCE_GAP_FILTER_UPDATE,
        "source_stages_sha256": "b0d24c93f0c88f94442d23a7e790c8c7ec79e670f009168595c0f0d74b48c415",
        "target_computation_sha256": "bf68c3b1e395814d64b9fcaba8551a56648e46ee8852bbd177817fa8015e0fca",
        "target_stages_sha256": "7770196a96718bedcc81d545dd48b378ff8a6d0d2f6fca8af400d2f622dbcff5",
        "changed_files": ("reference_candidates.py",),
        "evidence_sha256": "55b6c650924a1469c97dd9cc060ad4af0c1df75e34d3644bcdd642ae25ca8093",
        "reason": "새 기준 목소리 후보의 발화 사이에 긴 무음이 있으면 다시 생성합니다. 저장된 후보와 검수 기록은 유지합니다.",
    },
    "0f7c4787fafed6a085981519df9d2c1ee89818f14b5c932e823a2072e0f0e710": {
        "kind": _REFERENCE_GAP_FILTER_UPDATE,
        "source_stages_sha256": "7d1ff0f79014d5ae1901fb3e9d96fecd04a8ada7b4bc62c58e9c7aec635a89c1",
        "target_computation_sha256": "ebac0156df82f62724274e0db29fc13ee82e0907392827c37d08b6009acc25a7",
        "target_stages_sha256": "6e7f2df9a3bc96ab2e8a47788c24c98e3e834a2265706f4c9ad646d085fb6f9d",
        "changed_files": ("reference_candidates.py",),
        "evidence_sha256": "55b6c650924a1469c97dd9cc060ad4af0c1df75e34d3644bcdd642ae25ca8093",
        "reason": "새 기준 목소리 후보의 발화 사이에 긴 무음이 있으면 다시 생성합니다. 저장된 후보와 검수 기록은 유지합니다.",
    },
    # CRLF and LF releases. Evidence is the normalized pilot regression test file.
    "013c7ca9e78aecb2a4568930341f3ea2d75c4257d0241bea1ccab1d3b2a5a0db": {
        "kind": _PREFLIGHT_QUALITY_RETRY_UPDATE,
        "source_stages_sha256": "2a6cce7e0c31a69d72e8b95b5f9db9bba28f9756a2c9fb630a8c64e063a3660f",
        "target_computation_sha256": "2a4c393dad188c1f800a5de8bd949ab9697f9a0ebbb99b751365431d5463682f",
        "target_stages_sha256": "b0d24c93f0c88f94442d23a7e790c8c7ec79e670f009168595c0f0d74b48c415",
        "changed_files": ("call_generation_history.py", "pilot.py", "tts.py"),
        "evidence_sha256": "a70940fdc9f24dbc099c1e3a2950058a5be7c897de66d784c0361e0546f7fe6c",
        "reason": "모든 기준 목소리의 첫 샘플을 시도한 뒤 실패한 샘플을 다시 생성합니다. 기존에 통과한 샘플은 보존합니다.",
    },
    "8c37266b4ba45b9e407aeca3d078be3d0a216936b1c1fd4d1f0573208a69fc51": {
        "kind": _PREFLIGHT_QUALITY_RETRY_UPDATE,
        "source_stages_sha256": "47f7319a980a8fbe42a973fd05dc463bbb12e5f219094db9040f1c80c54ac7ea",
        "target_computation_sha256": "0f7c4787fafed6a085981519df9d2c1ee89818f14b5c932e823a2072e0f0e710",
        "target_stages_sha256": "7d1ff0f79014d5ae1901fb3e9d96fecd04a8ada7b4bc62c58e9c7aec635a89c1",
        "changed_files": ("call_generation_history.py", "pilot.py", "tts.py"),
        "evidence_sha256": "a70940fdc9f24dbc099c1e3a2950058a5be7c897de66d784c0361e0546f7fe6c",
        "reason": "모든 기준 목소리의 첫 샘플을 시도한 뒤 실패한 샘플을 다시 생성합니다. 기존에 통과한 샘플은 보존합니다.",
    },
    "1a55d55a872bc02d08feb6709c24157c2f6ef8fd197502dd10e643469aed1db1": {
        "kind": _PREFLIGHT_QUALITY_RETRY_UPDATE,
        "source_stages_sha256": "05c07d33e0264ba7ef697e90dfc1a273c134efc065008a4bdbc65b44f14affb2",
        "target_computation_sha256": "013c7ca9e78aecb2a4568930341f3ea2d75c4257d0241bea1ccab1d3b2a5a0db",
        "target_stages_sha256": "2a6cce7e0c31a69d72e8b95b5f9db9bba28f9756a2c9fb630a8c64e063a3660f",
        "changed_files": ("pilot.py", "studio_steps.py"),
        "evidence_sha256": "efa74df63701653a7ac0fd149d03e3c4e706e48503d713f6398d3f4858cb59f1",
        "reason": "통과한 호출어 샘플을 보존하고 실패한 샘플을 같은 기준으로 다시 생성할 수 있습니다.",
    },
    "fe8a0de0868bed40f830651a07146a5bbc58cc7b77c2f245c8b4ecb3ebafb78b": {
        "kind": _PREFLIGHT_QUALITY_RETRY_UPDATE,
        "source_stages_sha256": "aecacf85cf420f3c5e946b49b2670415576e52d1d3cbfbd23269400e61b45216",
        "target_computation_sha256": "8c37266b4ba45b9e407aeca3d078be3d0a216936b1c1fd4d1f0573208a69fc51",
        "target_stages_sha256": "47f7319a980a8fbe42a973fd05dc463bbb12e5f219094db9040f1c80c54ac7ea",
        "changed_files": ("pilot.py", "studio_steps.py"),
        "evidence_sha256": "efa74df63701653a7ac0fd149d03e3c4e706e48503d713f6398d3f4858cb59f1",
        "reason": "통과한 호출어 샘플을 보존하고 실패한 샘플을 같은 기준으로 다시 생성할 수 있습니다.",
    },
    "6db73e2aedb147470d1f386e2482bfaa6aa4d5af63f25ef314864e0b2ee75d2e": {
        "kind": "audited_postgeneration_voice_repair_update",
        "source_stages_sha256": "5c757fbab706cf6ebb0126efa5d1d2ae374debd67590daa502e6782b78401b18",
        "target_computation_sha256": "8ec72f66469ab1ebbc7a58202bc39e68d75d0d8dcae4a1fbdd9e16dc220b9012",
        "target_stages_sha256": "37e5396812e3c28715d2818a51fa120c17834bcbdd4ef7f3fd2400601ae29c34",
        "changed_files": ("postgeneration_repair.py", "studio_steps.py"),
        "evidence_sha256": "40b6e3e4d8d297c4d6f8715913e555de6b9cae3454d505ec8acdec3d5653e165",
        "reason": "기존 적합 음원·판정과 생성 기록을 보존하고, 본검수에서 부적합한 목소리의 호출어만 다시 생성해 재검수합니다.",
    },
    "6431480661a735e7d43424958721adc6b9a602850bb08f6433a5924263d2af7d": {'kind': 'audited_preflight_autosave_update', 'source_stages_sha256': 'de2168f88958a953def0c2857aa7aa5c9d19852c888832874fdef78b03b140af', 'target_computation_sha256': '6db73e2aedb147470d1f386e2482bfaa6aa4d5af63f25ef314864e0b2ee75d2e', 'target_stages_sha256': '5c757fbab706cf6ebb0126efa5d1d2ae374debd67590daa502e6782b78401b18', 'changed_files': ['call_generation_history.py', 'clone_reference.py', 'pilot.py', 'reference_candidates.py', 'review.py', 'tts.py'], 'evidence_sha256': '6cc3e376ef231ab2811951511e0dc7616e3fc20f32b080e8d59fccaa51be92e5', 'reason': '기존 목소리·샘플·검수 기록은 보존하고 사전 검수를 항목별 자동 저장으로 바꿉니다. 새 기준 목소리는 원본을 보존한 채 긴 앞뒤 무음만 정리합니다.'},
    "37414060bd8360fe99e199d30beede76ab9be863aab56d57ff21f51895c7b44d": {
        "source_stages_sha256": "5dd679355fcac55872fa253b63df9337db2fb90acf4d70c281bfbac6296e3810",
        "target_computation_sha256": "6431480661a735e7d43424958721adc6b9a602850bb08f6433a5924263d2af7d",
        "target_stages_sha256": "de2168f88958a953def0c2857aa7aa5c9d19852c888832874fdef78b03b140af",
        "changed_files": ("clone_reference.py", "pilot.py", "studio_steps.py", "tts.py"),
        "evidence_sha256": "3d98904afa79beb9b3ac8937834785e2b196e84b95af8180e5929f31b911ba60",
    },
}


def _audited_call_generation_recovery_update(previous, current):
    source = previous.get("computation_sha256")
    audit = _AUDITED_CALL_GENERATION_RECOVERY_UPDATES.get(source)
    acquisition = None
    if audit is None:
        prior = _AUDITED_ACQUISITION_UPDATES.get(source)
        if prior:
            retry = _AUDITED_CALL_GENERATION_RECOVERY_UPDATES.get(prior["target_computation_sha256"])
            # Keep earlier download upgrades available through the exact shared release.
            if (retry and retry.get("kind") == _PREFLIGHT_QUALITY_RETRY_UPDATE
                    and retry["source_stages_sha256"] == prior["target_stages_sha256"]):
                audit = {**retry, "source_stages_sha256": prior["source_stages_sha256"],
                         "changed_files": set(retry["changed_files"]) | set(prior["changed_files"])}
                acquisition = prior["evidence_sha256"]
    if not isinstance(audit, dict):
        return None
    preceding = []
    seen = {source}
    while audit.get("kind") in _PRESERVED_CALL_UPDATES and audit["target_computation_sha256"] != current.get("computation_sha256"):
        intermediate = audit["target_computation_sha256"]
        if intermediate in seen:
            return None
        seen.add(intermediate)
        next_audit = _AUDITED_CALL_GENERATION_RECOVERY_UPDATES.get(intermediate)
        if (not next_audit or next_audit.get("kind") not in _PRESERVED_CALL_UPDATES
                or next_audit["source_stages_sha256"] != audit["target_stages_sha256"]):
            return None
        preceding.append(audit["evidence_sha256"])
        audit = {**next_audit, "source_stages_sha256": audit["source_stages_sha256"],
                 "changed_files": set(next_audit["changed_files"]) | set(audit["changed_files"])}
    old_files, new_files = previous.get("files"), current.get("files")
    if (not isinstance(old_files, dict) or not isinstance(new_files, dict)
            or identity(old_files) != source or identity(new_files) != current.get("computation_sha256")
            or identity(previous.get("stages", {})) != audit["source_stages_sha256"]
            or current.get("computation_sha256") != audit["target_computation_sha256"]
            or identity(current.get("stages", {})) != audit["target_stages_sha256"]
            or not re.fullmatch(r"[0-9a-f]{64}", audit.get("evidence_sha256", ""))):
        return None
    changed = sorted(name for name in old_files.keys() | new_files.keys()
                     if old_files.get(name) != new_files.get(name))
    if changed != sorted(audit["changed_files"]):
        return None
    return {"kind": audit.get("kind", "audited_call_generation_recovery_update"), "changed_files": changed,
            "source_computation_sha256": source,
            "target_computation_sha256": current["computation_sha256"],
            "evidence_sha256": audit["evidence_sha256"],
            **({"preceding_acquisition_evidence_sha256": acquisition} if acquisition else {}),
            **({"preceding_evidence_sha256": preceding} if preceding else {}),
            **({"reason": audit["reason"]} if audit.get("reason") else {})}


# Exact 0.14.3 source identity and computational fingerprint, audited before
# adding migration support. Other snapshot-less versions are never guessed.
_LEGACY_COMPATIBLE_CONTRACTS = {
    "9d05b6d391a18920f28c964cf8f12c26faec7c5f98152688c73a5a499b4dd141":
        "28f88142c4ab88361199fd2fae2ec1fca1ba863412c206fb0cd5e6b5515def14"}


# An acquisition or fixed-public-source validation update still changes
# computational files. It requires an audited, exact source/target pair, not a
# blanket exception for download or admission code.
# Final release fingerprints and the preserved-input equivalence receipt are
# filled only after the complete source tree has been frozen and tested.
_AUDITED_ACQUISITION_UPDATES = {
    # Exact CRLF and LF pairs in validation/steady_download_gain_v1.json.
    "a89dd8f89ed2534935a153104333b79181d0367292c4e46bd086a41b5d4ae77e": {
        "source_stages_sha256": "3b723b31d0a8e004620e79f6abdb67424fa3c2b85cae36c82e33cef4a59ab941",
        "target_computation_sha256": "1a55d55a872bc02d08feb6709c24157c2f6ef8fd197502dd10e643469aed1db1",
        "target_stages_sha256": "05c07d33e0264ba7ef697e90dfc1a273c134efc065008a4bdbc65b44f14affb2",
        "changed_files": ("downloads.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "b8d1c9b40abb91dbbe1500a6ab922f769e08bafbff5e375e2260e4cee328e829": {
        "source_stages_sha256": "8589b8bc6d86d7e04e33bdefbbb47a1216265092d074befd234cd62d6cdcd734",
        "target_computation_sha256": "1a55d55a872bc02d08feb6709c24157c2f6ef8fd197502dd10e643469aed1db1",
        "target_stages_sha256": "05c07d33e0264ba7ef697e90dfc1a273c134efc065008a4bdbc65b44f14affb2",
        "changed_files": ("downloads.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "4c6fdddc4349ac998869657de3066a4c143a36369275583ae6dd4fe1fd8b6978": {
        "source_stages_sha256": "56910287134bf8f3688743b6f11c54f6bf3dc5c14b1778e84f3dd6357f79d4dd",
        "target_computation_sha256": "1a55d55a872bc02d08feb6709c24157c2f6ef8fd197502dd10e643469aed1db1",
        "target_stages_sha256": "05c07d33e0264ba7ef697e90dfc1a273c134efc065008a4bdbc65b44f14affb2",
        "changed_files": ("downloads.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "0002ac6e810f3656cd0ba4400a9f434b088e936c1f7f69ffb1311e251ca79a3e": {
        "source_stages_sha256": "ba58808e7fa0de597f6a97b8b60800272b403d0887259b6b63ddbacdc691dfdf",
        "target_computation_sha256": "1a55d55a872bc02d08feb6709c24157c2f6ef8fd197502dd10e643469aed1db1",
        "target_stages_sha256": "05c07d33e0264ba7ef697e90dfc1a273c134efc065008a4bdbc65b44f14affb2",
        "changed_files": ("downloads.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "1098e002acf28cfa8d863b0dd6701a1b3c366de19f3267ef7c3eaf380bef402f": {
        "source_stages_sha256": "5bb03ab00820d47d6d0bd4bd6cb20aa107c88533c0b543b567aefe672536a8c3",
        "target_computation_sha256": "1a55d55a872bc02d08feb6709c24157c2f6ef8fd197502dd10e643469aed1db1",
        "target_stages_sha256": "05c07d33e0264ba7ef697e90dfc1a273c134efc065008a4bdbc65b44f14affb2",
        "changed_files": ("downloads.py", "gpu_runtime_install.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "e93c1365da51c7777ab12fa9a6982418cc508df49bc95577c36c63c6a228af71": {
        "source_stages_sha256": "b7973889bfc2002f19fb8568daf72a2bc18c867ba297addb9f33965698b5f625",
        "target_computation_sha256": "fe8a0de0868bed40f830651a07146a5bbc58cc7b77c2f245c8b4ecb3ebafb78b",
        "target_stages_sha256": "aecacf85cf420f3c5e946b49b2670415576e52d1d3cbfbd23269400e61b45216",
        "changed_files": ("downloads.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "5adf2d4c54e21988777354b18cbaec0ed7b41426c7b397bd8cd8066061fe99da": {
        "source_stages_sha256": "35990c7529bad56c4ae9605f2fd3abc050b916dc271063b873f96575e90dad2e",
        "target_computation_sha256": "fe8a0de0868bed40f830651a07146a5bbc58cc7b77c2f245c8b4ecb3ebafb78b",
        "target_stages_sha256": "aecacf85cf420f3c5e946b49b2670415576e52d1d3cbfbd23269400e61b45216",
        "changed_files": ("downloads.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "688c877c6a38656dae27c34a209e8623c7a171277aba91a5973e7f65986b9183": {
        "source_stages_sha256": "7b464f3270916a7e65359731791f8d636514156b77ab6bd92b0b3e23ec12a720",
        "target_computation_sha256": "fe8a0de0868bed40f830651a07146a5bbc58cc7b77c2f245c8b4ecb3ebafb78b",
        "target_stages_sha256": "aecacf85cf420f3c5e946b49b2670415576e52d1d3cbfbd23269400e61b45216",
        "changed_files": ("downloads.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "cc89568eca719ab7a44cd752ea14a1d9a5929c2548b70c71b3158eb3d8e90e6e": {
        "source_stages_sha256": "f17e93b18f2858bb895d47dc58706373a8894d3919a132929accc472ffbd75ed",
        "target_computation_sha256": "fe8a0de0868bed40f830651a07146a5bbc58cc7b77c2f245c8b4ecb3ebafb78b",
        "target_stages_sha256": "aecacf85cf420f3c5e946b49b2670415576e52d1d3cbfbd23269400e61b45216",
        "changed_files": ("downloads.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    "7ce9423ef77c82e8517ec2218298ba4dac15d86bda010ea7ee8f84fbc306193d": {
        "source_stages_sha256": "9c174445612be55c8f1918b4f28d85e53cfe40c835a900fb4beae63937584c1d",
        "target_computation_sha256": "fe8a0de0868bed40f830651a07146a5bbc58cc7b77c2f245c8b4ecb3ebafb78b",
        "target_stages_sha256": "aecacf85cf420f3c5e946b49b2670415576e52d1d3cbfbd23269400e61b45216",
        "changed_files": ("downloads.py", "gpu_runtime_install.py", "material_downloads.py",),
        "evidence_sha256": "6cd0caafc69b0dad12a30b644c880a4e01a8e888c52dde1e96e893a98e2442c7",
    },
    # Exact non-material VoiceDesign option pin exclusion; all source evidence stays frozen.
    '8ec72f66469ab1ebbc7a58202bc39e68d75d0d8dcae4a1fbdd9e16dc220b9012': {'source_stages_sha256': '37e5396812e3c28715d2818a51fa120c17834bcbdd4ef7f3fd2400601ae29c34', 'target_computation_sha256': '1770934c2cf9b6e4e84edd532d1591991836f69604a7930cb6da6f3c199917f6', 'target_stages_sha256': '0e766b081f2651106fcb613fcbfd0208c4527a2974714e25068c6e25350e3a8d', 'changed_files': ['material_policy.py'], 'evidence_sha256': '807cb103d36fd144d7834ca803c0e1d3d3d8e89d941f3496723fa60ac54ef26f'},
    "04d4bd5dcfa9667ff2a650e4163007181fafe9b0cdd2e8cc72ad3e9526380d04": {
        "source_stages_sha256": "aef7b4226a131faa19df24a46220015e901d696f3c130fb67064114fbb2b38de",
        "target_computation_sha256": "9074dae60dd74e2439198457ecbfb639df5a418831a2d73937feae53ee22de70",
        "target_stages_sha256": "a01c4fcc065be2c5dd003f82fbe9c3d630a3e7a840d4c0da935c2551b51c702c",
        "changed_files": ('downloads.py', 'evaluation_materials.py', 'evaluation_rir.py', 'material_downloads.py', 'official_music.py', 'studio_data.py', 'studio_steps.py'),
        "evidence_sha256": "250073e4bae086eefaf11e1a00a57baf169fcbff8376a0dea0e4ff12196c818c",
    },
    # Exact 0.24.0 -> 0.24.1 original-owner validation repair.
    "41e7cbd1606ebbed420f5b07f971296207d263ed878acbab3d26a7b388f9edec": {'source_stages_sha256': 'f13dad4d451cefc5269ff1f1bad5e9f4a740bbd97cc7b25298b51c67fa5dca7e', 'target_computation_sha256': '190472c48c47978effa8a0360fd56287ca72c8c250e321619bbe00984f518ccb', 'target_stages_sha256': '24b984a10bd10d23663ef9e463286730fbd51ea0f658235b363e0a09b2cdf966', 'changed_files': ('material_policy.py',), 'evidence_sha256': '30765776c7006abc7630249662f36039bbf2f7080d520dc412d43b2a9e98e0b6'},
    # Exact GPU-required evaluation / Windows publication repair.
    "190472c48c47978effa8a0360fd56287ca72c8c250e321619bbe00984f518ccb": {'source_stages_sha256': '24b984a10bd10d23663ef9e463286730fbd51ea0f658235b363e0a09b2cdf966', 'target_computation_sha256': '93eb771702f0dce745787f0e1493d0150118ea652896d22521c649f08e03f0a1', 'target_stages_sha256': '8f4ca49e07e13b564543574f39649dd0ea725267152bb5fd017bcc35dffa82d3', 'changed_files': ('evaluation_backend.py', 'gpu_runtime_install.py', 'studio_steps.py'), 'evidence_sha256': '9010a49f2879a605120a816d6e6847ec97428da7439856ad3f2fe8278b10afd4'},
}
_DEVICE_SCORING_UPDATE_FILES = ("evaluate.py", "evaluation_backend.py", "gpu_evaluation.py", "studio_steps.py")
_DEVICE_SCORING_UPDATE_EVIDENCE = "a785daaa8a9bddd63d4085a4008abf5404580d80c75b3b020a1cff24e8c0a889"
# Exact archive, installed and checkout transitions. Earlier artifacts stay bound to their original
# producer and the evaluator accepts only checkpoints from the selected device.
_AUDITED_DEVICE_SCORING_UPDATES = {
    "44f052c866346c8b7bf64d46ceecb0e7c48a388839113517afcffbf8bfa14c94": (
        "19357b8698c6e2c88ad0edd1263b583388ca912f7cd578dc0df6cc76f87963c6",
        "b0f78379936e78ef37ee0423a823890a4d7920e2315adddd3fd19f608927765d",
        "424f2d50c7a4934f1f4ba9fa658ad3e10280c8add9d210759e39a98228e42ea8",
    ),
    "3a183cff9f4e4ca9d803f12252328c484b3b321bc6b630ce3ed7c3bba26767ad": (
        "c8bf31ed4a262beb73215905bfc103dcdc23669fd33112647380b49466a7f105",
        "d0a57b31dc4f382f2311b8f7b4245254313ae78b22397fbce52507ac4e1a1996",
        "d33648c7a5c26cf266b45d36d21e3c32c71fdcbde204d8f53b7ec832686d2fcf",
    ),
    "f25a46ac9977e15a0a4baa6c01aad750c98c3c1c12c7f8434f5ca56c6120a0d0": (
        "3c3de079ba18c586073ef8d01c375632e82cfd6cb4bcff32bb12d7f2068bc19b",
        "d793146f66220c271b0acce7ec0f5ef90cbbc924620d81f7261b1b50b934898e",
        "080558a7338d546ab06619e2709482a886cdf7f68be522bfbe1aab545d22569f",
    ),
}
_ENDING_REPAIR_UPDATE_FILES = ("pilot.py", "postgeneration_repair.py", "review.py", "studio_steps.py", "tts_runtime.py")
_ENDING_REPAIR_UPDATE_EVIDENCE = "d8af805e43d77bebe78b5613f3b05a19668c587432d06125df0a9eb8b5080188"
_AUDITED_ENDING_REPAIR_UPDATES = {
    "b0f78379936e78ef37ee0423a823890a4d7920e2315adddd3fd19f608927765d": (
        "424f2d50c7a4934f1f4ba9fa658ad3e10280c8add9d210759e39a98228e42ea8",
        "b7a0a4edd404148982f042eb56147ed7585ddd694b5baec2d0b225422dc1f695",
        "08218668f0934896c38a3f24c44146a294e896c4ebddbb5df19a1e963325ee19",
    ),
    "d0a57b31dc4f382f2311b8f7b4245254313ae78b22397fbce52507ac4e1a1996": (
        "d33648c7a5c26cf266b45d36d21e3c32c71fdcbde204d8f53b7ec832686d2fcf",
        "40cb1a8286cb3df6ef87cbd784ff2b8cf21b4bcd61368dca49406c11899a84cb",
        "3967fb71da59d3790cfc920713b9f3583e3e7a2c62cae297927787d136f9159d",
    ),
    "d793146f66220c271b0acce7ec0f5ef90cbbc924620d81f7261b1b50b934898e": (
        "080558a7338d546ab06619e2709482a886cdf7f68be522bfbe1aab545d22569f",
        "b177bceeda1098bcdace0c9dcf9cab3c499c1445c0818a6cb92410dc20728d2b",
        "634b7dbe9860a5d437df0edb3f817597e6ab4499a4e7db0b2e601c9a7dba3040",
    ),
}
_SYNTHESIS_QUALITY_UPDATE_FILES = ("pilot.py", "postgeneration_repair.py", "reference_attempt.py", "review.py",
                                   "tts_runtime.py")
_SYNTHESIS_QUALITY_UPDATE_EVIDENCE = "d9b109787444f082220d964e097517484f7cb1adea825a4e15d604581e914761"
# Exact archive and checkout variants preserve completed stages and verify
# the existing journals before applying the new rules to future attempts.
_AUDITED_SYNTHESIS_QUALITY_UPDATES = {
    "db7d2ded47badd9f205e00807cfef9d580c302b615111fa4dc50c02529dff969": (
        "2a4902cb809741733f293611805911783d5f4203bf1b5ae04bb8e9439c8c6dfd",
        "7a04d315b8e71f55a4b406640c8e0a8d3ccada6c98e2d80ec1d78a5fd462f532",
        "0c56641815115d80d05318831d29163d3abee9d8b479d690868e9173354995d2",
    ),
    "896ae8521789c8fc1b4557866610e48b8590849b89e28dba6ad893baf84b3a89": (
        "84772686839fe0fc6560e2ec97a74bed6a98d715f076a0a0818604b9d91c3b02",
        "6566f2fb916b3804f85eabc070959f078b8f89ec29a859a05246f067090e30fb",
        "34a56629ffc9e4848828a006973e4728590c94751b5928f22138708b2b0d9567",
    ),
    "b7a0a4edd404148982f042eb56147ed7585ddd694b5baec2d0b225422dc1f695": (
        "08218668f0934896c38a3f24c44146a294e896c4ebddbb5df19a1e963325ee19",
        "2a6e60e76bef456ee7a8710d0cec2f47b519b801ea5f72719a1c1ce7ab83d854",
        "8b8bfdf7c11186114d06414f929d3f3795a0f013adcc9c4cae6195fd2be171cb",
    ),
    "40cb1a8286cb3df6ef87cbd784ff2b8cf21b4bcd61368dca49406c11899a84cb": (
        "3967fb71da59d3790cfc920713b9f3583e3e7a2c62cae297927787d136f9159d",
        "16bd6ff1b84fdb0090de4c43d7bb6ca3fd39d23ff2aeaab199c24b1f9532d0dd",
        "4d0865d6a9314eff1a8e55a1c91e1a3a3be4034a04ed674abcb62ffc568e3f71",
    ),
    "b177bceeda1098bcdace0c9dcf9cab3c499c1445c0818a6cb92410dc20728d2b": (
        "634b7dbe9860a5d437df0edb3f817597e6ab4499a4e7db0b2e601c9a7dba3040",
        "4001b1f190fd86d2cc7d79832ae5376e4c3327c895df86cf4090035d1f2375c8",
        "cafe0373b50ec788c143ddfe2835334a08a63aa32b07324356c2847c2294f961",
    ),
}
_CUDA_WORKFLOW_UPDATE_FILES = ("gpu_features.py", "pilot.py", "postgeneration_repair.py", "studio_steps.py",
                               "tts_cuda_graph.py", "tts_cuda_predictor.py", "tts_runtime.py")
_CUDA_WORKFLOW_UPDATE_EVIDENCE = "a8bd1acfabc17c150333a8f42ef14376a7dcc3427dc1add5d9379758eddc799a"
_GPU_PIPELINE_UPDATE_FILES = (
    "calibration.py", "checkpoint_io.py", "evaluate.py", "evaluation_workers.py", "features.py",
    "gpu_evaluation.py", "paired.py", "pilot.py", "reference_attempt.py", "reference_candidates.py", "studio_steps.py",
)
_GPU_PIPELINE_UPDATE_EVIDENCE = "a2e4b8ba8d47292b0b4bc49b1dc98be0bdd65b0dd083e31998a7e49022ecf705"
_AUDITED_GPU_PIPELINE_UPDATES = {
    source: {
        "source_stages_sha256": source_stages, "target_computation_sha256": target,
        "target_stages_sha256": target_stages, "changed_files": _GPU_PIPELINE_UPDATE_FILES,
        "evidence_sha256": _GPU_PIPELINE_UPDATE_EVIDENCE,
    }
    for source, source_stages, target, target_stages in (
        (
            "fc8f6535b70620c9e30ab69d6f151aed8dc4b430382fbf49bffc1a6fbe8ef54e",
            "f3c26d66ed2cc86289042f4e9db409201252a75e1f7c00faf59f67ce30a322f0",
            "6eff1f3cbcef4f8209623de9eab1abeb5b058b4f8cf4bd82895506df1df7343d",
            "3b85487d8010c66f8e936c93c2fb5c6fb5e81e2a8aeffd2f8e81e475f538e56d",
        ),
        (
            "67fed88c37d16b596c136f4146c9fc9f2cc5c57c28308eacfa28f4e4bdc86b2e",
            "c184388ec90a3a74c02761855d0fda62c440ca059bcd4bc3e0eb8c4421d0edc9",
            "72f64306915b5806a3ac16b269b5bbee06441510a2e997f0eb9d3a11bed6d433",
            "f14f752fc3fb81f36ad21f4cabcd2a03fdaa407798a4154b8fe088eacfb3a087",
        ),
        (
            "59d22e4b989411e1475ab437d3122c4578be28c780b1fb82d42fa1720302b53a",
            "7281936d3b90aaec6f6215cbd008648c5e20da56e958fe77760808f3221c0088",
            "ae346401a8c2296490f882929f63b25e548a0098fa6dfcc62ac1968612d11802",
            "f12c75816ea2c253ba8a7a676cb9fea7aaf7ec119610893e6648e6ec0c2e67cf",
        ),
        (
            "5e45e23221acaaeb22e5922918b621adcc0861d8d7aeada4234c05e1d0e65317",
            "d08a6bfc67a9d1ee11d5254d6891430c871aa709ef769c13b51f4a8c4b9147a9",
            "aa70d676ed56d85ea8f03bd6d89a0756b937a6cfa9d4d45bc8a1fc47083eb644",
            "e30f516dfe3aa53824b6b2791c4ab2d534cc0865d13b755ade912ba72276867a",
        ),
    )
}
# Verify both installed packages and the Unix/Windows checkout forms. New
# call scopes bind the GPU batch policy; started scopes keep their original
# journal, and feature caches retain their bound frontend.
_AUDITED_CUDA_WORKFLOW_UPDATES = {
    "2a6e60e76bef456ee7a8710d0cec2f47b519b801ea5f72719a1c1ce7ab83d854": (
        "8b8bfdf7c11186114d06414f929d3f3795a0f013adcc9c4cae6195fd2be171cb",
        "fc8f6535b70620c9e30ab69d6f151aed8dc4b430382fbf49bffc1a6fbe8ef54e",
        "f3c26d66ed2cc86289042f4e9db409201252a75e1f7c00faf59f67ce30a322f0",
    ),
    "16bd6ff1b84fdb0090de4c43d7bb6ca3fd39d23ff2aeaab199c24b1f9532d0dd": (
        "4d0865d6a9314eff1a8e55a1c91e1a3a3be4034a04ed674abcb62ffc568e3f71",
        "67fed88c37d16b596c136f4146c9fc9f2cc5c57c28308eacfa28f4e4bdc86b2e",
        "c184388ec90a3a74c02761855d0fda62c440ca059bcd4bc3e0eb8c4421d0edc9",
    ),
    "7a04d315b8e71f55a4b406640c8e0a8d3ccada6c98e2d80ec1d78a5fd462f532": (
        "0c56641815115d80d05318831d29163d3abee9d8b479d690868e9173354995d2",
        "59d22e4b989411e1475ab437d3122c4578be28c780b1fb82d42fa1720302b53a",
        "7281936d3b90aaec6f6215cbd008648c5e20da56e958fe77760808f3221c0088",
    ),
    "6566f2fb916b3804f85eabc070959f078b8f89ec29a859a05246f067090e30fb": (
        "34a56629ffc9e4848828a006973e4728590c94751b5928f22138708b2b0d9567",
        "5e45e23221acaaeb22e5922918b621adcc0861d8d7aeada4234c05e1d0e65317",
        "d08a6bfc67a9d1ee11d5254d6891430c871aa709ef769c13b51f4a8c4b9147a9",
    ),
}
_ACQUISITION_UPDATE_FILES = {
    "downloads.py", "download_control.py", "material_downloads.py", "studio_data.py",
    "evaluation_materials.py", "evaluation_rir.py", "studio_evaluation_data.py", "official_music.py", "studio_steps.py",
    "material_policy.py", "evaluation_backend.py", "gpu_runtime_install.py",
}

# Only the audited reference-bank expansion can rebind this release. Existing
# generation code, reference waveforms and evaluation families stay unchanged.
_AUDITED_REFERENCE_UPDATES = {
    "9074dae60dd74e2439198457ecbfb639df5a418831a2d73937feae53ee22de70": {
        "source_stages_sha256": "a01c4fcc065be2c5dd003f82fbe9c3d630a3e7a840d4c0da935c2551b51c702c",
        "target_computation_sha256": "5c883156eb3b70a0ff3dffb0b469d6281add62884c9891f3aff0f43c5691b289",
        "target_stages_sha256": "a85ec45815ccc7ba85a2c9a82ab8960280bed3e8d77d36fb33ec9e3cb07e3abe",
        "evidence_sha256": "7592afc3d3c2d85512d7a7aed1b54ee12e2a96c2f91260b8d873c413c4bd4df3",
    },
}

# Reference admission changes approval provenance, never the generated audio or
# the mandatory pronunciation pilot. Only frozen, tested release pairs qualify.
_AUDITED_REFERENCE_ADMISSION_UPDATES = {
    "1df90740a1b663b970b81042f570ae7e614fe09ab723f4d6242e60e6743902d1": {
        "source_stages_sha256": "ccbc03ebd7c3c608bfa83184fbff9bc81001d2345047c473d78fc1c1e694e4e3",
        "target_computation_sha256": "744dedd32fdbeed761227caf17b89b10e679122130557c575075d1aa74e25d18",
        "target_stages_sha256": "e1dbe0d98f0cd2b765f8e4115f068a6d3cb7c1f28ed8ba59691020b2ca4e78b5",
        "changed_files": ("reference_bank.py", "reference_qc.py", "studio_steps.py"),
        # Canonical JSON identity of docs/reference_admission_0.21.0_audit.json.
        "evidence_sha256": "2aeb248eadb1a676619b940b1d765cb31f1325c7b0cce266c9897cdd44a49180",
    },
}


def _audited_reference_admission_update(previous, current):
    audit = _AUDITED_REFERENCE_ADMISSION_UPDATES.get(previous.get("computation_sha256"))
    if not isinstance(audit, dict):
        return None
    old_files, new_files = previous.get("files"), current.get("files")
    if (previous.get("schema_version") != 1 or current.get("schema_version") != 1
            or not isinstance(old_files, dict) or not isinstance(new_files, dict)
            or identity(old_files) != previous.get("computation_sha256")
            or identity(new_files) != current.get("computation_sha256")
            or current.get("computation_sha256") != audit.get("target_computation_sha256")
            or identity(previous.get("stages")) != audit.get("source_stages_sha256")
            or identity(current.get("stages")) != audit.get("target_stages_sha256")):
        return None
    changed = sorted(name for name in old_files.keys() | new_files.keys()
                     if old_files.get(name) != new_files.get(name))
    allowed = {"reference_qc.py", "reference_bank.py", "review.py", "studio_steps.py"}
    if (not changed or changed != sorted(audit.get("changed_files", ()))
            or not set(changed).issubset(allowed)
            or not re.fullmatch(r"[0-9a-f]{64}", audit.get("evidence_sha256", ""))):
        return None
    return {"kind": "audited_reference_admission_update", "changed_files": changed,
            "source_computation_sha256": previous["computation_sha256"],
            "target_computation_sha256": current["computation_sha256"],
            "evidence_sha256": audit["evidence_sha256"]}


_AUDITED_PILOT_UPDATES = {
    "744dedd32fdbeed761227caf17b89b10e679122130557c575075d1aa74e25d18": {
        "source_stages_sha256": "e1dbe0d98f0cd2b765f8e4115f068a6d3cb7c1f28ed8ba59691020b2ca4e78b5",
        "target_computation_sha256": "194ed2bcfda035f24009c11d6a9b71f6cd79639f9a5e8a03361ca4466db4ac4c",
        "target_stages_sha256": "3a137e646251e373319242ac3c518999a06d8ab430fe5dff66c2e50516b7ec8a",
        # Canonical JSON identity of docs/pilot_one_per_voice_0.22.0_audit.json.
        "evidence_sha256": "720ef26f5f850ed9e35a8bd4d20f55deb2d22a97ba917e77c904caa1a4acd6d7",
    },
}


def _audited_pilot_update(previous, current):
    audit = _AUDITED_PILOT_UPDATES.get(previous.get("computation_sha256"))
    if not isinstance(audit, dict):
        return None
    old_files, new_files = previous.get("files"), current.get("files")
    if (previous.get("schema_version") != 1 or current.get("schema_version") != 1
            or not isinstance(old_files, dict) or not isinstance(new_files, dict)
            or identity(old_files) != previous.get("computation_sha256")
            or identity(new_files) != current.get("computation_sha256")
            or current.get("computation_sha256") != audit.get("target_computation_sha256")
            or identity(previous.get("stages")) != audit.get("source_stages_sha256")
            or identity(current.get("stages")) != audit.get("target_stages_sha256")):
        return None
    changed = sorted(name for name in old_files.keys() | new_files.keys()
                     if old_files.get(name) != new_files.get(name))
    if (changed != ["pilot.py", "studio_steps.py"]
            or not re.fullmatch(r"[0-9a-f]{64}", audit.get("evidence_sha256", ""))):
        return None
    return {"kind": "audited_one_call_per_training_voice", "changed_files": changed,
            "source_computation_sha256": previous["computation_sha256"],
            "target_computation_sha256": current["computation_sha256"],
            "evidence_sha256": audit["evidence_sha256"]}


_AUDITED_HARD_PER_PHRASE_UPDATES = {
    "194ed2bcfda035f24009c11d6a9b71f6cd79639f9a5e8a03361ca4466db4ac4c": {
        "source_stages_sha256": "3a137e646251e373319242ac3c518999a06d8ab430fe5dff66c2e50516b7ec8a",
        "target_computation_sha256": "de8c59b13dd11d3f0688409c091c79016f27453a5d849d6b596bf31b6865758a",
        "target_stages_sha256": "e73d5b7a8280e34852bf33090ea1f2d69ff46d79470e1bd82549480d2f20c0a5",
        # Canonical JSON identity of docs/hard_per_phrase_0.23.0_audit.json.
        "evidence_sha256": "1a129b6eeebe366dce54b763acd4132c4e37c4cca125b059c12b01d509be0c81",
    },
}


def _audited_hard_per_phrase_update(previous, current):
    """Only a tested, pinned release may change an unstarted Hard budget."""
    audit = _AUDITED_HARD_PER_PHRASE_UPDATES.get(previous.get("computation_sha256"))
    if not isinstance(audit, dict):
        return None
    old_files, new_files = previous.get("files"), current.get("files")
    if (previous.get("schema_version") != 1 or current.get("schema_version") != 1
            or not isinstance(old_files, dict) or not isinstance(new_files, dict)
            or identity(old_files) != previous.get("computation_sha256")
            or identity(new_files) != current.get("computation_sha256")
            or current.get("computation_sha256") != audit.get("target_computation_sha256")
            or identity(previous.get("stages")) != audit.get("source_stages_sha256")
            or identity(current.get("stages")) != audit.get("target_stages_sha256")):
        return None
    changed = sorted(name for name in old_files.keys() | new_files.keys()
                     if old_files.get(name) != new_files.get(name))
    if (changed != ["hard_tts.py", "pool_review.py", "studio_steps.py"]
            or not re.fullmatch(r"[0-9a-f]{64}", audit.get("evidence_sha256", ""))):
        return None
    return {"kind": "audited_hard_per_phrase_update", "changed_files": changed,
            "source_computation_sha256": previous["computation_sha256"],
            "target_computation_sha256": current["computation_sha256"],
            "evidence_sha256": audit["evidence_sha256"]}


_AUDITED_HARD_REVIEW_UPDATES = {
    "de8c59b13dd11d3f0688409c091c79016f27453a5d849d6b596bf31b6865758a": {
        "source_stages_sha256": "e73d5b7a8280e34852bf33090ea1f2d69ff46d79470e1bd82549480d2f20c0a5",
        "target_computation_sha256": "41e7cbd1606ebbed420f5b07f971296207d263ed878acbab3d26a7b388f9edec",
        "target_stages_sha256": "f13dad4d451cefc5269ff1f1bad5e9f4a740bbd97cc7b25298b51c67fa5dca7e",
        "evidence_sha256": "e0227e6cb109e7479b9aa10f4f721cbe1b072b4ee665ff2f3e6e896e647bfd8b",
    },
}


def _audited_hard_review_update(previous, current):
    """A release-bound review change cannot relax an unrelated computation."""
    audit = _AUDITED_HARD_REVIEW_UPDATES.get(previous.get("computation_sha256"))
    if not isinstance(audit, dict):
        return None
    old_files, new_files = previous.get("files"), current.get("files")
    if (previous.get("schema_version") != 1 or current.get("schema_version") != 1
            or not isinstance(old_files, dict) or not isinstance(new_files, dict)
            or identity(old_files) != previous.get("computation_sha256")
            or identity(new_files) != current.get("computation_sha256")
            or current.get("computation_sha256") != audit.get("target_computation_sha256")
            or identity(previous.get("stages")) != audit.get("source_stages_sha256")
            or identity(current.get("stages")) != audit.get("target_stages_sha256")):
        return None
    changed = sorted(name for name in old_files.keys() | new_files.keys()
                     if old_files.get(name) != new_files.get(name))
    if (changed != ["pool_review.py", "studio_steps.py"]
            or not re.fullmatch(r"[0-9a-f]{64}", audit.get("evidence_sha256", ""))):
        return None
    return {"kind": "audited_one_hard_representative_per_phrase", "changed_files": changed,
            "source_computation_sha256": previous["computation_sha256"],
            "target_computation_sha256": current["computation_sha256"],
            "evidence_sha256": audit["evidence_sha256"]}


def _audited_reference_update(previous, current):
    audit = _AUDITED_REFERENCE_UPDATES.get(previous.get("computation_sha256"))
    if not isinstance(audit, dict):
        return None
    old_files, new_files = previous.get("files"), current.get("files")
    if (not isinstance(old_files, dict) or not isinstance(new_files, dict)
            or identity(old_files) != previous.get("computation_sha256")
            or identity(new_files) != current.get("computation_sha256")
            or current.get("computation_sha256") != audit.get("target_computation_sha256")
            or identity(previous.get("stages")) != audit.get("source_stages_sha256")
            or identity(current.get("stages")) != audit.get("target_stages_sha256")):
        return None
    changed = sorted(name for name in old_files.keys() | new_files.keys()
                     if old_files.get(name) != new_files.get(name))
    if changed != ["project.py", "studio_steps.py"]:
        return None
    evidence = audit.get("evidence_sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", evidence):
        return None
    return {"kind": "audited_reference_budget_update", "changed_files": changed,
            "source_computation_sha256": previous["computation_sha256"],
            "target_computation_sha256": current["computation_sha256"],
            "evidence_sha256": evidence}


def _audited_acquisition_update(previous, current):
    """Return the audit for an exact stage update that preserves stored work."""
    source = previous.get("computation_sha256")
    cuda_workflow = _AUDITED_CUDA_WORKFLOW_UPDATES.get(source)
    synthesis_quality = _AUDITED_SYNTHESIS_QUALITY_UPDATES.get(source)
    ending_repair = _AUDITED_ENDING_REPAIR_UPDATES.get(source)
    device_scoring = _AUDITED_DEVICE_SCORING_UPDATES.get(source)
    pipeline = _AUDITED_GPU_PIPELINE_UPDATES.get(source)
    pipeline_files = set(_GPU_PIPELINE_UPDATE_FILES)
    if not pipeline and cuda_workflow:
        source_stages, intermediate, intermediate_stages = cuda_workflow
        next_audit = _AUDITED_GPU_PIPELINE_UPDATES.get(intermediate)
        if (next_audit and next_audit["source_stages_sha256"] == intermediate_stages
                and next_audit["target_computation_sha256"] == current.get("computation_sha256")):
            pipeline = dict(next_audit, source_stages_sha256=source_stages,
                            prior_evidence_sha256=_CUDA_WORKFLOW_UPDATE_EVIDENCE,
                            changed_files=sorted(set(next_audit["changed_files"]) | set(_CUDA_WORKFLOW_UPDATE_FILES)))
            pipeline_files = pipeline_files | set(_CUDA_WORKFLOW_UPDATE_FILES)
    if pipeline:
        audit = pipeline
        allowed_files = pipeline_files
        kind = "audited_gpu_pipeline_update"
    elif cuda_workflow:
        old_stages, new_computation, new_stages = cuda_workflow
        allowed_files = _CUDA_WORKFLOW_UPDATE_FILES
        audit = dict(source_stages_sha256=old_stages, target_computation_sha256=new_computation,
                     target_stages_sha256=new_stages, changed_files=allowed_files,
                     evidence_sha256=_CUDA_WORKFLOW_UPDATE_EVIDENCE)
        kind = "audited_cuda_workflow_update"
    elif synthesis_quality:
        old_stages, new_computation, new_stages = synthesis_quality
        allowed_files = _SYNTHESIS_QUALITY_UPDATE_FILES
        audit = dict(source_stages_sha256=old_stages, target_computation_sha256=new_computation,
                     target_stages_sha256=new_stages, changed_files=allowed_files,
                     evidence_sha256=_SYNTHESIS_QUALITY_UPDATE_EVIDENCE)
        kind = "audited_synthesis_quality_update"
    elif ending_repair or device_scoring:
        old_stages, new_computation, new_stages = ending_repair or device_scoring
        allowed_files = _ENDING_REPAIR_UPDATE_FILES if ending_repair else _DEVICE_SCORING_UPDATE_FILES
        evidence = _ENDING_REPAIR_UPDATE_EVIDENCE if ending_repair else _DEVICE_SCORING_UPDATE_EVIDENCE
        audit = dict(source_stages_sha256=old_stages, target_computation_sha256=new_computation,
                     target_stages_sha256=new_stages, changed_files=allowed_files, evidence_sha256=evidence)
        kind = "audited_call_ending_repair_update" if ending_repair else "audited_device_scoring_update"
    else:
        audit = _AUDITED_ACQUISITION_UPDATES.get(source)
        allowed_files = _ACQUISITION_UPDATE_FILES
        kind = "audited_acquisition_update"
    if not isinstance(audit, dict):
        return None
    hash_keys = ("source_stages_sha256", "target_computation_sha256", "target_stages_sha256", "evidence_sha256")
    if any(not isinstance(audit.get(key), str) or not re.fullmatch(r"[0-9a-f]{64}", audit[key]) for key in hash_keys):
        return None  # An unfinished release audit can never authorize a rebind.
    old_files, new_files = previous.get("files"), current.get("files")
    if (previous.get("schema_version") != 1 or current.get("schema_version") != 1
            or not isinstance(old_files, dict) or not isinstance(new_files, dict)
            or identity(old_files) != previous.get("computation_sha256")
            or identity(new_files) != current.get("computation_sha256")
            or current["computation_sha256"] != audit["target_computation_sha256"]
            or identity(previous.get("stages")) != audit["source_stages_sha256"]
            or identity(current.get("stages")) != audit["target_stages_sha256"]):
        return None
    changed = sorted(name for name in old_files.keys() | new_files.keys() if old_files.get(name) != new_files.get(name))
    approved = audit.get("changed_files")
    if (not isinstance(approved, (list, tuple)) or not approved or changed != sorted(approved)
            or not set(changed).issubset(allowed_files)):
        return None  # Catalogs, pins, and every unlisted module must be intact.
    return {"kind": kind, "source_computation_sha256": previous["computation_sha256"],
            **({"prior_evidence_sha256": audit["prior_evidence_sha256"]} if "prior_evidence_sha256" in audit else {}),
            "target_computation_sha256": current["computation_sha256"], "changed_files": changed,
            "source_stages_sha256": audit["source_stages_sha256"], "target_stages_sha256": audit["target_stages_sha256"],
            "evidence_sha256": audit["evidence_sha256"]}


# Exact release contracts. The earlier frontend-only state predates the current
# workflow. The other entries cover the release and supported checkout endings.
_REFACTOR_SOURCE_CONTRACTS = {
    "cc24819956322f867eb6ed5f709f11f3d5db85a750011079f5a3059551471b95":
        ("f51dac506d3fe881ef0784a2c93ecb5b8394134151b6fd3c5c6b12d11ecd13ec", "stable_workflow"),
    "390f571d486164696794d84fcfe2d1389f339d616b7dba6902302d5acdc8f97c":
        ("b118008e36d81930a90a0b6c999ace0efb26712cbc2459c722bc1ea6d2b018f3", "stable_workflow"),
    "db464351a60b9104729dc60653633629a955be7f6d1ed90f7f70cde3e9bea7a9":
        ("5313d4c36596c66ad4e3e8fb64a64aef6c1e8cdece4c11902c2d482872bce383", "stable_workflow"),
    "1098e002acf28cfa8d863b0dd6701a1b3c366de19f3267ef7c3eaf380bef402f":
        ("5bb03ab00820d47d6d0bd4bd6cb20aa107c88533c0b543b567aefe672536a8c3", "frontend_only"),
}
_REFACTOR_TARGET_CONTRACTS = {
    "3a183cff9f4e4ca9d803f12252328c484b3b321bc6b630ce3ed7c3bba26767ad":
        "c8bf31ed4a262beb73215905bfc103dcdc23669fd33112647380b49466a7f105",
    "44f052c866346c8b7bf64d46ceecb0e7c48a388839113517afcffbf8bfa14c94":
        "19357b8698c6e2c88ad0edd1263b583388ca912f7cd578dc0df6cc76f87963c6",
    "90390b874b598b8e1c3b88bb8576866338a6c5755f01808914d51c30ba52a548":
        "2c13b40a580bb0eca9e2256d49acd2184d0bd4dad063b827ffafcf5ebedcb6f1",
    "7a6218a51809fb4364dbe4bf484b57acb255f8c083a31c2da9fb75d6a9c21894":
        "c801be32d8fa7aeade0ac5df063f63aff5a5b72b98eb5ce3d915906a1d85e30c",
    "f25a46ac9977e15a0a4baa6c01aad750c98c3c1c12c7f8434f5ca56c6120a0d0":
        "3c3de079ba18c586073ef8d01c375632e82cfd6cb4bcff32bb12d7f2068bc19b",
    # Carry the same audited refactoring scopes to the device-specific release.
    **{target: stages for _, target, stages in _AUDITED_DEVICE_SCORING_UPDATES.values()},
    **{target: stages for _, target, stages in _AUDITED_ENDING_REPAIR_UPDATES.values()},
}


_OPTIONAL_HARD_AUDIO_UPDATES = {
    # Exact predecessor and destination contracts for the four-pool workflow.
    # Preserve the frozen workload until the user explicitly submits no phrases.
    ("1b59f80983499e7cb3d5f79c7141c760f1db6c33422e73844c7b3f0389bf13ed",
     "dad1fcf500be8032fa6586eafe3b731777471cc8c80440cf1f7cb28f566b8b53"):
        ("b9f5c67f05d4b1330b2108ba14c0282e32c00eccac088b91c67fd4862992c1c5",
         "cfc7afd41d318f05d3f41dfc2d9175c2e56ac4cd3b1720841fa2f931d1bc5324"),
    ("812356f2306b1185798048abce0118c84f78ea541d06d78812207cc3111c6ac3",
     "70a1650f347f51273b828fe358fd3205259463f5f275d9f49928f5b921bbc2d6"):
        ("c7a5e85a65891222dc8916be79a4e616a2ad481f6b9b25dfcbef9346b2f96101",
         "1b250dce07b0ec9bae320abe7e6b5b7c30ffbe9c944e9c5924212907d3ab1100"),
    ("b00f707ad5072543c87a4005ca217f8eba2805a73fe3110b0b7ac6e7479ef1a1",
     "1bd46f1353355c8239be9fbde92152148541a09d44be5cd98643f03e1e72de86"):
        ("a04e553b988fce4d4f55d7a152d5efe881052b8019652a50a9f87da76e449424",
         "b9e1e008f5a876ed207c1b53605b76954f6e2ed5415a77598316811f5b947aba"),
}


def _audited_refactor_update(previous, current):
    """Accept only fully audited source and destination execution contracts."""
    previous_sha, current_sha = previous.get("computation_sha256"), current.get("computation_sha256")
    optional_hard = _OPTIONAL_HARD_AUDIO_UPDATES.get((previous_sha, current_sha))
    if optional_hard:
        source_stages, target = optional_hard
        scope = "stable_workflow"
    else:
        source = _REFACTOR_SOURCE_CONTRACTS.get(previous_sha)
        target = _REFACTOR_TARGET_CONTRACTS.get(current_sha)
        if source is None or target is None:
            return None
        source_stages, scope = source
    for contract, stages in ((previous, source_stages), (current, target)):
        files = contract.get("files")
        if (contract.get("schema_version") != 1 or not isinstance(files, dict)
                or identity(files) != contract.get("computation_sha256")
                or identity(contract.get("stages")) != stages):
            return None
    return {"kind": "audited_refactor_update", "scope": scope,
            "source_computation_sha256": previous["computation_sha256"],
            "target_computation_sha256": current["computation_sha256"],
            "source_stages_sha256": source_stages, "target_stages_sha256": target}


def _refactor_update_preserves_scope(state, audit):
    root = Path(state["project"]).parent
    if (root / "final_lock.json").exists():
        return False
    from .studio_steps import workflow_plan
    if workflow_plan(state["settings"]) != state["plan"]:
        return False
    if audit["scope"] == "stable_workflow":
        return True
    if (audit["scope"] != "frontend_only" or state["index"] != 0
            or state["plan"][0]["id"] != "frontend" or set(state.get("results", {})) - {"frontend"}
            or set(state.get("inputs", {})) - {"dependency_backend"}
            or any(row.get("stage") != "frontend" or row.get("artifact_bindings") for row in state.get("history", []))):
        return False
    # Project creation seeds empty manifests before the frontend stage can run.
    data = root / "data"
    try:
        _, config = load_project(state["project"])
        manifests = {Path(path) for path in config["manifests"].values()}
        if data.is_symlink() or (data.exists() and not data.is_dir()):
            return False
        if data.is_dir():
            for folder in data.iterdir():
                if (folder.name not in {"positive", "negative", "materials", "eval"}
                        or folder.is_symlink() or not folder.is_dir()):
                    return False
                for path in folder.iterdir():
                    if (path.relative_to(root) not in manifests or path.is_symlink()
                            or not path.is_file() or path.stat().st_size != 0):
                        return False
    except (OSError, ValueError):
        return False
    for name in ("features", "models", "review", "runs"):
        folder = root / name
        if folder.is_dir() and any(folder.iterdir()):
            return False
    reports = root / "reports"
    return not reports.is_dir() or all(path.name == "setup_summary.json" for path in reports.iterdir())


def _timestamp(value):
    try:
        return datetime.fromisoformat(value).timestamp()
    except (ValueError, TypeError):
        return None


def _interval_seconds(intervals):
    """Union intervals: receipts and the current worker must never double count."""
    end, seconds = None, 0.0
    for start, stop in sorted(intervals):
        if stop <= start:
            continue
        seconds += stop - max(start, end if end is not None else start) if end is None or stop > end else 0
        end = max(end if end is not None else stop, stop)
    return seconds


def _job_log_tail(job, limit=24000):
    """Read a bounded tail from this task's own log, never another attempt."""
    if not job.get("task_id") or not job.get("log"):
        return ""
    path = Path(job["log"])
    directory = Path(job.get("directory", path.parent))
    if (directory.name != job["task_id"] or path.name != "output.log"
            or path.parent.resolve() != directory.resolve()):
        return ""
    try:
        with path.open("rb") as handle:
            length = handle.seek(0, 2)
            handle.seek(max(0, length - limit))
            return handle.read(limit).decode("utf-8", errors="replace")
    except OSError:
        return ""


def _evaluation_log_progress(job):
    """Session counts only; polling never opens score caches or evaluation WAVs."""
    pattern = (r"(?m)^Evaluate (?:development|final): (\d+)/(\d+) "
               r"\((?:CPU workers=(\d+)|CUDA batch=(\d+)(?:, CPU rechecked=(\d+))?)\)\r?$")
    for match in reversed(list(re.finditer(pattern, _job_log_tail(job)))):
        done, total = int(match[1]), int(match[2])
        if not 0 <= done <= total or total == 0:
            continue
        cuda = match[4] is not None
        result = {"done": done, "total": total, "unit": "개 음원",
                  "label": "성능 평가 · GPU" if cuda else "성능 평가 · CPU",
                  "phase": "finalizing" if done == total else "scoring",
                  "source": "current_task_log", "task_id": job["task_id"],
                  "backend": "cuda" if cuda else "cpu"}
        if cuda:
            result["batch_size"] = int(match[4])
            if match[5] is not None:
                result["cpu_rechecked_sessions"] = int(match[5])
        else:
            result["workers"] = int(match[3])
        return result
    return {"done": None, "total": None, "unit": "개 음원", "label": "평가 음원 검증 중",
            "phase": "validation", "source": "current_task_log", "task_id": job.get("task_id")}


@contextmanager
def workspace_lease(workspace):
    """Only one Studio server owns a workspace, even on different ports."""
    directory = _safe_root(workspace) / ".koww-studio"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "server.json"
    lock = (directory / "server.lock").open("a+b")
    if lock.seek(0, 2) == 0:
        lock.write(b"0")
        lock.flush()
    lock.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as error:
        lock.close()
        raise RuntimeError("이 작업 폴더의 학습 화면이 이미 실행 중입니다. 기존 화면을 사용하세요.") from error
    owner = {"pid": os.getpid(), "creation_identity": process_identity(os.getpid()),
             "started_at": now(), "lease_id": uuid.uuid4().hex}
    try:
        if path.exists():
            write_json(directory / "previous_servers" / (uuid.uuid4().hex + ".json"), read_json(path))
        write_json(path, owner)
        yield
    finally:
        if path.exists() and read_json(path).get("lease_id") == owner["lease_id"]:
            path.unlink()
        lock.seek(0)
        if os.name == "nt":
            msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


class StudioManager:
    def __init__(self, workspace, *, popen=None):
        self.workspace = _safe_root(workspace)
        self.directory = self.workspace / ".koww-studio"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.registry_path = self.directory / "projects.json"
        self.token = secrets.token_urlsafe(32)
        self._lock = threading.RLock()
        self._report_diagnostics_lock = threading.Lock()
        self._popen = popen or subprocess.Popen
        self._children = {}
        self._reference_worker = None
        self._implementation_id = _implementation()
        self._execution_contract = _execution_contract()
        # Most releases cannot project an older reference review contract.
        # Check the bindings already read before hashing the source tree again.
        self._pre_reference_review_contract = (
            _execution_contract(legacy_reference_review=True)
            if _can_project_pre_reference_review(self._execution_contract["files"]) else None)
        self._timing_receipts = {}
        self._microphones = {}
        self._journals = {}
        self._rates = {}
        self._progress_snapshots = {}
        self._history_metadata = {}
        self._positive_preview_indexes = {}
        self._history_download_plans = {}
        self._closing = threading.Event()
        self._thread = None
        self.registry = read_json(self.registry_path) if self.registry_path.exists() else {"projects": {}, "active_project_id": None}
        self._recover()

    def _path(self, project_id):
        if project_id not in self.registry["projects"]:
            raise ValueError("등록되지 않은 모델 학습입니다.")
        project = _safe_root(self.registry["projects"][project_id])
        return project.parent / ".studio" / "workflow.json"

    def _load(self, project_id):
        state = read_json(self._path(project_id))
        if state.get("id") != project_id or state.get("workspace") != str(self.workspace):
            raise ValueError("저장된 모델 학습의 실행 근거가 일치하지 않습니다.")
        self._finish_no_hard_batch(state)
        return state

    def _save(self, state):
        stamp = now()
        # Record observed status boundaries from this version onward. Unknown
        # legacy/offline intervals stay unclassified instead of becoming CPU
        # time merely because a status file once said "running".
        timing = state.setdefault("timing_observations", {"schema_version": 1, "segments": []})
        segments = timing["segments"]
        if not segments or segments[-1]["status"] != state["status"]:
            if segments and "end" not in segments[-1]:
                segments[-1]["end"] = stamp
            segments.append({"status": state["status"], "start": stamp})
        if state["status"] == "completed":
            segments[-1]["end"] = stamp
            state.setdefault("completed_at", stamp)
        state["updated_at"] = stamp
        write_json(self._path(state["id"]), state)

    def _timing(self, state):
        start = _timestamp(state.get("started_at") or state.get("created_at"))
        end = time.time()
        complete = state.get("status") == "completed"
        if complete:
            finished = state.get("completed_at")
            if not finished:
                finished = next((entry.get("completed_at") for entry in reversed(state.get("history", []))
                                 if entry.get("completed_at")), state.get("updated_at"))
            end = _timestamp(finished) or start or end
        start = min(start if start is not None else end, end)
        intervals = []
        for entry in state.get("history", []):
            key = (entry.get("result"), entry.get("sha256"))
            if not all(key):
                continue
            if key not in self._timing_receipts:
                try:
                    result = read_json(key[0])
                    self._timing_receipts[key] = (_timestamp(result.get("started_at")),
                                                  _timestamp(result.get("completed_at")))
                except (OSError, ValueError, TypeError):
                    self._timing_receipts[key] = (None, None)
            left, right = self._timing_receipts[key]
            if left is not None and right is not None:
                intervals.append((max(start, left), min(end, right)))
        job = state.get("job") or {}
        if not complete and job and self._job_alive(job):
            left = _timestamp(job.get("started_at"))
            if left is not None:
                intervals.append((max(start, left), end))
        active = min(end - start, _interval_seconds(intervals))
        review_intervals, paused_intervals = [], []
        for segment in (state.get("timing_observations") or {}).get("segments", []):
            left = _timestamp(segment.get("start"))
            right = _timestamp(segment.get("end")) if segment.get("end") else end
            if left is None or right is None:
                continue
            target = review_intervals if segment.get("status") in ("waiting_review", "waiting_input") else paused_intervals
            if segment.get("status") in ("waiting_review", "waiting_input", "ready", "paused", "interrupted", "error"):
                target.append((max(start, left), min(end, right)))
        total = max(0, end - start)
        review = min(total - active, _interval_seconds(review_intervals))
        paused = min(total - active - review, _interval_seconds(paused_intervals))
        unknown = max(0, total - active - review - paused)
        return {"total_seconds": round(total, 1), "active_seconds": round(active, 1),
                "review_wait_seconds": round(review, 1), "paused_seconds": round(paused, 1),
                "unclassified_seconds": round(unknown, 1), "complete": complete,
                "active_scope": "verified_worker_lifetime", "legacy_estimate": unknown > 1}

    def _recover(self):
        for project_id in self.registry["projects"]:
            state = self._load(project_id)
            self._finish_trial_material_budget_change(state)
            if state["status"] in ("running", "pausing"):
                job = state.get("job") or {}
                if not self._job_alive(job):
                    try:
                        if not self._finish_job(state):
                            state.update(status="interrupted", next_action="완료한 자료를 보존했습니다. 이어서 진행을 누르세요.")
                        elif (state["status"] == "ready" and (state.get("navigation_checkpoint") or {}).get("step") == "evaluation"
                              and state["plan"][state["index"]]["id"] == "results"):
                            state.update(status="paused", auto_continue=False,
                                         next_action="재개를 누르면 학습 결과를 준비합니다.")
                    except (OSError, ValueError, KeyError) as error:
                        state.update(status="error", auto_continue=False, error={"message": str(error), "type": type(error).__name__},
                                     next_action="이전 작업의 완료 근거를 확인해야 합니다. 원본은 보존했습니다.")
                    self._save(state)

    def recipes(self):
        from .studio_data import material_recipe
        from .studio_steps import _recommended_dependency_backend, preset_settings
        from .project import voice_candidates
        presets = []
        for key, label in (("check", "동작 확인용"), ("trial", "시험 모델용"), ("production", "상용 모델용")):
            settings = preset_settings(key)
            recipe = material_recipe(key, evaluation_policy=settings["evaluation_policy"],
                                     material_acquisition_policy=settings.get("material_acquisition_policy"),
                                     fma_acquisition_policy=settings.get("fma_acquisition_policy"),
                                     material_review_policy=settings.get("material_review_policy"),
                                     official_noise_acquisition_policy=settings.get("official_noise_acquisition_policy"))
            if key == "trial" and settings.get("material_acquisition_policy") == "automatic_v3":
                batch = read_json(files("korean_openwakeword") / "resources/yodas2_trial_500_v1.json")
                recipe["yodas2_initial_batch"] = {"target_hours": batch["target_hours"],
                                                  "archive_bytes": batch["archive_bytes"]}
            if key == "production":
                from .storage_budget import commercial_storage_budget
                recipe["storage_budget"] = commercial_storage_budget(
                    settings, base_archive_bytes=recipe["known_download_bytes"],
                    result_audio_mode="studio_reference_v1")
                recipe["estimated_workspace_bytes_scope"] = "legacy_partial_not_total"
            bank = voice_candidates(validation_count=settings["validation_references"],
                                    train_count=settings["train_references"],
                                    policy=settings["voice_design_policy"])
            presets.append({**settings, **recipe, "id": key, "label": label,
                            "reference_design": self._voice_design(bank, settings)})
        return {"presets": presets, "default_directory": str(self.workspace / "models"),
                "dependency_setup": _dependency_setup_options(_recommended_dependency_backend()),
                "storage_note": "호출어별 학습 자료와 결과를 models 폴더에 자동으로 저장합니다. 공통 자료와 캐시는 작업 폴더 안에서 공유합니다."}

    def _model_request(self, payload):
        """Validate creation and preview inputs without changing stored state."""
        from .studio_steps import preset_settings, workflow_plan
        if not isinstance(payload, dict) or not isinstance(payload.get("wakeword"), str):
            raise ValueError("호출어를 문자열로 입력하세요.")
        preset = payload.get("preset", "check")
        if not isinstance(preset, str):
            raise ValueError("작업 규모를 선택하세요.")
        settings = preset_settings(preset)
        if payload.get("reference_voice_review") is True:
            # New interactive projects choose candidate voices directly. Older
            # matched projects retain their frozen source-bank policy.
            from .reference_candidates import TRAIN_CANDIDATES_PER_GROUP, VALIDATION_CANDIDATES_PER_GROUP
            settings["reference_selection_policy"] = "candidate_pool_v3"
            settings["reference_preparation_policy"] = "initial_candidate_batches_v1"
            settings["reference_train_candidates_per_group"] = TRAIN_CANDIDATES_PER_GROUP[settings["train_references"]]
            settings["reference_validation_candidates_per_group"] = VALIDATION_CANDIDATES_PER_GROUP
        overrides = payload.get("advanced") or {}
        if not isinstance(overrides, dict):
            raise ValueError("세부 설정 형식이 올바르지 않습니다.")
        if payload.get("directory") not in (None, ""):
            raise ValueError("모델 저장 폴더는 자동으로 정해집니다. 저장 경로를 입력하지 마세요.")
        mapping = {"positive_originals": "originals", "augmentation_rounds": "rounds", "updates": "updates",
                   "generic_hours": "generic_hours", "korean_hours": "korean_hours", "call_duration_s": "call_duration_s"}
        if set(overrides) - set(mapping):
            raise ValueError("지원하지 않는 세부 설정입니다.")
        for key, value in overrides.items():
            if value is not None and value != "":
                settings[mapping[key]] = value
        if "call_duration_s" in settings:
            from .training_context import DEFAULT_FEATURE_FRAMES, frames_for_call
            if frames_for_call(settings["call_duration_s"]) == DEFAULT_FEATURE_FRAMES:
                settings.pop("call_duration_s")
        if type(settings["rounds"]) is not int:
            raise ValueError("증강 횟수는 정수 1 / 3 / 5로 입력하세요.")
        word = payload["wakeword"].strip()
        if not re.fullmatch(r"[가-힣]+", word):
            raise ValueError("호출어는 한글로 입력하세요. 경로나 특수 문자는 사용할 수 없습니다.")
        return word, preset, settings, workflow_plan(settings)

    def _model_location(self, word, preset, settings):
        """Read-only resolver shared by previews and actual model creation."""
        choice = _model_choice(word, preset, settings)
        # Old registered paths and their immutable settings remain in place,
        # including the Hangul folders made by 0.17.1 and projects/... paths.
        for known_id in self.registry["projects"]:
            saved = self._load(known_id)
            if saved["index"] > 0 and saved.get("inputs", {}).get("dependency_backend") == "cpu":
                continue
            if _model_choice(saved["wakeword"], saved["preset"], saved["settings"]) == choice:
                target = Path(saved["project"]).parent
                if (target / "final_lock.json").exists() and saved["status"] != "completed":
                    raise ValueError("최종 평가로 잠긴 모델 학습입니다. 기존 자료와 평가 잠금을 유지합니다.")
                return target, saved
        models = self.workspace / "models"
        if _safe_root(models) != models or (models.exists() and not models.is_dir()):
            raise ValueError("models 저장 폴더가 다른 위치를 가리키거나 파일과 겹칩니다. 기존 자료를 확인하세요.")
        numbers = [int(match.group(1)) for entry in models.iterdir()
                   if (match := re.fullmatch(r"model_([0-9]+)", entry.name, re.IGNORECASE))] if models.exists() else []
        target = models / f"model_{max(numbers, default=0) + 1:04d}"
        if _safe_root(target) != target:
            raise ValueError("모델 저장 폴더가 다른 위치를 가리킵니다. 기존 자료를 확인하세요.")
        return target, None

    def model_location(self, payload):
        with self._lock:
            word, preset, settings, _ = self._model_request(payload)
            target, _ = self._model_location(word, preset, settings)
            return {"directory": str(target)}

    def create(self, payload):
        with self._lock:
            if isinstance(payload, dict):
                for key in ("download_checkpoint", "navigation_checkpoints", "reference_voice_review"):
                    if key in payload and type(payload[key]) is not bool:
                        raise ValueError("화면 진행 확인 설정은 참 또는 거짓으로 지정하세요.")
                if payload.get("download_checkpoint") and payload.get("navigation_checkpoints"):
                    raise ValueError("다운로드 전용 확인과 전체 단계 확인 중 하나만 선택하세요.")
                if payload.get("reference_voice_review") and not payload.get("navigation_checkpoints"):
                    raise ValueError("기준 목소리 검수에는 전체 단계 확인이 필요합니다.")
            word, preset, settings, plan = self._model_request(payload)
            dependency_backend = payload.get("dependency_backend", _STUDIO_GPU_BACKEND)
            if dependency_backend != _STUDIO_GPU_BACKEND:
                raise ValueError("Studio 학습에는 NVIDIA GPU(CUDA 12.8)가 필요합니다.")
            target, saved = self._model_location(word, preset, settings)
            if saved:
                self.registry["active_project_id"] = saved["id"]
                write_json(self.registry_path, self.registry)
                return self.describe(saved)
            # Claim a fresh folder exclusively: even an empty directory made
            # between resolution and creation belongs to someone else.
            target.mkdir(parents=True, exist_ok=False)
            project_id = uuid.uuid4().hex[:12]
            project = target / "project.json"
            create_project(target, word, "word_" + project_id,
                           positive_originals=settings["originals"], augmentation_rounds=settings["rounds"],
                           updates=settings["updates"], generic_hours=settings["generic_hours"],
                           korean_hours=settings["korean_hours"],
                           validation_voice_families=settings["validation_references"],
                           call_duration_s=settings.get("call_duration_s"))
            _, config = load_project(project)
            from .reference_attempt import ENGINE_DESIGN_BATCH_POLICY

            config["tts"]["reference_batch_policy"] = ENGINE_DESIGN_BATCH_POLICY
            config["targets"]["validation_originals"] = settings["validation_originals"]
            config["audio_storage_policy"] = settings["audio_storage_policy"]
            if settings.get("fma_acquisition_policy"):
                config["fma_acquisition_policy"] = settings["fma_acquisition_policy"]
            if settings.get("official_noise_acquisition_policy"):
                config["official_noise_acquisition_policy"] = settings["official_noise_acquisition_policy"]
            write_json(project, config)
            state = {"schema_version": 1, "id": project_id, "workspace": str(self.workspace),
                     "storage_workspace": str(self.workspace),
                     "project": str(project), "wakeword": word, "preset": preset, "settings": settings,
                     "config_sha256": digest(project), "implementation_id": self._implementation_id,
                     "created_at": now(), "status": "ready", "index": 0,
                     "plan": plan, "results": {}, "inputs": {}, "job": None,
                     "error": None, "next_action": "시작하면 자료 준비부터 자동으로 진행합니다."}
            if payload.get("download_checkpoint") is True:
                # Web navigation is orchestration only: preserve the canonical
                # settings, computational plan and every worker request.
                state["download_checkpoint"] = {"policy": "explicit_download_v1", "state": "awaiting_start"}
                state["next_action"] = "자료 다운로드 시작을 누르세요."
            if payload.get("navigation_checkpoints") is True:
                self._navigation_bounds(state)
                state["navigation_checkpoint"] = {"policy": "explicit_story_v1", "step": "downloads", "state": "awaiting_start"}
                state["next_action"] = "자료 다운로드 시작을 누르세요."
            state["inputs"]["dependency_backend"] = dependency_backend
            state["dependency_setup_selected"] = True
            state["next_action"] = "NVIDIA GPU 학습 도구 준비를 시작하세요."
            if payload.get("reference_voice_review") is True:
                state["reference_voice_review_policy"] = "candidate_pool_v2"
            state["execution_contract"] = {**self._execution_contract,
                "settings_sha256": identity(settings), "plan_sha256": identity(state["plan"])}
            selected_cache = os.environ.get("KOWW_CACHE_ROOT")
            state["cache_root"] = str(_safe_root(selected_cache) if selected_cache else Path(state["storage_workspace"]) / "cache")
            self.registry["projects"][project_id] = str(project)
            self.registry["active_project_id"] = project_id
            self._save(state)
            write_json(self.registry_path, self.registry)
            return self.describe(state)

    def _job_alive(self, job):
        child = self._children.get(job.get("task_id"))
        if child is not None and child.poll() is None:
            return True
        owner = self._worker_owner(job)
        return any(record.get("pid") and record.get("creation_identity") and
                   process_identity(record["pid"]) == record["creation_identity"] for record in (owner, job))

    def _worker_owner(self, job):
        path = Path(job["directory"]) / "owner.json" if job.get("directory") else None
        if not path or not path.exists():
            return {}
        owner = read_json(path)
        if owner.get("task_id") != job.get("task_id") or owner.get("request_sha256") != job.get("request_sha256"):
            raise ValueError("실제 작업 프로세스의 소유 기록이 실행 요청과 다릅니다.")
        return owner

    def _guard_config(self, state):
        # A running manager stamps requests with the source identity captured
        # at startup. Refuse before allocating work if files have since changed;
        # the strict worker gate must never receive a knowingly stale request.
        if _implementation() != self._implementation_id:
            raise ValueError("웹 서버 실행 코드가 업데이트되었습니다. 서버를 다시 시작한 뒤, 호환 업데이트가 표시되면 적용하고 이어서 진행하세요. 기존 자료와 검수 기록은 보존됩니다.")
        if digest(state["project"]) != state["config_sha256"]:
            raise ValueError("모델 학습 설정이 변경되었습니다. 실행 중인 실험 설정은 덮어쓰지 않습니다.")
        if state.get("implementation_id") != self._implementation_id:
            root = Path(state["project"]).parent
            jobs = root / ".studio" / "jobs"
            unstarted = (state.get("status") == "ready" and type(state.get("index")) is int
                         and state["index"] == 0 and state.get("results", {}) == {}
                         and state.get("inputs", {}) in ({}, {"dependency_backend": _STUDIO_GPU_BACKEND})
                         and state.get("history", []) == []
                         and state.get("job") in (None, {}) and state.get("last_job") in (None, {})
                         and not (jobs.exists() and any(jobs.iterdir())) and not _lock_paths(root))
            if not unstarted:
                upgrade = self._migration_view(state)
                if upgrade and upgrade["state"] == "available":
                    raise ValueError("라이브러리 코드가 변경되었습니다. 호환되는 업데이트 적용 후 이어가기 버튼을 누르세요. 기존 자료는 보존됩니다.")
                raise ValueError("라이브러리 코드가 변경되었습니다. " + (upgrade or {}).get("reason", "기존 실행 자료를 보존하고 새 실험을 만드세요."))
            # A configuration made before the first worker has no execution or
            # human decisions to reinterpret. Preserve its exact prior state,
            # then bind only future requests to this implementation. Started
            # experiments still require an explicit compatibility migration.
            directory = root / ".studio" / "migrations" / uuid.uuid4().hex
            directory.mkdir(parents=True, exist_ok=False)
            before = directory / "workflow_before.json"
            before.write_bytes(self._path(state["id"]).read_bytes())
            receipt = directory / "receipt.json"
            write_json(receipt, {
                "schema_version": 1, "kind": "unstarted_workflow_implementation_rebind",
                "old_implementation_id": state.get("implementation_id"),
                "new_implementation_id": self._implementation_id,
                "project": state["project"], "config_sha256": state["config_sha256"],
                "previous_workflow": {"path": str(before), "sha256": digest(before)},
                "migrated_at": now(),
                "reason": "No workflow execution or human decisions exist; frozen project configuration is unchanged",
                "preserved_scope": "Existing downloads, audio, approvals, models and evaluation files are unchanged"})
            state["implementation_id"] = self._implementation_id
            state["execution_contract"] = {**self._execution_contract,
                "settings_sha256": identity(state["settings"]), "plan_sha256": identity(state["plan"])}
            state.setdefault("migrations", []).append({"path": str(receipt), "sha256": digest(receipt)})
            self._save(state)

    def _reference_budget_change(self, state):
        """Expand only before call generation; never reinterpret a trained run."""
        from .studio_steps import preset_settings
        settings = state["settings"]
        old = settings.get("train_references")
        target = preset_settings(state["preset"])["train_references"]
        if type(old) is not int or old >= target:
            return None
        positions = {entry["id"]: i for i, entry in enumerate(state["plan"])}
        if ("references" not in positions or "references_review" not in positions
                or state["index"] > positions["references_review"]):
            return None
        root = Path(state["project"]).parent
        approval = read_json(root / "approval.json")
        if (root / "final_lock.json").exists() or approval.get("generation_policy_approved"):
            return None
        for directory in (root / "data/pilot", root / "data/generated", root / "runs"):
            if directory.exists() and any(p.is_file() for p in directory.rglob("*")):
                return None
        families = read_json(root / "voices.json")["families"]
        if sum(f.get("split") == "train" for f in families) < target:
            return None  # A frozen, smaller bank needs its own explicit plan.
        return {"old_train_references": old, "train_references": target,
                "validation_references": settings["validation_references"],
                "resume_index": min(state["index"], positions["references"]),
                "preserves_existing_bank": True}

    def _trial_material_budget_change(self, state):
        from .budgets import TRIAL_KOREAN_HOURS
        settings = state["settings"]
        index = state["index"]
        if (state.get("preset") != "trial" or settings.get("material_acquisition_policy") != "automatic_v3"
                or settings.get("korean_hours") != 2000 / 3
                or index >= len(state["plan"]) or state["plan"][index]["id"] not in ("frontend", "data_download")
                or (state.get("results", {}).get("data_download") or {}).get("state") == "completed"):
            return None
        root, config = load_project(state["project"])
        if (root / "final_lock.json").exists() or config["targets"]["korean_hours"] != settings["korean_hours"]:
            return None
        job = state.get("job") or {}
        if job.get("stage") == "data_download" and job.get("directory"):
            completed = Path(job["directory"]) / "result.json"
            if completed.exists() and (read_json(completed).get("result") or {}).get("state") == "completed":
                return None
        return {"old_korean_hours": settings["korean_hours"], "korean_hours": TRIAL_KOREAN_HOURS}

    def _finish_trial_material_budget_change(self, state):
        pending = state.get("pending_trial_material_budget_change")
        if not pending:
            return
        project = Path(state["project"])
        receipt = read_json(bound_file(project.parent, pending))
        updated = bound_file(project.parent, receipt["trial_material_budget_change"]["updated_config"])
        if digest(updated) != state["config_sha256"]:
            raise ValueError("자료 목표 변경의 새 설정 기록이 올바르지 않습니다.")
        current = digest(project)
        if current != state["config_sha256"]:
            if current != receipt["config_sha256"]:
                raise ValueError("자료 목표를 변경하는 동안 학습 설정 파일이 바뀌었습니다.")
            write_json(project, read_json(updated))
        state.pop("pending_trial_material_budget_change")
        self._save(state)

    def _migration_view(self, state):
        if state.get("implementation_id") == self._implementation_id or state.get("status") == "completed":
            return None
        def blocked(reason):
            return {"state": "blocked", "reason": reason, "action": None}
        if self._job_alive(state.get("job") or {}):
            return blocked("현재 작업이 끝난 뒤 업데이트 호환성을 다시 확인합니다.")
        previous = state.get("execution_contract") or {}
        audited_update = None
        refactor_update = None
        reference_update = None
        reference_admission_update = None
        pilot_update = None
        hard_update = None
        hard_review_update = None
        candidate_update = None
        call_recovery_update = None
        if previous:
            if (previous.get("schema_version") != 1 or previous.get("settings_sha256") != identity(state["settings"])
                    or previous.get("plan_sha256") != identity(state["plan"])):
                return blocked("저장된 설정 또는 단계 계약이 달라 자동으로 이관할 수 없습니다. 기존 자료는 보존됩니다.")
            remaining = [entry["id"] for entry in state["plan"][state["index"]:]]
            legacy_wav = _DEVELOPMENT_LEGACY_WAV_STAGES.get(self._execution_contract["stages"].get("development"))
            if (legacy_wav and previous.get("stages", {}).get("development") == legacy_wav
                    and state["settings"].get("development_audio_format", "wav") == "wav"):
                remaining = [stage for stage in remaining if stage != "development"]
            changed = [stage for stage in remaining if not previous.get("stages", {}).get(stage)
                       or previous["stages"][stage] != self._execution_contract["stages"].get(stage)]
            if changed:
                comparison = self._execution_contract
                legacy = self._pre_reference_review_contract
                if (legacy and "reference_voice_review.py" not in previous.get("files", {})
                        and not state.get("inputs", {}).get("reference_voice_review")):
                    comparison = legacy
                    changed = [stage for stage in remaining
                               if previous.get("stages", {}).get(stage) != comparison["stages"].get(stage)]
                if changed:
                    from .reference_attempt import ADAPTIVE_DESIGN_BATCH_POLICY
                    stored_policy = read_json(state["project"])["tts"].get("reference_batch_policy")
                    predecessor = {
                        None: (1, {"legacy_reference_dispatch": True}),
                        ADAPTIVE_DESIGN_BATCH_POLICY: (0, {"legacy_reference_engines": True}),
                    }.get(stored_policy)
                    if predecessor:
                        digest_index, projection = predecessor
                        if all(previous.get("files", {}).get(name) == hashes[digest_index]
                               for name, hashes in _REFERENCE_DISPATCH_LEGACY_DIGESTS.items()):
                            projected = _execution_contract(legacy_reference_review=comparison is legacy, **projection)
                            if projected and all(previous["stages"].get(stage) == projected["stages"].get(stage)
                                                 for stage in remaining):
                                changed = []
                audited_update = _audited_acquisition_update(previous, comparison) if changed else None
                refactor_update = _audited_refactor_update(previous, comparison) if changed else None
                reference_update = _audited_reference_update(previous, comparison) if changed else None
                reference_admission_update = _audited_reference_admission_update(previous, comparison) if changed else None
                pilot_update = _audited_pilot_update(previous, comparison) if changed else None
                hard_update = _audited_hard_per_phrase_update(previous, comparison) if changed else None
                hard_review_update = _audited_hard_review_update(previous, comparison) if changed else None
                candidate_update = _audited_reference_candidate_update(previous, comparison) if changed else None
                call_recovery_update = _audited_call_generation_recovery_update(previous, comparison) if changed else None
                if call_recovery_update and call_recovery_update.get("kind") not in _PRESERVED_CALL_UPDATES:
                    if not self._can_update_call_generation_recovery(state):
                        return blocked("호출어 자동 복구 업데이트는 실행 중인 작업과 학습 결과를 보존하기 위해 특징 추출 전 작업에만 적용할 수 있습니다.")
                    generic_binding = self._call_recovery_generic_import(state)
                    if generic_binding:
                        call_recovery_update["preserved_precomputed_generic_metadata"] = generic_binding
                if (call_recovery_update and "tts.py" in call_recovery_update["changed_files"]
                        and call_recovery_update.get("kind") != _SHORT_CLONE_UPDATE):
                    generated = Path(state["project"]).parent / "data/generated"
                    if any(stage in remaining and (generated / folder / "contract.json").is_file()
                           for stage, folder in (("hard_pilot", "hard_pilot"), ("hard_generation", "hard"))):
                        return blocked("진행 중이던 유사어 생성의 저장 계약을 유지하려면 이전 버전에서 해당 단계를 완료하세요.")
                candidate_compatible = (not candidate_update or
                                        (self._can_update_reference_optional_listening(state)
                                         if candidate_update.get("kind") == "audited_reference_optional_listening_update"
                                         else self._can_update_reference_candidates(state)))
                if candidate_update and not candidate_compatible:
                    return blocked("기준 목소리 후보 선택은 호출어 샘플 생성 전의 미확정 작업에만 적용할 수 있습니다. 기존 음원과 검수 기록은 보존됩니다.")
                if hard_update and not self._can_update_hard_budget(state):
                    return blocked("유사어 생성이 시작된 작업은 수량과 기존 기록을 유지합니다. 새 문구당 설정은 별도 모델에서 사용하세요.")
                if pilot_update and not self._can_update_pilot(state):
                    return blocked("목소리별 발음 검수 수량 변경은 대량 생성 전 작업에만 적용할 수 있습니다. 기존 음원과 검수 기록은 보존됩니다.")
                if reference_admission_update and not self._can_update_reference_admission(state):
                    return blocked("기준 목소리 자동 검사는 호출어 생성 전 작업에만 적용할 수 있습니다. 기존 자료와 검수 기록은 보존됩니다.")
                if refactor_update and not _refactor_update_preserves_scope(state, refactor_update):
                    return blocked("저장된 작업 범위가 이 업데이트에서 검증한 이관 범위를 벗어났습니다. 기존 자료는 보존됩니다.")
                if changed and all(update is None for update in (audited_update, refactor_update, reference_update, reference_admission_update, pilot_update, hard_update, hard_review_update, candidate_update, call_recovery_update)):
                    return blocked("남은 단계의 자료·생성·학습·채점 코드가 달라 호환 이관할 수 없습니다. 기존 자료를 보존하고 새 실험을 만드세요.")
        elif (_LEGACY_COMPATIBLE_CONTRACTS.get(state.get("implementation_id"))
              != self._execution_contract["computation_sha256"]):
            return blocked("이 구버전에는 검증된 단계 계약이 없습니다. 기존 자료를 보존하고 별도 호환 검증이 필요합니다.")
        budget_change = self._reference_budget_change(state) if reference_update else None
        trial_change = self._trial_material_budget_change(state)
        return {"state": "available", "action": "migrate",
                "reason": ("받은 한국어 자료를 재사용하고 시험 모델용 한국어 비호출 목표를 500시간으로 조정합니다."
                           if trial_change else
                           call_recovery_update.get("reason") or "기존 기준 목소리와 통과한 호출어를 보존하고, 긴 앞뒤 무음을 정리한 입력으로 실패한 호출어만 제한된 횟수 안에서 자동 복구합니다. 검사 기준과 실제 검수 기록은 유지합니다."
                           if call_recovery_update else
                           "기존 후보와 선택·청취·확정 기록을 보존하고, 기준 목소리의 청취 필수 조건을 해제합니다. 기존 확정 기록은 변경하지 않습니다."
                           if candidate_update and candidate_update.get("kind") == "audited_reference_optional_listening_update" else
                           "기존 후보와 선택·청취·확정 기록을 보존하고, 없는 분류의 첫 후보만 준비합니다. 기존 완료 단계는 다시 실행하지 않습니다."
                           if candidate_update and candidate_update.get("kind") == "audited_reference_candidate_preparation_update" else
                           "기존 기준 목소리와 검수 기록을 보존하고, 성별·연령별 후보를 다섯 개씩 듣고 선택하는 검수로 전환합니다. 학습용과 공통 평가용을 각각 확정합니다."
                           if candidate_update else
                           "기존 음원과 검수 기록을 보존합니다. 아직 답변하지 않은 유사어 검수는 문구별 대표 1개로 줄이고, 전체 듣기는 별도로 제공합니다."
                           if hard_review_update else
                           "기존 호출어 음원과 검수 기록을 보존하고, 아직 시작하지 않은 유사어 생성을 문구당 수량으로 설정합니다."
                           if hard_update else
                           "기존 음원과 검수 기록을 보존하고 학습용 목소리마다 호출어 1개씩 확인하도록 목록을 갱신합니다."
                           if pilot_update else
                           "기존 목소리와 검수 기록을 보존하고 기준 목소리를 자동 검사합니다. 호출어 발음 대표 검수는 유지합니다."
                           if reference_admission_update else
                           "기존 목소리·검수 결과를 보존하고 부족한 학습용 기준 목소리만 추가합니다. 호출어 생성 전 작업에만 수량 변경을 적용합니다."
                           if reference_update else
                           "재사용한 공개 자료를 원래 준비 기록에 맞춰 검증하도록 수정한 업데이트입니다. 기존 음원·검수 결과·설정은 보존됩니다."
                           if audited_update and audited_update.get("changed_files") == ["material_policy.py"] else
                           "GPU 평가 도구 설치를 복구합니다. 검증을 통과한 설치 파일과 기존 학습 기록을 재사용합니다."
                           if audited_update and audited_update.get("changed_files") == ["gpu_runtime_install.py"] else
                           "기존 평가 결과를 보존합니다. 새 GPU 채점은 모든 음원을 GPU에서 계산하며, 이전 방식으로 중단된 GPU 채점은 새 평가로 시작합니다."
                           if audited_update and audited_update.get("kind") == "audited_device_scoring_update" else
                           "기존 음원과 판정을 보존하면서, 새 호출어에 잘림 검사와 부적합 음원의 끝 음절 재검수를 적용합니다."
                           if audited_update and audited_update.get("kind") == "audited_call_ending_repair_update" else
                           "기존 음원과 검수 기록을 보존하고 새 합성부터 품질 확인과 재시도 규칙을 적용할 수 있습니다."
                           if audited_update and audited_update.get("kind") == "audited_synthesis_quality_update" else
                           "저장한 음원과 특징을 확인하고 새 합성 작업과 특징 추출에 CUDA 가속을 적용할 수 있습니다."
                           if audited_update and audited_update.get("kind") == "audited_cuda_workflow_update" else
                           "저장한 자료와 검수 결과를 보존하고, 평가·특징 추출·학습을 완료 기록부터 재개할 수 있습니다."
                           if audited_update and audited_update.get("kind") == "audited_gpu_pipeline_update" else
                           "GPU 평가에 실패하면 CPU로 전환하지 않고 멈춥니다. 기존 CPU 점수는 보존하고 별도의 GPU 평가로 진행합니다."
                           if audited_update and audited_update.get("changed_files") == ["evaluation_backend.py", "gpu_runtime_install.py", "studio_steps.py"] else
                           "다운로드 순서·진행 표시 변경의 자료 동일성을 확인한 업데이트입니다. 기존 설정과 완료 결과를 검증한 뒤 적용할 수 있습니다."
                           if audited_update else "설정·검수·완료 기록을 검증하고 리팩토링 업데이트를 적용할 수 있습니다."
                           if refactor_update else "남은 단계의 계산·자료 계약이 같습니다. 기존 설정과 완료 결과를 검증하고 업데이트를 적용할 수 있습니다."),
                **({"audited_acquisition_update": audited_update} if audited_update else {}),
                **({"audited_refactor_update": refactor_update} if refactor_update else {}),
                **({"audited_reference_update": reference_update} if reference_update else {}),
                **({"audited_reference_admission_update": reference_admission_update} if reference_admission_update else {}),
                **({"audited_pilot_update": pilot_update} if pilot_update else {}),
                **({"audited_hard_per_phrase_update": hard_update} if hard_update else {}),
                **({"audited_hard_review_update": hard_review_update} if hard_review_update else {}),
                **({"audited_reference_candidate_update": candidate_update} if candidate_update else {}),
                **({"audited_call_generation_recovery_update": call_recovery_update} if call_recovery_update else {}),
                **({"reference_budget_change": budget_change} if budget_change else {}),
                **({"trial_material_budget_change": trial_change} if trial_change else {}),
                "preserves": ["project_settings", "completed_artifacts", "review_answers", "history"]}

    def _can_update_call_generation_recovery(self, state):
        positions = {stage["id"]: i for i, stage in enumerate(state["plan"])}
        root = Path(state["project"]).parent
        if (state.get("status") == "completed" or state["index"] >= positions.get("features", -1)
                or state["settings"].get("pilot_review_policy") != PREPOST_PILOT_POLICY
                or self._job_alive(state.get("job") or {}) or self._reference_review_job_alive(state)
                or self._reference_preparation_job_alive(state) or (root / "final_lock.json").exists()):
            return False
        later = {stage["id"] for stage in state["plan"][positions["features"]:]}
        if (any(entry.get("stage") in later for entry in state.get("history", []))
                or any(stage in state.get("results", {}) for stage in later)):
            return False
        generic_binding = self._call_recovery_generic_import(state)
        allowed_metadata = bound_file(root, generic_binding) if generic_binding else None
        return not any(path.is_file() and path.stat().st_size
                       and not (allowed_metadata and path.samefile(allowed_metadata))
                       for folder in ("features", "runs") if (root / folder).exists()
                       for path in (root / folder).rglob("*"))

    def _call_recovery_generic_import(self, state):
        """A completed public-data import is not model-specific feature extraction."""
        from .frontend import PINNED_ASSETS
        root = Path(state["project"]).parent
        try:
            config = read_json(state["project"])
            path = resolved(root, config["pool_features"]["generic_negative"]) / "metadata.json"
            metadata = read_json(path)
            source = resolved(root, metadata["feature_path"])
            if (metadata.get("role") != "generic_negative" or metadata.get("split") != "train"
                    or metadata.get("imported_precomputed") is not True
                    or metadata.get("quality_review") != "accepted"
                    or type(metadata.get("feature_rows")) is not int or metadata["feature_rows"] <= 0
                    or not re.fullmatch(r"[0-9a-f]{64}", metadata.get("feature_sha256", ""))
                    or metadata.get("canonical_frontend_assets") != {
                        "melspectrogram": PINNED_ASSETS["melspectrogram.onnx"],
                        "embedding": PINNED_ASSETS["embedding_model.onnx"]}
                    or not source.is_file()):
                return None
            for entry in state.get("history", []):
                if entry.get("stage") != "data_connect" or digest(entry["result"]) != entry.get("sha256"):
                    continue
                completed = read_json(entry["result"])
                result = completed.get("result", {})
                imported = result.get("result", {}).get("generic_feature_import", {})
                if (result.get("state") == "completed" and imported.get("imported") is True
                        and resolved(root, imported["output"]).samefile(path.parent)
                        and resolved(root, imported["features"]).samefile(source)):
                    return {"path": str(path.relative_to(root)), "sha256": digest(path)}
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return None

    def _can_update_reference_candidates(self, state, *, allow_frozen=False):
        positions = {stage["id"]: i for i, stage in enumerate(state["plan"])}
        root = Path(state["project"]).parent
        if (state.get("status") == "completed" or state["index"] > positions.get("pilot", -1)
                or state["settings"].get("pilot_review_policy") != PREPOST_PILOT_POLICY
                or state.get("inputs", {}).get("reference_voice_review") and not allow_frozen
                or self._job_alive(state.get("job") or {}) or self._reference_review_job_alive(state)
                or (root / "final_lock.json").exists()
                or read_json(root / "approval.json").get("generation_policy_approved")):
            return False
        downstream = set(positions) - {"frontend", "data_download", "data_review", "data_connect", "references", "references_review"}
        if any(entry.get("stage") in downstream for entry in state.get("history", [])):
            return False
        if any(stage in state.get("results", {}) for stage in downstream):
            return False
        # A detached downstream artifact must not be hidden by an absent receipt.
        return not any(path.is_file() and path.stat().st_size for folder in ("data/pilot", "data/positive", "data/generated", "runs")
                       if (root / folder).exists() for path in (root / folder).rglob("*"))

    def _can_update_reference_optional_listening(self, state):
        if not self._can_update_reference_candidates(state, allow_frozen=True):
            return False
        binding = state.get("inputs", {}).get("reference_voice_review")
        if not binding:
            return True
        try:
            root = Path(state["project"]).parent
            manifest = read_json(bound_file(root, binding))
            if (manifest.get("kind") not in ("reference_voice_review_v2", "reference_voice_review_v3")
                    or "listening_policy" in manifest):
                return False
            from .reference_voice_review import overlay_reference_banks
            _, originals = self.reference_preview_rows(state["id"], include_design=True)
            banks = {split: [row for row in originals if row["split"] == split] for split in ("train", "validation")}
            overlay_reference_banks(root, banks, binding)
            return True
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            return False

    def _can_update_hard_review(self, state):
        positions = {stage["id"]: i for i, stage in enumerate(state["plan"])}
        root = Path(state["project"]).parent
        if (state["index"] > positions["hard_review"] or self._job_alive(state.get("job") or {})
                or (root / "final_lock.json").exists()
                or state.get("inputs", {}).get("review_answers", {}).get("hard")
                or state.get("inputs", {}).get("review_results", {}).get("hard")):
            return False
        _, config = load_project(state["project"])
        if read_rows(resolved(root, config["manifests"]["hard_negative"])) or state.get("results", {}).get("hard_connect"):
            return False
        # A detached saved answer must not be evaded by rebuilding its queue.
        old_queues = {digest(path) for path in (root / ".studio").glob("hard_representatives*.jsonl")}
        for path in (root / ".studio/answers").glob("*.json"):
            if read_json(path).get("queue_sha256") in old_queues:
                return False
        return not (root / "review/content_results.json").exists()

    def _can_update_hard_budget(self, state):
        from .studio_steps import preset_settings
        positions = {stage["id"]: i for i, stage in enumerate(state["plan"])}
        if state["index"] > positions["hard_generation"] or self._job_alive(state.get("job") or {}):
            return False
        if state["settings"]["train_references"] != preset_settings(state["preset"])["train_references"]:
            return False
        root = Path(state["project"]).parent
        if (root / "final_lock.json").exists() or "hard_generation" in state.get("results", {}):
            return False
        if any(item.get("stage") == "hard_generation" for item in state.get("history", [])):
            return False
        return not any(path.is_file() for folder in ("data/generated/hard", "runs")
                       if (root / folder).exists() for path in (root / folder).rglob("*"))

    def _can_update_reference_admission(self, state):
        positions = {stage["id"]: i for i, stage in enumerate(state["plan"])}
        if state["index"] > positions.get("pilot", positions["positives"]) or self._job_alive(state.get("job") or {}):
            return False
        root = Path(state["project"]).parent
        if (root / "final_lock.json").exists() or read_json(root / "approval.json").get("generation_policy_approved"):
            return False
        return not any(path.is_file() for folder in ("data/pilot", "data/generated", "runs")
                       if (root / folder).exists() for path in (root / folder).rglob("*"))

    def _can_update_pilot(self, state):
        positions = {stage["id"]: i for i, stage in enumerate(state["plan"])}
        if state["index"] > positions["pilot_review"] or self._job_alive(state.get("job") or {}):
            return False
        root = Path(state["project"]).parent
        if (root / "final_lock.json").exists() or read_json(root / "approval.json").get("generation_policy_approved"):
            return False
        return not any(path.is_file() for folder in ("data/generated", "runs")
                       if (root / folder).exists() for path in (root / folder).rglob("*"))

    def _legacy_cuda_failure(self, state):
        """Identify the verified failure from the old CUDA package loader."""
        index, plan = state["index"], state["plan"]
        error, job = state.get("error"), state.get("last_job") or {}
        legacy_message = ("GPU 평가를 시작하지 못했습니다: GPU 실행에 필요한 구성 요소를 사용할 수 없습니다. "
                          "CUDAExecutionProvider is unavailable; GPU evaluation cannot silently become CPU evaluation "
                          "CPU로 자동 전환하지 않습니다. 문제를 해결한 뒤 다시 진행하세요.")
        if (state["status"] != "error" or index >= len(plan) or plan[index]["id"] != "evaluation"
                or state.get("job") or job.get("stage") != "evaluation" or not isinstance(error, dict)
                or error.get("stage") != "evaluation" or error.get("type") != "RuntimeError"
                or error.get("message") != legacy_message):
            return None
        history = state.get("history") or []
        if not history or history[-1].get("stage") != "evaluation":
            return None
        entry = history[-1]
        root = Path(state["project"]).parent.resolve()
        try:
            directory = Path(job["directory"]).resolve()
            if directory.parent != root / ".studio/jobs" or directory.name != job.get("task_id"):
                return None
            request_path = bound_file(root, {"path": directory / "request.json", "sha256": job["request_sha256"]})
            result_path = bound_file(root, {"path": entry["result"], "sha256": entry["sha256"]})
            if result_path != directory / "result.json":
                return None
            request, result = read_json(request_path), read_json(result_path)
            implementation = request.get("implementation_id")
            if (not isinstance(implementation, str) or not implementation or implementation == self._implementation_id
                    or request.get("stage") != "evaluation" or request.get("project") != state["project"]
                    or request.get("task_id") != job["task_id"] or result.get("task_id") != job["task_id"]
                    or request.get("config_sha256") != state["config_sha256"]
                    or result.get("config_sha256") != state["config_sha256"]
                    or result.get("request_sha256") != job["request_sha256"] or result.get("error") != error):
                return None
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None
        return {"implementation_id": implementation, "result": {"path": str(result_path), "sha256": entry["sha256"]}}

    def migrate(self, project_id):
        """Explicit, audited compatibility rebind; never an implicit resume."""
        with self._lock:
            state = self._load(project_id)
            self._finish_trial_material_budget_change(state)
            if state.get("status") == "completed":
                return self.describe(state)  # Historical workflows are never rewritten for a UI update.
            if state.get("implementation_id") == self._implementation_id:
                return self.describe(state)
            compatibility = self._migration_view(state)
            if not compatibility or compatibility["state"] != "available":
                raise ValueError((compatibility or {}).get("reason", "이 업데이트는 자동 이관할 수 없습니다."))
            if digest(state["project"]) != state["config_sha256"]:
                raise ValueError("모델 학습 설정이 변경되어 업데이트를 적용할 수 없습니다.")
            for other_id in self.registry["projects"]:
                other = self._load(other_id)
                if self._job_alive(other.get("job") or {}) or self._reference_review_job_alive(other):
                    raise ValueError("실행 중인 작업이 있습니다. 해당 작업이 끝난 뒤 업데이트를 적용하세요.")
            self._verify_history(state)
            self._recover_dead_locks(state)
            if _lock_paths(Path(state["project"]).parent):
                raise ValueError("소유자를 확인할 수 없는 자료 잠금이 있어 업데이트를 적용할 수 없습니다.")
            directory = Path(state["project"]).parent / ".studio" / "migrations" / uuid.uuid4().hex
            directory.mkdir(parents=True, exist_ok=False)
            before = directory / "workflow_before.json"
            before.write_bytes(self._path(project_id).read_bytes())
            receipt = directory / "receipt.json"
            prior_cuda_failure = self._legacy_cuda_failure(state)
            trial_change = compatibility.get("trial_material_budget_change")
            if trial_change:
                project = Path(state["project"])
                before_config = directory / "project_before.json"
                before_config.write_bytes(project.read_bytes())
                config = read_json(before_config)
                config["targets"]["korean_hours"] = trial_change["korean_hours"]
                after_config = directory / "project_after.json"
                write_json(after_config, config)
                trial_change = {**trial_change,
                                "previous_config": {"path": str(before_config), "sha256": digest(before_config)},
                                "updated_config": {"path": str(after_config), "sha256": digest(after_config)}}
            write_json(receipt, {"schema_version": 1, "kind": "compatible_workflow_update",
                "migrated_at": now(), "old_implementation_id": state.get("implementation_id"),
                "new_implementation_id": self._implementation_id, "config_sha256": state["config_sha256"],
                "previous_workflow": {"path": str(before), "sha256": digest(before)},
                "old_execution_contract": state.get("execution_contract"),
                "new_computation_sha256": self._execution_contract["computation_sha256"],
                "remaining_stages": [entry["id"] for entry in state["plan"][state["index"]:]],
                "history_sha256": identity(state.get("history", [])), "inputs_sha256": identity(state.get("inputs", {})),
                **({"trial_material_budget_change": trial_change} if trial_change else {}),
                **({"audited_acquisition_update": compatibility["audited_acquisition_update"]}
                   if compatibility.get("audited_acquisition_update") else {}),
                **({"audited_refactor_update": compatibility["audited_refactor_update"]}
                   if compatibility.get("audited_refactor_update") else {}),
                **({"audited_reference_update": compatibility["audited_reference_update"]}
                   if compatibility.get("audited_reference_update") else {}),
                **({"audited_reference_admission_update": compatibility["audited_reference_admission_update"]}
                   if compatibility.get("audited_reference_admission_update") else {}),
                **({"audited_pilot_update": compatibility["audited_pilot_update"]}
                   if compatibility.get("audited_pilot_update") else {}),
                **({"audited_hard_per_phrase_update": compatibility["audited_hard_per_phrase_update"]}
                   if compatibility.get("audited_hard_per_phrase_update") else {}),
                **({"audited_hard_review_update": compatibility["audited_hard_review_update"]}
                   if compatibility.get("audited_hard_review_update") else {}),
                **({"audited_reference_candidate_update": compatibility["audited_reference_candidate_update"]}
                   if compatibility.get("audited_reference_candidate_update") else {}),
                **({"audited_call_generation_recovery_update": compatibility["audited_call_generation_recovery_update"]}
                   if compatibility.get("audited_call_generation_recovery_update") else {}),
                **({"reference_budget_change": compatibility["reference_budget_change"]}
                   if compatibility.get("reference_budget_change") else {}),
                **({"previous_cuda_loader_failure": prior_cuda_failure} if prior_cuda_failure else {}),
                "preserved": compatibility["preserves"]})
            budget_change = compatibility.get("reference_budget_change")
            recovery_update = compatibility.get("audited_call_generation_recovery_update") or {}
            if recovery_update and recovery_update.get("kind") not in _PRESERVED_CALL_UPDATES:
                stage = state["plan"][state["index"]]["id"]
                result = state.get("results", {}).get(stage, {})
                if (state.get("status") == "waiting_input" and stage in ("pilot", "positives")
                        and result.get("input_kind") == "generation_policy"
                        and result.get("result", {}).get("full_target_reached") is False):
                    state.update(status="paused", auto_continue=False, error=None,
                                 next_action="통과한 호출어는 유지하고 실패한 항목만 자동 복구합니다. 이어서 진행하세요.")
            if compatibility.get("audited_reference_candidate_update"):
                # Separate state/outputs preserve every original WAV, manifest and
                # v1 answer; only a later explicit approval freezes selected voices.
                if compatibility["audited_reference_candidate_update"].get("kind") == "audited_reference_optional_listening_update":
                    pass  # Only the audited execution binding changes; review data and position are immutable here.
                elif compatibility["audited_reference_candidate_update"].get("kind") == "audited_reference_candidate_preparation_update":
                    state["reference_preparation_policy"] = "initial_candidate_batches_v1"
                    state.update(status="paused", auto_continue=False, error=None,
                                 next_action="기준 목소리 준비에서 빠진 분류의 첫 후보를 준비한 뒤 검수를 이어가세요.")
                else:
                    state["reference_voice_review_policy"] = "candidate_pool_v2"
                    state.update(status="paused", auto_continue=False, error=None,
                                 next_action="기준 목소리 후보를 듣고 성별·연령별로 선택하세요.")
            if compatibility.get("audited_hard_review_update") and self._can_update_hard_review(state):
                state["settings"]["hard_review_policy"] = "one_per_phrase_v1"
                if state["plan"][state["index"]]["id"] == "hard_review":
                    from .studio_steps import _hard_queue
                    descriptor = _hard_queue(state["project"], Path(state["project"]).parent / ".studio", "one_per_phrase_v1")
                    state["results"]["hard_review"] = {"state": "waiting_review", "reviews": [descriptor],
                                                       "message": "문구별 대표 음원을 확인하고 저장하세요."}
                    state.update(status="waiting_review", error=None)
            if compatibility.get("audited_hard_per_phrase_update"):
                from .studio_steps import preset_settings
                state["settings"].pop("hard_originals", None)
                state["settings"].update(hard_generation_policy="per_phrase_v1",
                    hard_samples_per_phrase=preset_settings(state["preset"])["hard_samples_per_phrase"])
            if compatibility.get("audited_pilot_update"):
                from .studio_steps import workflow_plan
                state["settings"]["pilot_review_policy"] = TRAIN_PILOT_POLICY
                state["plan"] = workflow_plan(state["settings"])
                pilot_index = next(i for i, stage in enumerate(state["plan"]) if stage["id"] == "pilot")
                state.update(index=min(state["index"], pilot_index), status="paused", auto_continue=False,
                             error=None, next_action="이어서 진행하면 기존 음원으로 목소리별 발음 검수 목록을 준비합니다.")
            if compatibility.get("audited_reference_admission_update"):
                from .studio_steps import workflow_plan
                state["settings"]["reference_admission_policy"] = "automatic_technical_v1"
                state["plan"] = workflow_plan(state["settings"])
                review_index = next(i for i, stage in enumerate(state["plan"]) if stage["id"] == "references_review")
                state.update(index=min(state["index"], review_index), status="paused", auto_continue=False,
                             error=None, next_action="이어서 진행하면 기준 목소리를 자동 검사합니다. 호출어 발음 검수는 그대로 진행합니다.")
            if budget_change:
                state["settings"]["train_references"] = budget_change["train_references"]
                state.update(index=budget_change["resume_index"], status="paused", auto_continue=False,
                             error=None, next_action="이어서 진행하면 기존 음원은 유지하고 부족한 학습용 목소리만 추가합니다.")
            if trial_change:
                state["settings"]["korean_hours"] = trial_change["korean_hours"]
                state["config_sha256"] = trial_change["updated_config"]["sha256"]
                state["pending_trial_material_budget_change"] = {"path": str(receipt), "sha256": digest(receipt)}
                if state.get("job"):
                    state["last_job"], state["job"] = state["job"], None
                state.update(status="paused", auto_continue=False, error=None,
                             next_action="받은 자료를 재사용합니다. 이어서 진행하면 500시간 목표로 준비합니다.")
            state["implementation_id"] = self._implementation_id
            state["execution_contract"] = {**self._execution_contract,
                "settings_sha256": identity(state["settings"]), "plan_sha256": identity(state["plan"])}
            state.setdefault("migrations", []).append({"path": str(receipt), "sha256": digest(receipt)})
            self._merge_results_checkpoint(state)
            if prior_cuda_failure:
                state.update(status="paused", auto_continue=False, error=None, evaluation_retry_pending=True,
                             next_action="선택한 장치로 평가를 다시 시작하려면 재개를 누르세요.")
            if state.get("status") in ("running", "pausing"):
                state.update(status="interrupted", auto_continue=False)
            self._save(state)
            self._finish_trial_material_budget_change(state)
            return self.describe(state)

    def _verify_history(self, state):
        verified = []
        for entry in state.get("history", []):
            if digest(entry["result"]) != entry["sha256"]:
                raise ValueError("이전 단계 완료 기록이 변경되었습니다.")
            verified.append((entry, read_json(entry["result"])))
        root, config = load_project(state["project"])
        policy = state["settings"].get("pilot_review_policy")
        positive_writer = {POSTGEN_PILOT_POLICY: "pilot_review", PREPOST_PILOT_POLICY: "positive_review"}.get(policy, "positives")
        writers = {resolved(root, config["manifests"][role]): writer for role, writer in
                   (("positive_train", positive_writer), ("positive_validation", positive_writer),
                    ("hard_negative", "hard_connect"))}
        latest = {}
        for index, (entry, completed) in enumerate(verified):
            if completed.get("error") or completed.get("result", {}).get("state") != "completed":
                continue
            for binding in completed.get("artifact_bindings", []):
                path = resolved(root, binding["path"])
                if writers.get(path) == entry["stage"]:
                    latest[path] = (index, binding["sha256"])
        observed = {}
        for index, (entry, completed) in enumerate(verified):
            for binding in completed.get("artifact_bindings", []):
                path = resolved(root, binding["path"])
                if path not in observed:
                    observed[path] = digest(path)
                if observed[path] == binding["sha256"]:
                    continue
                # data_connect creates empty future manifests. Only a later,
                # verified successful writer may fill those exact placeholders.
                # Earlier receipts and all non-placeholder artifacts stay intact.
                replacement = latest.get(path)
                if (entry["stage"] == "data_connect"
                        and binding["sha256"] == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
                        and path in writers):
                    if replacement and replacement[0] > index and replacement[1] == observed[path]:
                        continue
                    if (not replacement and writers[path] in ("pilot_review", "positive_review")
                            and state["index"] < len(state["plan"])
                            and state["plan"][state["index"]]["id"] == writers[path]):
                        from .pilot import matches_postgeneration_publication
                        if matches_postgeneration_publication(state["project"], self._effective_positive_generated(state), path):
                            continue
                raise ValueError("이전 단계의 결과 파일이 변경되었습니다: " + binding["path"])

    def _checkpoint_prefix_complete(self, state, count):
        stages = tuple(row["id"] for row in state["plan"][:count])
        if (len(stages) != count or state["index"] < count
                or any(state.get("results", {}).get(stage, {}).get("state") != "completed" for stage in stages)):
            return False
        connected = state["results"].get("data_connect", {})
        if connected.get("result", connected).get("shortages"):
            return False
        # A display marker alone cannot stand in for actual completed
        # worker receipts. Only read their small JSON, not downloaded archives.
        completed = {}
        for entry in state.get("history", []):
            if entry.get("stage") not in stages:
                continue
            if digest(entry["result"]) != entry.get("sha256"):
                raise ValueError("이전 단계 완료 기록이 변경되었습니다.")
            receipt = read_json(entry["result"])
            result = receipt.get("result", {})
            if not receipt.get("error") and result.get("state") == "completed":
                completed[entry["stage"]] = result
        return all(completed.get(stage) == state["results"][stage] for stage in stages)

    def _download_group_complete(self, state):
        return ([row["id"] for row in state["plan"][:4]] == ["frontend", "data_download", "data_review", "data_connect"]
                and self._checkpoint_prefix_complete(state, 4))

    @staticmethod
    def _navigation_bounds(state):
        plan = [row["id"] for row in state["plan"]]
        if "positive_review" in plan:
            positive_groups = (("call-pilot-generation", ("pilot",)), ("call-pilot-review", ("pilot_review",)),
                               ("positive-generation", ("positives",)), ("pronunciation", ("positive_review",)))
        elif "pilot" in plan:
            positive_groups = (("pronunciation", ("pilot", "pilot_review")), ("positive-generation", ("positives",)))
        else:
            positive_groups = (("positive-generation", ("positives",)), ("pronunciation", ("pilot_review",)))
        if state["settings"].get("omit_hard_audio") is True:
            hard_groups = ()
        elif "hard_pilot" in plan:
            hard_groups = (("hard-review", ("hard_pilot", "hard_review")),
                           ("hard-generation", ("hard_generation", "hard_connect")))
        else:
            hard_groups = (("hard-generation", ("hard_generation",)),
                           ("hard-review", ("hard_review", "hard_connect")))
        groups = _NAVIGATION_START + positive_groups + (("phrases", ("hard_phrases",)),) + hard_groups + _NAVIGATION_END
        if plan != [stage for _, stages in groups for stage in stages]:
            raise ValueError("화면 진행 확인과 실제 작업 순서가 다릅니다.")
        bounds, start = {}, 0
        for step, stages in groups:
            bounds[step] = (start, start + len(stages))
            start += len(stages)
        return bounds

    @staticmethod
    def _merge_results_checkpoint(state):
        """Carry unfinished reports across the old evaluation/results chapter boundary."""
        checkpoint = state.get("navigation_checkpoint") or {}
        index, plan = state["index"], state["plan"]
        if (isinstance(checkpoint, dict) and checkpoint.get("policy") == "explicit_story_v1" and index < len(plan)
                and plan[index]["id"] == "results"
                and (checkpoint.get("step"), checkpoint.get("state")) in
                (("evaluation", "awaiting_next"), ("results", "running"))):
            checkpoint.update(step="evaluation", state="running")
            if state["status"] == "paused" and not state.get("error"):
                state["next_action"] = "재개를 누르면 학습 결과를 준비합니다."

    def _verify_results_ready_to_open(self, state):
        if state["index"] != len(state["plan"]) or not self._checkpoint_prefix_complete(state, state["index"]):
            raise ValueError("학습 결과 준비 기록을 확인하지 못했습니다.")
        root = Path(state["project"]).parent.resolve()
        result = self._history_result(state, "results") or {}
        last = state["history"][-1]
        site = resolved(root, result.get("site", ""))
        if (last["stage"] != "results" or site.name != "index.html" or not site.is_relative_to(root / "reports")
                or not site.is_file() or not site.with_name("results-data.js").is_file()):
            raise ValueError("준비된 학습 결과 파일을 찾지 못했습니다.")
        provenance = site.with_name("provenance.json")
        receipt = read_json(last["result"])
        binding = next((entry for entry in receipt.get("artifact_bindings", [])
                        if resolved(root, entry["path"]) == provenance), None)
        if not binding:
            raise ValueError("학습 결과의 완료 기록을 찾지 못했습니다.")
        bound_file(root, binding)

    def _navigation_checkpoint_transition(self, state):
        checkpoint = state.get("navigation_checkpoint")
        if checkpoint is None:
            return None
        if (not isinstance(checkpoint, dict) or checkpoint.get("policy") != "explicit_story_v1"
                or checkpoint.get("state") not in ("awaiting_start", "running", "awaiting_next", "completed")):
            raise ValueError("화면 진행 확인 기록이 올바르지 않습니다.")
        bounds = self._navigation_bounds(state)
        if checkpoint.get("step") not in bounds:
            raise ValueError("화면 진행 확인 단계가 올바르지 않습니다.")
        phase, step, index = checkpoint["state"], checkpoint["step"], state["index"]
        start, end = bounds[step]
        if phase == "awaiting_start":
            repair = step == "pronunciation" and bool(state["inputs"].get("postgeneration_repair_rounds"))
            if index != start or state.get("job") or step == "downloads" and state.get("history"):
                raise ValueError("작업 시작 대기 기록이 실제 진행 상태와 다릅니다.")
            if step != "downloads" and not repair and state["plan"][index]["id"] not in _MANUAL_CHAPTER_STARTS:
                raise ValueError("작업 시작 대기 기록이 실제 진행 상태와 다릅니다.")
            return step
        if phase == "running":
            if not start <= index < end:
                raise ValueError("해당 화면의 작업 완료를 확인한 뒤 다음 단계로 진행하세요.")
            return step
        if (phase != "awaiting_next" or index != end or end >= len(state["plan"])
                or not self._checkpoint_prefix_complete(state, end)):
            raise ValueError("해당 화면의 작업과 필수 확인이 모두 완료되지 않았습니다.")
        return next((name for name, (left, _) in bounds.items() if left == end), None)

    def _download_checkpoint_transition(self, state):
        checkpoint = state.get("download_checkpoint")
        if checkpoint is None:
            return None
        if (not isinstance(checkpoint, dict) or checkpoint.get("policy") != "explicit_download_v1"
                or checkpoint.get("state") not in ("awaiting_start", "running", "awaiting_next", "released")):
            raise ValueError("다운로드 진행 확인 기록이 올바르지 않습니다.")
        phase, index = checkpoint["state"], state["index"]
        if phase == "awaiting_start":
            if index != 0 or state.get("history") or state.get("job"):
                raise ValueError("다운로드 시작 대기 기록이 실제 진행 상태와 다릅니다.")
            return "running"
        if phase == "running":
            if index >= 4:
                raise ValueError("다운로드 준비 완료를 확인한 뒤 다음 단계로 진행하세요.")
            return "running"
        if not self._download_group_complete(state) or phase == "awaiting_next" and index != 4:
            raise ValueError("다운로드·검사·자료 연결이 모두 완료되지 않았습니다.")
        return "released"

    def _launch(self, state):
        self._guard_config(state)
        storage_workspace = Path(state.get("storage_workspace", self.workspace))
        environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                           KOWW_CACHE_ROOT=state.get("cache_root", str(storage_workspace / "cache")))
        _set_torch_worker_backend(environment, state)
        self._stop_reference_worker()
        stage = state["plan"][state["index"]]
        if stage["id"] == "frontend":
            state["inputs"]["dependency_backend"] = _STUDIO_GPU_BACKEND
            state["dependency_setup_selected"] = True
        if stage["id"] == "references" and self._reference_preparation_required(state):
            previous = state.get("job") or state.get("last_job") or {}
            self._recover_reference_preparation_outputs(state, previous if previous.get("stage") == "references" else {})
            # A new explicit start/resume clears the previous pause request;
            # the archived marker remains available for recovery auditing.
            marker = Path(state["project"]).parent / ".studio/reference-candidates/preparation/pause.json"
            if marker.exists():
                marker.replace(marker.with_name("pause-before-" + uuid.uuid4().hex + ".json"))
        task_id = uuid.uuid4().hex
        task_dir = Path(state["project"]).parent / ".studio" / "jobs" / task_id
        task_dir.mkdir(parents=True)
        request = {"task_id": task_id, "project": state["project"], "workspace": str(storage_workspace),
                   "settings": state["settings"], "stage": stage["id"],
                   "context": {"results": state["results"],
                               "inputs": {**state["inputs"], "dependency_backend": _STUDIO_GPU_BACKEND}},
                   "config_sha256": state["config_sha256"], "implementation_id": self._implementation_id,
                   "result_path": str(task_dir / "result.json")}
        write_json(task_dir / "request.json", request)
        environment.pop("KOWW_STUDIO_REFERENCE_REVIEW", None)
        reference_review = state["inputs"].get("reference_voice_review")
        if reference_review:
            bound_file(Path(state["project"]).parent, reference_review)
            environment["KOWW_STUDIO_REFERENCE_REVIEW"] = json.dumps(reference_review)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + environment.get("PYTHONPATH", "")
        log_path = task_dir / "output.log"
        with log_path.open("ab") as log:
            child = self._popen([_stage_worker_python(environment), "-m", "korean_openwakeword.studio_worker",
                                 "--request", str(task_dir / "request.json")],
                                stdout=log, stderr=subprocess.STDOUT, cwd=Path(state["project"]).parent,
                                env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        creation = process_identity(child.pid)
        self._children[task_id] = child
        if stage["id"] == "evaluation":
            state.pop("evaluation_retry_pending", None)
        state.update(status="running", error=None, next_action="작업을 진행하고 있습니다.",
                     job={"task_id": task_id, "pid": child.pid, "creation_identity": creation,
                          "stage": stage["id"], "started_at": now(), "directory": str(task_dir),
                          "request_sha256": digest(task_dir / "request.json"), "log": str(log_path)})
        state.setdefault("started_at", now())
        self._save(state)

    def _finish_no_hard_batch(self, state):
        pending = state.get("pending_no_hard_batch")
        if not pending:
            return
        project = Path(state["project"])
        replacement = bound_file(project.parent, pending["replacement"])
        target = state["config_sha256"]
        if pending["replacement"]["sha256"] != target:
            raise ValueError("유사어 제외 학습 설정의 저장 기록이 다릅니다.")
        current = digest(project)
        if current != target:
            if current != pending["previous_config_sha256"]:
                raise ValueError("유사어 사용 여부를 저장하는 동안 학습 설정이 바뀌었습니다.")
            write_json(project, read_json(replacement))
            if digest(project) != target:
                raise ValueError("유사어 제외 학습 설정을 적용하지 못했습니다.")
        state.pop("pending_no_hard_batch")
        self._save(state)

    def _apply_no_hard_batch(self, state, worker_result, current_hash):
        from .project import BATCH, NO_HARD_BATCH
        from .studio_steps import HARD_AUDIO_STAGES

        output = worker_result["result"].get("result", {})
        replacement = output.get("project_without_hard")
        inputs = state["inputs"]
        skipped = inputs.get("hard_phrases_approved") is True and inputs.get("hard_phrases") == []
        if not skipped and replacement is None:
            return
        if (not skipped or output.get("user_approved") is not True or output.get("phrases") != []
                or not isinstance(replacement, dict) or replacement not in worker_result.get("artifact_bindings", [])
                or current_hash != worker_result["config_sha256"]):
            raise ValueError("유사어를 사용하지 않는다는 선택의 완료 기록이 올바르지 않습니다.")
        root, config = load_project(state["project"])
        path = bound_file(root, replacement)
        reduced = {**config, "batch": dict(NO_HARD_BATCH), "hard_negative_samples": 0}
        if config["batch"] != BATCH or read_json(path) != reduced:
            raise ValueError("유사어 사용 여부 외의 학습 설정이 변경되었습니다.")
        manifest = resolved(root, config["manifests"]["hard_negative"])
        if manifest.exists() and manifest.stat().st_size:
            raise ValueError("학습에 연결된 유사어 자료가 있으면 유사어를 생략할 수 없습니다.")
        # Persist the transaction and the new plan together before installing the
        # verified configuration. Recovery finishes an interrupted commit once.
        state["pending_no_hard_batch"] = {"replacement": replacement, "previous_config_sha256": current_hash}
        state["config_sha256"] = replacement["sha256"]
        state["settings"]["omit_hard_audio"] = True
        state["plan"] = [entry for entry in state["plan"] if entry["id"] not in HARD_AUDIO_STAGES]
        if "execution_contract" in state:
            state["execution_contract"].update(settings_sha256=identity(state["settings"]),
                                               plan_sha256=identity(state["plan"]))

    def _finish_job(self, state):
        job = state.get("job") or {}
        if not job.get("directory"):
            return False
        path = Path(job["directory"]) / "result.json"
        if not path.exists():
            return False
        result = read_json(path)
        if (result.get("task_id") != job["task_id"] or result.get("request_sha256") != job["request_sha256"]
                or result.get("config_sha256") != state["config_sha256"]):
            raise ValueError("단계 완료 기록이 실제 실행 요청과 일치하지 않습니다.")
        for binding in result.get("artifact_bindings", []):
            if digest(binding["path"]) != binding["sha256"]:
                raise ValueError("단계 결과 파일이 변경되었습니다: " + binding["path"])
        current_hash = digest(state["project"])
        if current_hash != result.get("result_config_sha256", state["config_sha256"]):
            raise ValueError("단계 이후 모델 학습 설정이 변경되었습니다.")
        state["config_sha256"] = current_hash
        state["last_job"] = job
        state["job"] = None
        if result.get("error"):
            state.update(status="error", error=result["error"], next_action="오류 원인을 확인한 뒤 이어서 진행을 누르세요.")
        else:
            output = result["result"]
            stage = job["stage"]
            state["results"][stage] = output
            phase = output.get("state", "completed")
            if phase == "waiting_review":
                for review in output.get("reviews", []):
                    if digest(review["queue"]) != review.get("queue_sha256"):
                        raise ValueError("완료 시점의 검수 목록이 변경되었습니다.")
                    if review.get("pool_manifest"):
                        review["pool_sha256"] = digest(review["pool_manifest"])
                    # An invalidated saved answer must not hide a repeated gate.
                    for key in ("review_answers", "review_results"):
                        state["inputs"].get(key, {}).pop(review["id"], None)
                state.update(status=phase, next_action="아래 음원을 확인하고 검수 완료·저장을 누르세요.")
            elif phase == "waiting_input":
                state.update(status=phase, next_action=output.get("message", "아래 선택을 확인하세요."))
            elif phase == "completed":
                if stage == "hard_phrases":
                    self._apply_no_hard_batch(state, result, current_hash)
                state["index"] += 1
                state.update(status="completed" if state["index"] >= len(state["plan"]) else "ready", next_action="다음 단계를 준비합니다.")
                if state["status"] == "completed":
                    state["auto_continue"] = False
                    state["completed_at"] = result.get("completed_at") if _timestamp(result.get("completed_at")) else now()
            elif phase == "paused" and stage == "references" and self._reference_preparation_required(state):
                state.update(status="paused", auto_continue=False,
                             next_action="현재 후보 묶음을 저장했습니다. 재개하면 남은 분류를 준비합니다.")
            elif phase == "paused" and stage in ("positives", "hard_pilot", "hard_generation"):
                state.update(status="paused", auto_continue=False,
                             next_action="완료한 음성을 저장했습니다. 재개하면 남은 음성을 생성합니다.")
            elif phase == "paused" and stage in STAGE_PAUSE_MESSAGES:
                state.update(status="paused", auto_continue=False,
                             next_action="완료한 작업을 저장했습니다. 이어서 진행을 누르면 남은 작업을 시작합니다.")
            else:
                state.update(status="error", error="지원하지 않는 단계 종료 상태: " + str(phase))
        state.setdefault("history", []).append({"stage": job["stage"], "started_at": job["started_at"],
                                                "completed_at": now(), "result": str(path), "sha256": digest(path)})
        checkpoint = state.get("download_checkpoint")
        if (checkpoint and job["stage"] == "data_connect" and state["status"] == "ready"
                and state["index"] == 4):
            if (not isinstance(checkpoint, dict) or checkpoint.get("policy") != "explicit_download_v1"
                    or checkpoint.get("state") != "running" or not self._download_group_complete(state)):
                raise ValueError("다운로드 준비 완료 근거를 확인할 수 없습니다.")
            checkpoint["state"] = "awaiting_next"
            state.update(status="paused", auto_continue=False,
                         next_action="자료 준비를 마쳤습니다. 다음을 누르세요.")
        navigation = state.get("navigation_checkpoint")
        if navigation and state["status"] in ("ready", "completed"):
            if not isinstance(navigation, dict) or navigation.get("policy") != "explicit_story_v1":
                raise ValueError("화면 진행 확인 기록이 올바르지 않습니다.")
            if job["stage"] == "results" and navigation.get("step") == "results" and navigation.get("state") == "running":
                # A report worker from before the update may finish while the server is stopped.
                navigation["step"] = "evaluation"
            bounds = self._navigation_bounds(state)
            step = navigation.get("step")
            if step not in bounds or navigation.get("state") != "running":
                raise ValueError("화면 진행 확인 기록이 실제 작업과 다릅니다.")
            if state["index"] == bounds[step][1]:
                if not self._checkpoint_prefix_complete(state, state["index"]):
                    raise ValueError("해당 화면의 작업 완료 근거를 확인할 수 없습니다.")
                if state["status"] == "completed":
                    navigation["state"] = "awaiting_next"
                    state["next_action"] = "학습 결과를 준비했습니다. 다음을 누르세요."
                else:
                    navigation["state"] = "awaiting_next"
                    state.update(status="paused", auto_continue=False,
                                 next_action="이 단계의 작업을 마쳤습니다. 다음을 누르세요.")
        self._save(state)
        self._finish_no_hard_batch(state)
        return True

    def _pilot_generation_retry(self, state):
        index = state["index"]
        if (state["status"] != "waiting_input" or index >= len(state["plan"])
                or state["plan"][index]["id"] != "pilot"
                or state["settings"].get("pilot_review_policy") != PREPOST_PILOT_POLICY):
            return None
        output = state["results"].get("pilot", {})
        result = output.get("result", {})
        if output.get("input_kind") != "generation_policy" or result.get("full_target_reached") is not False:
            return None
        accepted, target = result.get("technical_pass"), result.get("target")
        failures = result.get("exhausted_slots") or output.get("exhausted_slots")
        if (type(accepted) is not int or type(target) is not int or not 0 <= accepted < target
                or not isinstance(failures, list) or not 0 < len(failures) <= target - accepted):
            return None
        from .pilot import MAX_PREFLIGHT_QUALITY_RETRY_ROUNDS, preflight_quality_retry_rounds
        rounds = preflight_quality_retry_rounds(state["inputs"])
        if rounds >= MAX_PREFLIGHT_QUALITY_RETRY_ROUNDS:
            return None
        return {"accepted_count": accepted, "target_count": target, "failed_count": len(failures),
                "retry_rounds": rounds}

    def _hard_generation_retry(self, state):
        if state["status"] != "waiting_input" or state["index"] >= len(state["plan"]):
            return None
        stage = state["plan"][state["index"]]["id"]
        if stage not in ("hard_pilot", "hard_generation"):
            return None
        output = state["results"].get(stage, {})
        result = output.get("result", {})
        if output.get("input_kind") != "generation_policy" or result.get("full_target_reached") is not False:
            return None
        from .hard_tts import hard_generation_recovery_available
        journal, target = self._hard_generation_progress(state, Path(state["project"]).parent / "data", stage)
        if not hard_generation_recovery_available(journal.parent, pilot=stage == "hard_pilot"):
            return None
        accepted = self._journal_counts(journal)["passed"]
        if not 0 <= accepted < target:
            return None
        return {"accepted_count": accepted, "target_count": target, "failed_count": target - accepted}

    def retry_generation(self, project_id):
        return self.start(project_id, retry_failed_generation=True)

    def start(self, project_id, *, retry_failed_generation=False, expected_dependency_backend=None,
              expected_evaluation_backend=None, expected_start_step=None):
        with self._lock:
            state = self._load(project_id)
            self._finish_trial_material_budget_change(state)
            if expected_dependency_backend is not None or expected_evaluation_backend is not None:
                index = state["index"]
                stage = state["plan"][index]["id"] if index < len(state["plan"]) else None
                inputs = state["inputs"]
                evaluation_backend = _studio_evaluation_backend(state["settings"], inputs)
                if evaluation_backend == "auto":
                    evaluation_backend = "cuda"
                expected = ((expected_dependency_backend, "frontend", _STUDIO_GPU_BACKEND),
                            (expected_evaluation_backend, "evaluation", evaluation_backend))
                if any(choice is not None and (stage != expected_stage or choice != selected)
                       for choice, expected_stage, selected in expected):
                    raise ValueError("연산 도구 선택이나 현재 단계가 바뀌었습니다. 현재 선택을 확인한 뒤 다시 진행하세요.")
            pilot_retry = self._pilot_generation_retry(state) if retry_failed_generation else None
            retry = pilot_retry or (self._hard_generation_retry(state) if retry_failed_generation else None)
            if retry_failed_generation and (not retry or self._job_alive(state.get("job") or {})):
                raise ValueError("다시 생성할 음성이 없습니다. 현재 작업 상태를 확인하세요.")
            if state["status"] == "completed":
                if expected_start_step is not None:
                    return self.describe(state)
                checkpoint = state.get("navigation_checkpoint") or {}
                if checkpoint == {"policy": "explicit_story_v1", "step": "evaluation", "state": "awaiting_next"}:
                    self._verify_results_ready_to_open(state)
                    checkpoint["state"] = "completed"
                    state["next_action"] = "학습 결과를 확인하세요."
                    state["updated_at"] = now()
                    write_json(self._path(project_id), state)
                return self.describe(state)
            self._guard_config(state)
            if self._reference_preparation_job_alive(state):
                raise ValueError("기준 목소리 후보 준비 작업이 끝난 뒤 진행하세요.")
            if (self._reference_review_required(state) and self._reference_preparation_required(state)
                    and not self._reference_preparation_view(state)["ready"]):
                raise ValueError("모든 분류의 첫 후보 준비를 완료한 뒤 검수로 이동하세요.")
            checkpoint_state = self._download_checkpoint_transition(state)
            navigation_step = self._navigation_checkpoint_transition(state)
            if self._reference_review_required(state):
                reference_review = state["inputs"].get("reference_voice_review")
                if not reference_review:
                    raise ValueError("기준 목소리의 모든 묶음을 검수한 뒤 다음 단계로 이동하세요.")
                bound_file(Path(state["project"]).parent, reference_review)
            navigation = state.get("navigation_checkpoint") or {}
            if (navigation.get("state") == "awaiting_start" and navigation_step != "downloads"
                    and expected_start_step is None):
                return self.describe(state)  # A repeated Next request cannot start the new chapter.
            if expected_start_step is not None and (expected_start_step != navigation_step
                    or navigation.get("state") not in ("awaiting_start", "running")):
                raise ValueError("작업 시작 화면이 바뀌었습니다. 현재 화면을 확인하세요.")
            if (navigation.get("state") == "awaiting_next" and navigation_step
                    and state["plan"][state["index"]]["id"] in _MANUAL_CHAPTER_STARTS):
                navigation.update(step=navigation_step, state="awaiting_start")
                state.update(status="ready", auto_continue=False, input_submitted=False,
                             next_action="시작을 누르면 이 단계의 작업을 시작합니다.")
                self._save(state)
                return self.describe(state)
            if state["status"] in ("running", "pausing") and self._job_alive(state.get("job") or {}):
                state["auto_continue"] = True
                self._save(state)
                return self.describe(state)
            for other_id in self.registry["projects"]:
                other = self._load(other_id)
                if self._reference_review_job_alive(other):
                    raise ValueError("기준 목소리 다시 생성이 끝난 뒤 학습을 시작하세요.")
                if self.analysis.busy(other_id):
                    raise ValueError("모델 비교·선택 작업이 끝난 뒤 학습을 시작하세요.")
                scheduled = other["status"] in ("ready", "running", "pausing") and other.get("auto_continue")
                if other_id != project_id and (scheduled or self._job_alive(other.get("job") or {})):
                    raise ValueError("다른 모델 학습이 실행 중입니다. 해당 작업을 먼저 일시정지하세요.")
            if state["status"] == "completed":
                return self.describe(state)
            if state["status"] == "waiting_review":
                return self.describe(state)
            if state["status"] == "waiting_input" and not state.get("input_submitted") and not retry:
                return self.describe(state)
            state.update(auto_continue=True, input_submitted=False)
            self._verify_history(state)
            # Finish a worker that completed while the browser/server was closed.
            retrying_evaluation = (expected_evaluation_backend is not None
                and (state.get("job") or {}).get("stage") == "evaluation"
                and not self._job_alive(state["job"]))
            if state.get("job") and self._finish_job(state):
                if (state["status"] in ("waiting_review", "waiting_input", "completed")
                        or state["status"] == "error" and not retrying_evaluation
                        or (state.get("download_checkpoint") or {}).get("state") == "awaiting_next"
                        or (state.get("navigation_checkpoint") or {}).get("state") == "awaiting_next"):
                    return self.describe(state)
            if checkpoint_state:
                state["download_checkpoint"]["state"] = checkpoint_state
            if navigation_step:
                state["navigation_checkpoint"].update(step=navigation_step, state="running")
            self._recover_dead_locks(state)
            if pilot_retry:
                state["inputs"]["call_pilot_quality_retry"] = {
                    "review_round": len(state["inputs"].get("call_pilot_reviews", [])),
                    "rounds": pilot_retry["retry_rounds"] + 1,
                }
            self._launch(state)
            return self.describe(state)

    def pause(self, project_id):
        with self._lock:
            state = self._load(project_id)
            if self._reference_preparation_job_alive(state):
                return self.prepare_pause(project_id)
            state["auto_continue"] = False
            job = state.get("job") or {}
            if self._job_alive(job):
                candidate_preparation = job["stage"] == "references" and self._reference_preparation_required(state)
                next_action = request_stage_pause(state, job, candidate_preparation=candidate_preparation)
                state.update(status="pausing", next_action=next_action)
            elif job.get("stage") in ("positives", "hard_pilot", "hard_generation") and self._finish_job(state):
                if state["status"] == "ready":
                    state.update(status="paused", next_action="이어서 진행을 누르면 재개합니다.")
            elif state["status"] not in ("completed", "waiting_review", "waiting_input"):
                state.update(status="paused", next_action="이어서 진행을 누르면 재개합니다.")
            self._save(state)
            return self.describe(state)

    def _recover_dead_locks(self, state):
        previous = state.get("job") or state.get("last_job")
        if not previous or self._job_alive(previous):
            return
        root = Path(state["project"]).parent
        workspace = Path(state.get("storage_workspace", self.workspace))
        shared = workspace / "shared"
        paths = _lock_paths(root)
        for pattern in ("*/.writer.lock", "downloads/*/.writer.lock", "downloads/common_rir/*/.writer.lock", "mit_rir/16khz/*/.writer.lock",
                        "automatic_sources_v3/parts/*/.writer.lock",
                        "automatic_sources_v3/parts/*/.canonical_lock/.writer.lock"):
            paths.extend(shared.glob(pattern))
        nested = self._automatic_download_locks(shared) if previous.get("stage") == "data_download" else {}
        owners = {previous.get("pid"), self._worker_owner(previous).get("pid")} - {None}
        for path in dict.fromkeys([*paths, *nested]):
            record = read_json(path)
            pid = record.get("pid")
            job = previous if type(pid) is int and pid in owners else None
            if job is None and path in nested:
                job = self._archived_download_lock_job(root, workspace, nested[path], record)
            if job is None:
                raise ValueError("다른 작업의 자료 잠금이 남아 있습니다: " + str(path))
            if process_identity(pid) is not None:
                raise ValueError("잠금 소유 PID가 현재 살아 있습니다. 재사용된 PID라도 임의 해제하지 않습니다.")
            archive = root / ".studio" / "recovered_locks" / (identity(str(path)) + "_" + uuid.uuid4().hex + ".json")
            write_json(archive, {"original": str(path), "record": record, "job": job, "recovered_at": now()})
            path.unlink()

    @staticmethod
    def _automatic_download_locks(shared):
        """Derive nested file locks from the pinned provider inventory, without walking audio."""
        from .commercial_sources import _validate_resolution

        locks = {}
        for namespace in ("automatic_sources_v1", "automatic_sources_v2", "automatic_sources_v3"):
            for resolution in shared.glob(namespace + "/parts/*/originals/source_resolution.json"):
                if resolution.resolve() != resolution:
                    continue
                try:
                    saved = read_json(resolution)
                    _validate_resolution(saved)
                except (OSError, ValueError, TypeError, KeyError):
                    continue  # The acquisition step reports invalid provider data.
                part = resolution.parent.parent
                for asset in saved.get("assets", []) + saved.get("metadata_assets", []):
                    output = resolution.parent / asset["path"]
                    lock = output.parent / ("." + output.name + ".download") / ".writer.lock"
                    if lock.is_file() and lock.resolve() == lock:
                        locks[lock] = part
                if namespace in ("automatic_sources_v2", "automatic_sources_v3"):
                    for index in range(len(saved.get("assets", []))):
                        lock = part / "audio" / f"part_{index:04d}" / ".writer.lock"
                        if lock.is_file() and lock.resolve() == lock:
                            locks[lock] = part
        return locks

    def _archived_download_lock_job(self, root, workspace, part, record):
        """Use the recovered outer lock when a newer failure replaced last_job."""
        pid, began = record.get("pid"), _timestamp(record.get("started_at"))
        if type(pid) is not int or pid < 1 or began is None:
            return None
        outer_locks = {str(part / ".writer.lock"), str(part / ".canonical_lock" / ".writer.lock")}
        for path in (root / ".studio" / "recovered_locks").glob("*.json"):
            try:
                evidence = read_json(path)
                if evidence.get("original") not in outer_locks or evidence["record"]["pid"] != pid:
                    continue
                lower = _timestamp(evidence["record"].get("started_at"))
                upper = _timestamp(evidence.get("recovered_at"))
                if lower is None or upper is None or not lower <= began <= upper:
                    continue
                job = evidence["job"]
                task_id = job["task_id"]
                if job.get("stage") != "data_download" or not re.fullmatch(r"[0-9a-f]{32}", task_id):
                    continue
                directory = root / ".studio" / "jobs" / task_id
                if directory != Path(job["directory"]) or directory.resolve() != directory:
                    continue
                request_path = directory / "request.json"
                request = read_json(bound_file(root, {"path": request_path, "sha256": job["request_sha256"]}))
                if (request.get("task_id") != task_id or request.get("stage") != "data_download"
                        or Path(request["project"]) != root / "project.json" or Path(request["workspace"]) != workspace):
                    continue
                owner = self._worker_owner(job)
                started = _timestamp(owner.get("started_at"))
                if (owner.get("pid") == pid and owner.get("creation_identity")
                        and started is not None and started <= lower and not self._job_alive(job)):
                    return job
            except (OSError, ValueError, TypeError, KeyError):
                continue  # Insufficient evidence cannot authorize recovery.
        return None

    def tick(self):
        with self._lock:
            self._expire_reference_worker()
            for project_id in self.registry["projects"]:
                state = self._load(project_id)
                if state.get("reference_preparation_job"):
                    self._finish_reference_preparation(state)
                if state["status"] not in ("running", "pausing"):
                    continue
                job = state.get("job") or {}
                child = self._children.get(job.get("task_id"))
                if child is not None and child.poll() is None or self._job_alive(job):
                    continue
                continuing = state.get("auto_continue", False)
                try:
                    finished = self._finish_job(state)
                except (OSError, ValueError, KeyError) as error:
                    state.update(status="error", auto_continue=False, error={"message": str(error), "type": type(error).__name__},
                                 next_action="완료 근거 확인에 실패했습니다. 로그를 확인하세요.")
                    self._save(state)
                    continue
                if not finished:
                    state.update(status="interrupted", auto_continue=False,
                                 next_action="작업이 중단됐습니다. 로그를 확인한 뒤 이어서 진행하세요.")
                    self._save(state)
                elif state["status"] == "ready":
                    if continuing:
                        if (state.get("implementation_id") != self._implementation_id
                                and (state.get("execution_contract") or {}).get("computation_sha256")
                                == self._execution_contract["computation_sha256"]):
                            # A user-started run can adopt a display-only update after
                            # the current worker's completion has been verified.
                            self.migrate(project_id)
                            state = self._load(project_id)
                        self._launch(state)
                    else:
                        state.update(status="paused", next_action="일시정지했습니다. 이어서 진행을 누르세요.")
                        self._save(state)

    def _loop(self):
        while not self._closing.wait(.75):
            try:
                self.tick()
            except (OSError, ValueError, KeyError) as error:
                # Persist orchestration failures instead of abandoning a daemon.
                write_json(self.directory / "manager_error.json", {"error": str(error), "at": now()})

    def run(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()

    def close(self):
        self._closing.set()
        if self._thread:
            self._thread.join(timeout=3)
        with self._lock:
            self._stop_reference_worker(wait=False)
        for service in list(self._microphones.values()):
            with service._lock:
                service._close()

    def _can_edit_hard_phrases(self, state):
        plan, index = state["plan"], state["index"]
        status = state["status"]
        pending_start = status == "ready" and (state.get("navigation_checkpoint") or {}).get("state") == "awaiting_start"
        if (not pending_start and status not in ("paused", "waiting_input", "interrupted", "error") or state.get("hard_phrase_edit")
                or index >= len(plan) or not (self._history_result(state, "hard_phrases") or {}).get("phrases")):
            return False
        job = state.get("job") or {}
        if job and (status not in ("interrupted", "error") or self._job_alive(job)):
            return False
        stage, results = plan[index]["id"], state.get("results", {})
        result = results.get(stage, {})
        if status == "waiting_input" and result.get("input_kind") != "generation_policy":
            return False
        # An old worker may finish bulk generation after a pause request.
        # Allow the edit at the next boundary only before review or admission starts.
        after_generation = (status == "paused" and stage in ("hard_review", "hard_connect") and stage not in results
                            and (state.get("last_job") or {}).get("stage") == "hard_generation")
        if (stage not in ("hard_pilot", "hard_generation") and not after_generation) or "hard_connect" in results:
            return False
        root, config = load_project(state["project"])
        manifest = resolved(root, config["manifests"]["hard_negative"])
        return not (root / "final_lock.json").exists() and (not manifest.exists() or manifest.stat().st_size == 0)

    def edit_hard_phrases(self, project_id):
        with self._lock:
            state = self._load(project_id)
            if state["status"] == "waiting_input" and state.get("hard_phrase_edit"):
                return self.describe(state)
            if not self._can_edit_hard_phrases(state):
                raise ValueError("유사어 음성 생성이 일시정지된 뒤에 문구를 수정할 수 있습니다.")
            self._guard_config(state)
            if state.get("job"):
                self._recover_dead_locks(state)
            index = next(i for i, stage in enumerate(state["plan"]) if stage["id"] == "hard_phrases")
            saved = self._history_result(state, "hard_phrases")
            state["hard_phrase_edit"] = {key: state.get(key) for key in
                                         ("status", "index", "navigation_checkpoint", "next_action", "input_submitted", "error", "job")}
            state["hard_phrase_edit"]["phrases"] = saved["phrases"]
            if state.get("navigation_checkpoint"):
                state["navigation_checkpoint"] = {**state["navigation_checkpoint"], "step": "phrases", "state": "running"}
            state.update(index=index, status="waiting_input", auto_continue=False, input_submitted=False, error=None, job=None,
                         next_action="유사어를 수정한 뒤 다음을 누르세요.")
            self._save(state)
            return self.describe(state)

    def _apply_hard_phrase_edit(self, state, phrases):
        edit = state.pop("hard_phrase_edit", None)
        if not edit:
            return True
        if phrases == edit["phrases"]:
            state.update({key: value for key, value in edit.items() if key != "phrases"})
            state["auto_continue"] = False
            return False
        inputs = state["inputs"]
        replaced = {stage: state["results"].pop(stage) for stage in
                    ("hard_phrases", "hard_pilot", "hard_review", "hard_generation") if stage in state["results"]}
        old_records = {key: inputs.get(key, {}).pop("hard", None) for key in ("review_answers", "review_results")}
        state.setdefault("hard_phrase_history", []).append({"previous_revision": inputs.get("hard_phrase_revision"),
            "phrases": edit["phrases"], "results": replaced,
            **({"previous_job": edit["job"]} if edit.get("job") else {}),
            **{key: record for key, record in old_records.items() if record}})
        inputs["hard_phrase_revision"] = uuid.uuid4().hex
        return True

    def _dependency_selection_available(self, state):
        index = state["index"]
        if (index >= len(state["plan"]) or state["plan"][index]["id"] != "frontend"
                or self._job_alive(state.get("job") or {})):
            return False
        if state["status"] in ("ready", "paused", "error", "interrupted"):
            return True
        if state["status"] == "waiting_input":
            result = state["results"].get("frontend", {})
            return (result.get("input") or {}).get("kind", result.get("input_kind")) == "dependency_setup"
        return False

    def _save_dependency_selection(self, state, backend):
        self._guard_config(state)
        if state.get("job"):
            if self._finish_job(state):
                if not self._dependency_selection_available(state):
                    raise ValueError("작업이 완료되어 이 단계의 연산 도구를 변경할 수 없습니다.")
            else:
                state["last_job"] = state.pop("job")
        state["inputs"]["dependency_backend"] = backend
        state.update(status="paused", error=None, auto_continue=False, input_submitted=True,
                     dependency_setup_selected=True, next_action="설치·다운로드 시작을 누르세요.")
        self._save(state)
        return self.describe(state)

    def submit_input(self, project_id, payload):
        with self._lock:
            state = self._load(project_id)
            if "evaluation_backend" in payload or payload.get("dependency_backend", _STUDIO_GPU_BACKEND) != _STUDIO_GPU_BACKEND:
                raise ValueError("Studio 학습에는 NVIDIA GPU(CUDA 12.8)가 필요합니다.")
            defer_dependency_install = payload.get("defer_dependency_install", False)
            if type(defer_dependency_install) is not bool:
                raise ValueError("학습 도구 설치 연기 설정은 참 또는 거짓으로 지정하세요.")
            if defer_dependency_install:
                backend = payload.get("dependency_backend")
                if (backend != _STUDIO_GPU_BACKEND or set(payload) - {"dependency_backend", "defer_dependency_install"}
                        or not self._dependency_selection_available(state)):
                    raise ValueError("학습 도구를 선택하는 단계에서 작업이 없을 때만 설치를 미룰 수 있습니다.")
                return self._save_dependency_selection(state, backend)
            if state["status"] != "waiting_input":
                raise ValueError("현재 입력을 기다리는 단계가 아닙니다.")
            if state.get("hard_phrase_edit") and set(payload) != {"phrases"}:
                raise ValueError("수정할 유사어 문구를 입력하세요.")
            if "phrases" in payload:
                if state["plan"][state["index"]]["id"] != "hard_phrases":
                    raise ValueError("유사어 문구를 입력하는 단계가 아닙니다.")
                phrases = payload["phrases"]
                if not isinstance(phrases, list) or any(not isinstance(p, str) for p in phrases):
                    raise ValueError("유사어를 한 줄에 하나씩 입력하세요.")
                from .hard_tts import _phrases
                _, config = load_project(state["project"])
                if phrases:
                    phrases = _phrases(phrases, config["wakeword"])
                if state.get("hard_phrase_edit"):
                    self._guard_config(state)
                    if not self._apply_hard_phrase_edit(state, phrases):
                        self._save(state)
                        return self.describe(state)
                state["inputs"].update(hard_phrases=phrases, hard_phrases_approved=True)
            elif "admissions" in payload:
                admissions = payload["admissions"]
                if not isinstance(admissions, list) or not admissions or any(not isinstance(p, str) for p in admissions):
                    raise ValueError("준비된 자료 묶음의 승인 기록 경로가 필요합니다.")
                state["inputs"]["material_admissions"] = [str(_safe_root(p)) for p in admissions]
            elif "dependency_backend" in payload:
                if (payload["dependency_backend"] != _STUDIO_GPU_BACKEND
                        or set(payload) - {"dependency_backend", "defer_dependency_install"}
                        or not self._dependency_selection_available(state)):
                    raise ValueError("실행 도구를 설정하는 단계에서만 NVIDIA GPU 설정을 제출할 수 있습니다.")
                state["inputs"]["dependency_backend"] = payload["dependency_backend"]
            elif "source" in payload:
                source = payload["source"]
                if not isinstance(source, dict) or not isinstance(source.get("directory"), str):
                    raise ValueError("추가 자료의 음원 폴더를 선택하세요.")
                source = dict(source, directory=str(_safe_root(source["directory"])))
                state["inputs"].setdefault("additional_sources", []).append(source)
            else:
                raise ValueError("지원하지 않는 입력입니다.")
            state.update(status="paused", input_submitted=True)
            self._save(state)
            return self.start(project_id)

    review_descriptors = staticmethod(studio_reviews.review_descriptors)
    _call_review_phase = staticmethod(studio_reviews.call_review_phase)
    _preflight_draft_path = staticmethod(studio_reviews.preflight_draft_path)
    _preflight_draft = staticmethod(studio_reviews.read_preflight_draft)
    _draft_response = staticmethod(studio_reviews.draft_response)
    _save_preflight_draft = staticmethod(studio_reviews.save_preflight_draft)

    def review_queue(self, project_id, queue_id):
        state = self._load(project_id)
        review = next((r for r in self.review_descriptors(state) if r["id"] == queue_id), None)
        if not review:
            raise ValueError("현재 검수 목록이 아닙니다. 화면을 새로고침하세요.")
        return state, review, studio_reviews.verify_review_queue(state, review)

    def preflight_draft(self, project_id, queue_id):
        with self._lock:
            state, review, rows = self.review_queue(project_id, queue_id)
            return self._draft_response(self._preflight_draft(state, review, rows), rows)

    @staticmethod
    def _call_voice_reference(row):
        reference = row.get("preflight_reference")
        if not isinstance(reference, dict) or any(row.get(key) and reference.get(key)
                and row[key] != reference[key] for key in ("split", "voice_family_id")):
            return row
        return reference

    @staticmethod
    def _preflight_voice_label(row, reference=None, *, number=None):
        fallback = reference if isinstance(reference, dict) else {}
        direct = StudioManager._call_voice_reference(row)
        def trait(source, axis):
            value = source.get(axis)
            return _REFERENCE_PREVIEW_TRAIT_LABELS[axis].get(value, "") if isinstance(value, str) else ""
        gender = trait(direct, "gender") or trait(fallback, "gender")
        age = trait(direct, "age_group") or trait(fallback, "age_group")
        voice_number = row.get("voice_number")
        if type(voice_number) is not int or voice_number < 1:
            voice_number = fallback.get("voice_number")
        if type(number) is not int or number < 1:
            number = voice_number
        split = row.get("split")
        group = row.get("review_group") or row.get("group") or ({"train": "학습용", "validation": "공통 평가용"}.get(split, "") if isinstance(split, str) else "")
        group = group if isinstance(group, str) else ""
        return {"gender": gender, "age_group": age,
                **({"voice_number": voice_number} if type(voice_number) is int and voice_number > 0 else {}),
                "label": " · ".join(value for value in (group, gender, age,
                    f"{number}번" if type(number) is int and number > 0 else "") if value)}

    def _call_voice_label_index(self, state):
        """Small frozen reference metadata only; never scan generated audio pools.

        A family can be regenerated under the same id. Exact reference revisions
        therefore remain distinct; only a row with no reference hash may use the
        unambiguous family fallback retained for older projects.
        """
        index, ambiguous = {}, set()

        def read(binding, *, rows=False):
            if (not isinstance(binding, dict) or not isinstance(binding.get("path"), str)
                    or not isinstance(binding.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", binding["sha256"])):
                raise ValueError("기준 목소리 표시 근거가 없습니다.")
            return self._history_read(state, binding["path"], sha256=binding["sha256"], rows=rows,
                                      max_bytes=16 * 1024**2)

        def add(split, family, revision, metadata):
            if split not in ("train", "validation") or not isinstance(family, str) or not family:
                return
            if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{64}", revision):
                revision = None
            value = {key: metadata[key] for key in ("gender", "age_group", "voice_number") if metadata.get(key) is not None}
            for key in ((split, family, revision), (split, family, None)):
                if key in ambiguous:
                    continue
                previous = index.get(key, {})
                if any(previous.get(axis) is not None and previous[axis] != item for axis, item in value.items()):
                    ambiguous.add(key); index.pop(key, None)
                else:
                    index[key] = {**previous, **value}

        try:
            manifest = read(state.get("inputs", {}).get("reference_voice_review"))
            if not isinstance(manifest, dict):
                raise ValueError("기준 목소리 표시 기록이 아닙니다.")
            bank = read(manifest.get("voice_bank"))
            if not isinstance(bank, dict):
                raise ValueError("기준 목소리 표시 은행이 아닙니다.")
            families = bank.get("families", [])
            if not isinstance(families, list) or len(families) > 10000:
                raise ValueError("기준 목소리 표시 목록이 너무 큽니다.")
            originals, replacements = manifest.get("originals", {}), manifest.get("replacements", {})
            originals = originals if isinstance(originals, dict) else {}
            replacements = replacements if isinstance(replacements, dict) else {}
            seen = set()
            for split, setting in (("train", "train_references"), ("validation", "validation_references")):
                limit = state.get("settings", {}).get(setting)
                selected = [row for row in families if isinstance(row, dict) and row.get("split") == split]
                if type(limit) is int and limit >= 0:
                    selected = selected[:limit]
                for number, family in enumerate(selected, 1):
                    family_id = family.get("family_id")
                    if not isinstance(family_id, str) or not family_id:
                        continue
                    key = (split, family_id)
                    if key in seen:
                        for existing in list(index):
                            if existing[:2] == key:
                                ambiguous.add(existing); index.pop(existing, None)
                        ambiguous.add((*key, None)); continue
                    seen.add(key)
                    replacement = replacements.get(family_id, {})
                    replacement = replacement if isinstance(replacement, dict) else {}
                    if (replacement.get("voice_family_id") not in (None, family_id)
                            or replacement.get("split") not in (None, split)):
                        replacement = {}
                    metadata = {axis: replacement.get(axis, family.get(axis)) for axis in ("gender", "age_group")}
                    metadata["voice_number"] = number
                    revision = replacement.get("sha256") or originals.get(family_id)
                    add(split, family_id, revision if isinstance(revision, str) else None, metadata)
        except (ValueError, KeyError, OSError, TypeError):
            pass  # Missing legacy display evidence never changes audio or approval.
        records = state.get("inputs", {}).get("call_pilot_reviews", [])
        for record in records if isinstance(records, list) else []:
            if not isinstance(record, dict):
                continue
            try:
                rows = read(record.get("queue"), rows=True)
                if len(rows) > 1000:
                    continue
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    reference = row.get("preflight_reference")
                    if (not isinstance(reference, dict) or reference.get("voice_family_id") != row.get("voice_family_id")
                            or reference.get("split") != row.get("split") or not isinstance(reference.get("sha256"), str)):
                        continue
                    add(row["split"], row["voice_family_id"], reference["sha256"],
                        {**{axis: reference.get(axis) for axis in ("gender", "age_group")}, "voice_number": row.get("voice_number")})
            except (ValueError, KeyError, OSError, TypeError):
                continue
        return index

    def _call_voice_labels(self, state, rows, *, numbers=None):
        direct = [self._preflight_voice_label(row) for row in rows]
        index = self._call_voice_label_index(state) if any(
            not label["gender"] or not label["age_group"] or "voice_number" not in label for label in direct) else {}
        labels = []
        for position, row in enumerate(rows):
            revision = row.get("voice_reference_sha256")
            split, family = row.get("split"), row.get("voice_family_id")
            valid_identity = split in ("train", "validation") and isinstance(family, str)
            metadata = index.get((split, family, revision), {}) if valid_identity and (revision is None or isinstance(revision, str)) else {}
            if revision and not metadata:
                preparation = row.get("clone_reference_preparation")
                preparation = preparation if isinstance(preparation, dict) else {}
                source, prepared = preparation.get("source"), preparation.get("prepared")
                source = source if isinstance(source, dict) else {}
                prepared = prepared if isinstance(prepared, dict) else {}
                if (preparation.get("kind") == "clone_reference_preparation"
                        and preparation.get("policy") in ("clone_reference_edge_silence_v1", "clone_reference_internal_silence_v2")
                        and prepared.get("sha256") == revision and valid_identity
                        and isinstance(source.get("sha256"), str)
                        and re.fullmatch(r"[0-9a-f]{64}", source["sha256"])):
                    metadata = index.get((split, family, source["sha256"]), {})
            labels.append(self._preflight_voice_label(row, metadata, number=numbers[position] if numbers is not None else None))
        return labels

    @staticmethod
    def _postgeneration_review_limit(state):
        if not state.get("inputs", {}).get("postgeneration_repair_rounds"):
            return 0
        settings = state["settings"]
        return settings["originals"] + settings["validation_originals"]

    def _effective_positive_generated(self, state, *, presentation=False):
        generated = self._history_result(state, "positives")
        rounds = state.get("inputs", {}).get("postgeneration_repair_rounds", [])
        if generated is not None and rounds:
            if presentation:
                max_bytes = 2 * 1024**2 + self._postgeneration_review_limit(state) * (4096 + 100 * len(rounds))
                # Status/history/preview only read the small already-bound
                # completion evidence. Explicit saves and worker admission use
                # the full resolver below, including every generation journal.
                output = state.get("results", {}).get("positive_review", {})
                output = output.get("result", output)
                current = output.get("effective_generated")
                if current is None:
                    plan = self._history_read(state, rounds[-1]["request"]["plan"]["path"],
                        sha256=rounds[-1]["request"]["plan"]["sha256"], max_bytes=max_bytes)
                    binding = plan["parent_generated"]
                    current = self._history_read(state, binding["path"], sha256=binding["sha256"])
                metadata = current.get("postgeneration_repair")
                if metadata:
                    if metadata.get("plan") not in [entry["request"]["plan"] for entry in rounds]:
                        raise ValueError("표시할 호출어 복구 내역의 순서가 다릅니다.")
                    binding = metadata["evidence"]
                    evidence = self._history_read(state, binding["path"], sha256=binding["sha256"], max_bytes=max_bytes)
                    if evidence.get("plan") != metadata["plan"] or current != {**evidence.get("generated", {}), "postgeneration_repair": metadata}:
                        raise ValueError("표시할 호출어 복구 완료 근거가 다릅니다.")
                elif current != generated:
                    raise ValueError("표시할 호출어 원본 생성 기록이 다릅니다.")
                return current
            from .postgeneration_repair import resolve_postgeneration_repair
            generated = resolve_postgeneration_repair(state["project"], generated, rounds,
                reference_review=state.get("inputs", {}).get("reference_voice_review"))
        return generated

    def _postgeneration_repair_review(self, state, descriptor):
        if not state.get("inputs", {}).get("postgeneration_repair_rounds"):
            return {}
        from .postgeneration_repair import postgeneration_repair_review
        generated = self._effective_positive_generated(state)
        if not generated or generated.get("queue_binding", {}).get("sha256") != descriptor["queue_sha256"]:
            raise ValueError("다시 생성한 호출어 검수 목록의 연결이 다릅니다.")
        return postgeneration_repair_review(state["project"], generated,
            reference_review=state.get("inputs", {}).get("reference_voice_review"))

    def _postgeneration_review_display(self, state, descriptor, rows):
        """Open the verified representative queue without rebuilding the corpus."""
        generated = self._effective_positive_generated(state, presentation=True)
        metadata = (generated or {}).get("postgeneration_repair")
        rounds = state["inputs"]["postgeneration_repair_rounds"]
        if (not metadata or metadata != descriptor.get("postgeneration_repair")
                or metadata.get("plan") != rounds[-1]["request"]["plan"]
                or generated.get("queue_binding", {}).get("sha256") != descriptor["queue_sha256"]):
            raise ValueError("다시 생성한 호출어 검수 목록의 연결이 다릅니다.")
        binding = metadata["evidence"]
        evidence = self._history_read(state, binding["path"], sha256=binding["sha256"], max_bytes=2 * 1024**2 + len(rows) * 512)
        carried, pending = evidence.get("carried_decisions"), evidence.get("pending_ids")
        by_id = {row["sample_id"]: row["sha256"] for row in rows}
        if (not isinstance(carried, dict) or not isinstance(pending, list) or not pending
                or any(not isinstance(sample, str) for sample in pending)
                or len(by_id) != len(rows) or len(set(pending)) != len(pending)
                or set(pending) & carried.keys() or set(pending) | carried.keys() != by_id.keys()
                or any(not isinstance(answer, dict) or answer.get("decision") != "keep"
                       or answer.get("listened") is not True for answer in carried.values())):
            raise ValueError("다시 생성한 호출어의 검수 판정 연결이 다릅니다.")
        return {"retained_decisions": {sample: {"decision": answer["decision"], "listened": answer["listened"],
                "audio_sha256": by_id[sample], **({"ending_confirmed": True} if answer.get("ending_confirmed") is True else {})}
                for sample, answer in carried.items()}, "focus_sample_ids": pending}

    def _start_postgeneration_repair(self, state, rows, report_binding):
        from .postgeneration_repair import prepare_postgeneration_repair
        generated = self._effective_positive_generated(state)
        if not generated:
            raise ValueError("본생성 완료 근거가 없어 다시 생성할 수 없습니다.")
        request = prepare_postgeneration_repair(state["project"], generated, report_binding,
            reference_review=state.get("inputs", {}).get("reference_voice_review"))
        root = Path(state["project"]).parent
        report = read_json(bound_file(root, report_binding))
        bad = {(row["split"], row["voice_family_id"]): row for row in rows
               if report["decisions"][row["sample_id"]]["decision"] == "discard"}
        record = {"request": request, "source_queue_sha256": report["queue_sha256"],
                  "family_labels": [item["label"] for item in self._call_voice_labels(state, list(bad.values()))]}
        rounds = state["inputs"].setdefault("postgeneration_repair_rounds", [])
        if not rounds or rounds[-1]["request"]["plan"] != request["plan"]:
            rounds.append(record)
        state["results"].pop("positive_review", None)
        checkpoint = state.get("navigation_checkpoint")
        if checkpoint:
            checkpoint.update(step="pronunciation", state="awaiting_start")
        state.update(status="ready" if checkpoint else "paused", auto_continue=False, input_submitted=False,
                     next_action="시작을 누르면 부적합한 목소리의 호출어만 다시 생성합니다.")
        self._save(state)
        if checkpoint:
            return {"state": "postgeneration_repair_pending", "review_finalized": True, "workflow_action": "repair"}
        return self._resume_postgeneration_repair(state)

    def _resume_postgeneration_repair(self, state):
        try:
            view = self.start(state["id"])
        except (OSError, ValueError) as error:
            return {"state": "postgeneration_repair_pending", "review_finalized": True,
                    "workflow_action": "repair", "message": str(error)}
        started = view.get("status") in ("running", "pausing")
        return {"state": "postgeneration_repair_started" if started else "postgeneration_repair_pending",
                "review_finalized": True, "workflow_action": "repair"}

    def _postgeneration_repair_view(self, state):
        rounds = state.get("inputs", {}).get("postgeneration_repair_rounds", [])
        if not rounds:
            return None
        from .postgeneration_repair import postgeneration_repair_progress
        record, stage = rounds[-1], state["plan"][state["index"]]["id"] if state["index"] < len(state["plan"]) else "completed"
        request = record["request"]
        checkpoint = state.get("navigation_checkpoint") or {}
        view = {"state": "completed" if stage != "positive_review" else
                "waiting_review" if state["status"] == "waiting_review" else
                "running" if state["status"] in ("running", "pausing") else
                "awaiting_start" if checkpoint.get("state") == "awaiting_start" else
                "failed" if state["status"] in ("error", "waiting_input") else "paused",
                "round": request["round"], "repair_id": request["plan"]["sha256"],
                "source_queue_sha256": record["source_queue_sha256"],
                "total": request["target"], "unit": "개", "label": "부적합 목소리 호출어 다시 생성",
                "family_count": len(request["affected_families"]), "family_labels": record.get("family_labels", []),
                "retained_count": request["carried_review_count"], "recheck_count": request["pending_review_count"]}
        try:
            progress = postgeneration_repair_progress(state["project"], request)
            view.update(done=progress["done"], phase=progress.get("phase"))
        except (OSError, ValueError, KeyError) as error:
            view.update(done=None, state="failed", error=str(error))
        return view

    def retry_postgeneration(self, project_id, payload=None):
        """Recover the already saved human rejection without re-entering answers."""
        with self._lock:
            state = self._load(project_id)
            self._guard_config(state)
            if (state["index"] >= len(state["plan"]) or state["plan"][state["index"]]["id"] != "positive_review"
                    or state["settings"].get("pilot_review_policy") != PREPOST_PILOT_POLICY):
                raise ValueError("현재 호출어 발음 검수에서만 다시 생성할 수 있습니다.")
            rounds = state.get("inputs", {}).get("postgeneration_repair_rounds", [])
            if rounds and state["status"] in ("ready", "running", "pausing", "paused", "interrupted", "error"):
                expected = (payload or {}).get("queue_sha256")
                if expected and expected != rounds[-1].get("source_queue_sha256"):
                    raise ValueError("다시 생성할 호출어 목록이 바뀌었습니다.")
                if self._job_alive(state.get("job") or {}):
                    return {"state": "postgeneration_repair_started", "review_finalized": True, "workflow_action": "repair"}
                if (state.get("navigation_checkpoint") or {}).get("state") == "awaiting_start":
                    return {"state": "postgeneration_repair_pending", "review_finalized": True, "workflow_action": "repair"}
                return self._resume_postgeneration_repair(state)
            state, descriptor, rows = self.review_queue(project_id, "positive")
            if (payload or {}).get("queue_sha256", descriptor["queue_sha256"]) != descriptor["queue_sha256"]:
                raise ValueError("다시 생성할 호출어 목록이 바뀌었습니다.")
            root = Path(state["project"]).parent
            report = read_json(root / "review/positive_results.json")
            decisions = report.get("decisions", {})
            if (report.get("kind") != "positive_listening_review" or report.get("queue_sha256") != descriptor["queue_sha256"]
                    or report.get("source_scope") != "Human dispositions entered through the local review screen"
                    or not report.get("saved_at") or set(decisions) != {row["sample_id"] for row in rows}
                    or report.get("queued_audio_sha256") != {row["sample_id"]: row["sha256"] for row in rows}
                    or any(not isinstance(answer, dict) or answer.get("decision") not in ("keep", "discard") or answer.get("listened") is not True for answer in decisions.values())
                    or not any(answer["decision"] == "discard" for answer in decisions.values())):
                raise ValueError("실제로 저장한 부적합 판정과 현재 호출어 목록이 일치하지 않습니다.")
            archived = root / "review/evidence" / f"positive_review_{identity(report)}.json"
            if not archived.is_file() or read_json(archived) != report:
                raise ValueError("저장된 부적합 판정의 원본 근거가 없습니다.")
            return self._start_postgeneration_repair(state, rows,
                {"path": archived.relative_to(root).as_posix(), "sha256": digest(archived)})

    def save_review(self, project_id, queue_id, payload):
        from .review import PLAY_STARTED_POLICY, apply_review
        with self._lock:
            state, review, rows = self.review_queue(project_id, queue_id)
            call_phase = self._call_review_phase(state, review)
            if call_phase and payload.get("queue_sha256") != review["queue_sha256"]:
                raise ValueError("검수할 음원이 바뀌었습니다. 화면을 새로고침하세요.")
            if call_phase:
                self._guard_config(state)
            playback_policy = None
            if payload.get("action") in ("autosave", "finalize"):
                if call_phase != "pre":
                    raise ValueError("자동 저장은 호출어 사전 검수에서만 사용할 수 있습니다.")
                self._guard_config(state)
                if payload["action"] == "autosave":
                    return self._save_preflight_draft(state, review, rows, payload)
                draft = self._preflight_draft(state, review, rows)
                if type(payload.get("revision")) is not int or payload["revision"] != draft["revision"]:
                    raise ValueError("다른 화면에서 판정이 바뀌었습니다. 저장된 초안을 다시 불러오세요.")
                if set(draft["decisions"]) != {row["sample_id"] for row in rows}:
                    raise ValueError("아직 판정하지 않은 호출어가 있습니다. 재생하거나 다시 생성을 선택하세요.")
                payload = {"queue_sha256": review["queue_sha256"], "decisions": draft["decisions"]}
                playback_policy = PLAY_STARTED_POLICY
            evaluation_only = review.get("evaluation_only") is True
            if evaluation_only and (not review.get("pool_manifest") or review.get("pools") != []):
                raise ValueError("평가 전용 검수 자료는 학습 풀에 연결할 수 없습니다.")
            decisions = payload.get("decisions", payload)
            sample_first = review.get("synthetic_review_policy") == HARD_SAMPLE_REVIEW_POLICY
            allowed = ("keep", "discard") if call_phase else ("keep", "discard", "review")
            if (not isinstance(decisions, dict) or set(decisions) != {r["sample_id"] for r in rows}
                    or any(not isinstance(a, dict) or a.get("decision") not in allowed
                           or playback_policy is None and (call_phase or a.get("decision") == "keep" or sample_first and a.get("decision") == "discard")
                           and a.get("listened") is not True for a in decisions.values())):
                raise ValueError("모든 항목을 듣고 보존하거나 폐기·재검수를 표시하세요.")
            if call_phase == "post":
                carried = self._postgeneration_repair_review(state, review).get("carried_decisions", {})
                if any(decisions.get(sample, {}).get("decision") != answer.get("decision")
                       or decisions.get(sample, {}).get("listened") is not True
                       or decisions.get(sample, {}).get("ending_confirmed") != answer.get("ending_confirmed")
                       for sample, answer in carried.items()):
                    raise ValueError("기존 적합 판정은 보존됩니다. 새로 만든 호출어만 다시 검수하세요.")
            if review.get("pool_manifest"):
                if payload.get("policy_approved") is not True:
                    raise ValueError("자료 묶음 사용 동의에 체크한 뒤 저장하세요.")
                for row in rows:
                    if digest(resolved(Path(state["project"]).parent, row["path"])) != row["sha256"]:
                        raise ValueError("검수 음원이 변경되었습니다.")
                # Public previews needn't repeat their original's provenance.
                # Record real answers now; worker verifies the frozen source
                # pool's provenance, exclusions and technical admission later.
                result = {"state": "review_saved", "kept": sum(a["decision"] == "keep" for a in decisions.values()),
                          "total": len(rows), "admission_pending": True}
                if evaluation_only:
                    result.update(evaluation_only=True, intended_use="held_out_development_noise", pools=[])
            else:
                result = apply_review(state["project"], review["queue"], decisions, review["kind"],
                                      playback_policy=playback_policy, standard_call_retry=bool(call_phase))
            if call_phase == "pre":
                state["inputs"].setdefault("call_pilot_reviews", []).append({
                    "queue": {"path": review["queue"], "sha256": review["queue_sha256"]},
                    "report": result["report"],
                })
                if result.get("policy_approved") is not True:
                    result = self._retry_call_pilot(state, result)
                    return {**result, "review_finalized": True, "workflow_action": "retry"} if playback_policy else result
            if call_phase == "post" and result.get("policy_approved") is not True:
                repair = self._start_postgeneration_repair(state, rows, result["report"])
                return {**result, **repair}
            if (any(a.get("decision") == "review" for a in decisions.values())
                    or (review["kind"] in ("pilot", "positive") and result.get("policy_approved") is not True)):
                state.update(next_action=("본검수에서 제외한 음원이 있어 학습 자료를 확정하지 않았습니다."
                                         if call_phase == "post" else
                                         "재검수 또는 폐기 항목을 확인하세요. 승인 전에는 다음 작업을 시작하지 않습니다."))
                self._save(state)
                return result
            if not result.get("kept", result.get("source_count", 0)):
                state.update(next_action="보존한 음원이 없습니다. 생성 방식이나 자료 선택을 확인하세요.")
                self._save(state)
                return result
            answer = {"kind": "content_listening_review" if review.get("pool_manifest") else review["kind"] + "_listening_review",
                      "wakeword": state["wakeword"], "decisions": decisions, "saved_at": now(),
                      "source_scope": "Human dispositions entered through the local review screen",
                      "queue_sha256": digest(review["queue"]), "representative_queue_sha256": digest(review["queue"]),
                      "queued_audio_sha256": {r["sample_id"]: r["sha256"] for r in rows},
                      "whole_pool_policy_approved": payload.get("policy_approved") is True}
            if playback_policy:
                answer.update(autosave_policy=playback_policy, draft_revision=draft["revision"])
            if review.get("pool_manifest"):
                answer["source_manifest_sha256"] = digest(review["pool_manifest"])
            if review.get("synthetic_review_policy"):
                answer.update(synthetic_review_policy=review["synthetic_review_policy"],
                              representative_selection_sha256=review["representative_selection"]["sha256"],
                              consent_scope=("Heard one sample per phrase before approving bulk generation and use for kept phrases"
                                             if sample_first else "Heard one representative per phrase; other technical-pass originals are policy-admitted, not individually heard"))
            if evaluation_only:
                answer.update(evaluation_only=True, intended_use="held_out_development_noise", pools=[],
                              consent_scope="Held-out Development noise evaluation only; not for training")
            path = Path(state["project"]).parent / ".studio" / "answers" / (identity(answer) + ".json")
            write_json(path, answer)
            state["inputs"].setdefault("review_answers", {})[queue_id] = {"path": str(path), "sha256": digest(path)}
            state["inputs"].setdefault("review_results", {})[queue_id] = result
            if not self.review_descriptors(state):
                state.update(status="paused", input_submitted=True)
            self._save(state)
            if state["status"] == "paused" and state.get("auto_continue"):
                self.start(project_id)
            if playback_policy:
                current = self._load(project_id)
                return {**result, "review_finalized": True,
                        "workflow_action": "resume" if current["status"] == "paused" and current.get("input_submitted") else "none"}
            return result

    def _retry_call_pilot(self, state, result):
        # The saved queue and decision snapshot remain immutable. The worker
        # uses their bindings to carry approved families into the next round.
        pilot_index = next(i for i, stage in enumerate(state["plan"]) if stage["id"] == "pilot")
        for stage in ("pilot", "pilot_review"):
            state["results"].pop(stage, None)
        for key in ("review_answers", "review_results"):
            state["inputs"].get(key, {}).pop("pilot", None)
        checkpoint = state.get("navigation_checkpoint")
        if checkpoint:
            checkpoint.update(step="call-pilot-generation", state="awaiting_start")
        state.update(index=pilot_index, status="ready" if checkpoint else "paused", auto_continue=False,
                     next_action="다시 생성할 목소리를 저장했습니다. 시작을 누르면 해당 목소리만 다시 생성합니다.")
        self._save(state)
        if checkpoint:
            return {**result, "state": "pilot_retry_pending"}
        try:
            self.start(state["id"])
        except (OSError, ValueError) as error:
            return {**result, "state": "pilot_retry_pending", "message": str(error)}
        return {**result, "state": "pilot_retry_started"}

    @staticmethod
    def _reference_preview_design(family, row):
        description = row.get("description") or family.get("description", "")
        # Journal values describe the saved audio. Some older journals carry
        # these three traits only in the generation prompt.
        saved = family if not row.get("description") or description == family.get("description") else {}
        attributes = {**saved, **row}
        for axis, pattern in (
            ("gender", r"\b(man|woman|male|female)\b"),
            ("age_group", r"\b(child|teenager|young adult|middle-aged|older adult|adult)\b"),
            ("timbre", r"with a (.*?) timbre\b"),
        ):
            if not attributes.get(axis):
                match = re.search(pattern, description)
                if match:
                    attributes[axis] = match.group(1)
        gender = attributes.get("gender")
        if gender in ("male", "female"):
            attributes["gender"] = "man" if gender == "male" else "woman"
        design = {}
        for axis, labels in _REFERENCE_PREVIEW_TRAIT_LABELS.items():
            value = attributes.get(axis)
            if isinstance(value, str) and value in labels:
                design[axis] = {"value": value, "label": labels[value]}
        return design

    def reference_preview_rows(self, project_id, *, include_design=False):
        state = self._load(project_id)
        if state["settings"].get("reference_selection_policy") == "candidate_pool_v3":
            from .reference_candidates import source_slots
            return state, source_slots(state["project"], state["settings"])
        root = Path(state["project"]).parent
        bank = read_json(root / "voices.json")["families"]
        rows = []
        for split, key in (("train", "train_references"), ("validation", "validation_references")):
            families = [row for row in bank if row["split"] == split][:state["settings"][key]]
            selected = {family["family_id"]: (number, family) for number, family in enumerate(families, 1)}
            for row in read_rows(root / "data/references" / split / "references.jsonl"):
                if row.get("voice_family_id") in selected:
                    if (row.get("split") != split or row.get("provenance") != "qwen_synthetic_reference"
                            or row.get("human_reference_used") is not False):
                        raise ValueError("기준 목소리 출처가 올바르지 않습니다.")
                    if include_design:
                        number, family = selected[row["voice_family_id"]]
                        row = {**row, "voice_number": number, "voice_design": self._reference_preview_design(family, row)}
                    rows.append(row)
        if len({row["sample_id"] for row in rows}) != len(rows):
            raise ValueError("기준 목소리 목록에 중복 번호가 있습니다.")
        return state, rows

    @staticmethod
    def _reference_review_required(state):
        checkpoint = state.get("navigation_checkpoint") or {}
        return (state.get("reference_voice_review_policy") in ("grouped_v1", "candidate_pool_v2")
                and checkpoint.get("step") == "voices" and checkpoint.get("state") == "awaiting_next"
                and state["status"] == "paused" and state["settings"].get("pilot_review_policy") == PREPOST_PILOT_POLICY
                and state["index"] < len(state["plan"]) and state["plan"][state["index"]]["id"] == "pilot"
                and not (Path(state["project"]).parent / "final_lock.json").exists())

    @staticmethod
    def _reference_review_path(state):
        return Path(state["project"]).parent / ".studio/reference-review/state.json"

    def _stop_reference_worker(self, *, wait=True):
        worker = self._reference_worker
        if worker is None:
            return
        child = worker["child"]
        try:
            child.stdin.close()
        except OSError:
            pass
        if wait:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired as error:
                raise ValueError("이전 기준 목소리 작업을 종료하고 있습니다. 잠시 뒤 다시 시도하세요.") from error
        self._reference_worker = None

    def _expire_reference_worker(self):
        worker = self._reference_worker
        if worker is None:
            return
        if worker["child"].poll() is not None:
            self._stop_reference_worker()
        elif worker["result_path"].is_file():
            current = time.monotonic()
            if worker["idle_since"] is None:
                worker["idle_since"] = current
            elif current - worker["idle_since"] >= _REFERENCE_WORKER_IDLE_SECONDS:
                self._stop_reference_worker()

    def _reference_review_running(self, job):
        if (job.get("persistent") and job.get("directory")
                and (Path(job["directory"]) / "result.json").is_file()):
            # An atomic receipt ends this request; the worker can stay alive for the next one.
            # This also holds after the HTTP server restarts and no longer owns
            # the old resident-process handle. The caller verifies the receipt.
            return False
        return self._job_alive(job)

    def _reference_review_job_alive(self, state):
        if self._reference_preparation_job_alive(state):
            return True
        # Both ledgers can coexist after an audited migration. Neither may
        # permit another GPU writer while an outstanding request is live.
        for path in (self._reference_review_path(state), self._reference_candidate_path(state)):
            if path.exists():
                job = read_json(path).get("job") or {}
                if job.get("status") == "running" and self._reference_review_running(job):
                    return True
        return False

    def _reference_review_load(self, state, originals):
        path = self._reference_review_path(state)
        hashes = {row["voice_family_id"]: row["sha256"] for row in originals}
        try:
            saved = read_json(path)
        except FileNotFoundError:
            return {"originals": hashes, "replacements": {}, "heard": {}, "selected": {}, "approved": [], "job": None}
        if saved.get("originals") != hashes:
            raise ValueError("기준 목소리 원본이 기존 검수 기록과 일치하지 않습니다.")
        job = saved.get("job")
        if not job or job["status"] != "running":
            return saved
        if self._reference_review_running(job):
            return saved
        root = Path(state["project"]).parent
        result_path = Path(job["directory"]) / "result.json"
        if result_path.exists():
            result = read_json(result_path)
            if result.get("request_sha256") != job["request_sha256"] or result.get("task_id") != job["task_id"]:
                raise ValueError("기준 목소리 다시 생성 결과가 요청과 일치하지 않습니다.")
            if result.get("error"):
                job.update(status="failed", message=result["error"])
            else:
                replacements = result["replacements"]
                if set(replacements) != set(job["selected"]):
                    raise ValueError("선택한 목소리와 다시 생성한 목소리가 일치하지 않습니다.")
                for family, row in replacements.items():
                    if row["previous_reference_sha256"] != job["selected"][family]:
                        raise ValueError("교체 대상 기준 목소리가 변경되었습니다.")
                    bound_file(root, row)
                saved["replacements"].update(replacements)
                for family in job["families"]:
                    saved["heard"].pop(family, None)
                for family in job["selected"]:
                    saved["selected"].pop(family, None)
                saved["job"] = None
            self._children.pop(job["task_id"], None)
        else:
            self._children.pop(job["task_id"], None)
            job.update(status="failed", message="다시 생성 작업이 중단되었습니다. 선택한 목소리로 다시 시도하세요.")
        write_json(path, saved)
        return saved

    @staticmethod
    def _reference_review_rows(originals, saved):
        groups = {}
        rows = []
        genders = _REFERENCE_PREVIEW_TRAIT_LABELS["gender"]
        ages = _REFERENCE_PREVIEW_TRAIT_LABELS["age_group"]
        for original in originals:
            family, split = original["voice_family_id"], original["split"]
            design = original["voice_design"]
            gender = design.get("gender", {}).get("value", "unknown")
            age = design.get("age_group", {}).get("value", "unknown")
            key = f"{split}:{gender}:{age}"
            group = "학습용" if split == "train" else "공통 평가용"
            labels = [group, genders.get(gender), ages.get(age)]
            if gender == age == "unknown":
                labels.append("생성 설정 정보 없음")
            groups[key] = {"key": key, "label": " · ".join(filter(None, labels)), "approved": key in saved["approved"]}
            row = {**original, **saved["replacements"].get(family, {}), "group_key": key, "group": group}
            row["heard"] = saved["heard"].get(family) == row["sha256"]
            row["decision"] = "compare" if saved["selected"].get(family) == row["sha256"] else None
            rows.append(row)
        order = {value: index for index, value in enumerate((*ages, "unknown"))}
        return rows, sorted(groups.values(), key=lambda group: (group["key"].startswith("validation:"),
                      group["key"].split(":")[1], order[group["key"].rsplit(":", 1)[1]]))

    def _launch_reference_review(self, state, saved, group, rows):
        chosen = [row for row in rows if row["group_key"] == group and row["decision"] == "compare"]
        families = [row["voice_family_id"] for row in rows if row["group_key"] == group]
        if not chosen:
            raise ValueError("다시 생성할 목소리 번호를 선택하세요.")
        for project_id in self.registry["projects"]:
            other = self._load(project_id)
            if (self._job_alive(other.get("job") or {}) or self._reference_review_job_alive(other) or self.analysis.busy(project_id)
                    or other["status"] in ("ready", "running", "pausing") and other.get("auto_continue")):
                raise ValueError("다른 생성 또는 학습 작업이 끝난 뒤 다시 시도하세요.")
        root = Path(state["project"]).parent
        task_id = uuid.uuid4().hex
        directory = root / ".studio/reference-review/jobs" / task_id
        directory.mkdir(parents=True)
        request_path = directory / "request.json"
        hashes = sorted({row[key] for row in rows for key in ("sha256", "decoded_pcm_sha256") if row.get(key)})
        # Keep UI fields out of generation evidence.
        chosen = [{key: value for key, value in row.items() if key not in
                   ("group", "group_key", "heard", "decision", "voice_design", "voice_number")} for row in chosen]
        write_json(request_path, {"task_id": task_id, "project": state["project"], "config_sha256": state["config_sha256"],
                                  "rows": chosen, "all_hashes": hashes, "implementation_id": self._implementation_id})
        saved["job"] = self._dispatch_reference_request(state, request_path, group) | {
            "families": families, "selected": {row["voice_family_id"]: row["sha256"] for row in chosen}}

    def _dispatch_reference_request(self, state, request_path, group, *, before_send=None):
        """Share one resident model between legacy replacement and candidate batches."""
        root, directory = Path(state["project"]).parent, request_path.parent
        task_id = directory.name
        environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                           KOWW_CACHE_ROOT=state.get("cache_root", str(root / "cache")))
        _set_torch_worker_backend(environment, state)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + environment.get("PYTHONPATH", "")
        key = (state["project"], state["config_sha256"], environment["KOWW_CACHE_ROOT"],
               environment.get("KOWW_STUDIO_TORCH_BACKEND"))
        worker = self._reference_worker
        if worker is not None and (worker["key"] != key or worker["child"].poll() is not None
                                   or worker["child"].stdin.closed):
            self._stop_reference_worker()
            worker = None
        if worker is None:
            log_path = directory / "output.log"
            with log_path.open("ab") as log:
                child = self._popen([_stage_worker_python(environment), "-m", "korean_openwakeword.studio_worker",
                                     "--reference-review-worker"],
                                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, cwd=root, env=environment,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            worker = self._reference_worker = {"key": key, "child": child, "log": log_path}
        child = worker["child"]
        worker.update(result_path=directory / "result.json", idle_since=None)
        job = {"task_id": task_id, "pid": child.pid, "creation_identity": process_identity(child.pid),
               "directory": str(directory), "request_sha256": digest(request_path), "group": group,
               "status": "running", "persistent": True, "log": str(worker["log"])}
        if before_send is not None:
            before_send(job)
        try:
            child.stdin.write(json.dumps(str(request_path)).encode("ascii") + b"\n")
            child.stdin.flush()
        except OSError as error:
            self._stop_reference_worker()
            raise ValueError("기준 목소리 생성 작업을 시작하지 못했습니다. 다시 시도하세요.") from error
        return job

    @staticmethod
    def _reference_candidate_path(state):
        return Path(state["project"]).parent / ".studio/reference-candidates/state.json"

    @staticmethod
    def _reference_preparation_required(state):
        policy = state.get("reference_preparation_policy") or state["settings"].get("reference_preparation_policy")
        return (policy == "initial_candidate_batches_v1" and state.get("status") != "completed"
                and not state.get("inputs", {}).get("reference_voice_review"))

    def _reference_preparation_job_alive(self, state):
        job = state.get("reference_preparation_job") or {}
        return job.get("status") in ("running", "pausing") and self._job_alive(job)

    def _reference_preparation_view(self, state):
        from .reference_candidates import preparation_status

        root = Path(state["project"]).parent
        required = self._reference_preparation_required(state)
        policy = state.get("reference_preparation_policy") or state["settings"].get("reference_preparation_policy")
        stage = state["plan"][state["index"]]["id"] if state["index"] < len(state["plan"]) else "completed"
        stage_policy = state["settings"].get("reference_preparation_policy") == "initial_candidate_batches_v1"
        operation = "stage" if stage_policy and stage in (
            "frontend", "data_download", "data_review", "data_connect", "references", "references_review") else "helper"
        if policy != "initial_candidate_batches_v1":
            return {"policy": None, "required": False, "ready": True, "status": "completed", "operation": operation,
                    "rows": [], "done_groups": 20, "total_groups": 20,
                    "can_start": False, "can_pause": False, "can_resume": False}
        try:
            raw = preparation_status(root, verify=False,
                train_candidates_per_group=state["settings"].get("reference_train_candidates_per_group"),
                validation_goal=state.get("reference_validation_top_up",
                    state["settings"].get("reference_validation_candidates_per_group") if stage_policy else None))
        except FileNotFoundError:
            raw = {}
        helper = state.get("reference_preparation_job") or {}
        stage_active = (stage in ("references", "references_review") and self._job_alive(state.get("job") or {}))
        helper_active = self._reference_preparation_job_alive(state)
        active = stage_active or helper_active
        done_groups = int(raw.get("completed_groups", raw.get("done_groups", 0)))
        receipt = raw.get("receipt")
        if receipt:
            bound_file(root, receipt)
        ready = (done_groups == 20 and not active and raw.get("status") == "completed" and bool(receipt)
                 and (not helper or helper.get("status") == "completed")
                 and not (operation == "stage" and stage in ("references", "references_review")))
        status = "completed" if ready else helper.get("status") if helper else raw.get("status", "pending")
        if state.get("reference_validation_top_up") and not ready and status == "completed":
            status = "pending"
        if active:
            status = "pausing" if helper.get("status") == "pausing" or state.get("status") == "pausing" else "running"
        elif operation == "stage" and stage in ("references", "references_review") and state.get("status") in ("error", "interrupted"):
            status = "failed" if state["status"] == "error" else "interrupted"
        elif (operation == "stage" and stage in ("references", "references_review") and state.get("status") == "paused"
              and ((state.get("last_job") or {}).get("stage") == "references" or stage == "references_review")):
            status = "paused"
        elif status not in ("paused", "failed", "interrupted", "completed"):
            status = "pending"
        current_group = (raw.get("current") or {}).get("group", "")
        values = {row["split"]: row for row in raw.get("rows", [])}
        rows = []
        for split, label in (("train", "학습용 목소리 후보"), ("validation", "공통 평가용 목소리 후보")):
            entry = values.get(split, {})
            total = entry.get("total", 50)
            done = min(total, max(0, int(entry.get("completed", entry.get("done", 0)))))
            rows.append({"split": split, "label": label, "done": done, "total": total,
                         "active": active and current_group.startswith(split + ":"), "completed": done == total})
        eligible = self._reference_review_required(state)
        error = helper.get("error")
        return {"policy": policy, "required": required, "ready": ready, "status": status, "operation": operation, "rows": rows,
                "done_groups": done_groups, "total_groups": 20,
                "reused_candidates": raw.get("reused_candidates", 0),
                "generated_candidates": raw.get("generated_candidates", 0),
                "message": error or raw.get("message", ""), "error": error,
                "can_start": not ready and not active and ((operation == "helper" and eligible and not helper)
                             or operation == "stage" and stage in ("references", "references_review") and status == "pending"),
                "can_pause": active, "can_resume": operation == "helper" and eligible and not ready and not active
                and status in ("paused", "failed", "interrupted") or operation == "stage" and not ready and not active
                and stage in ("references", "references_review") and status in ("paused", "failed", "interrupted")}

    def _finish_reference_preparation(self, state):
        job = state.get("reference_preparation_job") or {}
        if job.get("status") not in ("running", "pausing") or self._job_alive(job):
            return
        directory = Path(job["directory"])
        result_path = directory / "result.json"
        if not result_path.exists():
            job.update(status="interrupted", error="후보 준비가 중단되었습니다. 재개하면 저장된 후보부터 이어갑니다.")
        else:
            result = read_json(result_path)
            if (digest(directory / "request.json") != job["request_sha256"]
                    or result.get("task_id") != job["task_id"] or result.get("request_sha256") != job["request_sha256"]
                    or result.get("config_sha256") != state["config_sha256"]):
                raise ValueError("기준 목소리 준비 결과가 저장한 실행 요청과 다릅니다.")
            if result.get("error"):
                job.update(status="failed", error=result["error"])
            else:
                prepared = result["result"]
                if prepared.get("status") == "completed":
                    binding = prepared["receipt"]
                    bound_file(Path(state["project"]).parent, binding)
                    state["inputs"]["reference_candidate_preparation"] = binding
                    job.update(status="completed", error=None)
                elif prepared.get("status") == "paused":
                    job.update(status="paused", error=None)
                else:
                    raise ValueError("기준 목소리 준비 작업의 종료 상태가 다릅니다.")
        self._children.pop(job["task_id"], None)
        self._save(state)

    def _recover_reference_preparation_outputs(self, state, prior):
        """Recover only a proved interrupted output, including its deeper lock."""
        root = Path(state["project"]).parent.resolve()
        ledger_path = self._reference_candidate_path(state)
        saved = read_json(ledger_path) if ledger_path.exists() else {}
        candidates = []
        owners = {prior.get("pid"), self._worker_owner(prior).get("pid")} if prior else set()
        if prior:
            candidates.append((Path(prior["directory"]) / ".writer.lock", owners))
        manual = saved.get("job") or {}
        manual_request = None
        if manual.get("task_id") and manual.get("request_sha256"):
            directory = (root / ".studio/reference-candidates/jobs" / manual["task_id"]).resolve()
            request_path = directory / "request.json"
            if (directory != Path(manual["directory"]).resolve() or digest(request_path) != manual["request_sha256"]):
                raise ValueError("기존 후보 작업의 재개 근거가 변경되었습니다.")
            manual_request = read_json(request_path)
            if manual_request.get("project") != state["project"] or manual_request.get("config_sha256") != state["config_sha256"]:
                raise ValueError("기존 후보 작업의 모델 설정이 다릅니다.")
            manual_owners = {manual.get("pid"), self._worker_owner(manual).get("pid")}
            candidates.extend(((directory / ".writer.lock", manual_owners), (directory / "audio/.writer.lock", manual_owners)))
        phase_path = root / ".studio/reference-candidates/preparation/state.json"
        current = read_json(phase_path).get("current") if phase_path.exists() else None
        if current:
            output = resolved(root, current["output"])
            plan = next((plan for plan in saved.get("batches", {}).get(current["group"], [])
                         if plan["batch_id"] == current["batch_id"]), None)
            jobs = root / ".studio/reference-candidates/jobs"
            if (plan is None or output.name != "audio" or not output.is_relative_to(jobs)
                    or output.parent.parent != jobs):
                raise ValueError("준비 중단 위치가 등록된 후보 생성 계획과 다릅니다.")
            plan_path = output / "plan.json"
            expected_new = output.parent.name == "initial_" + plan["batch_id"]
            expected_manual = manual_request is not None and manual_request.get("plan") == plan and output.parent == Path(manual["directory"]).resolve()
            if (plan_path.exists() and read_json(plan_path) != plan) or not (expected_new or expected_manual):
                raise ValueError("중단된 후보 출력의 실행 계획이 다릅니다.")
            candidates.append((output / ".writer.lock", owners if expected_new else owners | manual_owners))
        targets = {}
        for path, allowed in candidates:
            targets.setdefault(path.resolve(), set()).update(allowed)
        recover = {}
        for path, allowed in targets.items():
            if not path.exists():
                continue
            path = path.resolve()
            record = read_json(path)
            pid = record.get("pid")
            if not path.is_relative_to(root) or not pid or pid not in allowed or process_identity(pid) is not None:
                raise ValueError("후보 출력 잠금의 소유자가 살아 있거나 확인되지 않아 재개할 수 없습니다.")
            recover[path] = record
        for path, record in recover.items():
            archive = path.with_name("recovered-lock-" + uuid.uuid4().hex + ".json")
            write_json(archive, {"original": str(path), "record": record, "job": prior, "recovered_at": now()})
            path.unlink()

    def prepare_start(self, project_id):
        with self._lock:
            state = self._load(project_id)
            self._guard_config(state)
            self._finish_reference_preparation(state)
            view = self._reference_preparation_view(state)
            if view["ready"]:
                return self.describe(state)
            if not view["required"] or view["operation"] != "helper" or not self._reference_review_required(state):
                raise ValueError("현재 단계에서는 기준 목소리 후보 준비를 시작할 수 없습니다.")
            if self._reference_preparation_job_alive(state):
                return self.describe(state)
            for other_id in self.registry["projects"]:
                other = self._load(other_id)
                if (self._job_alive(other.get("job") or {}) or self._reference_review_job_alive(other) or self.analysis.busy(other_id)
                        or other["status"] in ("ready", "running", "pausing") and other.get("auto_continue")):
                    raise ValueError("다른 생성 또는 학습 작업이 끝난 뒤 후보 준비를 시작하세요.")
            self._verify_history(state)
            _, originals = self.reference_preview_rows(project_id, include_design=True)
            self._reference_candidate_load(state, originals)  # Reconcile a completed manual request before the exclusive writer.
            self._stop_reference_worker()
            prior = state.get("reference_preparation_job")
            if prior:
                self._recover_dead_locks({**state, "job": prior})
            self._recover_reference_preparation_outputs(state, prior)
            root = Path(state["project"]).parent
            task_id = uuid.uuid4().hex
            directory = root / ".studio/reference-candidates/preparation/jobs" / task_id
            directory.mkdir(parents=True)
            request_path = directory / "request.json"
            write_json(request_path, {"task_id": task_id, "kind": "reference_initial_candidate_preparation_v1",
                "project": state["project"], "config_sha256": state["config_sha256"],
                "implementation_id": self._implementation_id, "originals": originals,
                **({"validation_goal": state["reference_validation_top_up"]} if state.get("reference_validation_top_up") else {}),
                "migrations": state.get("migrations", []),
                "pause_path": str(directory / "pause.json")})
            log_path = directory / "output.log"
            environment = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1",
                               KOWW_CACHE_ROOT=state.get("cache_root", str(root / "cache")))
            _set_torch_worker_backend(environment, state)
            environment["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent) + os.pathsep + environment.get("PYTHONPATH", "")
            with log_path.open("ab") as log:
                child = self._popen([_stage_worker_python(environment), "-m", "korean_openwakeword.studio_worker",
                                     "--reference-preparation", str(request_path)],
                    stdout=log, stderr=subprocess.STDOUT, cwd=root, env=environment,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._children[task_id] = child
            state["reference_preparation_job"] = {"task_id": task_id, "pid": child.pid,
                "creation_identity": process_identity(child.pid), "directory": str(directory),
                "request_sha256": digest(request_path), "status": "running", "log": str(log_path)}
            self._save(state)
            return self.describe(state)

    def prepare_resume(self, project_id):
        return self.prepare_start(project_id)

    def prepare_pause(self, project_id):
        with self._lock:
            state = self._load(project_id)
            job = state.get("reference_preparation_job") or {}
            if self._reference_preparation_job_alive(state):
                write_json(Path(job["directory"]) / "pause.json", {"task_id": job["task_id"], "requested_at": now()})
                job["status"] = "pausing"
                self._save(state)
            else:
                self._finish_reference_preparation(state)
            return self.describe(state)

    def _reference_candidate_load(self, state, originals):
        from .reference_candidates import (WINDOW_REQUEST_KIND, create_candidate_review, ingest_candidate_batch,
                                           validate_candidate_review)

        root, path = Path(state["project"]).parent, self._reference_candidate_path(state)
        try:
            saved = read_json(path)
        except FileNotFoundError:
            return create_candidate_review(originals)
        validate_candidate_review(saved, originals)
        if self._reference_preparation_job_alive(state):
            return saved  # The preparation worker is the exclusive ledger writer.
        job = saved.get("job") or {}
        if job.get("kind") == WINDOW_REQUEST_KIND and job.get("status") in ("running", "failed"):
            return self._load_reference_window(state, root, path, saved, job)
        if job.get("status") != "running" or self._reference_review_running(job):
            return saved
        directory = (root / ".studio/reference-candidates/jobs" / job["task_id"]).resolve()
        if directory != Path(job["directory"]).resolve():
            raise ValueError("기준 목소리 후보 작업의 저장 위치가 다릅니다.")
        try:
            request_path = directory / "request.json"
            if digest(request_path) != job["request_sha256"]:
                raise ValueError("기준 목소리 후보 생성 요청이 변경되었습니다.")
            request = read_json(request_path)
            result = read_json(directory / "result.json")
            if (result.get("request_sha256") != job["request_sha256"]
                    or result.get("task_id") != job["task_id"]
                    or request.get("project") != state["project"]
                    or request.get("config_sha256") != state["config_sha256"]):
                raise ValueError("기준 목소리 후보 생성 결과가 요청과 일치하지 않습니다.")
            if result.get("error"):
                # A finalized failure may have exhausted all deterministic QC
                # attempts. Draw a fresh plan on the next explicit More action.
                job.update(status="failed", resumable=False, message=str(result["error"]))
            else:
                ingest_candidate_batch(root, saved, request["plan"], result["candidates"])
                saved["job"] = None
        except FileNotFoundError:
            job.update(status="failed", resumable=True,
                       message="후보 생성이 중단되었습니다. 후보 더 뽑기로 남은 후보를 이어서 생성하세요.")
        self._children.pop(job["task_id"], None)
        write_json(path, saved)
        return saved

    def _load_reference_window(self, state, root, ledger, saved, job):
        """Reopen published pages of an older two-page job using its receipts."""
        from .reference_candidates import (BATCH_SIZE, WINDOW_REQUEST_KIND, _candidate_request_pages,
                                           ingest_candidate_batch)

        jobs = (root / ".studio/reference-candidates/jobs").resolve()
        directory = (jobs / job["task_id"]).resolve()
        if directory.parent != jobs or directory != Path(job["directory"]).resolve():
            raise ValueError("기준 목소리 후보 작업의 저장 위치가 다릅니다.")
        request_path = bound_file(root, {"path": directory / "request.json", "sha256": job["request_sha256"]})
        request = read_json(request_path)
        if (request.get("kind") != WINDOW_REQUEST_KIND or request.get("task_id") != job["task_id"]
                or request.get("project") != state["project"] or request.get("config_sha256") != state["config_sha256"]):
            raise ValueError("기준 목소리 후보 생성 요청이 현재 모델과 다릅니다.")
        pages = _candidate_request_pages(directory, request)
        plans = [plan for _, plan in pages]
        if (plans[0]["batch_id"] != job.get("first_page")
                or any(plan.get("group_key") != job["group"]
                       or plan not in saved["batches"].get(job["group"], []) for plan in plans)):
            raise ValueError("추가 후보의 분류 또는 묶음 연결이 다릅니다.")
        bindings = []
        for output, plan in pages:
            result_path = output.parent / "result.json"
            if not result_path.exists():
                break
            if not result_path.resolve().is_relative_to(directory):
                raise ValueError("기준 목소리 후보 결과의 저장 위치가 다릅니다.")
            result = read_json(result_path)
            rows = result.get("candidates", [])
            if (result.get("task_id") != job["task_id"] or result.get("batch_id") != plan["batch_id"]
                    or result.get("request_sha256") != job["request_sha256"] or len(rows) != BATCH_SIZE
                    or {row["candidate_id"] for row in rows} != {item["candidate_id"] for item in plan["candidates"]}):
                raise ValueError("보여줄 기준 목소리 후보 묶음이 실행 요청과 다릅니다.")
            if not all(saved["candidates"].get(row["candidate_id"]) == row for row in rows):
                ingest_candidate_batch(root, saved, plan, rows)
            bindings.append({"path": result_path.relative_to(root).as_posix(), "sha256": digest(result_path)})

        result_path = directory / "result.json"
        if not result_path.exists():
            if job["status"] == "running" and self._reference_review_running(job):
                return saved
            job.update(status="failed", resumable=False,
                       message="이전 후보 작업이 중단됐습니다. 저장된 후보를 검수하거나 후보를 새로 생성하세요.")
            return saved
        if not result_path.resolve().is_relative_to(directory):
            raise ValueError("기준 목소리 후보 결과의 저장 위치가 다릅니다.")
        result = read_json(result_path)
        if result.get("task_id") != job["task_id"] or result.get("request_sha256") != job["request_sha256"]:
            raise ValueError("기준 목소리 후보 생성 결과가 실행 요청과 다릅니다.")
        if result.get("error"):
            job.update(status="failed", resumable=False, message=str(result["error"]))
            return saved
        if len(bindings) != 2 or result.get("pages") != bindings:
            raise ValueError("기준 목소리 후보 두 묶음의 저장 기록이 다릅니다.")
        saved["job"] = None
        self._children.pop(job["task_id"], None)
        write_json(ledger, saved)
        return saved

    def _launch_reference_candidates(self, state, saved, group, originals):
        from .reference_candidates import plan_candidate_batch, register_candidate_batch

        for project_id in self.registry["projects"]:
            other = self._load(project_id)
            if (self._job_alive(other.get("job") or {}) or self._reference_review_job_alive(other) or self.analysis.busy(project_id)
                    or other["status"] in ("ready", "running", "pausing") and other.get("auto_continue")):
                raise ValueError("다른 생성 또는 학습 작업이 끝난 뒤 다시 시도하세요.")
        root = Path(state["project"]).parent
        prior = saved.get("job") or {}
        if prior.get("status") == "failed" and prior.get("resumable") and prior.get("group") == group:
            directory = (root / ".studio/reference-candidates/jobs" / prior["task_id"]).resolve()
            request_path = directory / "request.json"
            if (Path(prior["directory"]).resolve() != directory or digest(request_path) != prior["request_sha256"]):
                raise ValueError("재개할 후보 생성 요청이 변경되었습니다.")
            request = read_json(request_path)
            if (request.get("project") != state["project"] or request.get("config_sha256") != state["config_sha256"]
                    or request.get("implementation_id") != self._implementation_id
                    or request.get("kind") != "reference_candidate_batch_v2"
                    or request["plan"]["group_key"] != group):
                raise ValueError("저장한 후보 생성 조건이 달라 재개할 수 없습니다.")
            # Recover only locks owned by this exact, confirmed-dead request.
            # Keep their contents as evidence instead of deleting unknown locks.
            owner = read_json(directory / "owner.json") if (directory / "owner.json").exists() else {}
            locks = list(directory.rglob(".writer.lock"))
            for path in locks:
                lock = read_json(path)
                if (lock.get("pid") not in {prior.get("pid"), owner.get("pid")}
                        or not lock.get("pid") or process_identity(lock["pid"]) is not None):
                    raise ValueError("후보 생성 잠금의 소유자가 살아 있거나 확인되지 않아 재개할 수 없습니다.")
            for path in locks:
                path.replace(path.with_name("recovered-lock-" + uuid.uuid4().hex + ".json"))
            result_path = directory / "result.json"
            if result_path.exists():
                result_path.replace(directory / ("failed-result-" + uuid.uuid4().hex + ".json"))
            def persist_retry(job):
                saved["job"] = job
                write_json(self._reference_candidate_path(state), saved)
            self._dispatch_reference_request(state, request_path, group, before_send=persist_retry)
            return
        plan = plan_candidate_batch(state["project"], saved, group)
        task_id = uuid.uuid4().hex
        directory = root / ".studio/reference-candidates/jobs" / task_id
        directory.mkdir(parents=True)
        request_path = directory / "request.json"
        hashes = {row[key] for row in originals for key in ("sha256", "decoded_pcm_sha256") if row.get(key)}
        # Include every prior candidate, including unselected batches, so no
        # train/evaluation or previously auditioned duplicate can be admitted.
        def collect(value):
            if isinstance(value, dict):
                for key, entry in value.items():
                    if key in ("sha256", "decoded_pcm_sha256") and isinstance(entry, str):
                        hashes.add(entry)
                    elif isinstance(entry, (list, dict)):
                        collect(entry)
            elif isinstance(value, list):
                for entry in value:
                    collect(entry)
        collect(saved)
        write_json(request_path, {"task_id": task_id, "kind": "reference_candidate_batch_v2", "plan": plan,
                                  "project": state["project"], "config_sha256": state["config_sha256"],
                                  "all_hashes": sorted(hashes), "implementation_id": self._implementation_id})
        register_candidate_batch(saved, plan)
        def persist(job):
            saved["job"] = job
            write_json(self._reference_candidate_path(state), saved)
        try:
            self._dispatch_reference_request(state, request_path, group, before_send=persist)
        except (OSError, ValueError):
            saved["job"] = {"status": "failed", "group": group,
                            "message": "기준 목소리 후보 생성을 시작하지 못했습니다. 다시 시도하세요."}
            write_json(self._reference_candidate_path(state), saved)
            raise

    @staticmethod
    def _reference_candidate_settings(row):
        """Describe saved option IDs without modifying generation evidence."""
        from .reference_candidates import OPTIONS

        age_key = row.get("age_group")
        age = OPTIONS["ages"].get(age_key) if isinstance(age_key, str) else None
        controls = row.get("voice_controls")
        if not age or not isinstance(controls, dict):
            return []
        settings = []
        for field in OPTIONS["fields"]:
            option = next((option for option in age["controls"].get(field["id"], [])
                           if option["id"] == controls.get(field["id"])), None)
            settings.append({"id": field["id"], "label": field["label"],
                             "value": option["label"] if option else ""})
        return settings

    def _freeze_reference_candidate_selection(self, state, saved, originals):
        from .reference_candidates import freeze_candidate_review
        from .reference_voice_review import overlay_reference_banks

        root = Path(state["project"]).parent
        if state["settings"].get("reference_selection_policy") != "candidate_pool_v3":
            from .reference_qc import admitted_reference_rows
            if admitted_reference_rows(root, read_json(root / "approval.json")) != saved["originals"]:
                raise ValueError("자동 검사를 통과한 원본 목소리 목록과 일치하지 않습니다.")
        manifest = freeze_candidate_review(root, saved, originals)
        banks = {split: [row for row in originals if row["split"] == split] for split in ("train", "validation")}
        frozen = snapshot_json(root, manifest, "reference_voice_review")
        overlay_reference_banks(root, banks, frozen)
        state["inputs"]["reference_voice_review"] = frozen
        self._save(state)
        return frozen

    @staticmethod
    def _reference_candidate_batches(saved):
        """List finished batches in this group without changing its latest batch."""
        from .reference_candidates import active_candidate_group, BATCH_SIZE

        group = active_candidate_group(saved)
        batches, rows = [], {}
        for plan in saved["batches"].get(group, []):
            candidate_ids = [item["candidate_id"] for item in plan["candidates"]]
            if (len(candidate_ids) != BATCH_SIZE or len(set(candidate_ids)) != BATCH_SIZE
                    or any(cid not in saved["candidates"] for cid in candidate_ids)):
                continue
            items = [saved["candidates"][cid] for cid in candidate_ids]
            if any(row["batch_id"] != plan["batch_id"] or row["group_key"] != group for row in items):
                continue
            batches.append({"id": plan["batch_id"], "number": len(batches) + 1, "count": BATCH_SIZE})
            rows[plan["batch_id"]] = items
        return group, saved["current_batch"].get(group), batches, rows

    def _reference_candidate_queue(self, state, originals, payload, *, batch_id=None):
        from .reference_candidates import candidate_action, candidate_review_view

        root = Path(state["project"]).parent
        saved = self._reference_candidate_load(state, originals)
        binding = state.get("inputs", {}).get("reference_voice_review")
        complete = bool(binding)
        editable = self._reference_review_required(state) and not complete
        if self._reference_preparation_required(state) and not self._reference_preparation_view(state)["ready"]:
            editable = False
        if binding:
            frozen = read_json(bound_file(root, binding))
            groups = [group["key"] for group in saved["groups"]]
            selected = frozen.get("selections", {})
            if (frozen.get("kind") != saved.get("kind") or frozen.get("approved_groups") != groups
                    or set(selected) != set(groups)
                    or any(cid not in saved["candidates"] for ids in selected.values() for cid in ids)):
                raise ValueError("확정한 기준 목소리와 후보 검수 기록의 연결이 다릅니다.")
            # The hash-bound frozen manifest is authoritative if an old server
            # stopped after saving its workflow input but before its last ledger
            # write. Hydrate only this response; never replay generation/approval.
            saved = {**saved, "approved": list(frozen["approved_groups"]),
                     "selected": selected, "heard": frozen["heard"]}
        if batch_id is not None:
            _, _, _, history = self._reference_candidate_batches(saved)
            if not isinstance(batch_id, str) or batch_id not in history:
                raise ValueError("현재 분류에서 생성이 끝난 목소리 후보 묶음을 선택하세요.")
            if payload is not None and payload.get("action") not in ("hear", "toggle"):
                raise ValueError("후보 묶음 보기 설정은 청취·선택 요청에만 함께 사용할 수 있습니다.")
        if payload is None and editable and candidate_review_view(root, saved)["review_complete"]:
            # All human approvals are already durable. A server interruption
            # between publication and the workflow binding can safely repeat
            # this idempotent, file-only finalization; it never loads a model.
            self._guard_config(state)
            self._freeze_reference_candidate_selection(state, saved, originals)
            complete, editable = True, False
        if payload is not None:
            # Guard every mutation, not just GPU work: an out-of-date server
            # cannot save judgments against a different computational contract.
            self._guard_config(state)
            if not editable or (saved.get("job") or {}).get("status") == "running":
                raise ValueError("현재 기준 목소리 후보 검수를 변경할 수 없습니다.")
            action = payload.get("action")
            if action == "more" and set(payload) == {"action", "group"}:
                self._launch_reference_candidates(state, saved, payload["group"], originals)
            elif action in ("hear", "toggle") and set(payload) == {"action", "id", "sha256"}:
                candidate_action(root, saved, action, candidate_id=payload["id"], sha256=payload["sha256"])
            elif action == "approve" and set(payload) == {"action", "group"}:
                candidate_action(root, saved, action, group_key=payload["group"])
                failed = saved.get("job") or {}
                if failed.get("status") == "failed" and failed.get("group") == payload["group"]:
                    # Selecting enough older candidates can finish a group even
                    # after a newer draw failed. Its stored request/result stay
                    # intact; that failure must not block the next group.
                    saved["job"] = None
                if candidate_review_view(root, saved)["review_complete"]:
                    # Commit the user's last approval before publication. The
                    # read reconciliation above handles an interrupted freeze.
                    write_json(self._reference_candidate_path(state), saved)
                    self._freeze_reference_candidate_selection(state, saved, originals)
                    complete, editable = True, False
            else:
                raise ValueError("기준 목소리 후보 검수 요청을 확인하세요.")
            write_json(self._reference_candidate_path(state), saved)
        view = candidate_review_view(root, saved)
        group, current_batch, batches, history = self._reference_candidate_batches(saved)
        if (batch_id is None and not view["items"] and batches
                and self._reference_preparation_required(state)
                and self._reference_preparation_view(state)["ready"]
                and (saved.get("job") or {}).get("status") != "running"):
            # Preparation preserves older pointers, including a failed initial
            # attempt. Show a proved finished batch without rewriting that pointer.
            batch_id = batches[0]["id"]
        if batch_id is not None:
            selected = set(saved["selected"].get(group, []))
            view["items"] = [{**row, "id": row["candidate_id"],
                              "selected": row["candidate_id"] in selected,
                              "heard": saved["heard"].get(row["candidate_id"]) == row["sha256"]}
                             for row in history[batch_id]]
        view.update(batches=batches, current_batch=current_batch,
                    view_batch=batch_id if batch_id is not None else current_batch)
        for name in ("items", "accepted"):
            for number, row in enumerate(view[name], 1):
                row["id"] = row.get("candidate_id", row.get("id"))
                row.setdefault("number", number)
                row["voice_settings"] = self._reference_candidate_settings(row)
                row["audio"] = (f"/reference-preview/candidate-audio/{quote(row['id'], safe='')}"
                                f"?project={quote(state['id'])}&rev={row['sha256']}")
        job = saved.get("job")
        public_job = {key: job[key] for key in ("group", "status", "message") if key in job} if job else None
        if job and job.get("status") == "running":
            progress_path = Path(job["directory"]) / "progress.json"
            try:
                progress = read_json(progress_path)
            except (OSError, ValueError):
                progress = {}
            public_job.update({key: progress[key] for key in ("completed", "total", "message") if key in progress})
        if (not public_job and not editable and not complete
                and state["settings"].get("reference_selection_policy") == "candidate_pool_v3"):
            # The merged chapter can open while its two metadata-only stages
            # advance. Keep the iframe polling without issuing a GPU request.
            preparing = {"phase": "preparing", "completed": 0, "total": 5}
            if state.get("implementation_id") != self._implementation_id:
                public_job = {**preparing, "status": "failed", "message": "업데이트를 적용한 뒤 목소리 분류 준비를 계속하세요."}
            elif state.get("status") in ("error", "interrupted", "waiting_input", "waiting_review", "completed"):
                public_job = {**preparing, "status": "failed", "message": "목소리 분류 준비가 중단되었습니다. 작업 상태를 확인하고 재개하세요."}
            else:
                public_job = {**preparing, "status": "running", "message": "목소리 분류를 준비하고 있습니다."}
        view.update(editable=editable, review_complete=complete, job=public_job)
        return view

    def reference_candidate_audio(self, project_id, candidate_id, revision):
        from .reference_candidates import candidate_audio
        with self._lock:
            state, originals = self.reference_preview_rows(project_id, include_design=True)
            if state.get("reference_voice_review_policy") != "candidate_pool_v2":
                raise ValueError("이 모델은 기준 목소리 후보 검수를 사용하지 않습니다.")
            saved = self._reference_candidate_load(state, originals)
            return candidate_audio(Path(state["project"]).parent, saved, candidate_id, revision)

    def reference_preview_queue(self, project_id, payload=None, *, batch_id=None):
        from .reference_voice_review import REVIEW_KIND, overlay_reference_banks

        with self._lock:
            state, originals = self.reference_preview_rows(project_id, include_design=True)
            if state.get("reference_voice_review_policy") == "candidate_pool_v2":
                return self._reference_candidate_queue(state, originals, payload, batch_id=batch_id)
            if batch_id is not None:
                raise ValueError("이 모델은 기준 목소리 후보 묶음 이동을 지원하지 않습니다.")
            root = Path(state["project"]).parent
            saved = self._reference_review_load(state, originals)
            binding = state["inputs"].get("reference_voice_review")
            complete = bool(binding)
            if binding:
                frozen = read_json(bound_file(root, binding))
                saved.update(replacements=frozen["replacements"], heard=frozen["heard"], approved=frozen["approved_groups"])
            rows, groups = self._reference_review_rows(originals, saved)
            editable = self._reference_review_required(state) and not complete
            if payload is not None:
                active = next((group["key"] for group in groups if not group["approved"]), None)
                action = payload.get("action")
                job = saved.get("job") or {}
                if not editable or job.get("status") == "running" or active is None:
                    raise ValueError("현재 묶음의 검수를 변경할 수 없습니다.")
                if action in ("hear", "toggle") and set(payload) == {"action", "id", "sha256"}:
                    row = next((row for row in rows if row["sample_id"] == payload["id"] and row["group_key"] == active), None)
                    if row is None or row["sha256"] != payload["sha256"]:
                        raise ValueError("기준 목소리 음원이 바뀌었습니다. 목록을 다시 불러오세요.")
                    bound_file(root, row)
                    family = row["voice_family_id"]
                    if action == "hear":
                        saved["heard"][family] = row["sha256"]
                    elif row["heard"]:
                        if row["decision"]:
                            saved["selected"].pop(family, None)
                        else:
                            saved["selected"][family] = row["sha256"]
                    else:
                        raise ValueError("음성을 끝까지 들은 뒤 교체할 목소리를 선택하세요.")
                elif action in ("regenerate", "approve") and set(payload) == {"action", "group"} and payload["group"] == active:
                    if not all(row["heard"] for row in rows if row["group_key"] == active):
                        raise ValueError("이 묶음의 모든 목소리를 끝까지 들어 주세요.")
                    if action == "regenerate":
                        self._guard_config(state)
                        self._launch_reference_review(state, saved, active, rows)
                    else:
                        if saved["selected"]:
                            raise ValueError("교체로 표시한 목소리를 다시 생성한 뒤 묶음을 확정하세요.")
                        if len(saved["approved"]) + 1 == len(groups):
                            from .reference_qc import admitted_reference_rows
                            if admitted_reference_rows(root, read_json(root / "approval.json")) != saved["originals"]:
                                raise ValueError("자동 검사를 통과한 기준 목소리 목록과 일치하지 않습니다.")
                            manifest = {"kind": REVIEW_KIND, "originals": saved["originals"],
                                        "replacements": saved["replacements"], "heard": saved["heard"],
                                        "approved_groups": [*saved["approved"], active]}
                            binding = snapshot_json(root, manifest, "reference_voice_review")
                            banks = {split: [row for row in originals if row["split"] == split] for split in ("train", "validation")}
                            overlay_reference_banks(root, banks, binding)
                            state["inputs"]["reference_voice_review"] = binding
                            self._save(state)
                            complete, editable = True, False
                        saved["approved"].append(active)
                else:
                    raise ValueError("기준 목소리 검수 요청을 확인하세요.")
                write_json(self._reference_review_path(state), saved)
                rows, groups = self._reference_review_rows(originals, saved)
            job = saved.get("job")
            public_job = {key: job[key] for key in ("group", "status", "message") if key in job} if job else None
            items = [{key: row[key] for key in ("sha256", "group", "group_key", "voice_number", "voice_design", "heard", "decision")}
                     | {"id": row["sample_id"], "text": row.get("text", ""),
                        "audio": f"/reference-preview/audio/{index}?project={quote(project_id)}&rev={row['sha256']}"}
                     for index, row in enumerate(rows)]
            return {"items": items, "groups": groups, "editable": editable, "review_complete": complete, "job": public_job}

    def reference_preview_audio(self, project_id, index, revision):
        with self._lock:
            state, originals = self.reference_preview_rows(project_id, include_design=True)
            saved = self._reference_review_load(state, originals)
            binding = state["inputs"].get("reference_voice_review")
            if binding:
                saved["replacements"] = read_json(bound_file(Path(state["project"]).parent, binding))["replacements"]
            rows, _ = self._reference_review_rows(originals, saved)
            if not 0 <= index < len(rows) or revision not in (None, rows[index]["sha256"]):
                raise ValueError("기준 목소리가 바뀌었습니다. 목록을 다시 불러오세요.")
            return bound_file(Path(state["project"]).parent, rows[index])

    def hard_preview_rows(self, project_id):
        """Read the frozen full pool without granting consent or recording listening."""
        state = self._load(project_id)
        generated = state.get("results", {}).get("hard_generation", {})
        descriptor = generated.get("result", generated).get("review")
        if not descriptor:
            raise ValueError("준비된 유사어 음원이 없습니다.")
        root = Path(state["project"]).parent
        path = resolved(root, descriptor["pool_manifest"])
        expected = descriptor.get("pool_sha256")
        if expected is None:
            # Older generation receipts bound the full pool in the following
            # review gate, rather than inside the generation result itself.
            for review in state.get("results", {}).get("hard_review", {}).get("reviews", []):
                if resolved(root, review.get("pool_manifest", "")) == path:
                    expected = review.get("pool_sha256")
            answer = state.get("inputs", {}).get("review_answers", {}).get("hard")
            if expected is None and answer:
                from .common import bound_file
                expected = read_json(bound_file(root, answer)).get("source_manifest_sha256")
        if not path.is_relative_to(root) or not expected or digest(path) != expected:
            raise ValueError("유사어 전체 음원 목록이 변경되었습니다.")
        rows = read_rows(path)
        if not rows or any(row.get("split") != "train" or row.get("provenance") != "qwen_tts"
                           or row.get("technical_pass") is not True for row in rows):
            raise ValueError("유사어 전체 듣기 목록의 출처가 올바르지 않습니다.")
        if len({row["sample_id"] for row in rows}) != len(rows):
            raise ValueError("유사어 전체 듣기 목록에 중복 번호가 있습니다.")
        return state, rows

    def positive_preview_rows(self, project_id, start, limit):
        """Read an audio slice, or just display metadata for the full directory."""
        state = self._load(project_id)
        result = self._effective_positive_generated(state, presentation=True)
        completed = next((entry for entry in reversed(state.get("history", [])) if entry["stage"] == "positives"), None)
        if result is None or not completed or not completed.get("sha256") or start < 0:
            raise ValueError("준비된 호출어 음원이 없습니다.")
        receipt = self._history_read(state, completed["result"], sha256=completed["sha256"])
        if receipt.get("result", {}).get("state") != "completed":
            raise ValueError("호출어 생성 완료 기록이 없습니다.")
        root = Path(state["project"]).parent.resolve()
        sources = result.get("preview_sources")
        artifacts = {resolved(root, entry["path"]): entry["sha256"] for entry in receipt["artifact_bindings"]}
        if result.get("postgeneration_repair"):
            artifacts.update({resolved(root, binding["path"]): binding["sha256"] for binding in sources.values()})
        rows, total = [], 0
        for split in ("train", "validation"):
            binding = sources[split] if sources else {"path": f"data/positive/{split}.jsonl"}
            path = resolved(root, binding["path"])
            expected = artifacts.get(path)
            if not path.is_relative_to(root) or not expected or binding.get("sha256", expected) != expected:
                raise ValueError("호출어 전체 음원 목록의 저장 근거가 다릅니다.")
            with path.open("rb") as handle:
                info = os.fstat(handle.fileno())
                stamp = (info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_ino, expected)
                cached = self._positive_preview_indexes.get(path)
                if cached and cached[0] == stamp:
                    offsets = cached[1]
                else:
                    offsets, cursor = array("Q"), 0
                    hasher = hashlib.sha256()
                    for line in handle:
                        hasher.update(line)
                        if line.strip():
                            offsets.append(cursor)
                        cursor += len(line)
                    if hasher.hexdigest() != expected:
                        raise ValueError("호출어 전체 음원 목록이 변경되었습니다.")
                    self._positive_preview_indexes[path] = (stamp, offsets)
                stop = len(offsets) if limit is None else min(len(offsets), start + limit - total)
                for index in range(max(0, start - total), stop):
                    handle.seek(offsets[index])
                    row = json.loads(handle.readline().decode("utf-8-sig"))
                    if (row.get("split") != split or row.get("text") != state["wakeword"]
                            or row.get("provenance") != "qwen_tts" or row.get("qc", {}).get("passed") is not True):
                        raise ValueError("호출어 전체 듣기 음원의 출처가 올바르지 않습니다.")
                    if limit is None:
                        row = {key: row[key] for key in ("split", "voice_family_id", "voice_number", "gender", "age_group",
                               "preflight_reference", "voice_reference_sha256", "clone_reference_preparation") if key in row}
                    rows.append((total + index, index + 1, row))
                total += len(offsets)
        if start >= total:
            raise ValueError("잘못된 호출어 음원 번호입니다.")
        return state, rows, total

    @staticmethod
    def _voice_design(bank, settings):
        from .voice_design import summarize_voice_design
        return {"policy": bank.get("policy", "legacy"),
                "counts": {split: summarize_voice_design(
                    [row for row in bank["families"] if row["split"] == split][:settings[key]])
                    for split, key in (("train", "train_references"), ("validation", "validation_references"))},
                "scope": "requested_conditions_not_measured_voices"}

    def _history_read(self, state, path, *, sha256=None, rows=False, max_bytes=2 * 1024**2):
        """Read small historical metadata, never re-hash an audio/archive pool.

        Completed views are presentation only. A stat-bound cache avoids opening
        the same frozen queues and receipts on every status poll; a changed or
        missing binding becomes unavailable rather than invented completion.
        """
        root = Path(state["project"]).parent.resolve()
        path = resolved(root, path)
        allowed = (root, self.workspace, Path(state.get("storage_workspace", self.workspace)).resolve())
        if not any(path.is_relative_to(directory) for directory in allowed):
            raise ValueError("저장된 내역의 경로가 작업 폴더 밖에 있습니다.")
        info = path.stat()
        if not path.is_file() or info.st_size > max_bytes:
            raise ValueError("저장된 세부 내역의 형식이나 크기를 확인하세요.")
        stamp = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, sha256, rows)
        cached = self._history_metadata.get(str(path))
        if cached and cached[0] == stamp:
            return cached[1]
        if sha256 is not None and digest(path) != sha256:
            raise ValueError("저장된 세부 내역이 변경되었습니다.")
        value = read_rows(path) if rows else read_json(path)
        self._history_metadata[str(path)] = (stamp, value)
        return value

    def _history_result(self, state, stage):
        completed = {row["id"] for row in state["plan"][:state["index"]]}
        entry = state.get("results", {}).get(stage)
        if stage not in completed or not isinstance(entry, dict) or entry.get("state") != "completed":
            return None
        result = entry.get("result", entry)
        return result if isinstance(result, dict) else None

    def result_audio_reference(self, state, site, name, *, query=False):
        """Resolve a Studio-only scored WAV through immutable result evidence.

        Large reference indexes are parsed once per exact file identity. Only
        the requested WAV is hashed; the frozen evaluation receipt provides
        the report/clip bindings without reopening the complete clip manifest.
        """
        root = Path(state["project"]).parent.resolve()
        site = Path(site).resolve()
        provenance_path = site / "provenance.json"
        if not provenance_path.is_file():
            return None  # Older copied sites do not need reference metadata.

        def metadata(path, sha256=None, max_bytes=2 * 1024**2):
            path = Path(path).resolve()
            def stamp():
                info = path.stat()
                return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns
            before = stamp()
            value = self._history_read(state, path, sha256=sha256, max_bytes=max_bytes)
            if stamp() != before:
                self._history_metadata.pop(str(path), None)
                raise ValueError("Result evidence changed while reading")
            return value

        def completed(stage, location, key):
            for entry in reversed(state.get("history", [])):
                if entry.get("stage") != stage:
                    continue
                receipt = metadata(entry["result"], sha256=entry["sha256"], max_bytes=16 * 1024**2)
                output = receipt.get("result", {})
                payload = output.get("result", output)
                if (receipt.get("error") or output.get("state") != "completed"
                        or not isinstance(payload.get(key), str)
                        or Path(payload[key]).resolve() != location):
                    continue
                bindings = {}
                for binding in receipt.get("artifact_bindings", []):
                    path = resolved(root, binding["path"])
                    value = binding["sha256"]
                    if not re.fullmatch(r"[0-9a-f]{64}", value) or path in bindings:
                        raise ValueError("Invalid completed result artifact binding")
                    bindings[path] = value
                return bindings
            return {}

        try:
            artifacts = completed("results", site / "index.html", "site")
            provenance_sha = artifacts.get(provenance_path)
            provenance = metadata(provenance_path, sha256=provenance_sha, max_bytes=32 * 1024**2)
            storage = provenance.get("audio_storage")
            if storage is None:
                return None
            if (not isinstance(storage, dict) or storage.get("mode") != "studio_reference_v1"
                    or provenance_sha is None or not site.is_relative_to(root)):
                raise ValueError("Unbound Studio result reference metadata")
            match = re.fullmatch(r"audio/([0-9a-f]{64})(\.wav|\.flac)", name)
            if match is None or query:
                raise ValueError("Invalid result audio name")
            references = storage.get("references")
            if (not isinstance(references, dict) or set(references) != {"path", "sha256"}
                    or references["path"] != "audio-references.json"
                    or not isinstance(references["sha256"], str)
                    or not re.fullmatch(r"[0-9a-f]{64}", references["sha256"])):
                raise ValueError("Invalid result audio reference binding")
            index = metadata(site / references["path"],
                sha256=references["sha256"], max_bytes=128 * 1024**2)
            evaluation_value = index.get("evaluation")
            if (index.get("schema_version") != 1 or index.get("kind") != "studio_scored_audio_references_v1"
                    or not isinstance(index.get("project"), str) or not Path(index["project"]).is_absolute()
                    or Path(index["project"]).resolve() != root / "project.json"
                    or not isinstance(evaluation_value, str) or not Path(evaluation_value).is_absolute()):
                raise ValueError("Result audio belongs to a different project")
            evaluation = Path(evaluation_value).resolve()
            if not evaluation.is_relative_to(root):
                raise ValueError("Result evaluation escaped its project")
            evaluation_artifacts = completed("evaluation", evaluation, "evaluation")
            receipt_sha = evaluation_artifacts.get(evaluation / "receipt.json")
            if (receipt_sha is None or receipt_sha != index.get("evaluation_receipt_sha256")
                    or receipt_sha != provenance.get("evaluation_receipt_sha256")):
                raise ValueError("Result audio evaluation binding changed")
            receipt = metadata(evaluation / "receipt.json", sha256=receipt_sha)
            for field, filename in (("report_sha256", "report.json"), ("clips_sha256", "clips.json")):
                if receipt.get(field) != index.get(field) or receipt.get(field) != evaluation_artifacts.get(evaluation / filename):
                    raise ValueError("Result audio scored report binding changed")
            registered = index.get("audio")
            reference = registered.get(match[1]) if isinstance(registered, dict) else None
            if (not isinstance(reference, dict) or set(reference) != {"path", "sha256"}
                    or reference.get("sha256") != match[1] or not isinstance(reference.get("path"), str)
                    or not Path(reference["path"]).is_absolute()):
                raise ValueError("Result audio is not registered")
            audio = Path(reference["path"]).resolve()
            allowed = (root, self.workspace, Path(state.get("storage_workspace", self.workspace)).resolve())
            if audio.suffix.lower() != match[2] or not any(audio.is_relative_to(path) for path in allowed):
                raise ValueError("Result audio format or selected workspace changed")
            before = audio.stat()
            if not audio.is_file() or digest(audio) != match[1]:
                raise ValueError("Result audio changed")
            after = audio.stat()
            if (before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (
                    after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns):
                raise ValueError("Result audio changed during verification")
            return audio
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            # Original storage paths and the private reference index never
            # become browser error details.
            raise ValueError("결과 음원 참조를 확인할 수 없습니다. 원본 음원과 완료 기록을 확인하세요.") from None

    def _history_download_files(self, state, result, *, planned=False, recover_groups=()):
        """List planned or verified files without opening the downloads.

        Byte counts describe the verified material, including cache reuse. They
        are not a claim that these bytes crossed the network during this run.
        The original large downloads are deliberately not opened or re-hashed.
        """
        from .studio_data import _cached_asset, _official_assets, MIT_REV
        settings = state["settings"]
        policy = {key: settings.get(key) for key in ("evaluation_policy", "noise_material_policy",
            "material_acquisition_policy", "fma_acquisition_policy", "material_review_policy",
            "official_noise_acquisition_policy")}
        key = identity([state["preset"], policy, result.get("recipe_version")])
        if key not in self._history_download_plans:
            # Only load static source pins. Calling preparation/planning helpers
            # here can import numerical runtimes or perform acquisition checks.
            assets = [a for a in _official_assets() if a["id"] not in ("dns_fan", "dns_door", "electronic_validation")]
            if policy["noise_material_policy"] == "reuse_negative_waveforms":
                assets = [a for a in assets if a["id"] not in ("audioset", "audioset_segments", "audioset_ontology", "fma", "fma_metadata")]
            if policy["material_acquisition_policy"] in ("automatic_v1", "automatic_v2", "automatic_v3") and state["preset"] in ("trial", "production"):
                assets = [a for a in assets if a["id"] != "zeroth" and not (state["preset"] == "production" and a["id"] == "generic")]
            resources = files("korean_openwakeword") / "resources"
            version = result.get("recipe_version", (policy["evaluation_policy"] or {}).get("evaluation_materials_recipe", 4))
            recipe = {"assets": assets, "recipe_version": version, "additional_download": {"files": 270}}
            if version in (5, 6):
                recipe["common_evaluation_catalog"] = read_json(resources / "evaluation_materials_v1.json")
                recipe["rir_archive"] = read_json(resources / "evaluation_rirs_v1.json")["archive"]
            if version < 6:
                recipe["evaluation_assets"] = read_json(resources / "evaluation_backgrounds_v4.json")["assets"]
            if policy["official_noise_acquisition_policy"]:
                from .official_music import official_music_preview
                recipe["official_music_bytes"] = official_music_preview()["selected_payload_bytes"]
            if state["preset"] != "check" and policy["material_acquisition_policy"] in ("automatic_v2", "automatic_v3"):
                from .studio_data import _automatic_space_plan
                space = _automatic_space_plan(state["preset"], material_acquisition_policy=policy["material_acquisition_policy"],
                                              fma_acquisition_policy=policy["fma_acquisition_policy"])
                recipe["yodas2_download_bytes_per_hour"] = space["download_forecast_bytes_per_hour"]["yodas2"]
            self._history_download_plans[key] = recipe
        recipe = self._history_download_plans[key]
        shared = Path(state.get("storage_workspace", self.workspace)) / "shared"
        directory, files_out, seen = shared / "downloads", [], set()

        def item(identifier, label, group, group_label, done=None, total=None, *, unit="bytes", complete=False):
            return {"id": identifier, "label": label, "group": group, "group_label": group_label,
                "state": "waiting" if planned else "complete" if complete else "unknown",
                "done": 0 if planned else done, "total": total, "unit": unit,
                "network_bytes": 0, "bytes_per_second": None, "eta_seconds": None}

        def receipt_file(asset, identifier, group, label, target=None):
            if target is None:
                target = (_cached_asset(asset, directory) if planned and asset.get("checksum_algorithm") != "md5"
                          else directory / asset["filename"])
            if str(target) in seen:
                return
            seen.add(str(target))
            size = asset.get("size_bytes")
            verified = False
            for candidate in (target.with_name(target.name + ".receipt.json"),
                              directory / (target.name + ".reused.receipt.json")):
                try:
                    record = self._history_read(state, candidate)
                    algorithm = asset.get("checksum_algorithm", "sha256")
                    checksum = record.get("publisher_md5") if algorithm == "md5" else record.get(algorithm)
                    verified = (record.get("completed_at") is not None and record.get("bytes") == size
                        and checksum == asset.get(algorithm) and checksum is not None
                        and record.get("source_url") == asset.get("source_url"))
                    if verified:
                        break
                except (ValueError, KeyError, OSError):
                    continue
            if planned:
                row = item(identifier, label, group, label, total=size)
                row["filename"] = Path(asset["filename"]).name
                if verified:
                    try:
                        row["cache_candidate"] = target.is_file() and target.stat().st_size == size
                    except OSError:
                        pass
                files_out.append(row)
                return
            row = item(identifier, label, group, label, size if verified else None, size, complete=verified)
            files_out.append({**row, "filename": Path(asset["filename"]).name})

        names = {"generic": ("generic_negative", "일반 비호출 · openWakeWord"),
                 "zeroth": ("zeroth", "한국어 낭독 · Zeroth"),
                 "audioset": ("audioset", "소음 증강 · AudioSet"),
                 "audioset_segments": ("audioset", "소음 증강 · AudioSet"),
                 "audioset_ontology": ("audioset", "소음 증강 · AudioSet"),
                 "fma": ("official_music", "소음 증강 음악 · FMA"),
                 "fma_metadata": ("official_music", "소음 증강 음악 · FMA")}
        selected_music = recipe.get("official_music_bytes") if planned else result.get("official_music_preparation")
        for asset in recipe["assets"]:
            if selected_music and asset["id"] in ("fma", "fma_metadata"):
                continue
            group, label = names.get(asset["id"], (asset["id"], asset["filename"]))
            receipt_file(asset, "base:" + asset["id"], group, label)
        for asset in recipe.get("evaluation_assets", []):
            receipt_file(asset, "evaluation:" + asset["id"], "evaluation_legacy", "평가용 배경 음원")
        for asset in recipe.get("common_evaluation_catalog", {}).get("archives", []):
            group, label = (("fsd50k", "평가용 환경음·전자음 · FSD50K") if asset["id"].startswith("fsd_") else
                ("musan", "평가용 말소리·음악 · MUSAN") if asset["id"] == "musan" else
                ("seoul", "평가용 한국어 대화 · Seoul") if asset["id"] == "seoul" else
                names.get(asset["id"], (asset["id"], asset["filename"])))
            receipt_file(asset, "common:" + asset["id"], group, label)
        if recipe.get("recipe_version") in (5, 6):
            asset = recipe["rir_archive"]
            receipt_file(asset, "common:rir_archive", "common_rir", "평가용 공간 울림 · OpenSLR RIR",
                         directory / "common_rir" / asset["filename"])
        music = result.get("official_music_preparation", {}).get("receipt")
        if planned and recipe.get("official_music_bytes"):
            size = recipe["official_music_bytes"]
            row = item("official_music", "소음 증강 음악 · FMA", "official_music",
                       "소음 증강 음악 · FMA", total=size)
            if "official_music" in recover_groups and self._official_music_is_cached(state, shared):
                row.update(done=size, cache_candidate=True)
            files_out.append(row)
        elif music:
            size = None
            try:
                record = self._history_read(state, music["path"], sha256=music["sha256"])
                members = record.get("files", [])
                if (record.get("kind") == "selective_fma_small_v1" and record.get("completed_at")
                        and members and all(type(row.get("compressed_bytes")) is int for row in members)):
                    size = sum(row["compressed_bytes"] for row in members)
            except (ValueError, KeyError, OSError):
                pass
            files_out.append(item("official_music", "소음 증강 음악 · FMA", "official_music",
                "소음 증강 음악 · FMA", size, size, complete=size is not None))
        # MIT WAVs have individual completion receipts, not a large ZIP receipt.
        try:
            inventory = self._history_read(state, shared / "mit_rir/provider_tree.json")
            expected_url = f"https://huggingface.co/api/datasets/davidscripka/MIT_environmental_impulse_responses/tree/{MIT_REV}/16khz?limit=1000"
            entries = [row for row in inventory.get("entries", []) if row.get("type") == "file" and row.get("path", "").endswith(".wav")]
            if inventory.get("source_url") != expected_url or len(entries) != recipe["additional_download"]["files"]:
                raise ValueError("저장된 공간 울림 자료 목록이 다릅니다.")
            size, completed = 0, 0
            for row in entries if not planned or "mit_rir" in recover_groups else ():
                target = shared / "mit_rir" / row["path"]
                try:
                    record = self._history_read(state, target.with_name(target.name + ".receipt.json"))
                    if (isinstance(record, dict) and record.get("completed_at") and record.get("bytes") == row["size"]
                            and record.get("sha256") == row.get("lfs", {}).get("oid")
                            and (not planned or target.is_file() and target.stat().st_size == row["size"])):
                        completed += 1
                        size += record["bytes"]
                except (ValueError, KeyError, OSError):
                    continue
            total = sum(row["size"] for row in entries)
            row = item("mit_rir", "학습용 공간 울림 · MIT RIR", "mit_rir", "학습용 공간 울림 · MIT RIR",
                       size if completed else None, total, complete=completed == len(entries))
            if planned and completed:
                row.update(done=size, cache_candidate=completed == len(entries))
            files_out.append(row)
        except (ValueError, KeyError, OSError):
            files_out.append(item("mit_rir", "학습용 공간 울림 · MIT RIR", "mit_rir", "학습용 공간 울림 · MIT RIR"))
        automatic = result.get("automatic_source_preparation", {})
        if planned and policy["material_acquisition_policy"] in ("automatic_v1", "automatic_v2", "automatic_v3"):
            from .studio_data import _automatic_source_plan
            components = _automatic_source_plan(state["preset"], settings["generic_hours"], settings["korean_hours"])["components"]
            for component in components:
                identifier = "automatic:" + component["id"]
                target = component["target_hours"]
                row = item(identifier, component["name"], identifier, component["name"], total=target, unit="hours")
                rate = recipe.get("yodas2_download_bytes_per_hour")
                if component["id"] == "yodas2" and rate is not None and target > 0:
                    row["estimated_download_bytes"] = math.ceil(target * rate)
                files_out.append(row)
        targets = {row["id"]: row["target_hours"] for row in result.get("automatic_source_plan", {}).get("components", [])}
        for component, actual in automatic.get("component_actual_hours", {}).items():
            target = targets.get(component)
            label = "한국어 웹 음성" if component == "yodas2" else component
            row = item("automatic:" + component, label, "automatic:" + component,
                "학습용 비호출 · " + label, actual, target, unit="hours", complete=target is not None and actual >= target)
            archive_bytes = automatic.get("component_verified_archive_bytes", {}).get(component)
            if type(archive_bytes) is int and archive_bytes >= 0:
                row["verified_archive_bytes"] = archive_bytes
            files_out.append(row)
        return files_out

    def _official_music_is_cached(self, state, shared):
        """Use the pinned receipt and file sizes for the download display."""
        from .official_music import POLICY, _destination, official_music_catalog

        directory = shared / "official_music_selective_v1"
        receipts = sorted(directory.glob("receipt_*.json"), key=lambda path: path.name)
        if not receipts:
            return False
        catalog = official_music_catalog()
        request = {"policy": POLICY, "catalog_sha256": identity(catalog)}
        members = [(row, _destination(shared, key, row)) for key, source in catalog["archives"].items()
                   for row in source["members"]]
        expected = {str(path): row for row, path in members}
        for path in receipts:
            try:
                receipt = self._history_read(state, path)
                entries = receipt.get("files") if isinstance(receipt, dict) else None
                if not isinstance(entries, list):
                    continue
                if (receipt.get("kind") == POLICY and receipt.get("request") == request and receipt.get("completed_at")
                        and path.stem == "receipt_" + identity(receipt) and len(entries) == len(expected)
                        and {entry["path"]: {key: value for key, value in entry.items() if key != "path"}
                             for entry in entries} == expected):
                    return all(file.is_file() and file.stat().st_size == row["size_bytes"] for row, file in members)
            except (OSError, ValueError, TypeError, KeyError):
                continue
        return False

    def _saved_automatic_download_hours(self, state):
        policy = state["settings"].get("material_acquisition_policy")
        if policy not in ("automatic_v1", "automatic_v2", "automatic_v3"):
            return {}
        path = Path(state["project"]).parent / ".studio" / "materials" / (
            "automatic_sources_" + policy.removeprefix("automatic_")) / "progress.json"
        try:
            checkpoint = self._history_read(state, path)
        except (OSError, ValueError):
            return {}
        hours = checkpoint.get("component_actual_hours", {}) if isinstance(checkpoint, dict) else {}
        if not isinstance(hours, dict):
            return {}
        return {key: value for key, value in hours.items()
                if type(value) in (int, float) and math.isfinite(value) and value >= 0}

    def _live_download_files(self, state, record, *, running):
        """Keep planned rows visible through preflight, transfer and pause."""
        files = record.get("files") if record.get("stage") == "data_download" else None
        files = files if isinstance(files, list) else []
        current = {row["id"]: row for row in files if isinstance(row, dict) and isinstance(row.get("id"), str)}
        mit = [current.pop(identifier) for identifier, row in list(current.items()) if row.get("group") == "mit_rir"]
        if mit:
            active_states = ("failed", "downloading", "retrying", "verifying", "waiting")
            states = {row.get("state") for row in mit}
            if states == {"reused"}:
                status = "reused"
            else:
                status = "complete" if states <= {"complete", "reused"} else next(
                    (status for status in active_states if status in states), "unknown")
            def total_for(key):
                amounts = [row.get(key) for row in mit]
                return sum(amounts) if all(type(value) is int and value >= 0 for value in amounts) else None
            current["mit_rir"] = {"id": "mit_rir", "state": status, "unit": "bytes",
                "done": total_for("done"), "total": total_for("total"),
                **({"connection_failed": True} if any(row.get("connection_failed") for row in mit) else {})}
        recover_groups = {key for key in ("official_music", "mit_rir")
                          if current.get(key, {}).get("state") not in ("reused", "complete", "failed")}
        planned = self._history_download_files(state, {}, planned=True, recover_groups=recover_groups)
        saved_hours = self._saved_automatic_download_hours(state) if any(row.get("unit") == "hours" for row in planned) else {}
        merged = []
        for row in planned:
            live = current.pop(row["id"], {})
            if live.get("deferred") and live.get("unit") is None:
                live = {}
            if row.get("unit") == live.get("unit") == "hours":
                live = {**live, "total": row["total"], "target_hours": row["total"]}
            combined = {**row, **live, "label": row["label"], "group_label": row["group_label"]}
            if row["id"] in recover_groups and row["done"] > (combined.get("done") or 0):
                combined.update(done=row["done"], total=row["total"])
            if row.get("unit") == "hours":
                hours = saved_hours.get(row["id"].removeprefix("automatic:"))
                if hours is not None and hours > (combined.get("done") or 0):
                    combined.update(done=hours, prepared_hours=hours)
            merged.append(combined)
        merged.extend(current.values())
        if not running:
            merged = [{**row, "network_bytes": 0, "bytes_per_second": None, "eta_seconds": None} for row in merged]
        return merged

    def history_review_rows(self, project_id, step):
        """Read the exact saved representative queue without reopening approval."""
        state = self._load(project_id)
        policy = state["settings"].get("pilot_review_policy")
        if policy == PREPOST_PILOT_POLICY and step == "call-pilot-review":
            return self._history_call_pilot_rows(state)
        pronunciation = ("positive_review", "positive") if policy == PREPOST_PILOT_POLICY else ("pilot_review", "pilot")
        stage, queue_id = {"pronunciation": pronunciation, "hard-review": ("hard_review", "hard")}.get(step, (None, None))
        if not stage or self._history_result(state, stage) is None:
            raise ValueError("완료된 발음 확인 기록이 아닙니다.")
        binding = state.get("inputs", {}).get("review_answers", {}).get(queue_id)
        if not binding:
            raise ValueError("저장된 발음 확인 기록이 없습니다.")
        limit = self._postgeneration_review_limit(state) if queue_id == "positive" else 0
        answer = self._history_read(state, binding["path"], sha256=binding["sha256"], max_bytes=2 * 1024**2 + limit * 512)
        if answer.get("wakeword") != state["wakeword"]:
            raise ValueError("저장된 발음 확인의 호출어가 다릅니다.")
        policy = answer.get("synthetic_review_policy")
        if step == "hard-review" and policy in ("one_per_phrase_v1", HARD_SAMPLE_REVIEW_POLICY):
            result = self._history_result(state, "hard_pilot" if policy == HARD_SAMPLE_REVIEW_POLICY else "hard_generation") or {}
            selection_path = result.get("review", {}).get("representative_selection", {}).get("path")
            if not selection_path and policy == "one_per_phrase_v1":
                selection_path = ".studio/hard_representative_selection_v1.json"
            if not selection_path:
                raise ValueError("저장된 유사어 대표 선정 기록이 없습니다.")
            selection = self._history_read(state, selection_path, sha256=answer["representative_selection_sha256"])
            if (selection.get("policy") != answer["synthetic_review_policy"]
                    or selection.get("source_manifest", {}).get("sha256") != answer.get("source_manifest_sha256")):
                raise ValueError("저장된 유사어 대표 선정 기록이 다릅니다.")
            queue = selection["representative_queue"]
        else:
            positive_stage = "positives" if state["settings"].get("pilot_review_policy") in (
                POSTGEN_PILOT_POLICY, PREPOST_PILOT_POLICY) else "pilot"
            result = self._history_result(state, positive_stage if step == "pronunciation" else "hard_generation") or {}
            if step == "pronunciation" and positive_stage == "positives" and state.get("inputs", {}).get("postgeneration_repair_rounds"):
                result = self._effective_positive_generated(state, presentation=True) or {}
            descriptor = result.get("review", {})
            queue = {"path": result.get("queue") or result.get("review_queue") or descriptor.get("queue"),
                     "sha256": answer.get("queue_sha256")}
        if not queue.get("path") or queue.get("sha256") != answer.get("queue_sha256"):
            raise ValueError("저장된 발음 확인 목록이 다릅니다.")
        rows = self._history_read(state, queue["path"], sha256=queue["sha256"], rows=True, max_bytes=2 * 1024**2 + limit * 4096)
        decisions = answer.get("decisions", {})
        if (not rows or len(rows) > (limit or 1000) or len({row["sample_id"] for row in rows}) != len(rows)
                or set(decisions) != {row["sample_id"] for row in rows}
                or any(answer.get("queued_audio_sha256", {}).get(row["sample_id"]) != row.get("sha256") for row in rows)):
            raise ValueError("저장된 발음 확인과 음원 목록이 일치하지 않습니다.")
        return state, answer, rows

    def _history_call_pilot_rows(self, state):
        from .review import PLAY_STARTED_POLICY, validate_started_decision
        if self._history_result(state, "pilot_review") is None:
            raise ValueError("완료된 호출어 사전 검수 기록이 아닙니다.")
        rows, decisions = [], {}
        saved_at, started_policy_used = None, False
        for round_record in state["inputs"].get("call_pilot_reviews", []):
            queue, report = round_record["queue"], round_record["report"]
            candidates = self._history_read(state, queue["path"], sha256=queue["sha256"], rows=True)
            answer = self._history_read(state, report["path"], sha256=report["sha256"])
            if (answer.get("wakeword") != state["wakeword"] or answer.get("queue_sha256") != queue["sha256"]
                    or set(answer["decisions"]) != {row["sample_id"] for row in candidates}
                    or any(answer["queued_audio_sha256"].get(row["sample_id"]) != row["sha256"] for row in candidates)):
                raise ValueError("저장된 사전 검수와 음원 목록이 일치하지 않습니다.")
            saved_at = answer.get("saved_at")
            policy = answer.get("autosave_policy")
            if policy not in (None, PLAY_STARTED_POLICY):
                raise ValueError("지원하지 않는 저장된 사전 검수 판정 방식입니다.")
            if policy == PLAY_STARTED_POLICY:
                for candidate in candidates:
                    validate_started_decision(answer["decisions"][candidate["sample_id"]],
                                              ending_check_required=candidate.get("ending_check_required") is True)
                if (answer.get("kind") != "pilot_listening_review"
                        or answer.get("source_scope") != "Human dispositions entered through the local review screen"
                        or answer.get("playback_started_count") != sum(decision["playback_started"] for decision in answer["decisions"].values())
                        or answer.get("playback_completed_count") != sum(decision["playback_completed"] for decision in answer["decisions"].values())):
                    raise ValueError("저장된 사전 검수의 실제 재생 기록이 올바르지 않습니다.")
                started_policy_used = True
            for candidate in candidates:
                sample_id = candidate["sample_id"]
                decision = answer["decisions"][sample_id]
                if decision.get("decision") == "keep" and (policy == PLAY_STARTED_POLICY or decision.get("listened") is True):
                    rows.append(candidate)
                    decisions[sample_id] = decision
        rows.sort(key=lambda row: (row["split"], row.get("voice_number") or 0, row["voice_family_id"]))
        families = {row["voice_family_id"] for row in rows}
        settings = state["settings"]
        if len(rows) != len(families) or len(rows) != settings["train_references"] + settings["validation_references"]:
            raise ValueError("승인된 사전 검수 목소리 구성이 올바르지 않습니다.")
        answer = {"decisions": decisions, "saved_at": saved_at}
        if started_policy_used:
            answer["autosave_policy"] = PLAY_STARTED_POLICY
        return state, answer, rows

    def _history_validation_samples(self, state):
        """Select one playable, previously unreviewed original per saved evaluation voice."""
        completed = next((entry for entry in reversed(state["history"]) if entry["stage"] == "positives"), None)
        if not completed or not re.fullmatch(r"[0-9a-f]{64}", completed.get("sha256", "")):
            return []
        receipt = self._history_read(state, completed["result"], sha256=completed["sha256"])
        if receipt["result"]["state"] != "completed":
            return []
        root = Path(state["project"]).parent
        manifest = root / "data/positive/validation.jsonl"
        binding = next((entry for entry in receipt["artifact_bindings"] if Path(entry["path"]) == manifest), None)
        if not binding or not re.fullmatch(r"[0-9a-f]{64}", binding.get("sha256", "")):
            return []
        expected = receipt["result"]["result"]["outputs"][1]["distribution"]["voice_family"]
        if not isinstance(expected, dict) or not expected or len(expected) != state["settings"]["validation_references"]:
            return []
        selected = {}
        # The frozen manifest is sorted by generation slot. Stop after the
        # first technical pass for each voice, leaving the larger pool intact.
        for clip in self._history_read(state, manifest, sha256=binding["sha256"], rows=True, max_bytes=8 * 1024**2):
            voice = clip.get("voice_family_id")
            if (voice in expected and voice not in selected and clip.get("split") == "validation"
                    and clip.get("text") == state["wakeword"] and clip.get("provenance") == "qwen_tts"
                    and clip.get("generation_method") == "clone" and clip.get("human_reference_used") is False
                    and clip.get("individual_human_listening") is False and clip.get("qc", {}).get("passed") is True
                    and Path(clip["path"]).parent == Path("data/generated/validation")
                    and Path(clip["path"]).suffix.lower() == ".wav"
                    and re.fullmatch(r"[0-9a-f]{64}", clip.get("sha256", ""))):
                selected[voice] = clip
                if len(selected) == len(expected):
                    return [selected[voice] for voice in sorted(selected)]
        return []

    def history_playback_rows(self, project_id, step):
        state, answer, rows = self.history_review_rows(project_id, step)
        if (step != "pronunciation" or state["status"] != "completed"
                or state["settings"].get("pilot_review_policy") != TRAIN_PILOT_POLICY
                or len(rows) != state["settings"].get("train_references")
                or any(clip.get("split") != "train" for clip in rows)
                or len({clip.get("voice_family_id") for clip in rows}) != len(rows)):
            return state, answer, rows
        try:
            validation = self._history_validation_samples(state)
            combined = rows + validation
            if (validation and len({clip["sample_id"] for clip in combined}) == len(combined)
                    and len({clip["sha256"] for clip in combined}) == len(combined)):
                return state, answer, ([{**clip, "review_group": "학습용"} for clip in rows]
                                       + [{**clip, "review_group": "공통 평가용"} for clip in validation])
        except (ValueError, KeyError, IndexError, OSError):
            pass  # Missing playback extras must not hide an intact review record.
        return state, answer, rows

    def _completed_stage_views(self, state):
        """Saved final values stay separate from the active worker's progress."""
        views = {}
        def row(identifier, label, actual, target=None, unit="개"):
            return {"id": identifier, "label": label, "done": actual, "total": target, "unit": unit}
        def add(step, stage, rows, **extra):
            if self._history_result(state, stage) is not None:
                views[step] = {"completed": True, "state": "completed", "rows": rows, **extra}
        settings = state["settings"]
        downloaded = self._history_result(state, "data_download")
        if downloaded is not None:
            try:
                records = self._history_download_files(state, downloaded)
                known = records and all(r["state"] == "complete" and r["unit"] == "bytes" and r["done"] is not None for r in records)
                size = sum(r["done"] for r in records) if known else None
                add("downloads", "data_download", [], progress={"done": size, "total": size, "unit": "bytes",
                    "label": "자료 다운로드", "files": records}, quantity_scope="verified_material_including_reuse_not_network_traffic")
            except (ValueError, KeyError, OSError):
                add("downloads", "data_download", [], progress=None)
        references = self._history_result(state, "references") or {}
        outputs = references.get("outputs", [])
        add("voices", "references_review", [row("train", "학습용 목소리", outputs[0].get("generated") if outputs else None, settings.get("train_references")),
            row("validation", "공통 평가용 목소리", outputs[1].get("generated") if len(outputs) > 1 else None, settings.get("validation_references"))])
        positives = self._history_result(state, "positives") or {}
        outputs = positives.get("outputs", [])
        add("positive-generation", "positives", [row("train", "학습용 호출어 음성", outputs[0].get("technical_pass") if outputs else None, settings.get("originals")),
            row("validation", "공통 평가용 호출어 음성", outputs[1].get("technical_pass") if len(outputs) > 1 else None, settings.get("validation_originals"))])
        phrases = self._history_result(state, "hard_phrases") or {}
        add("phrases", "hard_phrases", [], phrases=phrases.get("phrases", state.get("inputs", {}).get("hard_phrases", [])))
        hard = self._history_result(state, "hard_generation") or {}
        add("hard-generation", "hard_generation", [row("hard", "유사어 음성", hard.get("technical_pass"), hard.get("target_originals"))])
        features = self._history_result(state, "features") or {}
        labels = {"positive": "호출어 음성", "generic_negative": "일반 비호출", "korean_negative": "한국어 비호출", "hard_negative": "유사어 음성"}
        add("features", "features", [row(key, labels.get(key, key), value.get("feature_rows"),
            features.get("positive_expected_rows") if key == "positive" else value.get("feature_rows"), "개 특징")
            for key, value in features.get("pools", {}).items()])
        training = self._history_result(state, "training") or {}
        add("training", "training", [row(str(i), f"모델 {i + 1}", member.get("updates"), settings.get("updates"), "회")
            for i, member in enumerate(training.get("members", []))])
        evaluation = self._history_result(state, "evaluation") or {}
        development = self._history_result(state, "development") or {}
        sessions = evaluation.get("report", {}).get("sessions")
        target = development.get("audio_files")
        if target is not None and development.get("negative_recordings") is not None:
            target += development["negative_recordings"]
        add("evaluation", "evaluation", [row("evaluation", "성능 평가 음원", sessions, target, "개")])
        prepost = settings.get("pilot_review_policy") == PREPOST_PILOT_POLICY
        if prepost:
            pilot = self._history_result(state, "pilot") or {}
            add("call-pilot-generation", "pilot", [row("pilot", "호출어 샘플", pilot.get("technical_pass"), pilot.get("target"))])
        review_stages = [("pronunciation", "positive_review" if prepost else "pilot_review"), ("hard-review", "hard_review")]
        if prepost:
            review_stages.insert(0, ("call-pilot-review", "pilot_review"))
        for step, stage in review_stages:
            if self._history_result(state, stage) is None:
                continue
            try:
                _, answer, audio_rows = self.history_playback_rows(state["id"], step)
                decisions = answer["decisions"]
                voice_labels = self._call_voice_labels(state, audio_rows) if step in ("call-pilot-review", "pronunciation") else [{} for _ in audio_rows]
                items = [{"id": audio["sample_id"], "text": audio.get("text", ""),
                    "group": audio.get("review_group") or audio.get("voice_family_id"),
                    **({"split": audio["split"]} if audio.get("split") in ("train", "validation") else {}),
                    **({"voice_number": audio["voice_number"]} if "voice_number" in audio else {}),
                    "decision": decisions.get(audio["sample_id"], {}).get("decision"),
                    "listened": decisions.get(audio["sample_id"], {}).get("listened") is True,
                    "saved_review": audio["sample_id"] in decisions,
                    **voice_label,
                    **({
                        **{key: decisions.get(audio["sample_id"], {})[key] for key in ("playback_started", "playback_completed")
                           if key in decisions.get(audio["sample_id"], {})}} if step == "call-pilot-review" else {}),
                    "audio": f"/history-stage/audio/{i}?project={quote(state['id'])}&step={step}"}
                    for i, (audio, voice_label) in enumerate(zip(audio_rows, voice_labels))]
                add(step, stage, [row("review", "발음 확인", len(decisions), len(decisions))],
                    review={"items": items, "saved": True, "saved_at": answer.get("saved_at"),
                            **({"autosave_policy": answer["autosave_policy"]} if answer.get("autosave_policy") else {})})
            except (ValueError, KeyError, OSError):
                add(step, stage, [], review={"items": [], "saved": False})
        return views

    def _download_quality(self, state, progress, saved_download):
        """Read the generic feature scan and its published completion metadata."""
        from .assets import GENERIC_SHA

        root = Path(state["project"]).parent.resolve()
        try:
            imported = (saved_download or {}).get("generic_feature_import")
            output = imported.get("output") if isinstance(imported, dict) and imported.get("imported") is True else None
            if output is None:
                config = self._history_read(state, state["project"])
                output = config["pool_features"]["generic_negative"]
            metadata_path = resolved(root, output) / "metadata.json"
            if metadata_path.is_relative_to(root):
                record = self._history_read(state, metadata_path)
                total = record.get("feature_rows") if isinstance(record, dict) else None
                if (type(total) is int and total > 0
                        and record.get("role") == "generic_negative" and record.get("split") == "train"
                        and record.get("feature_sha256") == GENERIC_SHA
                        and record.get("imported_precomputed") is True
                        and record.get("quality_review") == "accepted"
                        and record.get("scanned_rows") == total):
                    return {"state": "complete", "done": total, "total": total}
        except (KeyError, OSError, TypeError, ValueError):
            pass
        if progress.get("stage") == "data_download" and progress.get("phase") == "quality" and progress.get("unit") == "rows":
            done, total = progress.get("done"), progress.get("total")
            if type(done) is int and type(total) is int and total > 0 and 0 <= done <= total:
                return {"state": "checking", "done": done, "total": total}
        return None

    def _evaluation_checkpoint_progress(self, state, progress):
        """Prefer this live worker's durable count over its 100-session log."""
        job = state.get("job") or {}
        if progress.get("source") != "current_task_log" or progress.get("phase") != "scoring":
            return progress
        owner = self._worker_owner(job)
        pid, creation = owner.get("pid"), owner.get("creation_identity")
        if not pid or not creation or process_identity(pid) != creation:
            return progress
        locations = getattr(self, "_evaluation_progress_locations", None)
        if locations is None:
            locations = self._evaluation_progress_locations = {}
        key = job["task_id"]
        folder = locations.get(key)
        if folder is None:
            reports = Path(state["project"]).parent / "reports"
            if not reports.is_dir():
                return progress
            # A bounded directory listing, never a walk through WAVs or scores.
            for candidate in reports.iterdir():
                if not re.fullmatch(r"studio_evaluation(?:_attempt[0-9]+)?", candidate.name):
                    continue
                try:
                    lock = read_json(candidate / ".writer.lock")
                    if (lock.get("pid") == pid and _timestamp(lock.get("started_at")) is not None
                            and _timestamp(job.get("started_at")) is not None
                            and _timestamp(lock["started_at"]) >= _timestamp(job["started_at"])):
                        folder = locations[key] = candidate
                        break
                except (OSError, ValueError, TypeError):
                    continue
        if folder is None:
            return progress
        try:
            lock = read_json(folder / ".writer.lock")
            if lock.get("pid") != pid:
                return progress
            path = folder / "_evaluation_work/checkpoint.json"
            if path.stat().st_size > 4096:
                return progress
            checkpoint = read_json(path)
            count = checkpoint.get("committed_sessions")
            if (checkpoint.get("schema_version") != 1 or type(count) is not int
                    or not re.fullmatch(r"[0-9a-f]{64}", checkpoint.get("binding", ""))
                    or not progress["done"] < count <= progress["total"]):
                return progress
            return {**progress, "done": count, "source": "current_task_checkpoint",
                    "phase": "finalizing" if count == progress["total"] else "scoring"}
        except (OSError, ValueError, TypeError, KeyError):
            return progress

    def _read_optional_progress(self, path, scope, view, *, max_bytes=None):
        return read_optional_progress(path, scope, view, self._progress_snapshots,
                                      read_json=read_json, max_bytes=max_bytes)

    def _owned_task_progress(self, state, view):
        """Read small, current-worker telemetry without inspecting its outputs.

        Unlike durable result receipts this record is only a display hint. A
        missing, stale or malformed record must never advance a workflow.
        """
        job = state.get("job") or {}
        if not job.get("directory") or not job.get("request_sha256"):
            return {}
        directory = Path(job["directory"]).resolve()
        expected = Path(state["project"]).parent.resolve() / ".studio/jobs" / job["task_id"]
        if directory != expected:
            return {}
        path = directory / "progress.json"
        try:
            scope = (job.get("stage"), job.get("task_id"))
            record = self._read_optional_progress(path, scope, view, max_bytes=32768)
            if (record.get("kind") != "studio_task_progress_v1"
                    or record.get("task_id") != job.get("task_id")
                    or record.get("request_sha256") != job["request_sha256"]
                    or record.get("stage") != job.get("stage")):
                return {}
            owner = self._worker_owner(job)
            if (not owner.get("pid") or not owner.get("creation_identity")
                    or record.get("pid") != owner["pid"]
                    or record.get("creation_identity") != owner["creation_identity"]
                    or process_identity(owner["pid"]) != owner["creation_identity"]):
                return {}
            started, updated = _timestamp(job.get("started_at")), _timestamp(record.get("updated_at"))
            if updated is None or started is not None and updated < started:
                return {}
            return record
        except (OSError, TypeError, ValueError):
            return {}

    @staticmethod
    def _archive_job_progress(state, job, filename, kind):
        """Read display-only telemetry bound to the current download request."""
        task = job.get("task_id")
        if job.get("stage") != "data_download" or not isinstance(task, str) or not re.fullmatch(r"[0-9a-f]{32}", task):
            return None
        directory = Path(state["project"]).parent.resolve() / ".studio/jobs" / task
        path = directory / filename
        try:
            if path.stat().st_size > 4096:
                return None
            record = read_json(path)
            if (not isinstance(record, dict) or record.get("kind") != kind
                    or record.get("task_id") != task or not job.get("request_sha256")
                    or record.get("request_sha256") != job["request_sha256"]):
                return None
            return record
        except (OSError, TypeError, ValueError):
            return None

    def _archive_batch_progress(self, state, job):
        record = self._archive_job_progress(state, job, "archive_batch_progress.json", "studio_archive_batch_progress_v1") or {}
        updated = _timestamp(record.get("updated_at"))
        if updated is None or not -2 <= time.time() - updated <= 12:
            return None
        fields = {key: record.get(key) for key in ("completed", "total", "done_bytes", "total_bytes")}
        if (not all(type(value) is int for value in fields.values())
                or not 0 <= fields["completed"] <= fields["total"] <= 10000 or fields["total"] == 0
                or not 0 <= fields["done_bytes"] <= fields["total_bytes"] or fields["total_bytes"] == 0):
            return None
        return fields

    def _archive_prep_progress(self, state, job):
        record = self._archive_job_progress(state, job, "archive_prep_progress.json", "studio_archive_prep_progress_v1") or {}
        pid, identity_value = record.get("controller"), record.get("controller_identity")
        status = record.get("status")
        if (status not in ("checking_archive", "extracting", "checking_extracted", "converting", "checking_audio")
                or type(pid) is not int or pid < 1 or not isinstance(identity_value, str)
                or not identity_value or process_identity(pid) != identity_value):
            return None
        return "preparing_ahead" if status == "checking_archive" else status

    def _progress_eta(self, state, job, progress):
        return estimate_progress_eta(state, job, progress, self._rates)

    def _describe_training_progress(self, state, job, view, owned_progress, progress_scope, read_progress):
        preparation = {}
        if owned_progress.get("phase") in _TRAINING_PREPARATION_PHASES:
            preparation = owned_progress
        elif not owned_progress:
            # Older workers wrote preparation hints using the same path.
            previous = self._read_optional_progress(Path(job["directory"]) / "progress.json",
                                                    progress_scope, view, max_bytes=32768)
            if (previous.get("kind") == "training_preparation_v1"
                    and previous.get("task_id") == job["task_id"]
                    and previous.get("phase") in _LEGACY_TRAINING_PREPARATION_PHASES):
                preparation = previous
        if preparation:
            view["training_preparation"] = view["progress"] = preparation
        else:
            members = Path(state["project"]).parent / "runs" / "studio_run"
            updates = state["settings"]["updates"]
            done = 0
            for path in members.glob("member*/progress.json"):
                record = read_progress(path)
                count = record.get("completed_updates", record.get("update", 0))
                if type(count) is int and 0 <= count <= updates:
                    done += count
            view["progress"] = {"done": done, "total": updates * 3, "unit": "학습 업데이트",
                                "label": "모델 3개 누적 학습량"}
            if owned_progress.get("phase") == "training" and "worker_rate" in owned_progress:
                view["progress"].update(phase="training", worker_rate=owned_progress["worker_rate"])

    def _describe_generation_progress(self, state, job, view, owned_progress):
        root = Path(state["project"]).parent
        folder = root / "data"
        pilot_targets = None
        initial_preparation = None
        if job["stage"] == "references" and self._reference_preparation_required(state):
            initial_preparation = view.get("reference_preparation") or self._reference_preparation_view(state)
            paths = []
            total = sum(row["total"] for row in initial_preparation["rows"])
        elif job["stage"] == "references":
            paths = [folder / "references" / split / "references.jsonl" for split in ("train", "validation")]
            total = state["settings"]["train_references"] + state["settings"]["validation_references"]
        elif (job["stage"] in ("pilot", "positives")
              and state["settings"].get("pilot_review_policy") == PREPOST_PILOT_POLICY):
            paths, total = self._call_generation_progress(state, folder, job["stage"])
        elif job["stage"] == "pilot":
            policy = state["settings"].get("pilot_review_policy")
            splits = ("train", "validation") if policy == COMBINED_PILOT_POLICY else ("train",)
            paths = [folder / "pilot" / split / "candidates.jsonl" for split in splits]
            if policy in (TRAIN_PILOT_POLICY, COMBINED_PILOT_POLICY):
                pilot_targets = [state["settings"][f"{split}_references"] for split in splits]
            total = sum(pilot_targets) if pilot_targets else 24
        elif job["stage"] in ("hard_pilot", "hard_generation"):
            journal, total = self._hard_generation_progress(state, folder, job["stage"])
            paths = [journal]
        else:
            bank = "pilot" if state["settings"].get("pilot_review_policy") == POSTGEN_PILOT_POLICY else "generated"
            paths = [folder / bank / split / "candidates.jsonl" for split in ("train", "validation")]
            total = state["settings"]["originals"] + state["settings"]["validation_originals"]
        counters = [self._journal_counts(p) if p is not None else {"passed": 0, "attempts": 0} for p in paths]
        done = sum(c["passed"] for c in counters)
        if job["stage"] == "pilot" and state["settings"].get("pilot_review_policy") == PREPOST_PILOT_POLICY:
            done = len(set().union(*(c.get("passed_families", ()) for c in counters)))
        if pilot_targets:
            done = sum(min(target, len(counter.get("passed_families", ())))
                       for target, counter in zip(pilot_targets, counters))
        labels = {"references": "기준 목소리 생성 완료", "pilot": "사전 검수용 호출어 생성 완료",
                  "positives": "호출어 생성 완료", "hard_pilot": "발음 확인용 유사어 생성 완료",
                  "hard_generation": "유사어 음성 생성 완료"}
        view["progress"] = {"done": done, "total": total, "unit": "개", "label": labels[job["stage"]]}
        view["counts"] = {"tts_generated": sum(c["attempts"] for c in counters), "technical_passed": done}
        if initial_preparation is not None:
            done = sum(row["done"] for row in initial_preparation["rows"])
            view["progress"].update(done=done, phase="reference_candidates_generation",
                rate_done=initial_preparation["generated_candidates"])
            # Generated/reused candidates are not a count of TTS attempts.
            view["counts"] = {"technical_passed": done}
        if owned_progress:
            for field in ("phase", "eta_eligible", "activity", "worker_rate", "phase_started_at"):
                if field in owned_progress:
                    view["progress"][field] = owned_progress[field]
            if owned_progress.get("eta_eligible") is False:
                view["progress"]["activity"] = {"phase": owned_progress.get("phase"),
                    "label": owned_progress.get("label", "음성 생성 준비 중")}
        if job["stage"] == "positives":
            view["next_action"] = (f"학습용 {counters[0]['passed']:,} / {state['settings']['originals']:,}개 · "
                                   f"공통 평가용 {counters[1]['passed']:,} / {state['settings']['validation_originals']:,}개")

    def _describe_evaluation_progress(self, state, job, view, owned_progress, material_progress, read_progress):
        view["progress"] = self._evaluation_checkpoint_progress(state, _evaluation_log_progress(job))
        view["progress_note"] = "음원 수 기준이며, 긴 비호출 음원은 더 오래 걸립니다."
        view["eta_seconds"] = None
        phase = view["progress"]["phase"]
        if phase == "validation" and owned_progress.get("phase") == "evaluation_environment":
            view["progress"] = owned_progress
            view["progress_note"] = ""
            view["next_action"] = "선택한 GPU 평가 환경을 준비합니다."
        elif phase == "validation" and owned_progress.get("phase") == "evaluation_gpu_probe":
            view["progress"] = owned_progress
            view["progress_note"] = ""
            view["next_action"] = "GPU에서 평가 모델을 시험 실행하고 있습니다."
        elif phase == "validation":
            view["next_action"] = "평가 음원의 무결성과 형식을 확인하고 있습니다."
        elif phase == "finalizing":
            view["next_action"] = "채점을 마쳤으며 결과를 정리하고 있습니다."
        if material_progress.exists():
            record = read_progress(material_progress)
            if (record and record.get("stage") == "evaluation" and record.get("phase") == "runtime_recommendation"
                    and record.get("updated_at", "") >= job.get("started_at", "")
                    and record.get("task_id", job["task_id"]) == job["task_id"]):
                view["progress"] = record
                view["progress_note"] = "저장된 점수로 모델별 감지 기준과 연속 감지 수를 비교합니다."
                view["next_action"] = "채점을 마쳤으며 모델별 추천 감지 설정을 찾고 있습니다."
        if (owned_progress.get("phase") == "scoring_activity"
                and view["progress"].get("phase") == "scoring"
                and isinstance(owned_progress.get("activity"), dict)):
            view["progress"]["activity"] = owned_progress["activity"]

    def _describe_progress(self, state, stage, job, view):
        progress_scope = (stage["id"], job.get("task_id") or (state.get("last_job") or {}).get("task_id"))

        def read_progress(path):
            return self._read_optional_progress(path, progress_scope, view)

        material_progress = Path(state["project"]).parent / ".studio" / "progress.json"
        download_record = {}
        if "data_download" in (stage["id"], job.get("stage")):
            previous_scope, previous = self._progress_snapshots.get(material_progress, (None, {}))
            download_record = read_progress(material_progress)
            started = _timestamp(job.get("started_at")) if job.get("stage") == "data_download" else None

            def from_download_attempt(record):
                updated = _timestamp(record.get("updated_at"))
                return (record.get("stage") == "data_download" and (started is None or updated is not None and updated >= started)
                        and record.get("task_id") in (None, progress_scope[1]))

            def has_download_files(record):
                return from_download_attempt(record) and isinstance(record.get("files"), list) and bool(record["files"])

            if not has_download_files(download_record) and previous_scope == progress_scope and has_download_files(previous):
                # Keep the current attempt's rows when a poll lands on a phase-only update.
                self._progress_snapshots[material_progress] = progress_scope, previous
                if from_download_attempt(download_record):
                    download_record = {**download_record, "files": previous["files"]}
                else:
                    download_record = previous
            elif not from_download_attempt(download_record):
                download_record = {}
        owned_progress = self._owned_task_progress(state, view) if job else {}
        if state.get("status") != "running":
            self._rates.pop(state["id"], None)
        if job:
            view["current_stage_elapsed_seconds"] = round(_elapsed(job.get("started_at")), 1)
            view["process_alive"] = self._job_alive(job)
            progress = Path(state["project"]).parent / ".studio" / "task_progress.json"
            if progress.exists():
                record = read_progress(progress)
                if record.get("task_id") == job["task_id"]:
                    view["progress"] = record
                    view["eta_seconds"] = record.get("eta_seconds")
            if owned_progress and job["stage"] != "evaluation":
                current_download = (job["stage"] == "data_download"
                    and download_record.get("stage") == "data_download"
                    and download_record.get("updated_at", "") >= job["started_at"])
                # The scoped file is intentionally small. File rows and the
                # current hash event remain in the material producer's record.
                view["progress"] = {**download_record, **owned_progress} if current_download else owned_progress
                view["eta_seconds"] = None
            if (job["stage"] == "data_download" and download_record.get("stage") == "data_download"
                    and download_record.get("updated_at", "") >= job["started_at"]
                    and not owned_progress):
                view["progress"] = download_record
                view["eta_seconds"] = download_record.get("eta_seconds")
            if job["stage"] == "training":
                self._describe_training_progress(state, job, view, owned_progress, progress_scope, read_progress)
            if job["stage"] in ("references", "pilot", "positives", "hard_pilot", "hard_generation"):
                self._describe_generation_progress(state, job, view, owned_progress)
            if job["stage"] == "features" and not owned_progress:
                matches = re.findall(r"(positive|korean_negative|hard_negative|generic_negative) R\d+: (\d+)/(\d+)", _job_log_tail(job))
                if matches:
                    role, done, total = matches[-1]
                    view["progress"] = {"done": int(done), "total": int(total), "unit": "개 특징", "label": role}
            if job["stage"] == "evaluation":
                self._describe_evaluation_progress(state, job, view, owned_progress, material_progress, read_progress)
            current = view["progress"]
            phase_started_at = current.get("phase_started_at")
            if type(phase_started_at) in (int, float) and math.isfinite(phase_started_at):
                # A UI-only elapsed clock, independent of the worker's rate.
                current = view["progress"] = {**current, "phase_elapsed_seconds": max(0, time.time() - phase_started_at)}
            if job["stage"] != "evaluation":
                estimate = self._progress_eta(state, job, current)
                if view["eta_seconds"] is None:
                    view["eta_seconds"] = estimate
        stage_result = state.get("results", {}).get(stage["id"], {})
        generation_held = state["status"] == "waiting_input" and stage_result.get("input_kind") == "generation_policy"
        if not job and (state["status"] == "paused" or generation_held) and stage["id"] in ("hard_pilot", "hard_generation"):
            journal, total = self._hard_generation_progress(state, Path(state["project"]).parent / "data", stage["id"])
            counts = self._journal_counts(journal)
            view["progress"] = {"done": counts["passed"], "total": total, "unit": "개",
                                "label": "발음 확인용 유사어 생성 완료" if stage["id"] == "hard_pilot" else "유사어 음성 생성 완료"}
            view["counts"] = {"tts_generated": counts["attempts"], "technical_passed": counts["passed"]}
        repair_progress = self._postgeneration_repair_view(state)
        if repair_progress is not None:
            view["postgeneration_repair"] = repair_progress
            if stage["id"] == "positive_review" and state["status"] != "waiting_review":
                view["progress"] = {key: repair_progress.get(key) for key in ("done", "total", "unit", "label", "phase")}
                view["eta_seconds"] = None
        return owned_progress, download_record

    def describe(self, state):
        index, plan = state["index"], state["plan"]
        stage = plan[index] if index < len(plan) else {"id": "completed", "label": "완료"}
        view = {key: state.get(key) for key in ("id", "wakeword", "preset", "status", "error", "next_action", "created_at")}
        view["hard_phrases_skipped"] = state["settings"].get("omit_hard_audio") is True
        dependency_backend = state.get("inputs", {}).get("dependency_backend")
        view["dependency_backend"] = dependency_backend
        view["dependency_setup_selected"] = state.get("dependency_setup_selected") is True
        view["dependency_backend_editable"] = self._dependency_selection_available(state)
        view["dependency_install_pending"] = (view["dependency_setup_selected"] and stage["id"] == "frontend"
                                              and state["status"] == "paused" and state.get("input_submitted") is True)
        if stage["id"] == "evaluation":
            evaluation_backend = _studio_evaluation_backend(state["settings"], state.get("inputs", {}))
            view["evaluation_backend"] = "cuda" if evaluation_backend == "auto" else evaluation_backend
            view["evaluation_retry_pending"] = state.get("evaluation_retry_pending") is True and view["status"] == "paused"
        frontend_evaluation_backend = _studio_evaluation_backend(state["settings"], {"dependency_backend": dependency_backend})
        if dependency_backend in ("cpu", "cu128"):
            packages, evaluation_runtime = _dependency_package_requirements()
            view["dependency_packages"] = packages[dependency_backend]
            view["dependency_download_bytes"] = _dependency_download_bytes(view["dependency_packages"])
            if dependency_backend == "cu128" or frontend_evaluation_backend in ("auto", "cuda"):
                view["evaluation_runtime_packages"] = evaluation_runtime
        if isinstance(state.get("download_checkpoint"), dict):
            view["download_checkpoint"] = {key: state["download_checkpoint"].get(key) for key in ("policy", "state")}
        if isinstance(state.get("navigation_checkpoint"), dict):
            view["navigation_checkpoint"] = {key: state["navigation_checkpoint"].get(key) for key in ("policy", "step", "state")}
        timing = self._timing(state)
        view.update(directory=str(Path(state["project"]).parent), stage=stage, stage_id=stage["id"],
                    settings={key: state["settings"][key] for key in (
                        "originals", "rounds", "updates", "generic_hours", "korean_hours", "call_duration_s",
                        "train_references", "validation_references", "validation_originals",
                        "hard_originals", "hard_samples_per_phrase", "hard_review_policy", "pilot_review_policy", "noise_material_policy", "reference_selection_policy", "reference_preparation_policy")
                        if key in state["settings"]},
                    reference_counts={"train": state["settings"]["train_references"],
                                      "validation": state["settings"]["validation_references"]},
                    reference_design=self._voice_design(read_json(Path(state["project"]).parent / "voices.json"), state["settings"]),
                    evaluation_policy=state.get("settings", {}).get("evaluation_policy"),
                    evaluation_policy_sha256=identity(state["settings"]["evaluation_policy"]) if state.get("settings", {}).get("evaluation_policy") else None,
                    stages=[{**entry, "status": "completed" if i < index else state["status"] if i == index else "pending"}
                            for i, entry in enumerate(plan)],
                    stage_progress={"done": index, "total": len(plan), "unit": "완료 단계"},
                    progress={"done": index, "total": len(plan), "unit": "완료 단계"},
                    elapsed_seconds=timing["total_seconds"], timing=timing,
                    migration=self._migration_view(state), eta_seconds=None)
        if not view["migration"] and self._can_edit_hard_phrases(state):
            view["can_edit_hard_phrases"] = True
        preview_counts = {split: self._journal_counts(Path(state["project"]).parent / "data/references" / split / "references.jsonl")["passed"]
                          for split in ("train", "validation")}
        candidate_selection = state.get("reference_voice_review_policy") == "candidate_pool_v2"
        if candidate_selection:
            view["reference_preparation"] = self._reference_preparation_view(state)
        planned_candidates = state["settings"].get("reference_selection_policy") == "candidate_pool_v3"
        if sum(preview_counts.values()) or planned_candidates:
            view["reference_preview"] = {"url": f"/reference-preview/?project={state['id']}",
                                         "count": sum(preview_counts.values()), **preview_counts,
                                         "candidate_selection": candidate_selection,
                                         "planned_count": (state["settings"]["train_references"] + state["settings"]["validation_references"]),
                                         "review_required": self._reference_review_required(state),
                                         "review_complete": bool(state.get("inputs", {}).get("reference_voice_review"))}
        hard_result = state.get("results", {}).get("hard_generation", {})
        hard_result = hard_result.get("result", hard_result)
        if hard_result.get("full_target_reached") and hard_result.get("review"):
            view["hard_preview"] = {"url": f"/hard-preview/?project={state['id']}",
                                    "count": hard_result.get("technical_pass", hard_result.get("target_originals"))}
        positive_result = self._history_result(state, "positives") or {}
        outputs = positive_result.get("outputs", [])
        if len(outputs) == 2 and all(row.get("full_target_reached") is True for row in outputs):
            view["positive_preview"] = {"url": f"/positive-preview/?project={quote(state['id'])}",
                                        "count": sum(row["technical_pass"] for row in outputs)}
        job = state.get("job") or {}
        owned_progress, download_record = self._describe_progress(state, stage, job, view)
        reviews = self.review_descriptors(state)
        material_results = state.get("results", {})
        downloaded = material_results.get("data_download", {})
        downloaded = downloaded.get("result", downloaded)
        connected = material_results.get("data_connect", {})
        connected = connected.get("result", connected)
        if state.get("settings", {}).get("material_acquisition_policy") in ("automatic_v1", "automatic_v2", "automatic_v3"):
            candidate = downloaded.get("candidate_unique_hours")
            admitted = connected.get("admitted_unique_hours")
            nominal = connected.get("generic_publisher_nominal_hours")
            if nominal is None:
                nominal = downloaded.get("generic_feature_import", {}).get("publisher_declared_hours")
            view["training_materials"] = {
                "targets": {"generic_negative": state["settings"]["generic_hours"],
                            "korean_negative": state["settings"]["korean_hours"]},
                "candidate": candidate, "admitted": admitted,
                "generic_publisher_nominal_hours": nominal}
            canonical_storage = downloaded.get("automatic_source_preparation", {})
            if canonical_storage.get("storage_policy") == "canonical_flac_only_v1":
                view["training_materials"]["storage"] = {key: canonical_storage.get(key)
                    for key in ("storage_policy", "canonical_storage_bytes", "source_storage_bytes",
                                "retired_original_bytes", "acquired_original_peak_bytes")}
        candidate_coverage = downloaded.get("evaluation_material_coverage")
        admitted_coverage = connected.get("evaluation_material_coverage")
        if candidate_coverage or admitted_coverage:
            view["evaluation_materials"] = {"candidate": candidate_coverage, "admitted": admitted_coverage,
                "scope": "원본 고유 시간 · 다운로드/기술 검사와 대표 검수 승인은 별도 · 실제 채점 시간은 결과에서 확인"}
            if (state.get("settings", {}).get("evaluation_policy") or {}).get("id") in ("common_development_v4", "common_development_v5"):
                def duration_view(coverage, budget):
                    if not coverage:
                        return None
                    budget = budget or {}
                    eligible = budget.get("eligible_hours")
                    if eligible is None and budget.get("eligible_seconds") is not None:
                        eligible = budget["eligible_seconds"] / 3600
                    return {"core_hours": (coverage.get("core_coverage") or {}).get("actual_total_hours"),
                            "initialization_margin_hours": coverage.get("initialization_margin_hours"),
                            "eligible_hours": eligible}
                view["evaluation_materials"]["duration"] = {
                    "candidate": duration_view(candidate_coverage, downloaded.get("negative_duration_budget")),
                    "admitted": duration_view(admitted_coverage, connected.get("negative_duration_budget"))}
        if reviews:
            r = reviews[0]
            call_phase = self._call_review_phase(state, r)
            revision = f"&rev={r['queue_sha256']}" if call_phase else ""
            view["review"] = {"queue_id": r["id"], "title": r.get("title", "음원 확인"),
                              "queue_sha256": r["queue_sha256"],
                              "description": r.get("description", "정상 음원은 보존하고 문제가 있는 항목만 표시하세요."),
                              "remaining_queues": len(reviews),
                              "url": f"/review/?project={state['id']}&queue={quote(r['id'])}" + revision}
        if state["status"] == "waiting_input":
            result = state["results"].get(stage["id"], {})
            edit = state.get("hard_phrase_edit")
            view["input"] = ({"kind": "hard_phrases", "phrases": edit["phrases"], "suggestions": edit["phrases"],
                              "editing_paused_generation": True} if edit else result.get("input", {
                              "kind": result.get("input_kind", "diagnostic"),
                              "description": result.get("message", "자료 준비가 필요합니다."),
                              "suggestions": result.get("suggestions", [])}))
            input_kind = (view.get("input") or {}).get("kind")
            retry = (self._pilot_generation_retry(state) or self._hard_generation_retry(state)) if not view["migration"] else None
            if retry:
                view["input"] = {**view["input"], "retry_action": "retry_generation",
                                 **{key: retry[key] for key in ("accepted_count", "target_count", "failed_count")}}
            if input_kind == "dependency_setup":
                recommended = view["input"].get("recommended_backend", result.get("recommended_backend"))
                view["dependency_setup"] = _dependency_setup_options(recommended)
                description = "NVIDIA GPU 학습 도구를 준비한 뒤 다시 실행 환경을 확인합니다."
                view["input"] = {**view["input"], "recommended_backend": _STUDIO_GPU_BACKEND,
                                 "description": description}
                view["next_action"] = description
            if input_kind == "hard_phrases":
                per_phrase = state["settings"].get("hard_samples_per_phrase")
                view["next_action"] = "유사어 문구를 입력하거나 비워 둔 채 다음을 누르세요."
                view["input"] = {**view["input"], "title": "유사어 문구 선택",
                    "description": (f"문구마다 {per_phrase:,}개의 유사어 음성을 만듭니다." if per_phrase is not None else
                                    f"입력한 문구로 총 {state['settings']['hard_originals']:,}개의 유사어 음성을 만듭니다."),
                    "label": "유사어 문구",
                    "hint": "모두 비워 두면 유사어 없이 진행합니다. 문구는 공백 없이 한글 1~16자로 입력하세요.",
                    **({"samples_per_phrase": per_phrase, "voice_count": state["settings"]["train_references"]}
                       if per_phrase is not None else {})}
        final = state["results"].get("results", {})
        if state["status"] == "completed" or final.get("site"):
            result = state.get("results", {}).get("evaluation", {})
            report = result.get("result", result).get("report", {})
            assessment = result.get("result", result).get("common_evaluation_assessment")
            hours = [r.get("negative", {}).get("hours") for r in report.get("models", [])]
            hours = [value for value in hours if isinstance(value, (int, float))]
            observed = min(hours) if hours else None
            common = state.get("settings", {}).get("evaluation_policy") is not None
            scope = ("공통 개발 평가 결과입니다." if common else "기존 설정의 개발 평가 결과입니다.")
            scope += " 독립 최종 평가는 아직 완료하지 않았습니다."
            if observed is not None:
                scope += f" 비호출 실측 {observed:.2f}시간"
                minimum = (state.get("settings", {}).get("evaluation_policy") or {}).get("development_negative_target_hours", [20])[0]
                if observed < minimum:
                    scope += f" · 계획의 {minimum}시간 이상 장시간 오호출 검증은 미완료입니다."
                else:
                    scope += "."
            view["results"] = {"url": f"/results/{state['id']}/", "mic_url": f"/mic/{state['id']}/",
                               "scope": scope, "negative_hours": observed,
                               "common_evaluation_assessment": assessment,
                               "independent_Final_completed": False}
        view["completed_stage_views"] = self._completed_stage_views(state)
        completed_downloads = view["completed_stage_views"].get("downloads", {}).get("progress") or {}
        if stage["id"] in ("frontend", "data_download", "data_review", "data_connect") or "downloads" in view["completed_stage_views"]:
            frontend_complete = (self._history_result(state, "frontend") is not None
                                 or "downloads" in view["completed_stage_views"])
            frontend_progress = owned_progress if job.get("stage") == "frontend" else {}
            phase = frontend_progress.get("phase")
            evaluation_runtime = view.get("evaluation_runtime_packages")
            if evaluation_runtime is None and frontend_evaluation_backend in ("auto", "cuda"):
                _, evaluation_runtime = _dependency_package_requirements()
            setup_items = _download_setup_rows(dependency_backend, evaluation_runtime, phase,
                complete=frontend_complete,
                log=_job_log_tail(job) if phase in ("environment_install", "evaluation_environment") else "")
            view["download_setup_items"] = setup_items
            if frontend_progress:
                view["progress"] = {**view["progress"], "setup_items": setup_items}
        if stage["id"] in ("frontend", "data_download", "data_review", "data_connect"):
            view["download_files"] = completed_downloads.get("files") or self._live_download_files(
                state, download_record, running=job.get("stage") == "data_download" and view.get("process_alive", False))
            if stage["id"] == "data_download" and view.get("process_alive"):
                batch = self._archive_batch_progress(state, job)
                preparing = self._archive_prep_progress(state, job)
                if batch or preparing:
                    overrides = {"archive_batch": batch} if batch else {"archive_preparation_status": preparing}
                    view["download_files"] = [{**row, **overrides} if row["id"] == "automatic:yodas2" else row
                                              for row in view["download_files"]]
        download_files = view.get("download_files", completed_downloads.get("files", ()))
        if stage["id"] == "data_download" and download_files:
            view["download_prepared_groups"] = prepared_download_groups(
                Path(view["directory"]), state["wakeword"], download_files, view["evaluation_policy"], view["progress"],
                read_metadata=lambda path: self._history_read(state, path),
            )
        if any(row.get("id") == "base:generic" for row in download_files):
            quality = self._download_quality(state, view["progress"], self._history_result(state, "data_download"))
            if quality is not None:
                view["download_quality"] = quality
        return view

    def _call_generation_progress(self, state, folder, stage):
        rounds = state["inputs"].get("call_pilot_reviews", [])
        revision = identity(rounds)
        kind = "preflight" if stage == "pilot" else "production"
        journals = {}
        preflight_journals = []
        if stage == "pilot":
            from .pilot import preflight_quality_retry_rounds
            retry_rounds = preflight_quality_retry_rounds(state["inputs"])
        for contract in (folder / "call_pronunciation").glob("*/*/contract.json"):
            scope = self._history_read(state, contract, max_bytes=16 * 1024**2).get("staged_scope", {})
            if scope.get("kind") != kind or scope.get("revision") != revision or contract.parent.name not in ("train", "validation"):
                continue
            journal = contract.with_name("candidates.jsonl")
            if stage == "pilot":
                retry_round = scope.get("quality_retry_round", 0)
                if type(retry_round) is int and 0 <= retry_round <= retry_rounds:
                    preflight_journals.append(journal)
            else:
                journals[contract.parent.name] = journal
        settings = state["settings"]
        if stage == "positives":
            total = settings["originals"] + settings["validation_originals"]
        elif rounds:
            report = rounds[-1]["report"]
            reviewed = self._history_read(state, report["path"], sha256=report["sha256"])
            total = sum(answer["decision"] == "discard" for answer in reviewed["decisions"].values())
        else:
            total = settings["train_references"] + settings["validation_references"]
        return (preflight_journals if stage == "pilot" else [journals.get(split) for split in ("train", "validation")]), total

    def _hard_generation_progress(self, state, folder, stage):
        from .hard_tts import hard_phrase_scope
        from .studio_steps import hard_generation_budget
        inputs = state["inputs"]
        phrases = inputs.get("hard_phrases", [])
        output = hard_phrase_scope(folder / "generated", inputs.get("hard_phrase_revision"))
        if stage == "hard_pilot":
            return output / "hard_pilot/candidates.jsonl", len(phrases)
        approved = self._history_result(state, "hard_review") or {}
        total = approved.get("total") if state["settings"].get("hard_review_policy") == HARD_SAMPLE_REVIEW_POLICY else None
        if total is None:
            total = hard_generation_budget(state["settings"], phrases)["total"]
        return output / "hard/candidates.jsonl", total

    def _journal_counts(self, path):
        """Incremental line scanning; UI polling never re-reads the full pool."""
        if not path.exists():
            return {"attempts": 0, "passed": 0}
        record = self._journals.setdefault(str(path), {"offset": 0, "attempts": 0, "passed": 0, "passed_families": set()})
        if path.stat().st_size < record["offset"]:
            record.update(offset=0, attempts=0, passed=0, passed_families=set())
        with path.open("rb") as handle:
            handle.seek(record["offset"])
            while True:
                before = handle.tell()
                line = handle.readline()
                if not line or not line.endswith(b"\n"):
                    record["offset"] = before
                    break
                row = json.loads(line)
                record["attempts"] += 1
                if row.get("qc", {}).get("passed", row.get("technical_pass", True)):
                    record["passed"] += 1
                    if row.get("voice_family_id"):
                        record["passed_families"].add(row["voice_family_id"])
                record["offset"] = handle.tell()
        return record

    def _project_list_entry(self, project_id, filename):
        # The selector needs a label and folder without the workflow history.
        entry = {"id": project_id}
        try:
            project = _safe_root(filename)
            entry["directory"] = str(project.parent)
            config = read_json(project)
            if isinstance(config, dict) and isinstance(config.get("wakeword"), str):
                entry["wakeword"] = config["wakeword"]
        except (OSError, ValueError):
            pass  # A missing label must not hide the remaining projects.
        return entry

    def snapshot(self, *, studio_view=False, project_id=None):
        with self._lock:
            registry = self.registry["projects"]
            active = self.registry.get("active_project_id")
            if studio_view:
                if project_id not in registry:
                    project_id = active if active in registry else next(iter(registry), None)
                state = self._load(project_id) if project_id is not None else None
                detail = self.describe(state) if state is not None else None
                projects = [detail if key == project_id else self._project_list_entry(key, filename)
                            for key, filename in registry.items()]
                states = [state] if state is not None else []
            else:
                states = [self._load(key) for key in registry]
                projects = [self.describe(state) for state in states]
            system = {"free_bytes": shutil.disk_usage(self.workspace).free, "python": sys.version.split()[0]}
            for state in states:
                preflight = state["results"].get("frontend", {}).get("result", {}).get("check", {})
                if preflight:
                    system.update(preflight)
                    break
            view = {"workspace": str(self.workspace), "token": self.token, "projects": projects,
                    "active_project_id": active, "system": system}
            if studio_view:
                view["selected_project_id"] = project_id
            return view

    def log(self, project_id):
        state = self._load(project_id)
        job = state.get("job") or state.get("last_job") or {}
        return _job_log_tail(job) or "아직 실행 로그가 없습니다."

    @property
    def analysis(self):
        with self._lock:
            if not hasattr(self, "_analysis_service"):
                from .studio_analysis import StudioAnalysis
                self._analysis_service = StudioAnalysis(self)
            return self._analysis_service

    def runtime_recommendations(self, state, *, report_diagnostics=None):
        """Read the frozen recommendation, optionally with report-only diagnostics."""
        def result(key):
            row = state.get("results", {}).get(key, {})
            return row.get("result", row)
        bundle, evaluation = result("package").get("bundle"), result("evaluation").get("evaluation")
        if not bundle or not evaluation:
            return None
        root = Path(state["project"]).resolve().parent
        report = Path(evaluation) / "report.json"
        from .calibration import (LEGACY_SEARCH_POLICY, PREVIOUS_SEARCH_POLICY, SEARCH_POLICY, read_recommendation,
                                  recommendation_is_available, report_recommendation)
        prefix = "studio_runtime_recommendations_" + digest(report)[:16] + "_"
        for policy in (SEARCH_POLICY, PREVIOUS_SEARCH_POLICY, LEGACY_SEARCH_POLICY):
            directory = root / "reports" / (prefix + identity(policy)[:12])
            if (directory / "receipt.json").is_file():
                recommendation = read_recommendation(state["project"], bundle, evaluation, directory, verify_inputs=False)
                if report_diagnostics is not None:
                    if report_diagnostics:
                        with self._report_diagnostics_lock:
                            recommendation = report_recommendation(state["project"], bundle, evaluation, directory, recommendation)
                    else:
                        ready = report_recommendation(state["project"], bundle, evaluation, directory, recommendation, compute=False)
                        recommendation = ready if ready is not None else dict(recommendation, report_diagnostics_pending=True)
                # Project an archived choice into the current policy for display and microphone testing.
                recommendation["candidates"] = [
                    dict(row, recommendation_available=True, status="recommended_over_false_alarm_limit")
                    if row.get("recommendation_available") is False and recommendation_is_available(row) else row
                    for row in recommendation["candidates"]
                ]
                return recommendation
        return None

    def microphone(self, project_id):
        if project_id not in self._microphones:
            with self._lock:
                if project_id in self._microphones:
                    return self._microphones[project_id]
                state = self._load(project_id)
                if "package" not in state["results"]:
                    raise ValueError("모델 학습과 실행 묶음 준비 후 시험할 수 있습니다.")
                from .microphone import MicrophoneService
                from .runtime import WakeWordDetector
                package = state["results"]["package"]
                original_bundle = package.get("result", package)["bundle"]
                original = read_json(Path(original_bundle) / "manifest.json")
                labels = {Path(row["path"]).stem: f"모델 {index + 1}"
                          for index, row in enumerate(original["members"])}
                # The microphone is a comparison of all original models. Old
                # per-candidate selection artifacts remain separate records.
                recommendation = self.runtime_recommendations(state)
                from .calibration import recommendation_is_available
                # Keep original settings when a recommendation is unavailable.
                runtimes = {row["id"]: {key: (row["runtime"] if recommendation_is_available(row)
                                              else row["original_runtime"])[key] for key in ("threshold", "consecutive_frames")}
                            for row in recommendation["candidates"]} if recommendation else None
                self._microphones[project_id] = MicrophoneService(WakeWordDetector(original_bundle), model_labels=labels,
                    runtime_recommendations=recommendation, recommended_runtimes=runtimes)
        return self._microphones[project_id]


def make_studio_server(manager, port=8793):
    resources = files("korean_openwakeword") / "resources"

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def log_message(self, *args):
            pass

        def guard(self, mutate=False, token=None):
            host = self.headers.get("Host", "")
            if host not in {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}:
                raise PermissionError("로컬 주소로 접속하세요.")
            origin = self.headers.get("Origin")
            if origin is not None and origin != "http://" + host:
                raise PermissionError("다른 사이트의 요청은 허용하지 않습니다.")
            if mutate and not hmac.compare_digest(self.headers.get("X-Koww-Token", ""), token or manager.token):
                raise PermissionError("화면을 새로고침하세요.")

        def respond(self, value, status=200, kind="application/json; charset=utf-8"):
            data = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "SAMEORIGIN")
            self.send_header("Permissions-Policy", "microphone=(self)")
            self.end_headers()
            self.wfile.write(data)

        def body(self, max_bytes=1000000, kind="application/json"):
            if self.headers.get("Transfer-Encoding"):
                raise ValueError("Chunked requests are not supported")
            length = int(self.headers.get("Content-Length", "-1"))
            if not 0 <= length <= max_bytes:
                raise ValueError("요청 크기가 올바르지 않습니다.")
            if self.headers.get("Content-Type", "").split(";")[0].strip() != kind:
                raise ValueError("요청 형식이 올바르지 않습니다.")
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError("요청을 모두 받지 못했습니다.")
            if kind != "application/json":
                return data
            value = json.loads(data)
            if not isinstance(value, dict):
                raise ValueError("JSON object is required")
            return value

        def do_GET(self):
            try:
                self.guard()
                url = urlsplit(self.path)
                path, query = unquote(url.path), parse_qs(url.query)
                if path == "/api/state":
                    if query.get("view") == ["studio"]:
                        return self.respond(manager.snapshot(studio_view=True, project_id=query.get("project", [None])[0]))
                    return self.respond(manager.snapshot())
                if path == "/api/recipes":
                    return self.respond(manager.recipes())
                if path in ("/", "/studio.js", "/studio.css", "/studio_story.js", "/studio_story.css", "/audio_listening.css", "/listening_player.js",
                            "/studio_background_grain.svg", "/studio_background_atmosphere.svg",
                            "/desktop_layout.css", "/desktop_layout.js"):
                    name = "studio.html" if path == "/" else path[1:]
                    kind = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
                            ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}[Path(name).suffix]
                    return self.respond((resources / name).read_bytes(), kind=kind)
                if path.startswith("/api/projects/") and path.endswith("/log"):
                    return self.respond({"log": manager.log(path.split("/")[3])})
                if path.startswith("/history-stage/audio/"):
                    state, _, rows = manager.history_playback_rows(query["project"][0], query["step"][0])
                    index = int(path.rsplit("/", 1)[1])
                    if not 0 <= index < len(rows):
                        raise ValueError("잘못된 저장 음원 번호입니다.")
                    root = Path(state["project"]).parent.resolve()
                    audio = resolved(root, rows[index]["path"])
                    if not audio.is_relative_to(root) or digest(audio) != rows[index]["sha256"]:
                        raise ValueError("저장된 확인 음원이 없거나 변경되었습니다.")
                    try:
                        return self.send_file(audio)
                    except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
                        # Changing story pages cancels the browser's old audio
                        # request. Its closed socket cannot receive an error.
                        return
                if path.startswith("/hard-preview/"):
                    project_id = query["project"][0]
                    state, rows = manager.hard_preview_rows(project_id)
                    base = f"?project={quote(project_id)}"
                    if path == "/hard-preview/":
                        return self.respond((resources / "reference_preview.html").read_bytes(), kind="text/html; charset=utf-8")
                    if path == "/hard-preview/queue":
                        return self.respond({"kind": "hard", "count": len(rows), "items": [{
                            "id": row["sample_id"], "text": row["text"], "voice_family_id": row["voice_family_id"],
                            "group": row["text"] + " · " + row["voice_family_id"],
                            "audio": f"/hard-preview/audio/{i}" + base} for i, row in enumerate(rows)]})
                    if path.startswith("/hard-preview/audio/"):
                        index = int(path.rsplit("/", 1)[1])
                        if not 0 <= index < len(rows):
                            raise ValueError("잘못된 유사어 음원 번호입니다.")
                        from .common import bound_file
                        audio = bound_file(Path(state["project"]).parent, rows[index])
                        return self.send_file(audio)
                if path.startswith("/positive-preview/"):
                    project_id = query["project"][0]
                    base = f"?project={quote(project_id)}"
                    if path == "/positive-preview/":
                        return self.respond((resources / "reference_preview.html").read_bytes(), kind="text/html; charset=utf-8")
                    if path == "/positive-preview/queue":
                        if query.get("view") == ["playlist"]:
                            state, rows, total = manager.positive_preview_rows(project_id, 0, None)
                            labels = manager._call_voice_labels(state, [row for _, _, row in rows])
                            groups, voice_groups = {}, {}
                            for (index, number, row), label in zip(rows, labels):
                                category = (row["split"], label["gender"], label["age_group"])
                                family_id = row.get("voice_family_id")
                                family = family_id if isinstance(family_id, str) and family_id else label.get("voice_number")
                                voices = voice_groups.setdefault(category, {})
                                voice_group = voices.setdefault(family, len(voices) + 1) if family is not None else None
                                groups.setdefault((*category, voice_group), []).append([index, number, label.get("voice_number")])
                            return self.respond({"kind": "positive", "count": total, "text": state["wakeword"], "groups": [
                                {"split": split, "gender": gender, "age_group": age, "voice_group": voice_group, "clips": clips}
                                for (split, gender, age, voice_group), clips in groups.items()]})
                        start = int(query.get("start", ["0"])[0])
                        state, rows, total = manager.positive_preview_rows(project_id, start, 100)
                        labels = manager._call_voice_labels(state, [row for _, _, row in rows], numbers=[number for _, number, _ in rows])
                        return self.respond({"kind": "positive", "count": total, "start": start, "items": [{
                            "id": row["sample_id"], "text": row["text"], "number": number,
                            "group": "학습용" if row["split"] == "train" else "공통 평가용",
                            **label,
                            "audio": f"/positive-preview/audio/{index}" + base} for (index, number, row), label in zip(rows, labels)]})
                    if path.startswith("/positive-preview/audio/"):
                        index = int(path.rsplit("/", 1)[1])
                        state, rows, _ = manager.positive_preview_rows(project_id, index, 1)
                        from .common import bound_file
                        return self.send_file(bound_file(Path(state["project"]).parent, rows[0][2]))
                if path.startswith("/reference-preview/"):
                    project_id = query["project"][0]
                    base = f"?project={quote(project_id)}"
                    if path == "/reference-preview/":
                        manager._load(project_id)
                        html = (resources / "reference_preview.html").read_text(encoding="utf-8")
                        html = render_page_config(html, {"save_url": "/reference-preview/save" + base, "token": manager.token})
                        return self.respond(html.encode(), kind="text/html; charset=utf-8")
                    if path == "/reference-preview/queue":
                        return self.respond(manager.reference_preview_queue(project_id, batch_id=query.get("batch", [None])[0]))
                    if path.startswith("/reference-preview/candidate-audio/"):
                        candidate_id = path.rsplit("/", 1)[1]
                        return self.send_file(manager.reference_candidate_audio(project_id, candidate_id, query.get("rev", [None])[0]))
                    if path.startswith("/reference-preview/audio/"):
                        index = int(path.rsplit("/", 1)[1])
                        return self.send_file(manager.reference_preview_audio(project_id, index, query.get("rev", [None])[0]))
                if path.startswith("/review/"):
                    project_id, queue_id = query["project"][0], query["queue"][0]
                    state, review, rows = manager.review_queue(project_id, queue_id)
                    base = f"?project={project_id}&queue={quote(queue_id)}"
                    call_phase = manager._call_review_phase(state, review)
                    if call_phase:
                        revision = review["queue_sha256"]
                        if query.get("rev") != [revision]:
                            raise ValueError("검수할 음원이 바뀌었습니다. 화면을 새로고침하세요.")
                        base += f"&rev={revision}"
                    if path == "/review/":
                        html = (resources / "review.html").read_text(encoding="utf-8")
                        html = render_page_config(html, {"queue_url": "/review/queue" + base,
                            "save_url": "/review/save" + base, "token": manager.token,
                            "saved_message": "저장 완료 · 다음 단계를 준비합니다."})
                        return self.respond(html.encode(), kind="text/html; charset=utf-8")
                    if path == "/review/queue":
                        purpose = "합성 목소리가 자연스럽고 서로 다른지 확인하세요." if review["kind"] == "references" else f"'{state['wakeword']}'만 명확하게 들리고 다른 말이 없는지 확인하세요."
                        if review["kind"] == "content":
                            purpose = "안내한 종류의 소리가 정상인지 확인하세요. 호출어 자체가 들리거나 깨진 음원은 폐기하세요."
                        payload = {"purpose": review.get("description", purpose), "wakeword": state["wakeword"],
                                   "queue_sha256": digest(review["queue"]),
                                   "items": [{"id": r["sample_id"], "text": r.get("text", r.get("category", "배경음")),
                                              "group": r.get("review_group"), "instruction": r.get("review_instruction"),
                                              **({"voice_number": r["voice_number"]} if "voice_number" in r else {}),
                                              "audio": f"/review/audio/{i}" + base} for i, r in enumerate(rows)]}
                        if review["kind"] in ("pilot", "positive") or review.get("synthetic_review_policy") or review["id"] == "hard":
                            payload["review_kind"] = "call" if review["kind"] in ("pilot", "positive") else "similar"
                            for item, row in zip(payload["items"], rows):
                                if row.get("split") in ("train", "validation"):
                                    item["split"] = row["split"]
                        if call_phase:
                            payload.update(review_phase=call_phase, require_listened_discard=True)
                            ending_totals = Counter(row["voice_family_id"] for row in rows if row.get("ending_check_required") is True)
                            ending_seen = Counter()
                            for item, label, row in zip(payload["items"], manager._call_voice_labels(state, rows), rows):
                                item.update(label)
                                if row.get("ending_check_required") is True:
                                    family = row["voice_family_id"]
                                    ending_seen[family] += 1
                                    item.update(ending_check_required=True, ending_check_index=ending_seen[family],
                                                ending_check_total=ending_totals[family])
                        if call_phase == "post" and state.get("inputs", {}).get("postgeneration_repair_rounds"):
                            payload.update(manager._postgeneration_review_display(state, review, rows))
                            for item, row in zip(payload["items"], rows):
                                item["audio_sha256"] = row["sha256"]
                        if call_phase == "pre":
                            draft = manager.preflight_draft(project_id, queue_id)
                            payload.update({key: value for key, value in draft.items() if key != "state"})
                            payload["require_listened_discard"] = False
                            for item, row in zip(payload["items"], rows):
                                item.update(audio_sha256=row["sha256"])
                        if review.get("pool_manifest"):
                            if review.get("evaluation_only") is True:
                                payload.update(policy_review=True, evaluation_only=True,
                                    intended_use="held_out_development_noise", pools=[],
                                    policy_text="이 자료를 학습에는 사용하지 않고, 학습과 분리한 소음 평가에만 사용하는 데 동의합니다.")
                            elif review.get("synthetic_review_policy") == HARD_SAMPLE_REVIEW_POLICY:
                                payload.update(policy_review=True, require_listened_discard=True,
                                    policy_text="정상으로 판정한 문구의 전체 음원을 생성하고, 자동 검사를 통과한 음원을 학습에 사용하는 데 동의합니다.")
                            elif review.get("synthetic_review_policy") == "one_per_phrase_v1":
                                payload.update(policy_review=True,
                                    policy_text="문구별 대표 음원을 듣고, 보존한 문구의 나머지 자동 검사 통과 음원도 학습에 사용하는 데 동의합니다. 폐기한 문구의 음원은 제외합니다.")
                            else:
                                payload.update(policy_review=True, policy_text="대표 음원 청취와 출처·기술 검사에 근거해 이 자료 묶음을 학습에 사용하는 데 동의합니다. 모든 원본을 들었다는 뜻은 아닙니다.")
                        return self.respond(payload)
                    if path.startswith("/review/audio/"):
                        index = int(path.rsplit("/", 1)[1])
                        if not 0 <= index < len(rows):
                            raise ValueError("잘못된 음원 번호입니다.")
                        audio = resolved(Path(state["project"]).parent, rows[index]["path"])
                        if digest(audio) != rows[index]["sha256"]:
                            raise ValueError("검수 음원이 변경되었습니다.")
                        return self.send_file(audio)
                if path.startswith("/results/"):
                    parts = path.split("/", 3)
                    state = manager._load(parts[2])
                    completed = state["results"].get("results", {})
                    site_path = completed.get("result", completed).get("site")
                    if not site_path:
                        raise ValueError("평가 결과 화면이 아직 준비되지 않았습니다.")
                    site = Path(site_path).parent
                    target = (site / (parts[3] or "index.html")).resolve()
                    if not target.is_relative_to(site.resolve()):
                        raise PermissionError("잘못된 결과 경로입니다.")
                    # View assets can improve without changing the archived
                    # evaluation or its original, immutable site export.
                    name = parts[3] or "index.html"
                    if (":" in name or "\\" in name
                            or any(part != part.rstrip(" .") for part in name.split("/"))):
                        raise PermissionError("잘못된 결과 리소스 이름입니다.")
                    if target.name.casefold() == "audio-references.json":
                        raise PermissionError("결과 음원 참조 목록은 직접 열 수 없습니다.")
                    if name.startswith("audio/"):
                        audio = manager.result_audio_reference(state, site, name, query=bool(url.query))
                        if audio is not None:
                            try:
                                return self.send_file(audio)
                            except OSError:
                                return self.respond({"error": "결과 원본 음원을 열 수 없습니다."}, 404)
                    if name == "index.html":
                        return self.respond(render_results_page(resources, paged=(site / "viewer-index.json").is_file()),
                                            kind="text/html; charset=utf-8")
                    if name in (*RESULTS_VIEW_ASSETS, "results.js", "results_paged.js"):
                        kind = "text/css; charset=utf-8" if name.endswith(".css") else "text/javascript; charset=utf-8"
                        return self.respond((resources / name).read_bytes(), kind=kind)
                    if name == "report-diagnostics.json":
                        return self.respond(manager.runtime_recommendations(state, report_diagnostics=True))
                    if name == "results-data.js":
                        data = target.read_bytes()
                        recommendation = manager.runtime_recommendations(state, report_diagnostics=False)
                        if recommendation:
                            data += ("\nwindow.KOWW_RESULTS.report.runtime_recommendations=" +
                                     json.dumps(recommendation, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c") + ";\n").encode("utf-8")
                        return self.respond(data, kind="text/javascript; charset=utf-8")
                    return self.send_file(target)
                if path.startswith("/mic/"):
                    return self.mic_get(path)
                if path.startswith("/analysis/"):
                    return self.analysis_get(path)
                self.respond({"error": "페이지를 찾을 수 없습니다."}, 404)
            except ConnectionError:
                return  # A cancelled read has no recipient for an error response.
            except PermissionError as error:
                self.respond({"error": str(error)}, 403)
            except (ValueError, KeyError, OSError, IndexError, RuntimeError, ImportError) as error:
                self.respond({"error": str(error)}, getattr(error, "status", 400))

        def send_file(self, path):
            if not path.is_file():
                return self.respond({"error": "파일이 없습니다."}, 404)
            # Stream long evaluation WAVs; do not retain them in server RAM.
            self.send_response(200)
            kind = "audio/flac" if path.suffix.lower() == ".flac" else mimetypes.guess_type(path.name)[0]
            self.send_header("Content-Type", kind or "application/octet-stream")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            with path.open("rb") as handle:
                shutil.copyfileobj(handle, self.wfile)

        def mic_get(self, path):
            parts = path.split("/", 3)
            project_id, rest = parts[2], parts[3] if len(parts) > 3 else ""
            prefix = "/mic/" + project_id
            if not rest and not path.endswith("/"):
                self.send_response(308)
                self.send_header("Location", "/mic/" + quote(project_id, safe="") + "/")
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            if rest == "api/info":
                if manager.analysis.busy(project_id):
                    raise ValueError("모델 비교·선택 작업을 마친 뒤 마이크를 연결하세요.")
                return self.respond(manager.microphone(project_id).info())
            if rest not in ("", "microphone.js", "microphone.css", "microphone_worklet.js", *DESKTOP_LAYOUT_ASSETS):
                return self.respond({"error": "Not found"}, 404)
            name = rest or "microphone.html"
            content = (resources / name).read_bytes()
            if name == "microphone.html":
                content = render_page_config(content.decode("utf-8"), {"api_base": prefix,
                    "worklet_url": prefix + "/microphone_worklet.js"}).encode("utf-8")
            kind = "text/html; charset=utf-8" if name.endswith("html") else "text/css; charset=utf-8" if name.endswith("css") else "text/javascript; charset=utf-8"
            return self.respond(content, kind=kind)

        def analysis_get(self, path):
            parts = path.split("/", 3)
            project_id, rest = parts[2], parts[3] if len(parts) > 3 else ""
            manager._load(project_id)
            if rest == "api/status":
                return self.respond(manager.analysis.status(project_id))
            if rest.startswith("download/"):
                return self.send_file(manager.analysis.download(project_id, rest.split("/", 1)[1]))
            if not rest:
                # Old bookmarks open the consolidated trial screen. Historical
                # analysis records and authenticated APIs remain available.
                self.send_response(308)
                self.send_header("Location", "/mic/" + quote(project_id, safe="") + "/")
                self.send_header("Content-Length", "0")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            return self.respond({"error": "페이지를 찾을 수 없습니다."}, 404)

        def do_POST(self):
            try:
                path = urlsplit(self.path).path
                if path.startswith("/mic/"):
                    self.guard()
                    project_id, action = path.split("/")[2], path.rsplit("/", 1)[1]
                    service = manager.microphone(project_id)
                    self.guard(mutate=True, token=service.token)
                    if action == "frame":
                        payload = self.body(max_bytes=4096, kind="application/octet-stream")
                        return self.respond(service.process_frame(self.headers.get("X-Koww-Session"), int(self.headers.get("X-Koww-Sequence", "-1")), payload))
                    payload = self.body(max_bytes=4096)
                    if action == "start":
                        with manager._lock:
                            if manager.analysis.busy(project_id):
                                raise ValueError("모델 비교·선택 작업을 마친 뒤 마이크를 연결하세요.")
                            service = manager.microphone(project_id)
                            self.guard(mutate=True, token=service.token)
                            return self.respond(service.start(payload))
                    if action == "stop":
                        return self.respond(service.stop(payload.get("session_id")))
                    raise ValueError("Unsupported microphone action")
                self.guard(mutate=True)
                if path == "/review/save":
                    query = parse_qs(urlsplit(self.path).query)
                    project_id, queue_id = query["project"][0], query["queue"][0]
                    limit = manager._postgeneration_review_limit(manager._load(project_id)) if queue_id == "positive" else 0
                    payload = self.body(max_bytes=1_000_000 + limit * 512)
                    return self.respond(manager.save_review(project_id, queue_id, payload))
                payload = self.body()
                if path.startswith("/analysis/"):
                    parts = path.split("/")
                    if len(parts) != 5 or parts[3] != "api" or parts[4] not in ("compare", "select"):
                        raise ValueError("지원하지 않는 분석 작업입니다.")
                    with manager._lock:
                        if any(manager._reference_review_job_alive(manager._load(project_id))
                               for project_id in manager.registry["projects"]):
                            raise ValueError("기준 목소리 후보 준비·생성이 끝난 뒤 모델을 비교하세요.")
                        manager._stop_reference_worker()
                        return self.respond(manager.analysis.launch(parts[2], parts[4], payload))
                if path == "/api/projects":
                    return self.respond(manager.create(payload))
                if path == "/api/model-location":
                    return self.respond(manager.model_location(payload))
                if path == "/reference-preview/save":
                    query = parse_qs(urlsplit(self.path).query)
                    return self.respond(manager.reference_preview_queue(query["project"][0], payload,
                                                                         batch_id=query.get("batch", [None])[0]))
                if path.startswith("/api/projects/"):
                    project_id, action = path.split("/")[3:5]
                    if action == "retry_postgeneration":
                        return self.respond(manager.retry_postgeneration(project_id, payload))
                    if action in ("start", "resume"):
                        return self.respond(manager.start(project_id,
                            expected_dependency_backend=payload.get("expected_dependency_backend"),
                            expected_evaluation_backend=payload.get("expected_evaluation_backend"),
                            expected_start_step=payload.get("expected_start_step")))
                    methods = {"pause": manager.pause,
                               "edit_hard_phrases": manager.edit_hard_phrases,
                               "retry_generation": manager.retry_generation,
                               "prepare_start": manager.prepare_start, "prepare_pause": manager.prepare_pause,
                               "prepare_resume": manager.prepare_resume,
                               "migrate": manager.migrate}
                    if action == "input":
                        return self.respond(manager.submit_input(project_id, payload))
                    if action in methods:
                        return self.respond(methods[action](project_id))
                raise ValueError("Unsupported action")
            except PermissionError as error:
                self.respond({"error": str(error)}, 403)
            except (ValueError, KeyError, OSError, IndexError, RuntimeError) as error:
                self.respond({"error": str(error)}, getattr(error, "status", 400))

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def service_actions(self):
            for service in list(manager._microphones.values()):
                service.expire()

    return Server(("127.0.0.1", port), Handler)


def serve_studio(workspace=None, port=8793, open_browser=True):
    if not 1 <= port <= 65535:
        raise ValueError("포트는 1~65535 사이여야 합니다.")
    with workspace_lease(workspace or Path.cwd()):
        _serve_studio(workspace or Path.cwd(), port, open_browser)


def _serve_studio(workspace, port, open_browser):
    manager = StudioManager(workspace)
    try:
        server = make_studio_server(manager, port)
    except OSError as error:
        raise RuntimeError(f"포트 {port}를 열 수 없습니다. 이미 열린 화면을 사용하거나 --port로 변경하세요.") from error
    manager.run()
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"한국어 호출어 학습: {url}\n작업 폴더: {manager.workspace}\n종료: Ctrl+C · 진행 상황은 저장됩니다.", flush=True)
    if open_browser:
        import webbrowser
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=.5)
    except KeyboardInterrupt:
        pass
    finally:
        manager.close()
        server.server_close()

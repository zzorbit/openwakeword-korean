import os
from pathlib import Path
import sys
import tempfile
from textwrap import dedent
import types
import subprocess

import pytest

from korean_openwakeword.storage import (
    local_tts_snapshot, project_storage, storage_environment, storage_paths,
)


def _directory_alias(link, target):
    if sys.platform == "win32":
        subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/j", str(link), str(target)],
                       check=True, capture_output=True, timeout=15)
    else:
        link.symlink_to(target, target_is_directory=True)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell 5.1 encoding regression")
def test_storage_script_is_readable_in_windows_powershell_51(tmp_path):
    script = Path(__file__).parents[1] / "scripts" / "Use-ProjectStorage.ps1"
    environment = dict(os.environ, KOWW_TEST_STORAGE_SCRIPT=str(script), KOWW_TEST_STORAGE_ROOT=str(tmp_path))
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command",
        "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); "
        ". $env:KOWW_TEST_STORAGE_SCRIPT -ProjectRoot $env:KOWW_TEST_STORAGE_ROOT"],
        env=environment, capture_output=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""
    assert result.stdout.startswith("프로젝트 캐시: " + str(tmp_path / "storage/runtime_cache"))


@pytest.mark.skipif(sys.platform != "win32", reason="Windows cache bootstrap")
def test_storage_script_diagnoses_dangling_hub_and_uses_explicit_override(tmp_path):
    script = Path(__file__).parents[1] / "scripts" / "Use-ProjectStorage.ps1"
    hub = tmp_path / "storage/runtime_cache/huggingface/hub"
    hub.parent.mkdir(parents=True)
    _directory_alias(hub, tmp_path / "unavailable_hub")
    alternate = tmp_path / "alternate cache/huggingface/hub"
    alternate.parent.mkdir(parents=True)
    shared_hub = tmp_path / "existing_hub"
    shared_hub.mkdir()
    _directory_alias(alternate, shared_hub)
    shell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    environment = dict(os.environ, KOWW_TEST_STORAGE_SCRIPT=str(script), KOWW_TEST_STORAGE_ROOT=str(tmp_path),
                       KOWW_CACHE_ROOT="previous_value")
    command = dedent('''
        [Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)
        try {
            . $env:KOWW_TEST_STORAGE_SCRIPT -ProjectRoot $env:KOWW_TEST_STORAGE_ROOT
            exit 10
        } catch {
            if ($env:KOWW_CACHE_ROOT -ne 'previous_value') { exit 11 }
            Write-Output $_.Exception.Message
        }
        . $env:KOWW_TEST_STORAGE_SCRIPT -ProjectRoot $env:KOWW_TEST_STORAGE_ROOT -CacheRoot 'alternate cache'
        Write-Output $env:HF_HUB_CACHE
    ''')
    result = subprocess.run([str(shell), "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", command],
                            env=environment, capture_output=True, encoding="utf-8", timeout=30)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert str(hub) in result.stdout and "-CacheRoot" in result.stdout
    assert str(alternate) in result.stdout and alternate.samefile(shared_hub)
    assert os.path.lexists(hub) and not hub.is_dir()
    assert not (hub.parent.parent / "tmp").exists()


def test_caches_and_previously_cached_temp_are_project_local_then_restored(tmp_path, monkeypatch):
    monkeypatch.delenv("KOWW_CACHE_ROOT", raising=False)
    monkeypatch.setenv("HF_HOME", "previous_user_cache")
    monkeypatch.setattr(tempfile, "tempdir", "previous_system_temp")
    constants = types.SimpleNamespace(HF_XET_CACHE="previous_xet", HF_HUB_CACHE="previous_hub")
    monkeypatch.setitem(sys.modules, "huggingface_hub.constants", constants)
    root = tmp_path / "project"
    with pytest.raises(RuntimeError):
        with storage_environment(root) as paths:
            assert paths["root"] == root / "cache"
            assert Path(tempfile.gettempdir()) == paths["temp"]
            assert os.environ["HF_HOME"] == str(paths["hf_home"])
            assert os.environ["HF_HUB_CACHE"] == str(paths["hf_hub"])
            assert constants.HF_XET_CACHE == str(paths["hf_xet"])
            assert all(p.is_dir() and p.is_relative_to(root) for p in paths.values())
            raise RuntimeError("intentional loader failure")
    assert os.environ["HF_HOME"] == "previous_user_cache"
    assert tempfile.tempdir == "previous_system_temp"
    assert constants.HF_XET_CACHE == "previous_xet"
    assert constants.HF_HUB_CACHE == "previous_hub"


def test_hub_constants_first_loaded_from_unscoped_environment(tmp_path):
    environment = dict(os.environ, HF_HOME=str(tmp_path / "previous_hf"),
                       HF_HUB_CACHE=str(tmp_path / "previous_hub"), HF_XET_CACHE=str(tmp_path / "previous_xet"))
    environment.pop("KOWW_CACHE_ROOT", None)
    script = dedent('''
        import os
        from pathlib import Path
        import sys
        from korean_openwakeword.storage import storage_environment

        assert "huggingface_hub.constants" not in sys.modules
        previous = {key: os.environ[key] for key in ("HF_HOME", "HF_HUB_CACHE", "HF_XET_CACHE")}
        root = Path(sys.argv[1])
        with storage_environment(root) as outer:
            from huggingface_hub import constants
            assert constants.HF_HOME == str(outer["hf_home"])
            with storage_environment(root / "another") as inner:
                assert constants.HF_HUB_CACHE == str(inner["hf_hub"])
            assert constants.HF_HUB_CACHE == str(outer["hf_hub"])
        for key, expected in previous.items():
            assert os.environ[key] == getattr(constants, key) == expected
    ''')
    result = subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path / "project")],
                            cwd=Path(__file__).resolve().parents[1], env=environment, capture_output=True,
                            text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_storage_scope_works_without_optional_hub(tmp_path, monkeypatch):
    def optional_module_missing(name):
        raise ModuleNotFoundError(name=name)

    monkeypatch.delenv("KOWW_CACHE_ROOT", raising=False)
    monkeypatch.setattr("korean_openwakeword.storage.import_module", optional_module_missing)
    with storage_environment(tmp_path) as paths:
        assert Path(tempfile.gettempdir()) == paths["temp"]


def test_explicit_shared_cache_and_codex_rejection(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    monkeypatch.setenv("KOWW_CACHE_ROOT", str(shared))
    assert storage_paths(tmp_path / "word")["root"] == shared
    monkeypatch.setenv("KOWW_CACHE_ROOT", str(tmp_path / ".codex" / "cache" / "wakeword"))
    with pytest.raises(ValueError, match=".codex"):
        storage_paths(tmp_path)


@pytest.mark.parametrize("cache_subdir", ["cache", "cache/huggingface/hub"])
def test_cache_alias_target_in_codex_is_rejected_before_creating_descendants(tmp_path, monkeypatch, cache_subdir):
    monkeypatch.delenv("KOWW_CACHE_ROOT", raising=False)
    project = tmp_path / "project"
    alias = project / cache_subdir
    alias.parent.mkdir(parents=True)
    target = tmp_path / ".codex" / "blocked-cache"
    target.mkdir(parents=True)
    _directory_alias(alias, target)
    with pytest.raises(ValueError, match=".codex"):
        with storage_environment(project):
            pytest.fail("Cache outside the permitted storage boundary")
    assert list(target.iterdir()) == []
    assert not (project / "cache/tmp").exists()


def test_cache_scope_preserves_valid_aliases_and_diagnoses_unreachable_hub(tmp_path, monkeypatch):
    project = tmp_path / "project"
    alias = project / "cache/huggingface/hub"
    alias.parent.mkdir(parents=True)
    shared = tmp_path / "shared_hub"
    _directory_alias(alias, shared)
    monkeypatch.delenv("KOWW_CACHE_ROOT", raising=False)

    with pytest.raises(ValueError, match="not a reachable directory") as caught:
        with storage_environment(project):
            pytest.fail("Unreachable cache")
    assert str(alias) in str(caught.value) and os.path.lexists(alias)
    assert not (project / "cache/tmp").exists()

    shared.mkdir()
    with storage_environment(project) as paths:
        assert paths["hf_hub"] == alias and alias.samefile(shared)


def test_remote_snapshot_uses_explicit_cache_and_pinned_revision(tmp_path, monkeypatch):
    monkeypatch.setattr("korean_openwakeword.storage._prepare_hub_cache", lambda *args: None)
    calls = []
    snapshot = tmp_path / "cache" / "huggingface" / "hub" / "snapshot"
    monkeypatch.delenv("KOWW_CACHE_ROOT", raising=False)
    def download(**kwargs):
        calls.append(kwargs)
        return str(snapshot)
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=download))
    assert local_tts_snapshot("Qwen/model", {"model_revisions": {"Qwen/model": "abc123"}}, tmp_path) == str(snapshot)
    assert calls == [{"repo_id": "Qwen/model", "revision": "abc123", "cache_dir": str(tmp_path / "cache/huggingface/hub")}]
    with pytest.raises(ValueError, match="pinned"):
        local_tts_snapshot("Qwen/model", {}, tmp_path)
    local = tmp_path / "existing_model"
    local.mkdir()
    assert local_tts_snapshot(str(local), {}, tmp_path) == str(local)
    assert len(calls) == 1  # local assets never cause a download


def test_project_api_enters_storage_before_loading_dependencies(tmp_path, monkeypatch):
    monkeypatch.delenv("KOWW_CACHE_ROOT", raising=False)
    @project_storage
    def actual(project, *, failure=False):
        assert Path(os.environ["TORCH_HOME"]) == Path(project).parent / "cache/torch"
        return tempfile.gettempdir()
    result = actual(tmp_path / "word/project.json")
    assert Path(result) == tmp_path / "word/cache/tmp"


def test_qwen_subloaders_receive_a_local_pinned_model_not_a_remote_repo(tmp_path, monkeypatch):
    monkeypatch.setattr("korean_openwakeword.storage._prepare_hub_cache", lambda *args: None)
    from korean_openwakeword.tts import _load_model
    monkeypatch.delenv("KOWW_CACHE_ROOT", raising=False)
    snapshot = tmp_path / "pinned_snapshot"
    snapshot.mkdir()
    calls = []
    def download(**kwargs):
        assert kwargs["revision"] == "fixed_revision"
        assert Path(kwargs["cache_dir"]).is_relative_to(tmp_path)
        return str(snapshot)
    def load(model_path, **kwargs):
        assert Path(model_path).is_dir()
        assert Path(os.environ["HF_XET_CACHE"]).is_relative_to(tmp_path)
        calls.append((model_path, kwargs))
        return "loaded"
    monkeypatch.setitem(sys.modules, "huggingface_hub", types.SimpleNamespace(snapshot_download=download))
    monkeypatch.setitem(sys.modules, "qwen_tts", types.SimpleNamespace(Qwen3TTSModel=types.SimpleNamespace(from_pretrained=load)))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(float32="float32", bfloat16="bfloat16", cuda=types.SimpleNamespace(is_available=lambda: False)))
    assert _load_model("Qwen/model", {"device": "auto", "attention": "sdpa", "model_revisions": {"Qwen/model": "fixed_revision"}}, tmp_path) == "loaded"
    assert calls == [(str(snapshot), {"device_map": "cpu", "dtype": "float32", "attn_implementation": "sdpa"})]


def test_qwen_auto_retries_other_devices_and_chooses_supported_precision(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from korean_openwakeword import tts

    class OutOfMemoryError(RuntimeError):
        pass

    calls, active = [], []

    @contextmanager
    def select(device):
        active.append(device)
        try:
            yield
        finally:
            active.pop()

    def load(_, *, device_map, dtype, attn_implementation):
        calls.append((device_map, dtype, attn_implementation))
        if device_map.startswith("cuda"):
            raise OutOfMemoryError("insufficient memory")
        return device_map

    cuda = types.SimpleNamespace(is_available=lambda: True, current_device=lambda: 1, device_count=lambda: 2,
        device=select, is_bf16_supported=lambda *, including_emulation: not including_emulation and active[-1] == "cuda:1",
        OutOfMemoryError=OutOfMemoryError, empty_cache=lambda: calls.append(("empty_cache", active[-1])))
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace(cuda=cuda, bfloat16="bf16", float16="fp16", float32="fp32"))
    monkeypatch.setitem(sys.modules, "qwen_tts", types.SimpleNamespace(Qwen3TTSModel=types.SimpleNamespace(from_pretrained=load)))
    monkeypatch.setattr(tts, "local_tts_snapshot", lambda *args: str(tmp_path))
    with pytest.warns(RuntimeWarning, match="trying the next available device"):
        assert tts._load_model("unused", {"device": "auto", "attention": "sdpa"}, tmp_path) == "cpu"
    assert calls == [("cuda:1", "bf16", "sdpa"), ("empty_cache", "cuda:1"),
                     ("cuda:0", "fp16", "sdpa"), ("empty_cache", "cuda:0"), ("cpu", "fp32", "sdpa")]
    calls.clear()
    with pytest.raises(OutOfMemoryError):
        tts._load_model("unused", {"device": "cuda:0", "attention": "sdpa"}, tmp_path)
    assert calls == [("cuda:0", "fp16", "sdpa")]


def test_link_probe_finishes_before_parallel_snapshot_workers_and_preserves_bytes(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    import huggingface_hub
    from huggingface_hub import file_download
    from korean_openwakeword.common import digest
    monkeypatch.delenv("KOWW_CACHE_ROOT", raising=False)
    cache = tmp_path / "cache/huggingface/hub"
    repository = cache / file_download.repo_folder_name(repo_id="Qwen/model", repo_type="model")
    snapshot = repository / "snapshots" / "fixed_revision"
    blobs = repository / "blobs"
    snapshot.mkdir(parents=True)
    blobs.mkdir()
    payloads = {str(i): ("model data " + str(i)).encode() for i in range(8)}
    for name, payload in payloads.items():
        (blobs / name).write_bytes(payload)
    hashes = {name: digest(blobs / name) for name in payloads}
    probes = []

    def unsupported_symlink(src, dst, **kwargs):
        probes.append((src, dst))
        error = OSError("Windows symlink privilege unavailable")
        error.winerror = 1314
        raise error

    def download(**kwargs):
        assert kwargs == {"repo_id": "Qwen/model", "revision": "fixed_revision", "cache_dir": str(cache)}
        assert file_download._are_symlinks_supported_in_dir[str(repository.resolve())] is False
        with ThreadPoolExecutor(max_workers=8) as workers:
            list(workers.map(lambda name: file_download._create_symlink(
                str(blobs / name), str(snapshot / name), new_blob=False), payloads))
        return str(snapshot)

    monkeypatch.setattr(file_download.os, "symlink", unsupported_symlink)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    with pytest.warns(UserWarning, match="does not support"):
        result = local_tts_snapshot("Qwen/model", {"model_revisions": {"Qwen/model": "fixed_revision"}}, tmp_path)
    assert result == str(snapshot)
    assert len(probes) == 1
    for name, payload in payloads.items():
        assert (snapshot / name).read_bytes() == (blobs / name).read_bytes() == payload
        assert digest(snapshot / name) == hashes[name] == digest(blobs / name)

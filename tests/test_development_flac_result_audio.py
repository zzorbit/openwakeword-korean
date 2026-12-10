"""Development results retain the exact scored WAV and FLAC containers."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from korean_openwakeword import site
from korean_openwakeword.common import digest, read_json, write_json
from test_korean_library_studio import create, http_server, manager


def _evaluation(directory, *, count=2, flac_path=None):
    directory.mkdir(parents=True)
    paths = (directory / "scored.wav", flac_path or directory / "scored.flac")
    for path in paths:
        sf.write(path, np.arange(1280, dtype=np.int16), 16000, subtype="PCM_16")
    hashes = [digest(path) for path in paths]
    clips = [{"sample_id": f"sample_{index}", "path": str(paths[index % 2]), "sha256": hashes[index % 2],
              "kind": "positive", "category": "clean", "duration_s": .08,
              "results": {"single": {"success": True, "max_score": .91}}} for index in range(count)]
    write_json(directory / "report.json", {"stage": "development", "wakeword": "보라야", "models": [{"id": "single"}]})
    write_json(directory / "clips.json", clips)
    write_json(directory / "receipt.json", {"report_sha256": digest(directory / "report.json"),
        "clips_sha256": digest(directory / "clips.json")})
    return paths, hashes


def _published_paths(output):
    if (output / "viewer-index.json").is_file():
        return [row["path"] for page in sorted((output / "clips").glob("page-*.json"))
                for row in read_json(page)["clips"]]
    script = (output / "results-data.js").read_text(encoding="utf-8")
    return [row["path"] for row in json.loads(script.removeprefix("window.KOWW_RESULTS=").removesuffix(";\n"))["clips"]]


def _assert_mixed_audio_evidence(output):
    provenance = read_json(output / "provenance.json")
    assert provenance["same_scored_audio"] is True
    assert provenance["same_scored_WAVs"] is False


@pytest.mark.parametrize("count", [2, 1001])
def test_portable_mixed_result_export_copies_both_exact_containers(tmp_path, count):
    evaluation, output = tmp_path / "evaluation", tmp_path / "site"
    paths, hashes = _evaluation(evaluation, count=count)
    payloads = [path.read_bytes() for path in paths]
    site.export_site(evaluation, output)
    for path in paths:
        path.unlink()
    for payload, sha256, suffix in zip(payloads, hashes, (".wav", ".flac"), strict=True):
        stored = output / "audio" / (sha256 + suffix)
        assert stored.read_bytes() == payload
        assert digest(stored) == sha256
        assert sf.info(stored).format == suffix[1:].upper()
    assert _published_paths(output) == [f"audio/{hashes[index % 2]}{paths[index % 2].suffix}"
                                       for index in range(count)]
    _assert_mixed_audio_evidence(output)


def _complete_site(manager, state, evaluation, output):
    outputs = {"evaluation": {"state": "completed", "result": {"evaluation": str(evaluation)}},
               "results": {"state": "completed", "result": {"site": str(output / "index.html")}}}
    root = Path(state["project"]).parent
    history = []
    for stage, paths in (("evaluation", [evaluation / n for n in ("receipt.json", "report.json", "clips.json")]),
                         ("results", [output / "provenance.json"])):
        result = root / ".studio" / "jobs" / stage / "result.json"
        write_json(result, {"result": outputs[stage], "artifact_bindings": [
            {"path": str(path), "sha256": digest(path)} for path in paths]})
        history.append({"stage": stage, "result": str(result), "sha256": digest(result)})
    state.update(plan=[{"id": "evaluation"}, {"id": "results"}], index=2, status="completed",
                 results=outputs, history=history)
    manager._save(state)


def test_studio_flac_reference_is_lazy_and_streams_verified_native_audio(manager, http_server, monkeypatch):
    state = manager._load(create(manager)["id"])
    root = Path(state["project"]).parent
    evaluation, output = root / "reports" / "evaluation", root / "reports" / "results"
    paths, hashes = _evaluation(evaluation)
    original_open = Path.open

    def metadata_only(path, *args, **kwargs):
        assert path not in paths, "Reference publication opened a scored audio file"
        return original_open(path, *args, **kwargs)

    with monkeypatch.context() as patch, site.studio_result_audio(Path(state["project"])):
        patch.setattr(Path, "open", metadata_only)
        site.export_site(evaluation, output)
    assert not (output / "audio").exists()
    assert _published_paths(output) == [f"audio/{hashes[0]}.wav", f"audio/{hashes[1]}.flac"]
    _assert_mixed_audio_evidence(output)
    _complete_site(manager, state, evaluation, output)
    route = f"/results/{state['id']}/audio/{hashes[1]}"
    status, body, headers = http_server(route + ".flac")
    assert status == 200
    assert body == paths[1].read_bytes()
    assert headers["Content-Type"] == "audio/flac"
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert http_server(route + ".wav")[0] == 400
    assert http_server(route + ".flac?path=other.flac")[0] == 400

    # Verify the same path after the result's reference metadata cache is warm.
    paths[1].write_bytes(body + b"changed")
    status, body, _ = http_server(route + ".flac")
    assert status == 400 and str(paths[1]).encode() not in body


def test_studio_flac_reference_rejects_files_outside_registered_workspace(manager, tmp_path):
    state = manager._load(create(manager)["id"])
    root = Path(state["project"]).parent
    evaluation, output = root / "reports" / "evaluation", root / "reports" / "results"
    paths, hashes = _evaluation(evaluation, flac_path=tmp_path / "outside.flac")
    with site.studio_result_audio(Path(state["project"])):
        site.export_site(evaluation, output)
    _complete_site(manager, state, evaluation, output)
    with pytest.raises(ValueError, match="결과 음원 참조"):
        manager.result_audio_reference(state, output, f"audio/{hashes[1]}.flac")
    assert paths[1].is_file()

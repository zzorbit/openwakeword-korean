"""Evaluation codec compatibility for the same held-out PCM and native checkpoints."""
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from korean_openwakeword.common import digest, identity, read_json, read_rows, write_json
from korean_openwakeword.paired import PairedPreparationPaused, evaluation_recipe, prepare_evaluation
from test_korean_library_paired_reverb import project, rirs


def test_waveform_and_metadata_are_exact_across_codecs_with_reverb(project):
    rirs(project)
    settings = {"originals": 2, "noise_sections": 1, "snrs": (10, 0),
                "noise_selection": "balanced_sources", "reverb_originals": 1}
    wav = prepare_evaluation(project, project.parent / "wav", **settings)
    flac = prepare_evaluation(project, project.parent / "flac", audio_format="flac", **settings)
    wav_rows, flac_rows = read_rows(wav["manifest"]), read_rows(flac["manifest"])
    assert len(wav_rows) == len(flac_rows) == 28
    assert any(row.get("rir_applied") for row in flac_rows)
    for wav_row, flac_row in zip(wav_rows, flac_rows):
        assert {k: v for k, v in wav_row.items() if k not in ("path", "sha256")} == {
            k: v for k, v in flac_row.items() if k not in ("path", "sha256")}
        assert Path(wav_row["path"]).suffix == ".wav"
        assert Path(flac_row["path"]).suffix == ".flac"
        for row, codec in ((wav_row, "WAV"), (flac_row, "FLAC")):
            info = sf.info(row["path"])
            assert (info.format, info.channels, info.samplerate, info.subtype) == (codec, 1, 16000, "PCM_16")
            assert digest(row["path"]) == row["sha256"]
        wav_pcm, _ = sf.read(wav_row["path"], dtype="int16")
        flac_pcm, _ = sf.read(flac_row["path"], dtype="int16")
        np.testing.assert_array_equal(wav_pcm, flac_pcm)

    assert wav["next"].endswith("exact WAVs.")
    assert flac["next"].endswith("exact FLACs.")
    wav_recipe = read_json(wav["recipe"]["path"])
    assert wav_recipe == evaluation_recipe(project, audio_format="wav", **settings)
    assert "audio_format" not in wav_recipe
    assert read_json(flac["recipe"]["path"]) == {**wav_recipe, "audio_format": "flac"}


@pytest.mark.parametrize("audio_format", ["wav", "flac"])
def test_resume_uses_its_declared_codec_and_verifies_the_saved_prefix(project, tmp_path, audio_format):
    output = project.parent / "paused"
    settings = {"originals": 2, "noise_sections": 1, "snrs": (10,), "audio_format": audio_format}
    ready = iter((False, True))
    with pytest.raises(PairedPreparationPaused):
        prepare_evaluation(project, output, pause_requested=lambda: next(ready), **settings)
    checkpoint = output / "_preparation/original_000001.json"
    group = read_json(checkpoint)
    assert len(group["entries"]) == 4
    published = {Path(row["path"]): row["sha256"] for row in group["entries"]}
    assert {path.suffix for path in published} == {"." + audio_format}
    other = "flac" if audio_format == "wav" else "wav"
    with pytest.raises(ValueError, match="checkpoint does not match"):
        prepare_evaluation(project, output, resume=True, **{**settings, "audio_format": other})

    path = next(iter(published))
    payload = path.read_bytes()
    path.write_bytes(payload + b"changed")
    with pytest.raises(ValueError, match="Checkpoint evaluation audio or lineage changed"):
        prepare_evaluation(project, output, resume=True, **settings)
    path.write_bytes(payload)

    copied = tmp_path / ("outside." + audio_format)
    copied.write_bytes(payload)
    redirected = {**group, "entries": [{**group["entries"][0], "path": str(copied)}, *group["entries"][1:]]}
    redirected["checksum"] = identity({key: value for key, value in redirected.items() if key != "checksum"})
    write_json(checkpoint, redirected)
    with pytest.raises(ValueError, match="Checkpoint evaluation audio or lineage changed"):
        prepare_evaluation(project, output, resume=True, **settings)
    write_json(checkpoint, group)

    timestamps = {path: path.stat().st_mtime_ns for path in published}
    result = prepare_evaluation(project, output, resume=True, **settings)
    assert {path: path.stat().st_mtime_ns for path in published} == timestamps
    assert result["audio_files"] == 8
    manifest = read_rows(result["manifest"])
    assert {Path(row["path"]): row["sha256"] for row in manifest[:4]} == published
    assert all(digest(row["path"]) == row["sha256"] for row in manifest)


def test_codec_validation_preserves_final_wav_contract(project):
    output = project.parent / "invalid"
    with pytest.raises(ValueError, match="Audio format"):
        prepare_evaluation(project, output, audio_format="ogg")
    with pytest.raises(ValueError, match="Final.*WAV"):
        evaluation_recipe(project, split="final", audio_format="flac")
    assert "audio_format" not in evaluation_recipe(project, split="final")
    assert not output.exists()

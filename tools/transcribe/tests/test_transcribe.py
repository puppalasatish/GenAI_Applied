from pathlib import Path
from types import SimpleNamespace

import pytest
import transcribe_batch as batch
import transcribe_folder as core


class FakeModel:
    """Mimics faster_whisper.WhisperModel.transcribe: (segment iterator, info)."""

    def __init__(self, fail_on: set[str] | None = None) -> None:
        self.fail_on = fail_on or set()
        self.calls: list[str] = []

    def transcribe(self, path, language=None, beam_size=5, vad_filter=True):
        name = Path(path).name
        self.calls.append(name)
        if name in self.fail_on:
            raise RuntimeError("corrupt audio")
        segments = iter(
            [
                SimpleNamespace(start=0.0, end=2.5, text=f" Hello from {name}."),
                SimpleNamespace(start=2.5, end=3661.042, text=" Second line. "),
                SimpleNamespace(start=3661.042, end=3662.0, text="   "),
            ]
        )
        return segments, SimpleNamespace(language=language or "en", duration=3662.0)


@pytest.fixture
def media_dir(tmp_path):
    folder = tmp_path / "videos"
    (folder / "sub").mkdir(parents=True)
    for name in ["a.mp4", "b.MP3", "notes.pdf", "sub/c.mkv"]:
        (folder / name).write_bytes(b"fake media")
    return folder


def factory(model):
    return lambda *args: model


@pytest.mark.parametrize(
    ("seconds", "expected"),
    [
        (0, "00:00:00,000"),
        (2.5, "00:00:02,500"),
        (3661.042, "01:01:01,042"),
        (59.9996, "00:01:00,000"),
    ],
)
def test_format_timestamp(seconds, expected):
    assert core.format_timestamp(seconds) == expected


def test_srt_and_txt_skip_empty_segments():
    segments = [core.Segment(0, 1, " Hi "), core.Segment(1, 2, " "), core.Segment(2, 3, "Bye")]
    assert core.to_srt(segments) == (
        "1\n00:00:00,000 --> 00:00:01,000\nHi\n\n2\n00:00:02,000 --> 00:00:03,000\nBye\n"
    )
    assert core.to_txt(segments) == "Hi\nBye\n"


def test_find_media(media_dir):
    assert [p.name for p in core.find_media(media_dir)] == ["a.mp4", "b.MP3"]
    assert len(core.find_media(media_dir, recursive=True)) == 3
    with pytest.raises(NotADirectoryError):
        core.find_media(media_dir / "a.mp4")


def test_folder_run_writes_outputs_and_resumes(media_dir, tmp_path):
    out = tmp_path / "out"
    model = FakeModel()
    args = [str(media_dir), "--out", str(out), "--recursive", "--language", "en"]
    assert core.main(args, model_factory=factory(model)) == 0
    assert (out / "sub" / "c.srt").exists()
    srt = (out / "a.srt").read_text(encoding="utf-8")
    assert "00:00:02,500 --> 01:01:01,042\nSecond line." in srt
    assert (out / "a.txt").read_text(encoding="utf-8") == "Hello from a.mp4.\nSecond line.\n"
    assert not list(out.rglob("*.partial"))

    second = FakeModel()
    assert core.main(args, model_factory=factory(second)) == 0
    assert second.calls == []  # everything was already done; the model is not even used


def test_folder_run_continues_after_a_failure(media_dir):
    model = FakeModel(fail_on={"a.mp4"})
    assert core.main([str(media_dir)], model_factory=factory(model)) == 1
    assert (media_dir / "b.txt").exists() and not (media_dir / "a.txt").exists()


def test_model_not_loaded_when_nothing_to_do(tmp_path):
    def boom(*args):
        raise AssertionError("model should not load")

    assert core.main([str(tmp_path)], model_factory=boom) == 0


def test_bad_formats_rejected(media_dir):
    with pytest.raises(SystemExit):
        core.main([str(media_dir), "--formats", "vtt"], model_factory=factory(FakeModel()))


def test_batch_manifest_retries_and_resumes(media_dir, tmp_path):
    manifest = tmp_path / "state.json"
    common = [str(media_dir), "--manifest", str(manifest), "--max-attempts", "2"]

    first = FakeModel(fail_on={"a.mp4"})
    assert batch.main(common, model_factory=factory(first)) == 1
    state = batch.Manifest(manifest)
    assert state.summary() == {"done": 1, "failed": 1}
    assert state.entries[str(media_dir / "a.mp4")]["error"] == "RuntimeError: corrupt audio"

    second = FakeModel(fail_on={"a.mp4"})
    assert batch.main(common, model_factory=factory(second)) == 1
    assert second.calls == ["a.mp4"]  # done file skipped, failed file retried
    assert batch.Manifest(manifest).entries[str(media_dir / "a.mp4")]["attempts"] == 2

    third = FakeModel()
    assert batch.main(common, model_factory=factory(third)) == 0
    assert third.calls == []  # attempts exhausted; it stays failed until the file changes

    (media_dir / "a.mp4").write_bytes(b"re-encoded media, different size")
    fourth = FakeModel()
    assert batch.main(common, model_factory=factory(fourth)) == 0
    assert fourth.calls == ["a.mp4"]
    assert batch.Manifest(manifest).summary() == {"done": 2}


def test_batch_redoes_done_file_if_outputs_deleted(media_dir, tmp_path):
    common = [str(media_dir), "--manifest", str(tmp_path / "m.json")]
    batch.main(common, model_factory=factory(FakeModel()))
    (media_dir / "b.srt").unlink()
    model = FakeModel()
    batch.main(common, model_factory=factory(model))
    assert model.calls == ["b.MP3"]


def test_batch_dry_run_limit_and_report(media_dir, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    common = [str(media_dir), "--manifest", str(manifest), "--recursive"]
    assert batch.main([*common, "--dry-run"], model_factory=None) == 0
    assert "3 file(s) to transcribe" in capsys.readouterr().out
    assert not manifest.exists()

    model = FakeModel()
    batch.main([*common, "--limit", "1"], model_factory=factory(model))
    assert len(model.calls) == 1
    batch.main([*common, "--report"])
    assert "done: 1" in capsys.readouterr().out

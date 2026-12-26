"""Transcribe every video/audio file in a folder with faster-whisper.

Writes `<name>.txt` (plain text) and `<name>.srt` (subtitles) next to each file, or into
`--out` with the same sub-folder layout. Files that already have both outputs are skipped, so an
interrupted run can simply be started again.

    python transcribe_folder.py videos/ --model small --language en
    python transcribe_folder.py videos/ --out transcripts/ --recursive --formats txt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MEDIA_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v",
    ".mp3", ".m4a", ".wav", ".flac", ".ogg", ".opus",
}  # fmt: skip
FORMATS = ("txt", "srt")


@dataclass
class Segment:
    start: float
    end: float
    text: str


def find_media(folder: str | Path, recursive: bool = False) -> list[Path]:
    folder = Path(folder)
    if not folder.is_dir():
        raise NotADirectoryError(f"not a folder: {folder}")
    paths = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in paths if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS)


def format_timestamp(seconds: float, sep: str = ",") -> str:
    """SRT style `HH:MM:SS,mmm`. Rounds to the nearest millisecond."""
    ms = max(0, round(seconds * 1000))
    hours, ms = divmod(ms, 3_600_000)
    minutes, ms = divmod(ms, 60_000)
    secs, ms = divmod(ms, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{ms:03d}"


def to_srt(segments: Iterable[Segment]) -> str:
    blocks = []
    for i, seg in enumerate((s for s in segments if s.text.strip()), start=1):
        times = f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}"
        blocks.append(f"{i}\n{times}\n{seg.text.strip()}\n")
    return "\n".join(blocks)


def to_txt(segments: Iterable[Segment]) -> str:
    return "\n".join(s.text.strip() for s in segments if s.text.strip()) + "\n"


def atomic_write(path: Path, text: str) -> None:
    """Write via a temp file + rename, so a crash never leaves a half-written transcript."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def output_paths(
    media: Path, root: Path, out_dir: Path | None, formats: Iterable[str] = FORMATS
) -> dict[str, Path]:
    base = (out_dir / media.relative_to(root)).parent if out_dir else media.parent
    return {fmt: base / f"{media.stem}.{fmt}" for fmt in formats}


def is_done(outputs: dict[str, Path]) -> bool:
    return all(p.exists() and p.stat().st_size > 0 for p in outputs.values())


def load_model(model_size: str = "small", device: str = "auto", compute_type: str = "default"):
    """Load faster-whisper lazily so the rest of this module works without it installed."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise SystemExit(
            'faster-whisper is not installed. Run: pip install -e ".[transcribe]"'
        ) from exc
    return WhisperModel(model_size, device=device, compute_type=compute_type)


def transcribe_file(
    model: Any, media: Path, *, language: str | None = None, beam_size: int = 5, vad: bool = True
) -> tuple[list[Segment], dict]:
    segments, info = model.transcribe(
        str(media), language=language, beam_size=beam_size, vad_filter=vad
    )
    result = [Segment(s.start, s.end, s.text) for s in segments]  # the iterator does the work
    meta = {
        "language": getattr(info, "language", language),
        "duration": round(float(getattr(info, "duration", 0.0) or 0.0), 2),
    }
    return result, meta


def write_outputs(segments: list[Segment], outputs: dict[str, Path]) -> None:
    writers = {"txt": to_txt, "srt": to_srt}
    for fmt, path in outputs.items():
        atomic_write(path, writers[fmt](segments))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Transcribe all media files in a folder.")
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: beside)")
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--model", default="small", help="tiny, base, small, medium, large-v3")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda")
    parser.add_argument("--compute-type", default="default", help="e.g. int8, float16")
    parser.add_argument("--language", default=None, help="e.g. en; default: auto-detect")
    parser.add_argument("--beam-size", type=int, default=5)
    parser.add_argument("--no-vad", action="store_true", help="disable voice activity filter")
    parser.add_argument("--formats", default="txt,srt", help="comma separated: txt,srt")
    parser.add_argument("--overwrite", action="store_true", help="redo files already done")
    return parser


def parse_formats(value: str) -> tuple[str, ...]:
    formats = tuple(f.strip().lower() for f in value.split(",") if f.strip())
    if not formats or any(f not in FORMATS for f in formats):
        raise SystemExit(f"--formats must be a comma separated subset of {','.join(FORMATS)}")
    return formats


def main(argv: list[str] | None = None, model_factory: Callable[..., Any] = load_model) -> int:
    args = build_parser().parse_args(argv)
    formats = parse_formats(args.formats)
    media = find_media(args.folder, args.recursive)
    todo = []
    for path in media:
        outputs = output_paths(path, args.folder, args.out, formats)
        if args.overwrite or not is_done(outputs):
            todo.append((path, outputs))
    print(f"{len(media)} media file(s), {len(media) - len(todo)} already done, {len(todo)} to do")
    if not todo:
        return 0

    model = model_factory(args.model, args.device, args.compute_type)
    failures = 0
    for n, (path, outputs) in enumerate(todo, start=1):
        start = time.perf_counter()
        try:
            segments, meta = transcribe_file(
                model, path, language=args.language, beam_size=args.beam_size, vad=not args.no_vad
            )
            write_outputs(segments, outputs)
        except Exception as exc:  # keep going; one bad file should not stop the batch
            failures += 1
            print(f"[{n}/{len(todo)}] FAILED {path.name}: {type(exc).__name__}: {exc}")
            continue
        took = time.perf_counter() - start
        print(
            f"[{n}/{len(todo)}] {path.name}: {len(segments)} segments, "
            f"{meta['duration']:.0f}s audio, lang={meta['language']}, {took:.1f}s"
        )
    print(f"done: {len(todo) - failures} ok, {failures} failed")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())

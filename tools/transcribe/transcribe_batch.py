"""Batch transcription across one or more folders, with a JSON manifest for long runs.

Compared with transcribe_folder.py this keeps a record of every file: done, failed (with the
error and attempt count) or pending. You can stop it at any point and run the same command
again; finished files are skipped, files that changed since are redone, and failed files are
retried up to --max-attempts.

    python transcribe_batch.py lectures/ talks/ --out transcripts/ --manifest batch.json
    python transcribe_batch.py lectures/ --dry-run          # show what would run
    python transcribe_batch.py lectures/ --report           # summary from the manifest only
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import transcribe_folder as core


class Manifest:
    """File state keyed by path. Saved atomically after every file."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.entries: dict[str, dict] = {}
        if path.exists():
            self.entries = json.loads(path.read_text(encoding="utf-8")).get("files", {})

    def save(self) -> None:
        data = {"updated": datetime.now(UTC).isoformat(timespec="seconds"), "files": self.entries}
        core.atomic_write(self.path, json.dumps(data, indent=2, sort_keys=True) + "\n")

    @staticmethod
    def fingerprint(media: Path) -> dict:
        stat = media.stat()
        return {"size": stat.st_size, "mtime": int(stat.st_mtime)}

    def needs_work(self, media: Path, outputs: dict[str, Path], max_attempts: int) -> bool:
        entry = self.entries.get(str(media))
        if entry is None or entry.get("source") != self.fingerprint(media):
            return True  # new or changed since last time
        if entry["status"] == "done":
            return not core.is_done(outputs)  # outputs deleted -> redo
        if entry["status"] == "failed":
            return entry.get("attempts", 0) < max_attempts
        return True

    def record(self, media: Path, status: str, **fields: Any) -> None:
        entry = self.entries.get(str(media), {})
        same_source = entry.get("source") == self.fingerprint(media)
        attempts = (entry.get("attempts", 0) if same_source else 0) + 1
        self.entries[str(media)] = {
            "status": status,
            "attempts": attempts,
            "source": self.fingerprint(media),
            "at": datetime.now(UTC).isoformat(timespec="seconds"),
            **fields,
        }

    def summary(self) -> Counter:
        return Counter(e["status"] for e in self.entries.values())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Resumable batch transcription.")
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=None, help="output root (default: beside)")
    parser.add_argument("--manifest", type=Path, default=Path("transcribe_manifest.json"))
    parser.add_argument("--recursive", action="store_true")
    parser.add_argument("--model", default="small")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--compute-type", default="default")
    parser.add_argument("--language", default=None)
    parser.add_argument("--formats", default="txt,srt")
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="stop after N files (0 = all)")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report", action="store_true", help="print manifest summary and exit")
    return parser


def plan(args: argparse.Namespace, manifest: Manifest, formats: tuple[str, ...]) -> list:
    todo = []
    for folder in args.folders:
        out_root = args.out / folder.name if args.out and len(args.folders) > 1 else args.out
        for media in core.find_media(folder, args.recursive):
            outputs = core.output_paths(media, folder, out_root, formats)
            if manifest.needs_work(media, outputs, args.max_attempts):
                todo.append((media, outputs))
    return todo[: args.limit] if args.limit else todo


def main(argv: list[str] | None = None, model_factory: Callable[..., Any] = core.load_model) -> int:
    args = build_parser().parse_args(argv)
    manifest = Manifest(args.manifest)
    if args.report:
        counts = manifest.summary()
        print(", ".join(f"{k}: {v}" for k, v in sorted(counts.items())) or "manifest is empty")
        for path, entry in sorted(manifest.entries.items()):
            if entry["status"] == "failed":
                print(f"  failed x{entry['attempts']}: {Path(path).name} - {entry.get('error')}")
        return 0

    formats = core.parse_formats(args.formats)
    todo = plan(args, manifest, formats)
    print(f"{len(todo)} file(s) to transcribe")
    if args.dry_run:
        for media, outputs in todo:
            print(f"  {media} -> {', '.join(str(p) for p in outputs.values())}")
        return 0
    if not todo:
        return 0

    model = model_factory(args.model, args.device, args.compute_type)
    for n, (media, outputs) in enumerate(todo, start=1):
        start = time.perf_counter()
        try:
            segments, meta = core.transcribe_file(model, media, language=args.language)
            core.write_outputs(segments, outputs)
        except Exception as exc:
            manifest.record(media, "failed", error=f"{type(exc).__name__}: {exc}")
            print(f"[{n}/{len(todo)}] FAILED {media.name}: {exc}")
        else:
            manifest.record(
                media,
                "done",
                segments=len(segments),
                seconds=round(time.perf_counter() - start, 1),
                outputs=[str(p) for p in outputs.values()],
                **meta,
            )
            print(f"[{n}/{len(todo)}] {media.name}: {len(segments)} segments")
        manifest.save()  # after every file, so a crash loses at most the current one

    counts = manifest.summary()
    print(f"manifest: {dict(sorted(counts.items()))}")
    return 1 if any(manifest.entries[str(m)]["status"] == "failed" for m, _ in todo) else 0


if __name__ == "__main__":
    sys.exit(main())

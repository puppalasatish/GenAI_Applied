"""Input documents: text today, images when the provider supports vision."""

from __future__ import annotations

import mimetypes
from dataclasses import dataclass, field
from pathlib import Path

from genai_kit.types import Attachment, Message

TEXT_SUFFIXES = {".txt", ".md", ".csv"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".gif"}


class UnsupportedDocument(ValueError):
    pass


@dataclass
class Document:
    text: str | None = None
    images: list[Attachment] = field(default_factory=list)
    source: str = ""

    @classmethod
    def from_path(cls, path: str | Path) -> Document:
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix in TEXT_SUFFIXES:
            return cls(text=path.read_text(encoding="utf-8"), source=path.name)
        if suffix in IMAGE_SUFFIXES:
            mime = mimetypes.guess_type(path.name)[0] or "image/png"
            return cls(images=[Attachment(mime, path.read_bytes())], source=path.name)
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader  # optional
            except ImportError as exc:
                raise UnsupportedDocument("PDF input needs `pip install pypdf`") from exc
            pages = [page.extract_text() or "" for page in PdfReader(str(path)).pages]
            return cls(text="\n".join(pages), source=path.name)
        raise UnsupportedDocument(f"unsupported file type: {suffix}")

    @property
    def is_visual(self) -> bool:
        return bool(self.images)

    def to_message(self, instruction: str) -> Message:
        body = instruction
        if self.text:
            body += f"\n\n<document>\n{self.text.strip()}\n</document>"
        return Message.user(body, attachments=self.images)

"""Extraction pipeline: schema-guided extraction, then business-rule verification."""

from __future__ import annotations

from dataclasses import dataclass, field

from doc_extractor.document import Document, UnsupportedDocument
from doc_extractor.schema import Invoice, check_consistency
from genai_kit import LLMClient, Message
from genai_kit.structured import FailedAttempt, generate_structured

SYSTEM = (
    "You extract invoice data. Copy values exactly as printed; never compute or guess "
    "missing numbers. Dates must be ISO 8601 (YYYY-MM-DD). Money values are strings with "
    "two decimals."
)
INSTRUCTION = "Extract the invoice in this document."


@dataclass
class ExtractionResult:
    invoice: Invoice
    issues: list[str] = field(default_factory=list)
    failed_attempts: list[FailedAttempt] = field(default_factory=list)
    rechecked: bool = False

    @property
    def needs_review(self) -> bool:
        return bool(self.issues)


class InvoiceExtractor:
    def __init__(self, client: LLMClient, *, max_attempts: int = 3, recheck: bool = True):
        self.client = client
        self.max_attempts = max_attempts
        self.recheck = recheck

    def extract(self, document: Document) -> ExtractionResult:
        if document.is_visual and not self.client.provider.supports_vision:
            raise UnsupportedDocument(
                f"provider {self.client.provider.name!r} cannot read images; "
                "use a vision-capable model or pass text"
            )
        messages = [Message.system(SYSTEM), document.to_message(INSTRUCTION)]
        result = generate_structured(
            self.client, Invoice, messages, max_attempts=self.max_attempts, label="extract"
        )
        invoice, failed = result.value, list(result.failed_attempts)
        issues = check_consistency(invoice)
        rechecked = False
        if issues and self.recheck:
            # One verification pass: show the model what does not add up.
            rechecked = True
            messages += [
                Message.assistant(invoice.model_dump_json()),
                Message.user(
                    "These values are inconsistent:\n- "
                    + "\n- ".join(issues)
                    + "\nRe-read the document and return corrected JSON. If the document "
                    "itself is inconsistent, keep the printed values."
                ),
            ]
            second = generate_structured(
                self.client, Invoice, messages, max_attempts=self.max_attempts, label="recheck"
            )
            invoice = second.value
            failed += second.failed_attempts
            issues = check_consistency(invoice)
        return ExtractionResult(invoice, issues, failed, rechecked)

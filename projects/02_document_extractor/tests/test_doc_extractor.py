import datetime as dt
import json
from decimal import Decimal
from pathlib import Path

import pytest
from doc_extractor.document import Document, UnsupportedDocument
from doc_extractor.extractor import InvoiceExtractor
from doc_extractor.mock_llm import invoice_handler, parse_date
from doc_extractor.schema import Invoice, check_consistency

from genai_kit import LLMClient, Message, ScriptedProvider

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


def make_extractor(**provider_kwargs) -> tuple[InvoiceExtractor, ScriptedProvider]:
    provider = ScriptedProvider(handler=invoice_handler, **provider_kwargs)
    return InvoiceExtractor(LLMClient(provider)), provider


def test_extracts_consistent_invoice():
    extractor, provider = make_extractor()
    result = extractor.extract(Document.from_path(SAMPLES / "invoice_harbour.txt"))
    inv = result.invoice
    assert inv.invoice_number == "INV-2026-0042"
    assert inv.invoice_date == dt.date(2026, 3, 14)
    assert inv.customer_name == "Riverside Design Studio"
    assert [i.amount for i in inv.line_items] == [
        Decimal("50.00"),
        Decimal("18.60"),
        Decimal("24.90"),
    ]
    assert inv.total == Decimal("102.85") and inv.currency == "USD"
    assert not result.needs_review and not result.rechecked
    assert len(provider.calls) == 1


def test_normalises_dates_and_currency():
    extractor, _ = make_extractor()
    inv = extractor.extract(Document.from_path(SAMPLES / "invoice_bluefin.txt")).invoice
    assert (inv.invoice_number, inv.invoice_date, inv.due_date) == (
        "BF-7781",
        dt.date(2026, 5, 2),
        dt.date(2026, 6, 1),
    )
    assert inv.currency == "EUR" and inv.tax == Decimal("121.60")


def test_inconsistent_document_is_rechecked_then_flagged():
    extractor, provider = make_extractor()
    result = extractor.extract(Document.from_path(SAMPLES / "invoice_mismatch.txt"))
    assert result.rechecked and result.needs_review
    assert any("!= total 121.30" in issue for issue in result.issues)
    assert "inconsistent" in provider.calls[-1][-1].content


def test_recheck_can_fix_a_model_mistake():
    text = (SAMPLES / "invoice_harbour.txt").read_text()
    good = json.loads(invoice_handler([Message.user(f"<document>\n{text}\n</document>")]))
    first_reply = json.dumps(dict(good, total="120.00"))  # model misreads the total once
    provider = ScriptedProvider([first_reply], handler=invoice_handler)
    result = InvoiceExtractor(LLMClient(provider)).extract(Document(text=text))
    assert result.rechecked and not result.needs_review
    assert result.invoice.total == Decimal("102.85")


def test_images_require_a_vision_provider(tmp_path):
    image = tmp_path / "scan.png"
    image.write_bytes(b"\x89PNG fake")
    doc = Document.from_path(image)
    extractor, _ = make_extractor()
    with pytest.raises(UnsupportedDocument):
        extractor.extract(doc)
    message = doc.to_message("Extract")
    assert message.attachments[0].mime_type == "image/png"


def test_check_consistency_rules():
    inv = Invoice(
        invoice_number="X",
        invoice_date="2026-01-10",
        due_date="2026-01-01",
        vendor_name="V",
        currency="usd",
        line_items=[{"description": "a", "quantity": 2, "unit_price": "1.00", "amount": "3.00"}],
        subtotal="3.00",
        tax="0",
        total="3.00",
    )
    issues = check_consistency(inv)
    assert any(i.startswith("line 1") for i in issues)
    assert "due date is before invoice date" in issues


@pytest.mark.parametrize(
    ("raw", "iso"),
    [("2026-03-14", "2026-03-14"), ("14/03/2026", "2026-03-14"), ("March 3, 2026", "2026-03-03")],
)
def test_parse_date(raw, iso):
    assert parse_date(raw) == iso

"""Demo: extract invoices from the sample documents.

Run:  python projects/02_document_extractor/demo.py [path ...]
"""

from __future__ import annotations

import sys
from pathlib import Path

from doc_extractor.document import Document
from doc_extractor.extractor import InvoiceExtractor
from doc_extractor.mock_llm import invoice_handler

from genai_kit import LLMClient, ScriptedProvider, get_provider

SAMPLES = Path(__file__).parent / "samples"


def main(argv: list[str]) -> int:
    paths = [Path(p) for p in argv] or sorted(SAMPLES.glob("*.txt"))
    client = LLMClient(get_provider(ScriptedProvider(handler=invoice_handler)))
    extractor = InvoiceExtractor(client)
    for path in paths:
        result = extractor.extract(Document.from_path(path))
        inv = result.invoice
        status = "NEEDS REVIEW" if result.needs_review else "ok"
        print(f"\n{path.name}: {status}")
        print(
            f"  {inv.vendor_name} | {inv.invoice_number} | {inv.invoice_date} | "
            f"{len(inv.line_items)} items | total {inv.total} {inv.currency}"
        )
        for issue in result.issues:
            print(f"  issue: {issue}")
    print(f"\n{client.cost.summary()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

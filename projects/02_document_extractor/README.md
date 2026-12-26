# 02 - Invoice / document extractor

**Problem.** Pull reliable fields out of semi-structured business documents (here: invoices in
three different layouts) and know when *not* to trust the result.

**Technique.** Two layers of validation:

1. **Schema** (Pydantic): types, ISO dates, `Decimal` money, currency code pattern, at least one
   line item. Failures go through the repair loop from `genai_kit.structured`.
2. **Business rules** (`check_consistency`): `qty x unit_price = amount`, items sum to subtotal,
   `subtotal + tax = total`, due date after invoice date. If a rule fails, the model gets one
   *recheck* round with the concrete discrepancy. If the document itself is wrong, the result is
   flagged `needs_review` instead of being silently "fixed".

The input interface is multimodal-ready: `Document` carries text and/or image attachments, and
`Message.attachments` become `image_url` parts for vision-capable providers. Offline, the scripted
brain reads text only, and images raise a clear `UnsupportedDocument` error.

## Run

```bash
python projects/02_document_extractor/demo.py                 # three bundled samples
python projects/02_document_extractor/demo.py my_invoice.txt  # your own text file
pytest projects/02_document_extractor
```

```
invoice_harbour.txt: ok
  HARBOUR STATIONERY CO. | INV-2026-0042 | 2026-03-14 | 3 items | total 102.85 USD
invoice_mismatch.txt: NEEDS REVIEW
  issue: subtotal 106.00 + tax 5.30 != total 121.30
```

To try a real vision model, set `GENAI_PROVIDER=openai` (see `docs/configuration.md`) and pass a
`.png`/`.jpg` scan.

## Notes

- Ask the model to *copy* numbers, not compute them. Arithmetic belongs in code, where it can be
  checked.
- `Decimal`, not `float`, for money: `0.1 + 0.2` problems are real in totals.
- The recheck round is the cheapest place to catch misreads: one extra call, only when needed.

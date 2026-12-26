"""Well-known repository locations."""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASETS = REPO_ROOT / "datasets"
HELPDESK_KB = DATASETS / "helpdesk_kb"
HELPDESK_QA = DATASETS / "helpdesk_qa.jsonl"

"""Evaluation CLI. Exits with status 1 when the system regresses against the baseline.

python -m evals.run --system v1
python -m evals.run --system v2            # fails: regression
python -m evals.run --system v1 --update-baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from evals.judge import LLMJudge, heuristic_judge_brain
from evals.runner import compare, evaluate, load_dataset, save_json, to_markdown
from evals.systems import offline_systems
from genai_kit import LLMClient, ScriptedProvider, get_provider
from genai_kit.paths import HELPDESK_KB, HELPDESK_QA
from genai_kit.retrieval import KnowledgeBase

PROJECT = Path(__file__).resolve().parents[1]
BASELINE = PROJECT / "baselines" / "v1.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", choices=["v1", "v2"], default="v1")
    parser.add_argument("--dataset", type=Path, default=HELPDESK_QA)
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument("--out", type=Path, default=PROJECT / "reports")
    args = parser.parse_args(argv)

    system = offline_systems(KnowledgeBase.from_folder(HELPDESK_KB))[args.system]
    judge = LLMJudge(LLMClient(get_provider(ScriptedProvider(handler=heuristic_judge_brain))))
    report = evaluate(args.system, system, load_dataset(args.dataset), judge)

    if args.update_baseline:
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(report.summary(), indent=2) + "\n", encoding="utf-8")
        print(f"baseline written: {args.baseline.name} (pass rate {report.pass_rate:.0%})")
        return 0

    comparison = None
    if args.baseline.exists():
        comparison = compare(report.summary(), json.loads(args.baseline.read_text("utf-8")))
    markdown = to_markdown(report, comparison)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.system}.md").write_text(markdown, encoding="utf-8")
    save_json(report, args.out / f"{args.system}.json")
    print(markdown)
    if judge.failures:
        print(f"warning: the judge failed on {judge.failures} case(s)", file=sys.stderr)
    return 0 if comparison is None or comparison.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

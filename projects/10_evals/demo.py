"""Demo: evaluate two versions of the help-desk bot and catch the regression.

Run:  python projects/10_evals/demo.py
For CI-style use with an exit code, see:  python -m evals.run --help  (from projects/10_evals)
"""

from __future__ import annotations

import json
from pathlib import Path

from evals.judge import LLMJudge, heuristic_judge_brain
from evals.runner import compare, evaluate, load_dataset
from evals.systems import offline_systems

from genai_kit import LLMClient, ScriptedProvider, get_provider
from genai_kit.paths import HELPDESK_KB, HELPDESK_QA
from genai_kit.retrieval import KnowledgeBase

BASELINE = Path(__file__).parent / "baselines" / "v1.json"


def main() -> None:
    systems = offline_systems(KnowledgeBase.from_folder(HELPDESK_KB))
    judge = LLMJudge(LLMClient(get_provider(ScriptedProvider(handler=heuristic_judge_brain))))
    dataset = load_dataset(HELPDESK_QA)
    baseline = json.loads(BASELINE.read_text(encoding="utf-8"))

    reports = {name: evaluate(name, system, dataset, judge) for name, system in systems.items()}
    metrics = list(reports["v1"].metric_means())
    print(f"{'metric':<20}" + "".join(f"{name:>10}" for name in reports))
    print(f"{'pass_rate':<20}" + "".join(f"{r.pass_rate:>10.2f}" for r in reports.values()))
    for metric in metrics:
        print(
            f"{metric:<20}"
            + "".join(f"{r.metric_means()[metric]:>10.3f}" for r in reports.values())
        )
    print(
        f"{'judge_agreement':<20}"
        + "".join(f"{r.judge_agreement():>10.2f}" for r in reports.values())
    )

    for name, report in reports.items():
        result = compare(report.summary(), baseline)
        status = "OK" if result.ok else "REGRESSION"
        print(f"\n{name} vs baseline: {status}")
        for line in result.regressions:
            print(f"  - {line}")

    print("\nWhere the judge and the must-include check disagree (worth a human look):")
    for report in reports.values():
        for case in report.cases:
            judge_ok = case.scores["judge_score"] >= 4
            if judge_ok != (case.scores["contains_all"] == 1.0):
                print(
                    f"  {report.system} {case.id}: judge={case.scores['judge_score']:.0f}, "
                    f"answer={case.answer!r}"
                )


if __name__ == "__main__":
    main()

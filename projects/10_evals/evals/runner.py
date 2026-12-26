"""Run a golden dataset through a system, score it, report and compare with a baseline."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean

from evals.judge import LLMJudge
from evals.metrics import contains_all, numbers_supported, token_f1
from evals.systems import System
from genai_kit.grounding import check_citations


def load_dataset(path: str | Path) -> list[dict]:
    rows = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("dataset ids must be unique")
    return rows


@dataclass
class CaseResult:
    id: str
    question: str
    answer: str
    scores: dict[str, float]
    judge_reason: str
    passed: bool
    tags: list[str] = field(default_factory=list)


@dataclass
class EvalReport:
    system: str
    cases: list[CaseResult]

    @property
    def pass_rate(self) -> float:
        return mean(c.passed for c in self.cases) if self.cases else 0.0

    def metric_means(self) -> dict[str, float]:
        names = self.cases[0].scores.keys() if self.cases else []
        return {n: round(mean(c.scores[n] for c in self.cases), 3) for n in names}

    def by_tag(self) -> dict[str, float]:
        tags: dict[str, list[bool]] = {}
        for case in self.cases:
            for tag in case.tags:
                tags.setdefault(tag, []).append(case.passed)
        return {t: round(mean(v), 3) for t, v in sorted(tags.items())}

    def judge_agreement(self) -> float:
        """How often the judge (score >= 4) agrees with the must-include check.

        Low agreement means one of them is miscalibrated; read the disagreeing cases.
        """
        if not self.cases:
            return 0.0
        agree = [
            (c.scores["judge_score"] >= 4) == (c.scores["contains_all"] == 1.0) for c in self.cases
        ]
        return round(mean(agree), 3)

    def summary(self) -> dict:
        return {
            "system": self.system,
            "cases": len(self.cases),
            "pass_rate": round(self.pass_rate, 3),
            "judge_agreement": self.judge_agreement(),
            "metrics": self.metric_means(),
            "passed_ids": sorted(c.id for c in self.cases if c.passed),
        }


PASS_RULE = "all must_include phrases present, judge score >= 4, faithful, citations valid"


def evaluate(name: str, system: System, dataset: list[dict], judge: LLMJudge) -> EvalReport:
    results = []
    for case in dataset:
        out = system(case["question"])
        valid, invalid = check_citations(out.answer, out.n_sources)
        verdict = judge.judge(case["question"], case["reference"], out.answer, out.context)
        scores = {
            "contains_all": contains_all(out.answer, case["must_include"]),
            "token_f1": round(token_f1(out.answer, case["reference"]), 3),
            "numbers_supported": numbers_supported(out.answer, out.context),
            # With sources the answer must cite them; with none it must not invent citations.
            "citations_ok": float(not invalid and (bool(valid) or out.n_sources == 0)),
            "judge_score": float(verdict.score) if verdict else 0.0,
            "faithful": float(verdict.faithful) if verdict else 0.0,
        }
        passed = (
            scores["contains_all"] == 1.0
            and scores["judge_score"] >= 4
            and scores["faithful"] == 1.0
            and scores["citations_ok"] == 1.0
        )
        reason = verdict.reason if verdict else "judge failed to return a verdict"
        results.append(
            CaseResult(
                case["id"], case["question"], out.answer, scores, reason, passed, case["tags"]
            )
        )
    return EvalReport(name, results)


@dataclass
class Comparison:
    regressions: list[str]
    improvements: list[str]

    @property
    def ok(self) -> bool:
        return not self.regressions


def compare(current: dict, baseline: dict, tolerance: float = 0.02) -> Comparison:
    """A regression is a metric that dropped by more than `tolerance`, or a case that used to
    pass and now fails. Newly passing cases are reported as improvements."""
    regressions, improvements = [], []
    for metric, old in baseline["metrics"].items():
        new = current["metrics"].get(metric, 0.0)
        if new < old - tolerance:
            regressions.append(f"{metric}: {old:.3f} -> {new:.3f}")
        elif new > old + tolerance:
            improvements.append(f"{metric}: {old:.3f} -> {new:.3f}")
    newly_failing = sorted(set(baseline["passed_ids"]) - set(current["passed_ids"]))
    newly_passing = sorted(set(current["passed_ids"]) - set(baseline["passed_ids"]))
    if newly_failing:
        regressions.append("cases now failing: " + ", ".join(newly_failing))
    if newly_passing:
        improvements.append("cases now passing: " + ", ".join(newly_passing))
    return Comparison(regressions, improvements)


def to_markdown(report: EvalReport, comparison: Comparison | None = None) -> str:
    s = report.summary()
    lines = [
        f"# Eval report: {report.system}",
        "",
        f"Pass rate **{s['pass_rate']:.0%}** on {s['cases']} cases. Pass rule: {PASS_RULE}.",
        "",
        f"Judge agrees with the must-include check on {s['judge_agreement']:.0%} of cases.",
        "",
        "| metric | mean |",
        "|---|---|",
        *[f"| {k} | {v:.3f} |" for k, v in s["metrics"].items()],
        "",
        "| tag | pass rate |",
        "|---|---|",
        *[f"| {k} | {v:.0%} |" for k, v in report.by_tag().items()],
    ]
    failures = [c for c in report.cases if not c.passed]
    if failures:
        lines += ["", "## Failing cases", ""]
        for c in failures:
            lines.append(
                f"- **{c.id}** {c.question}  \n  answer: {c.answer!r}  \n  judge: {c.judge_reason}"
            )
    if comparison:
        lines += ["", "## Against baseline", ""]
        lines += [f"- REGRESSION {r}" for r in comparison.regressions]
        lines += [f"- improved {i}" for i in comparison.improvements]
        if not comparison.regressions and not comparison.improvements:
            lines.append("- no change")
    return "\n".join(lines) + "\n"


def save_json(report: EvalReport, path: str | Path) -> None:
    data = {**report.summary(), "results": [asdict(c) for c in report.cases]}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

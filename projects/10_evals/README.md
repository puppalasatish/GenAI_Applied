# 10 - Evals: golden datasets, an LLM judge and regression reports

**Problem.** Changing a prompt, a model or `k` in retrieval can make answers worse in ways you
won't notice by trying a few questions by hand. I wanted a quick check that runs on every change
and fails the build when quality drops.

**Technique.** Run a fixed golden dataset through the system, score each answer several ways,
save a baseline, and compare each new run against it.

```mermaid
flowchart LR
    D[golden dataset<br/>datasets/helpdesk_qa.jsonl] --> S[system under test<br/>v1 or v2]
    S --> M[cheap metrics<br/>contains_all, token F1,<br/>numbers supported, citations]
    S --> J[LLM judge<br/>score 1-5 + faithful]
    M --> R[report]
    J --> R
    R --> C{compare with<br/>baselines/v1.json}
    C -->|regression| X[exit 1]
    C -->|ok| OK[exit 0]
```

| Layer | What it checks | Cost |
|---|---|---|
| `contains_all` | required phrases (`must_include`) are present | free |
| `token_f1` | word overlap with the reference answer | free |
| `numbers_supported` | every number in the answer also appears in the retrieved context | free |
| `citations_ok` | citations point at real sources; an answer with no sources cites none | free |
| `LLMJudge` | rubric score 1-5 plus a `faithful` flag, validated with Pydantic | one call per case |

A case passes only if all of these hold. The comparison flags a metric that drops by more than
0.02 and, more usefully, **lists the case ids that passed before and fail now**.

## Run

```bash
python projects/10_evals/demo.py           # v1 vs v2 side by side; always exits 0

cd projects/10_evals
python -m evals.run --system v1            # exit 0
python -m evals.run --system v2            # exit 1: regression
python -m evals.run --system v1 --update-baseline
```

Reports are written to `projects/10_evals/reports/` (git-ignored) as Markdown and JSON.

## Results (offline)

`v2` is a plausible "optimisation": retrieve one section instead of three and keep only the first
sentence of the answer.

| metric | v1 | v2 |
|---|---|---|
| pass rate | 0.93 | 0.79 |
| contains_all | 0.929 | 0.786 |
| judge score | 5.00 | 4.43 |
| citations ok | 1.00 | 1.00 |

The comparison reports `cases now failing: q05, q06`. Both are questions where the key fact is in
the second sentence of the section (how long the reset link lasts, how many backup codes you get).
The averages moved only a little; the case list is what tells you what broke.

## Design notes

- **Deterministic checks first, judge second.** Most regressions show up in the free metrics. The
  judge adds a view on correctness that string matching misses, but it is also a model that can be
  wrong.
- **Measure the judge too.** `judge_agreement` is how often "judge score >= 4" agrees with the
  must-include check. In the offline run they disagree on `q08`: the answer says "keeps both
  versions" but not "conflicted copy". The judge gives it 5, the phrase check fails it. Either the
  judge is lenient or the required phrase is too strict; a human should decide, which is why the
  demo prints these cases.
- **A broken judge is counted, not hidden.** If the judge returns unparseable output, the case gets
  `judge_score = 0`, `judge.failures` goes up, and the CLI prints a warning. Silently treating it as
  a pass (or a fail) would make the numbers meaningless.
- **Rubric in the system prompt, validated output.** `Verdict(score: 1..5, faithful, reason)` goes
  through `generate_structured`, so a judge that answers "7/10" is retried, then counted as failed.
- **Offline judge.** `heuristic_judge_brain` stands in for a judge model: key facts (numbers, or
  capitalised terms) from the reference plus token overlap, and a numbers-in-context check for
  faithfulness. With `GENAI_PROVIDER` set, the same `LLMJudge` uses a real model.

## Files

| File | Purpose |
|---|---|
| `evals/metrics.py` | normalise, exact match, contains_all, token F1, numbers supported |
| `evals/judge.py` | rubric, `Verdict`, `LLMJudge`, offline judge |
| `evals/systems.py` | the two versions of the help-desk QA system |
| `evals/runner.py` | `evaluate`, `EvalReport`, `compare`, Markdown/JSON output |
| `evals/run.py` | CLI with exit codes for CI |
| `baselines/v1.json` | committed baseline |

## Limits

- 14 cases is enough to show the workflow, not enough to trust small differences. With a real
  model I'd also run each case a few times and look at the spread.
- The heuristic judge is generous with paraphrases and strict with numbers. That is fine for the
  demo but it is not a substitute for spot-checking real judge verdicts by hand.

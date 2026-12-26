import json

import pytest
from evals.judge import LLMJudge, Verdict, heuristic_judge_brain
from evals.metrics import contains_all, exact_match, numbers_supported, token_f1
from evals.run import main as run_cli
from evals.runner import EvalReport, compare, evaluate, load_dataset
from evals.systems import Output, offline_systems

from genai_kit import LLMClient, Message, ScriptedProvider
from genai_kit.paths import HELPDESK_KB, HELPDESK_QA
from genai_kit.retrieval import KnowledgeBase


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase.from_folder(HELPDESK_KB)


@pytest.fixture
def judge():
    return LLMJudge(LLMClient(ScriptedProvider(handler=heuristic_judge_brain)))


def test_metrics_basics():
    assert exact_match("Hello, world! [1]", "hello world") == 1.0
    assert contains_all("Plus costs 4 USD", ["4 usd", "plus"]) == 1.0
    assert contains_all("Plus costs 4 USD", ["4 usd", "team"]) == 0.5
    assert token_f1("a b c", "a b c") == 1.0
    assert token_f1("x", "y") == 0.0
    assert numbers_supported("Valid for 60 minutes [1]", "The link lasts 60 minutes.") == 1.0
    assert numbers_supported("Valid for 90 minutes", "The link lasts 60 minutes.") == 0.0


def test_heuristic_judge_scores_good_and_bad_answers(judge):
    good = judge.judge("Q?", "Plus costs 4 USD per month.", "Plus costs 4 USD per month.", "4 USD")
    bad = judge.judge("Q?", "Plus costs 4 USD per month.", "I am not sure.", "4 USD")
    assert good.score == 5 and good.faithful
    assert bad.score <= 2


def test_judge_flags_numbers_missing_from_context(judge):
    verdict = judge.judge("Q?", "It lasts 60 minutes.", "It lasts 90 minutes.", "lasts 60 minutes")
    assert verdict.faithful is False


def test_broken_judge_is_counted_not_hidden():
    judge = LLMJudge(LLMClient(ScriptedProvider(default="I think it is fine")))
    assert judge.judge("Q?", "ref", "ans", "ctx") is None
    assert judge.failures == 1


def test_judge_output_is_validated():
    with pytest.raises(ValueError):
        Verdict(score=7, faithful=True, reason="too high")


def test_load_dataset_rejects_duplicate_ids(tmp_path):
    row = {"id": "a", "question": "q", "reference": "r", "must_include": [], "tags": []}
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_dataset(path)


def test_v1_meets_its_bar(kb, judge):
    report = evaluate("v1", offline_systems(kb)["v1"], load_dataset(HELPDESK_QA), judge)
    assert report.pass_rate >= 0.9
    assert report.metric_means()["citations_ok"] == 1.0
    assert judge.failures == 0


def test_v2_regression_is_detected(kb, judge):
    systems = offline_systems(kb)
    dataset = load_dataset(HELPDESK_QA)
    v1 = evaluate("v1", systems["v1"], dataset, judge).summary()
    v2 = evaluate("v2", systems["v2"], dataset, judge).summary()
    result = compare(v2, v1)
    assert not result.ok
    assert any("now failing" in line for line in result.regressions)
    assert compare(v1, v1).ok


def test_idk_answer_with_no_sources_is_not_a_citation_error(judge):
    dataset = [{"id": "x", "question": "q", "reference": "r", "must_include": [], "tags": []}]
    report = evaluate("idk", lambda q: Output("I don't know.", "", 0), dataset, judge)
    assert isinstance(report, EvalReport)
    assert report.cases[0].scores["citations_ok"] == 1.0


def test_cli_exit_codes(tmp_path):
    baseline = tmp_path / "base.json"
    common = ["--baseline", str(baseline), "--out", str(tmp_path / "reports")]
    assert run_cli(["--system", "v1", "--update-baseline", *common]) == 0
    assert run_cli(["--system", "v1", *common]) == 0
    assert run_cli(["--system", "v2", *common]) == 1
    assert (tmp_path / "reports" / "v2.md").exists()


def test_message_roundtrip_used_by_judge():
    assert Message.user("x").to_dict()["role"] == "user"

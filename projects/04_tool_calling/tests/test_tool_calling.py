import pytest
from tool_calling.agent import run_tool_loop
from tool_calling.mock_llm import tool_brain
from tool_calling.tools import registry, safe_eval

from genai_kit import Completion, LLMClient, Message, ScriptedProvider, ToolCall


def run(request: str, script=None):
    provider = ScriptedProvider(script, handler=tool_brain)
    client = LLMClient(provider)
    return run_tool_loop(client, registry, [Message.user(request)]), client


def test_schemas_are_generated_from_type_hints():
    schema = registry.get("convert_currency").schema
    assert schema["parameters"]["required"] == ["amount", "from_currency", "to_currency"]
    assert schema["parameters"]["properties"]["amount"]["type"] == "number"
    unit = registry.get("get_weather").schema["parameters"]["properties"]["unit"]
    assert unit["enum"] == ["celsius", "fahrenheit"]


@pytest.mark.parametrize(
    ("expr", "value"), [("2 + 3 * 4", 14), ("(1 + 1) ^ 3", 8), ("-7 // 2", -4), ("10 % 4", 2)]
)
def test_safe_eval(expr, value):
    assert safe_eval(expr) == value


@pytest.mark.parametrize("expr", ["__import__('os')", "a + 1", "2 ** 1000", "[1, 2]"])
def test_safe_eval_rejects_non_arithmetic(expr):
    with pytest.raises(ValueError):
        safe_eval(expr)


def test_parallel_tool_calls_then_answer():
    result, client = run("What's the weather in London, and convert 100 USD to EUR?")
    assert result.stopped_reason == "final" and result.steps == 2
    assert [r.name for r in result.tool_results] == ["get_weather", "convert_currency"]
    assert "London is 12 C" in result.answer and "92.59 EUR" in result.answer
    assert len(client.tracer.find("tool.get_weather")) == 1


def test_tool_errors_are_reported_not_raised():
    result, _ = run("What's the weather in Atlantis?")
    assert result.tool_errors and "no weather data" in result.answer


def test_model_recovers_from_bad_arguments():
    bad = Completion(tool_calls=[ToolCall("bad_0", "calculate", {"expr": "6 * 7"})])
    result, _ = run("Calculate 6 * 7", script=[bad])
    assert "invalid arguments" in result.tool_results[0].content
    assert result.tool_results[-1].ok and result.answer == "6 * 7 = 42."


def test_step_limit_and_repeat_guard():
    looping = Completion(tool_calls=[ToolCall("c", "calculate", {"expression": "1+1"})])
    client = LLMClient(ScriptedProvider(default=None, handler=lambda m, t: looping))
    result = run_tool_loop(client, registry, [Message.user("x")], max_steps=4)
    assert result.stopped_reason == "max_steps"
    assert [r.ok for r in result.tool_results] == [True, True, False, False]


def test_plain_answer_without_tools():
    result, _ = run("Tell me a joke")
    assert result.steps == 1 and not result.tool_results

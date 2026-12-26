import textwrap

import pytest
from code_explorer.ask import Explorer, parse_question
from code_explorer.cli import main as cli
from code_explorer.index import CodeIndex
from code_explorer.mock_llm import explorer_brain

from genai_kit import LLMClient, ScriptedProvider

FILES = {
    "shop/__init__.py": "",
    "shop/models.py": '''
        TAX_RATE = 0.2

        class Cart:
            """A shopping cart."""

            def __init__(self):
                self.items = []

            def add(self, item: "Item") -> None:
                self.items.append(item)

            def total(self) -> float:
                return sum(i.price for i in self.items) * (1 + TAX_RATE)

        async def fetch_cart(cart_id: int) -> Cart:
            return Cart()
        ''',
    "shop/checkout.py": """
        from shop.models import Cart as ShopCart

        def checkout(cart: ShopCart) -> float:
            amount = cart.total()
            return round(amount, 2)

        def quick_checkout():
            cart = ShopCart()
            return checkout(cart)
        """,
    "shop/broken.py": "def oops(:\n",
    ".venv/ignored.py": "def should_not_be_indexed(): pass\n",
}


@pytest.fixture
def index(tmp_path):
    for rel, text in FILES.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text), encoding="utf-8")
    return CodeIndex.build(tmp_path)


def test_definitions_have_qualnames_kinds_and_signatures(index):
    (total,) = index.where_defined("Cart.total")
    assert total.qualname == "shop.models.Cart.total"
    assert total.kind == "method" and total.signature == "total(self) -> float"
    assert index.where_defined("fetch_cart")[0].kind == "async function"
    assert index.where_defined("TAX_RATE")[0].kind == "constant"
    assert index.where_defined("Cart")[0].doc == "A shopping cart."


def test_excludes_and_parse_errors(index):
    assert index.where_defined("should_not_be_indexed") == []
    assert "shop/broken.py" in index.errors


def test_import_aliases_resolve_to_original_name(index):
    refs = index.where_used("Cart")
    places = {(r.file, r.kind) for r in refs}
    assert ("shop/checkout.py", "import") in places
    assert ("shop/checkout.py", "call") in places  # ShopCart() counts as a use of Cart
    assert ("shop/checkout.py", "name") in places  # annotation `cart: ShopCart`


def test_callers_and_outline(index):
    assert index.callers("checkout") == ["shop.checkout.quick_checkout"]
    assert index.callers("total") == ["shop.checkout.checkout"]
    outline = [d.name for d in index.outline("models.py")]
    assert outline == ["TAX_RATE", "Cart", "__init__", "add", "total", "fetch_cart"]


def test_fuzzy_search_matches_name_parts(index):
    assert index.search("how is the shopping cart fetched")[0].name == "fetch_cart"


@pytest.mark.parametrize(
    ("question", "tool", "args"),
    [
        ("Where is `Cart.total` defined?", "find_definition", {"name": "Cart.total"}),
        ("what does checkout do", "find_definition", {"name": "checkout"}),
        ("Who calls checkout?", "find_callers", {"name": "checkout"}),
        ("where is Cart called", "find_usages", {"name": "Cart", "kind": "call"}),
        ("Where is TAX_RATE used?", "find_usages", {"name": "TAX_RATE"}),
        ("What is in shop/models.py?", "file_outline", {"path": "shop/models.py"}),
        ("Explain the checkout flow", None, None),
    ],
)
def test_question_rules(question, tool, args):
    parsed = parse_question(question)
    assert (parsed is None) if tool is None else parsed == (tool, args)


def test_rules_answer_without_the_model(index):
    provider = ScriptedProvider()  # would raise if called
    answer = Explorer(index, LLMClient(provider)).ask("Where is Cart defined?")
    assert answer.route == "rules"
    assert answer.text.startswith("shop/models.py:4 class shop.models.Cart")
    assert provider.calls == []


def test_llm_route_uses_tools(index):
    client = LLMClient(ScriptedProvider(handler=explorer_brain(index.names())))
    answer = Explorer(index, client).ask("Which functions use quick_checkout or fetch_cart?")
    assert answer.route == "llm"
    assert answer.tool_calls[0].startswith("find_usages")
    plain = Explorer(index, client).ask("Which setting holds the tax rate?")
    assert plain.tool_calls[0].startswith("search_code")
    assert "TAX_RATE" in plain.text


def test_tool_loop_is_bounded(index):
    from genai_kit import Completion, ToolCall

    looping = Completion(tool_calls=[ToolCall("c", "find_definition", {"name": "Cart"})])
    client = LLMClient(ScriptedProvider(handler=lambda m, t: looping))
    answer = Explorer(index, client, max_steps=3).ask("tell me about carts")
    assert answer.text.startswith("Stopped") and len(answer.tool_calls) == 3


def test_cli(index, capsys):
    assert cli([str(index.root), "Who calls checkout?"]) == 0
    out = capsys.readouterr().out
    assert "shop.checkout.quick_checkout" in out and "skipped shop/broken.py" in out

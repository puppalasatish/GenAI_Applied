"""Repository-wide pytest configuration.

Every test runs against the offline scripted provider, even if the developer's
shell has real provider credentials exported.
"""

import pytest


@pytest.fixture(autouse=True)
def _force_offline_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GENAI_PROVIDER", "mock")

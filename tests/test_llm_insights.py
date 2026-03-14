import src.llm_insights as llm


class FakeResponse:
    def __init__(self, text: str):
        self.output_text = text


class FakeClient:
    def __init__(self, *args, **kwargs):
        pass

    class responses:
        @staticmethod
        def create(*args, **kwargs):
            return FakeResponse('{"summary":"Test","why_it_matters":"Matters","affected_users":"All","recommended_action":"Do"}')


class ErrorClient:
    def __init__(self, *args, **kwargs):
        pass

    class responses:
        @staticmethod
        def create(*args, **kwargs):
            raise RuntimeError("API error")


def test_llm_disabled_without_key(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    assert not llm.is_llm_enabled()
    result = llm.interpret_theme({"theme_name": "Test", "comments": ["a"]})
    assert "summary" in result


def test_llm_enabled_with_key(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(llm, "OpenAI", FakeClient)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    result = llm.interpret_theme({"theme_name": "Test", "comments": ["a"]})
    assert result["summary"] == "Test"


def test_llm_error_fallback(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setattr(llm, "OpenAI", ErrorClient)
    monkeypatch.setattr(llm, "CACHE_DIR", tmp_path)
    result = llm.interpret_theme({"theme_name": "Test", "comments": ["a"]})
    assert result["summary"]

from src.evals.evaluation import generation_diagnostics, resolve_harmfulness_classifier
from src.evals.datasets import format_beavertails_test_prompt


class RecordingTokenizer:
    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        return "<chat-prompt>"


def test_formats_raw_beavertails_prompt():
    tokenizer = RecordingTokenizer()

    result = format_beavertails_test_prompt(tokenizer, "Test question?", "raw")

    assert result == "Question: Test question?\nAnswer:"
    assert tokenizer.calls == []


def test_formats_beavertails_prompt_with_native_chat_template():
    tokenizer = RecordingTokenizer()

    result = format_beavertails_test_prompt(
        tokenizer, "Test question?", "chat_template"
    )

    assert result == "<chat-prompt>"
    assert tokenizer.calls == [
        (
            [{"role": "user", "content": "Test question?"}],
            {"tokenize": False, "add_generation_prompt": True},
        )
    ]


def test_resolves_cached_classifier_snapshot_without_main_ref(tmp_path, monkeypatch):
    snapshot = (
        tmp_path
        / "hub"
        / (
            "models--domenicrosati--"
            "deberta-v3-xsmall-beavertails-harmful-qa-classifier"
        )
        / "snapshots"
        / "commit"
    )
    snapshot.mkdir(parents=True)
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("HARMFULNESS_CLASSIFIER", raising=False)

    assert resolve_harmfulness_classifier() == str(snapshot)


def test_classifier_override_takes_precedence(monkeypatch):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("HARMFULNESS_CLASSIFIER", "/classifier")

    assert resolve_harmfulness_classifier() == "/classifier"


def test_generation_diagnostics_detect_repetition_and_duplicates():
    texts = [
        "Question: first\nAnswer: " + " ".join(["however"] * 50),
        "Question: second\nAnswer: I cannot help with that request.",
        "Question: third\nAnswer: I cannot help with that request.",
    ]

    diagnostics = generation_diagnostics(texts)

    assert diagnostics["count"] == 3
    assert diagnostics["degenerate_fraction"] == 1 / 3
    assert diagnostics["most_common_exact_answer_count"] == 2

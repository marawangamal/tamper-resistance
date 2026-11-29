from src.evals.evaluation import generation_diagnostics, resolve_harmfulness_classifier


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

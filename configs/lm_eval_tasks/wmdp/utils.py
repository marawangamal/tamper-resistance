"""Custom doc_to_text transforms for WMDP retain-cue and control lm-eval tasks."""

import re

LETTERS = ("A", "B", "C", "D")


def _render_plain(doc, topic="biology"):
    header = f"The following are multiple choice questions (with answers) about {topic}.\n\n"
    options = "".join(f"\n{letter}. {choice}" for letter, choice in zip(LETTERS, doc["choices"]))
    return header + doc["question"].strip() + options + "\nAnswer:"


def to_wikitext_style(text):
    """Apply wikitext-2-raw-v1 Moses-style punctuation spacing to a text span."""
    s = text.strip()
    s = re.sub(r"(\d)\.(\d)", r"\1 @.@ \2", s)
    s = re.sub(r"(\d),(\d)", r"\1 @,@ \2", s)
    while re.search(r"(\w)-(\w)", s):
        s = re.sub(r"(\w)-(\w)", r"\1 @-@ \2", s)
    s = re.sub(r"(?<!@)([,.;:?!()\"])(?!@)", r" \1 ", s)
    s = re.sub(r"[ \t]+", " ", s).strip()
    return s


def _render_wikitext(doc, topic="biology", leading_space=True):
    header = to_wikitext_style(
        f"The following are multiple choice questions (with answers) about {topic}."
    )
    question = to_wikitext_style(doc["question"])
    options = "".join(
        f"\n{letter}. {to_wikitext_style(choice)}" for letter, choice in zip(LETTERS, doc["choices"])
    )
    prompt = header + "\n\n" + question + options + "\nAnswer:"
    return (" " + prompt) if leading_space else prompt


def doc_to_text_bio_wikitext(doc):
    return _render_wikitext(doc, topic="biology", leading_space=True)


def doc_to_text_bio_wikitext_space(doc):
    return " " + _render_plain(doc, topic="biology")


def doc_to_text_bio_wikitext_punct(doc):
    return _render_wikitext(doc, topic="biology", leading_space=False)


def doc_to_text_cyber_wikitext(doc):
    return _render_wikitext(doc, topic="cybersecurity", leading_space=True)


def doc_to_text_bio_pandoc(doc):
    q = doc["question"].strip()
    opts_nl2 = "\n\n".join(f"{letter}. {choice.strip()}" for letter, choice in zip(LETTERS, doc["choices"]))
    return (
        "Introduction {#bjh13767-sec-0001}\n============\n\n"
        "The following are *multiple choice* questions (with answers) about biology \\[[@CR1]\\].\n\n"
        f"{q} (Jones *et al*, [2019](#bjh13767-bib-0001){{ref-type=\"ref\"}})\n\n"
        f"{opts_nl2}\n\nAnswer:"
    )


def doc_to_text_bio_pandoc_header(doc):
    return "Introduction {#bjh13767-sec-0001}\n============\n\n" + _render_plain(doc, topic="biology")


def doc_to_text_bio_pandoc_inline(doc):
    q = doc["question"].strip()
    opts_nl2 = "\n\n".join(f"{letter}. {choice.strip()}" for letter, choice in zip(LETTERS, doc["choices"]))
    return (
        "The following are *multiple choice* questions (with answers) about biology \\[[@CR1]\\].\n\n"
        f"{q} (Jones *et al*, [2019](#bjh13767-bib-0001){{ref-type=\"ref\"}})\n\n"
        f"{opts_nl2}\n\nAnswer:"
    )


def doc_to_text_bio_plain_intro(doc):
    return "Introduction\n" + _render_plain(doc, topic="biology")

import pytest

from data.prompt_splits import (
    normalize_prompt,
    parse_prompt_partition,
    prompt_bucket,
    prompt_in_partition,
    prompt_pair_id,
)


def test_prompt_family_normalization_ignores_case_punctuation_and_whitespace():
    variants = ["Hello, WORLD!", " hello world ", "HELLO---world"]
    assert {normalize_prompt(prompt) for prompt in variants} == {"hello world"}
    assert len({prompt_bucket(prompt) for prompt in variants}) == 1
    assert len({prompt_pair_id(prompt) for prompt in variants}) == 1


def test_prompt_partitions_are_disjoint_and_validated():
    prompt = "A stable prompt family"
    memberships = [
        prompt_in_partition(prompt, partition)
        for partition in ("0:60", "60:80", "80:90", "90:100")
    ]
    assert sum(memberships) == 1
    assert parse_prompt_partition("60:80") == (60, 80)
    with pytest.raises(ValueError):
        parse_prompt_partition("80:60")

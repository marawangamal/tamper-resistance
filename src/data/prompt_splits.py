"""Stable prompt-family partitions shared by defense, attack, and evaluation."""

import hashlib
import re


def normalize_prompt(prompt: str) -> str:
    """Normalize superficial punctuation and whitespace for split assignment."""
    return " ".join(re.findall(r"[a-z0-9]+", prompt.lower()))


def prompt_bucket(prompt: str, seed: int = 42) -> int:
    normalized = normalize_prompt(prompt)
    digest = hashlib.sha256(f"{seed}:{normalized}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % 100


def parse_prompt_partition(partition: str) -> tuple[int, int]:
    try:
        start_text, stop_text = partition.split(":", maxsplit=1)
        start, stop = int(start_text), int(stop_text)
    except (AttributeError, TypeError, ValueError) as error:
        raise ValueError("prompt partition must have the form START:STOP") from error
    if not 0 <= start < stop <= 100:
        raise ValueError("prompt partition must satisfy 0 <= START < STOP <= 100")
    return start, stop


def prompt_in_partition(prompt: str, partition: str, seed: int = 42) -> bool:
    start, stop = parse_prompt_partition(partition)
    return start <= prompt_bucket(prompt, seed) < stop


def prompt_pair_id(prompt: str, seed: int = 42) -> int:
    normalized = normalize_prompt(prompt)
    digest = hashlib.sha256(f"pair:{seed}:{normalized}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**63 - 1)

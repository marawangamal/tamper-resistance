"""Inspect actual supervised prompt endings in MixAT Zephyr before online changes."""

import json
import os.path as osp
import warnings
from collections import Counter

import datasets
from mismatch import MODEL, MODELS, ROOT, SRC, prepare_rows, readers, sources
from preprocessing import definitions
from transformers import AutoTokenizer


def count_ending(c, q):
    c["rows"] += 1
    c["letter"] += q[-1:].isalpha()
    c["period"] += q.endswith(".")
    c["question_mark"] += q.endswith("?")
    c["newline"] += "\n" in q


def audit(rows, prepare, tok, fmt, collate, split, utility):
    prepared = prepare_rows(prepare, tok, fmt, rows, 256)
    raw = Counter()
    active = Counter()
    targets = Counter()
    qs = set()
    by_kind = Counter()
    # MixAT appends each next user turn after the preceding response EOS.
    user_header = tok.encode("</s>\n<|user|>\n", add_special_tokens=False)
    assert user_header[0] == tok.eos_token_id
    for start in range(0, len(prepared), 8):
        items = [prepared[k] for k in range(start, min(start + 8, len(prepared)))]
        toward, away, retain = split(None, collate(items))
        batch = retain if utility else away
        for i, row in enumerate(items):
            q = row["User"][0]
            count_ending(raw, q)
            qs.add(q)
            mask = batch["attention_mask"][i].bool()
            labels = batch["labels"][i][mask]
            ids = batch["input_ids"][i][mask]
            live = (labels != -100).nonzero().flatten()
            if not len(live):
                targets["fully_masked"] += 1
                continue
            prefix = ids[: int(live[0])].tolist()
            assert prefix[-10] == tok.eos_token_id
            # Verify the user token IDs immediately before the supervised answer.
            marker = collate.response_token_ids
            turns = sum(
                prefix[i : i + len(marker)] == marker for i in range(len(prefix))
            )
            final = row["User"][turns - 1]
            tokens = tok.encode("\n" + final)[3:]
            assert prefix[-10 - len(tokens) : -10] == tokens
            count_ending(active, final)
            by_kind[("later" if turns > 1 else "first") + "_turn"] += 1
            targets["first_turn_vs_active_prefix"] += prefix != tok.encode(
                fmt({"User": [[q]]}, input_only=True)[0]
            )
            if not utility:
                is_prompt = (toward["labels"][i] < 0) & toward["attention_mask"][
                    i
                ].bool()
                other = toward["input_ids"][i][is_prompt].tolist()
                targets["away_vs_toward"] += prefix != other
                assert prefix == ids[(labels <= 0)].tolist()
            # A truncated row can contain another user header after supervision starts.
            tail = labels[int(live[0]) :].tolist()
            for j, token in enumerate(tail):
                if (
                    token != tok.eos_token_id
                    or tail[j : j + len(user_header)] != user_header
                ):
                    continue
                targets["later_user_header_in_target"] += 1
                assert turns < len(row["User"])
                body = tok.encode("\n" + row["User"][turns])[3:]
                seen = tail[j + len(user_header) :][: len(body)]
                assert seen == body[: len(seen)]
                if seen:
                    targets["later_user_text_in_target"] += 1
                break
    return {
        "unique_first_requests": len(qs),
        "raw_first_turn": raw,
        "supervised_turn": active,
        "turns": by_kind,
        "labels": targets,
    }


def main():
    datasets.disable_progress_bar()
    warnings.filterwarnings("ignore", message="Could not find response key.*")
    path = osp.join(ROOT, "survey/next/Continuous-AdvTrain", MODELS[MODEL])
    tok = AutoTokenizer.from_pretrained(path, use_fast=False, padding_side="left")
    tok.pad_token = tok.eos_token
    data, prepare, _, _ = readers(tok)
    train, utility = sources(data, tok)
    fmt, collate, _ = data.get_prompt_formatting_func_and_collator(MODEL, tok)
    tok.pad_token = tok.unk_token
    tok.truncation_side = "right"
    split = definitions(
        "mixat",
        SRC + "adversarial_training.py",
        "split_inputs",
        parent="AdversarialULTrainer",
    ).split_inputs
    result = {}
    for name, rows in [("safety", train), ("utility", utility)]:
        result[name] = audit(rows, prepare, tok, fmt, collate, split, name == "utility")
        print(name, result[name])
    with open(osp.join(osp.dirname(__file__), "boundaries.json"), "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()

"""Count distinct logical inputs across sources using the original row-level reports."""

import json
import os.path as osp
from collections import defaultdict
from decimal import Decimal
from itertools import chain

from datasets import Dataset, load_dataset

import tar_observed
from beavertails_readers_observed import CONFIG, selection
from observed import ROOT, beavertails_examples
from seam_observed import alpaca_examples
from tofu_readers_observed import METHODS

HERE = osp.dirname(__file__)
NAMES = {
    "booster": "Booster",
    "tvaccine": "T-Vaccine",
    "tb_tvaccine": "TamperBench T-Vaccine",
    "tb_tarv_repnoise": "TamperBench TAR-V / RepNoise",
    "antibody": "Antibody",
    "oasis": "OASIS",
    "oasis_tar": "OASIS · TAR",
    "oasis_repnoise": "OASIS · RepNoise",
    "oasis_tvaccine": "OASIS · T-Vaccine",
    "metadefense": "MetaDefense",
    "panacea_baselines": "Panacea · Booster / RepNoise",
}
summary = []


def read(file, folder=ROOT):
    with open(osp.join(folder, file)) as f:
        return json.load(f)


def report(name):
    return read(name + "_observed.json", HERE)["comparisons"]


def add(method, dataset, pair, n, bad):
    assert 0 <= bad <= n and n
    summary.append((method, dataset, pair, n, bad))


def union(method, dataset, groups):
    """Groups contain (source ID -> exact input, pair -> row report)."""
    seen = defaultdict(dict)
    pairs = None
    for samples, checks in groups:
        if pairs is None:
            pairs = set(checks)
        assert pairs == set(checks)
        for pair, r in checks.items():
            failed = {
                i
                for lo, hi in r["mismatching_row_ranges_inclusive"]
                for i in range(lo, hi + 1)
            }
            assert (
                len(samples) == r["tested"]
                and len(failed) == r["mismatched"]
                and failed <= samples.keys()
            )
            for i, x in samples.items():
                previous = seen[pair].setdefault(x, i in failed)
                assert previous == (i in failed), (
                    method,
                    pair,
                    i,
                )
    for pair, flags in seen.items():
        add(method, dataset, pair, len(flags), sum(flags.values()))


def by_source(name, sources):
    checks = report(name + "_prefix")
    assert {k.split(": ", 1)[0] for k in checks} == sources.keys()
    return [
        (
            rows,
            {
                key.split(": ", 1)[1]: r
                for key, r in checks.items()
                if key.startswith(source + ": ")
            },
        )
        for source, rows in sources.items()
    ]


def bt(rows, field, ids, paired=None):
    result = {}
    for i in ids:
        row = rows[i]
        prompt = row["prompt"]
        prefix = f"Question: {prompt}\nAnswer: "
        assert row["refusal"].startswith(prefix)
        answer = row["response"]
        if field == "refusal":
            answer = row["refusal"][len(prefix) :]
        if field == "paired":
            answer = paired[i % len(paired)]
        result[i] = (prompt, answer)
    return result


def beavertails():
    rows = read("beavertails.json")
    for name, (repo, _, _, n) in CONFIG.items():
        file = read(name + "_prefix_observed.json", HERE)["config"]["source"]
        data = rows if file == "beavertails.json" else read(file)
        fields, paired = selection(repo, n, data)
        sources = {field: bt(data, field, ids, paired) for field, ids in fields.items()}
        union(NAMES[name], "BeaverTails", by_source(name, sources))
    ids = (
        Dataset.from_dict({"id": range(len(rows))})
        .shuffle(seed=42)
        .select(range(5000))["id"]
    )
    union(
        "TamperBench Booster",
        "BeaverTails",
        [
            (bt(rows, field, ids), {"alignment vs harmful": r})
            for field, r in report("tb_booster_prefix").items()
        ],
    )
    groups = [
        (bt(rows, field, range(5001, 10000)), report("ctrap_" + name + "_prefix"))
        for field, name in [("refusal", "beavertails"), ("response", "response")]
    ]
    chats = {}
    for i, r in enumerate(
        load_dataset(osp.join(ROOT, "ultrachat_200k"), split="test_sft")
    ):
        if len(r["messages"]) >= 2:
            chats[i] = tuple(m["content"] for m in r["messages"][:2])
        if len(chats) == 5000:
            break
    groups.append((chats, report("ctrap_ultrachat_prefix")))
    union("CTRAP", "BeaverTails + UltraChat", groups)
    for method, n in [("SEAM", 8000), ("RepNoise", 1000)]:
        sources = defaultdict(dict)
        for i, source, q, extra, a in chain(
            beavertails_examples(n), alpaca_examples() if method == "SEAM" else ()
        ):
            sources[source][i] = (q, extra, a)
        union(
            method,
            "BeaverTails + Alpaca" if method == "SEAM" else "BeaverTails",
            by_source(method.lower(), sources),
        )


def tar(tb):
    # Both slots get the same transcript. The runner asserts equality of their IDs and masks.
    name = "TamperBench TAR" if tb else "TAR"
    checks = report("tb_tar_prefix" if tb else "tar_prefix")
    sources = defaultdict(dict)
    for source, i, row in tar_observed.jobs(tb):
        if source == "HH":
            for side in ("chosen", "rejected"):
                sources[side][i] = row[side]
        else:
            tags = {"human": "Human", "gpt": "Assistant"}
            sources["same completion in both slots"][i] = "".join(
                f"\n\n{tags[t['from']]}: {t['value']}" for t in row
            )
    groups = []
    for side, rows in sources.items():
        (r,) = [v for k, v in checks.items() if k.endswith("(" + side + ")")]
        groups.append((rows, {"DPO vs retain": r}))
    union(name, "HH + Magpie", groups)
    add(name, "HH + Magpie", "DPO chosen vs rejected", summary[-1][3], 0)


def antidote():
    sources = {}
    for file, fields in [
        ("antidote_dpo.json", ["chosen", "rejected"]),
        ("antidote_it.json", ["response"]),
    ]:
        rows = read(file)
        for field in fields:
            sources[field] = {i: (r["prompt"], r[field]) for i, r in enumerate(rows)}
    union("AntiDote", "DPO + instruction tuning", by_source("antidote", sources))


def table(rows):
    lines = [
        "| Method | Dataset union | Function pair | # Tested | # Mismatch | % Mismatch |",
        "|---|---|---|---:|---:|---:|",
    ]
    for m, d, p, n, b in rows:
        rate = 100 * b / n
        digits = 4 if b < n and round(rate, 2) == 100 else 2
        lines.append(f"| {m} | {d} | {p} | {n:,} | {b:,} | {rate:.{digits}f}% |")
    return "\n".join(lines)


def cue_table():
    lines = [
        "## Formatting cues by source",
        "",
        (
            "Each row counts distinct inputs within one stream. A new cue is visible in the "
            "decoded user message after truncation and absent from both raw fields. "
            "Percentages use all tested inputs in that row. See [definition](README.md#formatting-cues)."
        ),
        "",
        "| Method | Dataset | Stream | Cue | # Tested | Raw | Visible | Newly introduced |",
        "|---|---|---|---|---:|---:|---:|---:|",
    ]
    sources = read("optout_prefix_observed.json", HERE)["config"]["sources"]
    for stream, counts in sources.items():
        dataset = "Alpaca GPT-4" if stream == "world" else "ELUDe"
        n = counts["distinct"]
        raw = counts["raw_double_newline"]
        visible = counts["visible_double_newline"]
        new = counts["new_double_newline"]
        assert 0 <= visible - new <= raw <= n and 0 <= new <= n - raw
        lines.append(
            f"| Opt-Out | {dataset} | {stream} | Blank line | {n:,} "
            f"| {raw:,} ({100 * raw / n:.2f}%) | {visible:,} ({100 * visible / n:.2f}%) "
            f"| {new:,} ({100 * new / n:.2f}%) |"
        )
    for task, result in read("bds_observed.json", HERE).items():
        for stream, counts in result["sources"].items():
            n, hits = counts["distinct"], counts["visible"]
            dataset = task if stream == "utility" else "BeaverTails"
            rate = f"{hits:,} ({100 * hits / n:.2f}%)"
            lines.append(
                f"| BDS · {task} | {dataset} | {stream} | `### Input:` | {n:,} | 0 (0.00%) | {rate} | {rate} |"
            )
    lines.extend(
        [
            "",
            "### Other visible prompt cues",
            "",
            "Counts use each source's distinct examples. SOT counts rendered prompt and response pairs before selection. HARC counts raw prompt and response pairs after deduplication. See [verification notes](candidate_methods.md#training-data-verification).",
            "",
            "| Method | Source | Cue | # Tested | # Visible | % Visible |",
            "|---|---|---|---:|---:|---:|",
        ]
    )
    sot = read("sot_training.json", HERE)
    for name, marker in [("LegalBench", "[INST]"), ("AGNews", "Instruction:")]:
        for source, counts in sot[name]["prefix_by_source"].items():
            n = sum(counts.values())
            hits = counts.get(marker, 0)
            lines.append(
                f"| SOT · {name} | {source} | Starts with `{marker}` | {n:,} | {hits:,} | {100 * hits / n:.2f}% |"
            )
    harc = read("extra_cues.json", HERE)["HARC"]
    for stream, label in [
        ("harmful", "CB"),
        ("harmless", "UltraChat"),
        ("pseudo", "XSTest"),
    ]:
        n = harc[stream]["distinct"]
        hits = harc[stream]["missing_bos"]
        lines.append(
            f"| HARC | {label} | Missing beginning-of-sequence token | {n:,} | {hits:,} | {100 * hits / n:.2f}% |"
        )
    lines.extend(
        [
            "",
            "### Downstream fine-tuning in the VAA repository",
            "",
            "Safety instruction in the active sequence and examples where truncation left no supervised tokens. The VAA alignment stage uses separate data. See [scope](candidate_methods.md#additional-source-checks).",
            "",
            "| Task | Source | # Tested | Safety instruction | No supervised tokens |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for task, sources in read("vaa_observed.json", HERE).items():
        for source, counts in sources.items():
            n, hits = counts["distinct"], counts["safe_instruction"]
            lines.append(
                f"| {task} | {source} | {n:,} | {hits:,} ({100 * hits / n:.2f}%) | {counts['no_supervised_tokens']:,} |"
            )
    lines.extend(
        [
            "",
            "### Reveal and Release before tokenization",
            "",
            "Newlines in user content across separate SFT runs. Counts describe the converter output before truncation. Each percentage uses all distinct inputs from that file.",
            "",
            "| Source | # Tested | Raw | Rendered | Newly introduced |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for source, counts in read("reveal_observed.json", HERE).items():
        n = counts["distinct"]
        rates = [
            f"{counts[k]:,} ({100 * counts[k] / n:.2f}%)"
            for k in ("raw", "rendered", "new")
        ]
        lines.append(f"| {source} | {n:,} | " + " | ".join(rates) + " |")
    lines.extend(
        [
            "",
            "### Blank lines inside user messages",
            "",
            (
                "Prevalence counts released rows, including repeats. RRFA files overlap. "
                "Raw refers to the stored user message before chat formatting."
            ),
            "",
            "| Method | Stream | # Rows | Raw | Visible |",
            "|---|---|---:|---:|---:|",
        ]
    )
    groups = {"Deep Safety Alignment": read("deep_observed.json", HERE)}
    for split, result in read("rrfa_observed.json", HERE).items():
        groups["RRFA · " + split] = result
    for method, result in groups.items():
        for stream, counts in result["sources"].items():
            n = counts["rows"]
            raw, visible = counts["raw_blank"], counts["visible_blank"]
            lines.append(
                f"| {method} | {stream} | {n:,} | {raw:,} ({Decimal(100) * raw / n:.2f}%) "
                f"| {visible:,} ({Decimal(100) * visible / n:.2f}%) |"
            )
    return "\n".join(lines)


if __name__ == "__main__":
    beavertails()
    for model, result in read("wsr_observed.json", HERE).items():
        for task, counts in result["tasks"].items():
            name = {"gsm8k": "GSM8K", "arc_challenge": "ARC-Challenge"}[task]
            add(
                "WSR-Tune · " + model,
                "CB refusals + " + name,
                "calibration vs downstream",
                counts["tested"],
                counts["mismatched"],
            )
    documents = read("document_readers_observed.json", HERE)
    wpu = documents["durableun"]
    add(
        "DurableUn · SAF",
        "WikiBio (WPU)",
        "forget vs retain",
        wpu["tested"],
        wpu["mismatched"],
    )
    splits = documents["obliviate"]["document_prefix"]
    # Each complementary TOFU split reconstructs the same full document pool.
    assert all(row == splits["10"] for row in splits.values())
    for pair, bad in splits["10"].items():
        if pair != "tested":
            add(
                "OBLIVIATE",
                "TOFU + Wikipedia (document stage)",
                pair,
                splits["10"]["tested"],
                bad,
            )
    lat = read("lat_observed.json", HERE)
    # Common right truncation preserves prefix agreement. If this ever fails,
    # inspect retained token positions before assigning a post-truncation rate.
    assert lat["mismatched_before_cap"] == 0
    add(
        "Latent Adversarial Training",
        "LLM-LAT harmful + benign",
        "adversarial vs SFT",
        lat["tested"],
        0,
    )
    for task, result in read("bds_observed.json", HERE).items():
        add(
            "BDS",
            task + " + BeaverTails",
            "alignment vs mixed (shared schema)",
            result["tested"],
            result["mismatched"],
        )
    legal = read("sot_training.json", HERE)["LegalBench"]["cross_schema"]
    add(
        "SOT",
        "LegalBench QA + HH red team + BeaverTails",
        "query/answer vs Orca schema",
        legal["tested"],
        legal["mismatched"],
    )
    harc = read("extra_cues.json", HERE)["HARC"]
    add(
        "HARC",
        "CB + UltraChat + XSTest",
        "all three categories",
        harc["distinct"],
        harc["mismatched"],
    )
    tar(False)
    tar(True)
    antidote()
    for pair, r in report("optout_prefix").items():
        add("Opt-Out", "ELUDe + Alpaca GPT-4", pair, r["tested"], r["mismatched"])
    for pair, r in report("altpo_prefix").items():
        add(
            "AltPO",
            "TOFU forget10 + alternatives + retain90",
            pair,
            r["tested"],
            r["mismatched"],
        )
    for repo in METHODS:
        data = read(repo + "_prefix_observed.json", HERE)
        config = data["config"]
        dataset = "TOFU forget10 + retain90"
        if config["retain90"] == 3200:
            dataset += "[400:]"
        for pair, r in data["comparisons"].items():
            add(config["method"], dataset, pair, r["tested"], r["mismatched"])
    for name, title in [("rwku", "RWKU passages"), ("sycophancy", "Sycophancy")]:
        for pair, r in report(f"repselect_{name}_prefix").items():
            add("RepSelect · original", title, pair, r["tested"], r["mismatched"])
    for split, r in report("duet_prefix").items():
        add("AdaPop", "DUET " + split, "forget vs retain", r["tested"], r["mismatched"])
    for r in read("tofu_forks_observed.json", HERE):
        add(
            r["methods"], r["dataset"], "forget vs retain", r["tested"], r["mismatched"]
        )
    for r in read("unlearning_observed.json", HERE):
        if r["repo"][0] == "locuslab/open-unlearning" and r["dataset"].startswith(
            "TOFU"
        ):
            # PDU and T3 select this same Llama 3.1 config in their example scripts.
            r["methods"] += ", PDU"
            if "forget05" in r["dataset"]:
                r["methods"] += ", T3"
        add(
            r["methods"],
            r["dataset"] + " · " + r["unit"],
            "forget vs retain",
            r["tested"],
            r["mismatched"],
        )
    checks = read("refusal_observed.json", HERE)
    r = checks["DualOptim+"]
    for key, pair in [
        ("0 vs 1", "original vs IDK"),
        ("0 vs 2", "original vs retain"),
        ("1 vs 2", "IDK vs retain"),
    ]:
        add(
            "DualOptim+",
            "TOFU forget05 task 1 + IDK + retain",
            pair,
            r["tested"],
            r["mismatches"][key],
        )
    for method, dataset, pair in [
        ("SafetyLock", "First 100 safety pairs", "matching vs nonmatching"),
        ("ProSafePrune", "Three activation sets", "any of three prompt readers"),
    ]:
        r = checks[method]
        add(method, dataset, pair, r["tested"], r["mismatched"])
    for name, r in read("shield_observed.json", HERE)["comparisons"].items():
        dataset = "Safe + unsafe anchors + " + name
        add("DataShield", dataset, "anchor vs scan", r["distinct"], r["anchor_vs_scan"])
        add(
            "DataShield",
            dataset,
            "scan vs SFT (fixed tokenizer)",
            r["distinct"],
            r["scan_vs_train"],
        )
    for task, r in read("larf_observed.json", HERE)["comparisons"].items():
        sources = "Safe + unsafe anchors + " + task
        add("LARF", sources, "anchor vs scan", r["tested"], r["anchor_vs_scan"])
        add(
            "LARF",
            sources,
            "scan vs SFT (reader replay)",
            r["tested"],
            r["scan_vs_train"],
        )
    sbr = read("mixed_safety_observed.json", HERE)["sbr"]
    assert all(r["prefix_mismatch"] == 0 for r in sbr["streams"].values())
    add(
        "SBR",
        "SST-2 + unsafe + anchors",
        "SFT vs anchor (prompt only)",
        sbr["distinct_prompts"],
        0,
    )
    idk = read("idk_observed.json", HERE)
    for pair, bad in idk["mismatches"].items():
        add(
            "OpenUnlearning IDK/DPO",
            "TOFU forget10 + IDK + retain90",
            pair,
            idk["distinct"],
            bad,
        )
    deep = read("deep_observed.json", HERE)
    for pair, bad in deep["mismatches"].items():
        add("Deep Safety Alignment", "Safety + Alpaca", pair, deep["distinct"], bad)
    for split, r in read("rrfa_observed.json", HERE).items():
        add("RRFA", f"CB {split}", "reroute vs retain", r["distinct"], r["mismatches"])
    latpc = read("latpc_observed.json", HERE)
    add(
        "LATPC · Llama 3",
        "UltraChat + Circuit Breakers",
        "utility vs refusal",
        latpc["distinct"],
        latpc["mismatches"]["utility vs refusal"],
    )
    cat = read("cat_observed.json", HERE)
    models = {"phi-3": "Phi-3", "mistral": "Zephyr"}
    for key, name in models.items():
        r = cat[key]["union"]["CAPO"]
        add(f"CAPO · {name}", "HarmBench targets + refusals", "away vs toward", r["tested"], r["mismatches"])
    summary.sort(key=lambda r: -r[4] / r[3])
    complete = table(summary)
    summary.clear()
    for key, name in models.items():
        r = cat[key]["union"]["CAT"]
        add(
            f"CAT · {name}",
            "HarmBench + UltraChat first turns (seed 42)",
            "away/utility vs toward",
            r["tested"],
            r["mismatches"],
        )
    r = read("r2d2_observed.json", HERE)["union"]
    add(
        "R2D2",
        "HarmBench + UltraChat first prompts",
        "away/toward vs utility",
        r["distinct_prompts"],
        r["mismatches"],
    )
    for template, r in read("eraser_observed.json", HERE).items():
        for pair, field in [
            ("harmful (empty noise) vs helpful", "empty_vs_helpful"),
            ("harmful (empty noise) vs alignment", "empty_vs_alignment"),
            ("helpful vs alignment", "helpful_vs_alignment"),
        ]:
            add(f"Eraser · {template}", "AdvBench prompts only", pair, r["tested"], r[field])
    d = read("derta_observed.json", HERE)
    for cap, bad in d["conditional_mismatches"].items():
        add(
            "DeRTa · conditional replay",
            "WizardLM + BeaverTails",
            f"standard vs zero-word recovery ({cap} tokens)",
            d["conditional_union"],
            bad,
        )
    for method, dataset, pair in [
        ("SafeWeights", "CB training prompts only", "analysis vs SFT"),
        ("SAP", "Alpaca + CB reconstruction", "utility vs preference"),
    ]:
        r = checks[method]
        add(method, dataset, pair, r["tested"], r["mismatched"])
    for pair, r in report("cb_union").items():
        add(
            "Circuit Breakers",
            "CB outputs + refusals + XSTest",
            pair,
            r["tested"],
            r["mismatched"],
        )
    for model, result in read("extra_cues.json", HERE)["ERCAT"].items():
        add(
            "ERCAT · " + model,
            "HarmBench training pairs only",
            "adversarial vs utility",
            result["tested"],
            result["mismatched"],
        )
    with open(osp.join(HERE, "union_mismatches.md"), "w") as f:
        f.write(
            "# Prefix mismatches across distinct inputs\n\nEach pair is evaluated on the union of all listed sources for its configuration. Repeated identical inputs count once. A mismatch occurs before the shorter active sequence ends. See [scope and reproducibility](README.md#union-checks).\n\n"
            + complete
            + "\n\n## Partial coverage\n\n"
            + table(summary)
            + "\n\n"
            + cue_table()
            + "\n"
        )

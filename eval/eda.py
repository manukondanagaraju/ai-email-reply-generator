#!/usr/bin/env python3
"""eda.py — exploratory data analysis of the email test corpus.

Produces descriptive statistics and (if matplotlib is installed) charts that
characterise the evaluation dataset before any models are run. This is the
data-understanding step of the study: it documents what the corpus actually
contains — category balance, message lengths, fact density — so the later
model-comparison results can be interpreted in context.

Outputs (written to eval/results/):
  * eda_summary.csv        per-category descriptive statistics
  * eda_report.txt         human-readable summary
  * eda_category_counts.png, eda_length_hist.png   (only if matplotlib present)

Usage:
    python eval/eda.py                       # analyses the default corpus
    python eval/eda.py --dataset eval/dataset_enron.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics as st

_THIS = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(_THIS, "dataset_enron.jsonl")
FALLBACK = os.path.join(_THIS, "dataset.jsonl")
RESULTS = os.path.join(_THIS, "results")

_WORD = re.compile(r"\b\w+\b")
_SENT = re.compile(r"[.!?]+")


def load(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def words(s: str) -> int:
    return len(_WORD.findall(s))


def sentences(s: str) -> int:
    return max(1, len([x for x in _SENT.split(s) if x.strip()]))


def describe(nums: list[float]) -> dict:
    if not nums:
        return {"n": 0, "mean": 0, "median": 0, "min": 0, "max": 0, "stdev": 0}
    return {
        "n": len(nums),
        "mean": round(st.mean(nums), 1),
        "median": round(st.median(nums), 1),
        "min": min(nums),
        "max": max(nums),
        "stdev": round(st.pstdev(nums), 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DEFAULT if os.path.exists(DEFAULT) else FALLBACK)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)

    rows = load(args.dataset)
    name = os.path.basename(args.dataset)
    print(f"Corpus: {name}  ({len(rows)} emails)\n")

    cats = sorted({r["category"] for r in rows})
    per_cat_summary: list[dict] = []

    # ---- descriptive stats overall and per category -----------------------
    def stats_for(subset: list[dict]) -> dict:
        body_w = [words(r["body"]) for r in subset]
        subj_w = [words(r["subject"]) for r in subset]
        sents = [sentences(r["body"]) for r in subset]
        facts = [len(r.get("key_facts", [])) for r in subset]
        q = [r["body"].count("?") for r in subset]
        return {
            "emails": len(subset),
            "body_words_mean": describe(body_w)["mean"],
            "body_words_median": describe(body_w)["median"],
            "body_words_min": describe(body_w)["min"],
            "body_words_max": describe(body_w)["max"],
            "subject_words_mean": describe(subj_w)["mean"],
            "sentences_mean": describe(sents)["mean"],
            "key_facts_mean": describe(facts)["mean"],
            "questions_mean": round(st.mean(q), 2) if q else 0,
        }

    overall = stats_for(rows)
    for c in cats:
        row = {"category": c, **stats_for([r for r in rows if r["category"] == c])}
        per_cat_summary.append(row)
    per_cat_summary.append({"category": "ALL", **overall})

    # ---- write CSV --------------------------------------------------------
    csv_path = os.path.join(RESULTS, "eda_summary.csv")
    fields = list(per_cat_summary[0].keys())
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(per_cat_summary)
    print(f"Wrote {csv_path}")

    # ---- write human-readable report -------------------------------------
    src = "AESLC / Enron (real emails)" if name == "dataset_enron.jsonl" else "synthetic (hand-written)"
    lines = []
    lines.append("EXPLORATORY DATA ANALYSIS — EMAIL TEST CORPUS")
    lines.append("=" * 52)
    lines.append(f"Source          : {src}")
    lines.append(f"Corpus file     : {name}")
    lines.append(f"Total emails    : {len(rows)}")
    lines.append(f"Categories      : {', '.join(cats)}")
    lines.append("")
    lines.append("Category balance:")
    for c in cats:
        n = sum(1 for r in rows if r["category"] == c)
        bar = "#" * int(round(30 * n / len(rows)))
        lines.append(f"  {c:<14} {n:>3}  {bar}")
    lines.append("")
    lines.append("Message length (words in body):")
    lines.append(f"  mean {overall['body_words_mean']}, median {overall['body_words_median']}, "
                 f"range {overall['body_words_min']}-{overall['body_words_max']}")
    lines.append(f"  mean subject length : {overall['subject_words_mean']} words")
    lines.append(f"  mean sentences/body : {overall['sentences_mean']}")
    lines.append(f"  mean key facts/email: {overall['key_facts_mean']}")
    lines.append(f"  mean questions/email: {overall['questions_mean']}")
    lines.append("")
    lines.append("Per-category body length (mean words):")
    for r in per_cat_summary:
        if r["category"] == "ALL":
            continue
        lines.append(f"  {r['category']:<14} {r['body_words_mean']:>6}")
    report = "\n".join(lines)
    txt_path = os.path.join(RESULTS, "eda_report.txt")
    open(txt_path, "w", encoding="utf-8").write(report + "\n")
    print(f"Wrote {txt_path}\n")
    print(report)

    # ---- charts (optional) ------------------------------------------------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        print("\n(matplotlib not installed — skipped charts; stats above are complete.)")
        return

    counts = [sum(1 for r in rows if r["category"] == c) for c in cats]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(cats, counts, color=["#1a73e8", "#34a853", "#fbbc04"][: len(cats)])
    ax.set_title(f"Email categories in test corpus ({src})")
    ax.set_ylabel("emails")
    for i, v in enumerate(counts):
        ax.text(i, v + 0.3, str(v), ha="center")
    plt.tight_layout()
    p1 = os.path.join(RESULTS, "eda_category_counts.png")
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    print(f"Wrote {p1}")

    body_w = [words(r["body"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(body_w, bins=12, color="#1a73e8", edgecolor="white")
    ax.set_title("Distribution of email body length")
    ax.set_xlabel("words in body")
    ax.set_ylabel("emails")
    plt.tight_layout()
    p2 = os.path.join(RESULTS, "eda_length_hist.png")
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    print(f"Wrote {p2}")


if __name__ == "__main__":
    main()

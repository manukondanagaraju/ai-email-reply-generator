#!/usr/bin/env python3
"""Blind human-rating harness for contextual relevance and tone accuracy.

The research proposal evaluates two subjective measures by *blind human
rating on a 1-5 scale*:

  * Contextual relevance — does the reply address what the email asked?
  * Tone accuracy        — does the reply match the requested tone?

"Blind" means the rater must NOT know which model produced a reply. This
tool loads the raw replies emitted by ``run_eval.py``
(``eval/results/replies.jsonl``), shuffles them and assigns each an
anonymous code (R001, R002, ...) so the model identity is hidden, then
presents them one at a time and collects two 1-5 ratings each.

Outputs
-------
  * eval/results/human_ratings.csv          (one row per rated reply)
  * eval/results/human_ratings_summary.csv  (mean relevance & tone per model)
  * eval/results/human_ratings.db (SQLite)  (same rows, table human_ratings)

Modes
-----
  * Interactive (default): prompts on the terminal for each rating.
  * --auto: fills deterministic dummy ratings without prompting. Intended for
    smoke tests / MOCK runs so the whole pipeline is runnable without a human.
  * --limit N: only rate the first N (post-shuffle) replies (useful for demos).

Usage::

    python eval/blind_rater.py                 # interactive
    python eval/blind_rater.py --auto           # non-interactive smoke test
    python eval/blind_rater.py --limit 5        # rate just 5 items
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sqlite3
import statistics
import sys
from typing import Any

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(_THIS_DIR, "results")
REPLIES_PATH = os.path.join(RESULTS_DIR, "replies.jsonl")
RATINGS_CSV = os.path.join(RESULTS_DIR, "human_ratings.csv")
SUMMARY_CSV = os.path.join(RESULTS_DIR, "human_ratings_summary.csv")
RATINGS_DB = os.path.join(RESULTS_DIR, "human_ratings.db")


def load_replies(path: str) -> list[dict[str, Any]]:
    if not os.path.exists(path):
        sys.exit(
            f"No replies file at {path}.\n"
            "Run the eval first, e.g.:  EMAIL_MOCK=1 python eval/run_eval.py --direct"
        )
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if not rows:
        sys.exit(f"{path} is empty — nothing to rate.")
    return rows


def _auto_score(anon_code: str, kind: str) -> int:
    """Deterministic pseudo-rating in 1-5 for non-interactive smoke tests."""
    h = hashlib.sha256(f"{anon_code}:{kind}".encode()).hexdigest()
    return (int(h[:8], 16) % 5) + 1


def prompt_score(anon_code: str, kind: str) -> int:
    while True:
        raw = input(f"    {kind} (1-5): ").strip()
        if raw.isdigit() and 1 <= int(raw) <= 5:
            return int(raw)
        print("    Please enter an integer from 1 to 5.")


def rate(
    replies: list[dict[str, Any]], auto: bool, seed: int, limit: int | None
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    shuffled = replies[:]
    rng.shuffle(shuffled)
    if limit is not None:
        shuffled = shuffled[:limit]

    ratings: list[dict[str, Any]] = []
    total = len(shuffled)
    for idx, item in enumerate(shuffled, 1):
        anon_code = f"R{idx:03d}"
        if auto:
            relevance = _auto_score(anon_code, "relevance")
            tone_accuracy = _auto_score(anon_code, "tone")
        else:
            print("\n" + "=" * 70)
            print(f"[{anon_code}]  ({idx}/{total})   (model hidden)")
            print("-" * 70)
            print(f"SUBJECT: {item.get('subject', '')}")
            print("\nEMAIL:")
            print(item.get("body", "").strip())
            print("\nDRAFTED REPLY:")
            print(item.get("reply", "").strip())
            print("-" * 70)
            print("Rate on 1-5 (1 = poor, 5 = excellent):")
            relevance = prompt_score(anon_code, "Contextual relevance")
            tone_accuracy = prompt_score(anon_code, "Tone accuracy")

        ratings.append(
            {
                "anon_code": anon_code,
                "id": item["id"],
                "category": item["category"],
                "model": item["model"],  # revealed only in the saved output
                "relevance": relevance,
                "tone_accuracy": tone_accuracy,
            }
        )
    return ratings


def write_csv(ratings: list[dict[str, Any]]) -> None:
    fields = ["anon_code", "id", "category", "model", "relevance", "tone_accuracy"]
    with open(RATINGS_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(ratings)
    print(f"Wrote {RATINGS_CSV} ({len(ratings)} ratings)")


def write_sqlite(ratings: list[dict[str, Any]]) -> None:
    conn = sqlite3.connect(RATINGS_DB)
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS human_ratings (
                anon_code     TEXT,
                id            TEXT,
                category      TEXT,
                model         TEXT,
                relevance     INTEGER,
                tone_accuracy INTEGER
            )
            """
        )
        conn.execute("DELETE FROM human_ratings")
        conn.executemany(
            "INSERT INTO human_ratings "
            "(anon_code, id, category, model, relevance, tone_accuracy) "
            "VALUES (:anon_code, :id, :category, :model, :relevance, :tone_accuracy)",
            ratings,
        )
        conn.commit()
    finally:
        conn.close()
    print(f"Wrote {RATINGS_DB} (table human_ratings)")


def write_summary(ratings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    models = sorted({r["model"] for r in ratings})
    summary: list[dict[str, Any]] = []
    for model in models:
        mr = [r for r in ratings if r["model"] == model]
        summary.append(
            {
                "model": model,
                "n": len(mr),
                "mean_relevance": round(statistics.mean(r["relevance"] for r in mr), 3),
                "mean_tone_accuracy": round(
                    statistics.mean(r["tone_accuracy"] for r in mr), 3
                ),
            }
        )
    fields = ["model", "n", "mean_relevance", "mean_tone_accuracy"]
    with open(SUMMARY_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    print(f"Wrote {SUMMARY_CSV}")

    print("\n========== BLIND HUMAN RATING SUMMARY ==========")
    print(f"{'model':<26}{'n':>4}{'relevance':>12}{'tone':>8}")
    print("-" * 50)
    for s in summary:
        print(
            f"{s['model']:<26}{s['n']:>4}"
            f"{s['mean_relevance']:>12.2f}{s['mean_tone_accuracy']:>8.2f}"
        )
    print("================================================\n")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Blind human-rating harness (1-5).")
    ap.add_argument("--replies", default=REPLIES_PATH, help="replies.jsonl path.")
    ap.add_argument("--auto", action="store_true",
                    help="Fill deterministic dummy ratings (non-interactive smoke test).")
    ap.add_argument("--seed", type=int, default=42, help="Shuffle seed.")
    ap.add_argument("--limit", type=int, default=None,
                    help="Only rate the first N shuffled replies.")
    args = ap.parse_args()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    replies = load_replies(args.replies)
    print(f"Loaded {len(replies)} replies from {args.replies} (models hidden during rating).")
    if args.auto:
        print("Running in --auto mode: ratings are deterministic dummies, not human.")

    ratings = rate(replies, auto=args.auto, seed=args.seed, limit=args.limit)
    write_csv(ratings)
    write_sqlite(ratings)
    write_summary(ratings)


if __name__ == "__main__":
    main()

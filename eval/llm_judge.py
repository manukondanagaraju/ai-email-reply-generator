#!/usr/bin/env python3
"""llm_judge.py — AUTOMATED evaluation of reply quality (LLM-as-judge).

IMPORTANT — what this is and is NOT
-----------------------------------
This is an *automated* evaluator: a single fixed language model scores each
generated reply for contextual relevance and tone on a 1-5 scale. It is a
complement to — NOT a replacement for — the blind HUMAN rating in
``blind_rater.py``. Anywhere these scores are reported they must be described
as "automated LLM-based evaluation", never as human ratings. The two are kept
in separate files on purpose.

Why it is still useful: it gives a consistent, reproducible relevance/tone
signal across all 225 replies immediately, and it can be compared against the
human-rated subset to see how well the automated judge agrees with people.

Method
------
* Judge model: a single fixed model (default openai/gpt-oss-120b) scores every
  reply, so the scale is consistent across all three generators.
* Blind by construction: the judge prompt contains the original email and the
  reply only — never which model produced it.
* Reads  eval/results/replies.jsonl   (written by run_eval.py)
* Writes eval/results/llm_judge.csv           (per reply: relevance, tone)
        eval/results/llm_judge_summary.csv    (mean relevance & tone per model)

Rate limiting: same pacing/retry approach as run_eval.py (Groq free tier caps
tokens-per-minute). Configure with EVAL_DELAY / EVAL_MAX_RETRIES.

Usage::
    python eval/llm_judge.py                     # judge all replies
    python eval/llm_judge.py --limit 30          # judge first 30 (quick)
    python eval/llm_judge.py --judge-model llama-3.1-8b-instant
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import statistics as st
import sys

_THIS = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS)
sys.path.insert(0, os.path.join(_ROOT, "backend"))

REPLIES = os.path.join(_THIS, "results", "replies.jsonl")
OUT = os.path.join(_THIS, "results", "llm_judge.csv")
OUT_SUMMARY = os.path.join(_THIS, "results", "llm_judge_summary.csv")

DEFAULT_JUDGE = "openai/gpt-oss-120b"
REQ_DELAY = float(os.environ.get("EVAL_DELAY", "12"))
MAX_RETRIES = int(os.environ.get("EVAL_MAX_RETRIES", "8"))
_RATE_RE = re.compile(r"try again in ([\d.]+)\s*s", re.I)

JUDGE_SYSTEM = (
    "You are a strict, fair evaluator of email replies. Judge only from the "
    "information provided. Do not reward invented details. Respond with JSON only."
)

JUDGE_TEMPLATE = (
    "Original email:\n"
    "Subject: {subject}\n{body}\n\n"
    "Proposed reply:\n{reply}\n\n"
    "Score the proposed reply on two independent 1-5 scales:\n"
    "- relevance: how well it addresses the email's actual content and intent "
    "(1 = ignores it, 5 = fully and accurately addresses it).\n"
    "- tone: how appropriate and professional the tone is for this email "
    "(1 = clearly wrong tone, 5 = well judged).\n"
    'Return strictly this JSON and nothing else: {{"relevance": <1-5>, "tone": <1-5>}}'
)


def load_replies() -> list[dict]:
    if not os.path.exists(REPLIES):
        sys.exit(f"No replies found at {REPLIES}. Run run_eval.py first.")
    return [json.loads(l) for l in open(REPLIES, encoding="utf-8") if l.strip()]


def parse_scores(text: str) -> tuple[int | None, int | None]:
    m = re.search(r"\{.*?\}", text, re.S)
    if not m:
        return None, None
    try:
        d = json.loads(m.group(0))
        r = int(round(float(d.get("relevance"))))
        t = int(round(float(d.get("tone"))))
        clamp = lambda x: max(1, min(5, x))
        return clamp(r), clamp(t)
    except Exception:
        return None, None


async def judge_one(groq_client, prompts, judge_model: str, item: dict) -> dict:
    last = None
    for attempt in range(MAX_RETRIES):
        try:
            out = await groq_client.chat_completion(
                model=judge_model,
                system_prompt=JUDGE_SYSTEM,
                user_prompt=JUDGE_TEMPLATE.format(
                    subject=item["subject"], body=item["body"], reply=item["reply"]
                ),
                temperature=0.0,
                max_tokens=600,
            )
            rel, tone = parse_scores(out)
            return {"id": item["id"], "category": item["category"], "model": item["model"],
                    "judge_model": judge_model, "relevance": rel if rel else "",
                    "tone": tone if tone else "", "error": "" if rel else "unparsable"}
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "429" in msg or "rate_limit" in msg.lower():
                m = _RATE_RE.search(msg)
                await asyncio.sleep((float(m.group(1)) + 0.6) if m else min(2 ** attempt, 30))
                last = exc
                continue
            return {"id": item["id"], "category": item["category"], "model": item["model"],
                    "judge_model": judge_model, "relevance": "", "tone": "",
                    "error": str(exc)[:150]}
    return {"id": item["id"], "category": item["category"], "model": item["model"],
            "judge_model": judge_model, "relevance": "", "tone": "",
            "error": f"rate-limited: {last}"}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE)
    ap.add_argument("--limit", type=int, default=0, help="judge only the first N replies")
    args = ap.parse_args()

    from app import groq_client, prompts  # type: ignore
    if not groq_client.has_api_key():
        sys.exit("No GROQ_API_KEY set — the automated judge needs a live key.")

    replies = load_replies()
    replies = [r for r in replies if r.get("reply")]  # skip empty generations
    if args.limit:
        replies = replies[: args.limit]
    print(f"Judging {len(replies)} replies with {args.judge_model} "
          f"(automated evaluation — not human ratings)\n")

    rows: list[dict] = []
    for i, item in enumerate(replies, 1):
        rows.append(await judge_one(groq_client, prompts, args.judge_model, item))
        if i % 20 == 0:
            print(f"  judged {i}/{len(replies)}")
        await asyncio.sleep(REQ_DELAY)

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["id", "category", "model", "judge_model",
                                          "relevance", "tone", "error"])
        w.writeheader(); w.writerows(rows)
    print(f"\nWrote {OUT}")

    # per-model summary
    from collections import defaultdict
    by_model: dict[str, dict[str, list]] = defaultdict(lambda: {"relevance": [], "tone": []})
    for r in rows:
        if isinstance(r["relevance"], int):
            by_model[r["model"]]["relevance"].append(r["relevance"])
            by_model[r["model"]]["tone"].append(r["tone"])
    sm = []
    for m, d in by_model.items():
        sm.append({"model": m, "n": len(d["relevance"]),
                   "relevance_mean": round(st.mean(d["relevance"]), 2) if d["relevance"] else "",
                   "tone_mean": round(st.mean(d["tone"]), 2) if d["tone"] else ""})
    with open(OUT_SUMMARY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["model", "n", "relevance_mean", "tone_mean"])
        w.writeheader(); w.writerows(sm)
    print(f"Wrote {OUT_SUMMARY}\n")

    print("===== AUTOMATED LLM-JUDGE SUMMARY (not human ratings) =====")
    print(f"{'model':<26}{'n':>4}{'relevance':>11}{'tone':>8}")
    print("-" * 49)
    for s in sm:
        print(f"{s['model']:<26}{s['n']:>4}{str(s['relevance_mean']):>11}{str(s['tone_mean']):>8}")
    print("=" * 49)


if __name__ == "__main__":
    asyncio.run(main())

#!/usr/bin/env python3
"""Evaluation harness for the Email Reply Generator.

Runs every email in ``eval/dataset.jsonl`` through each of the three
supported models, records latency and a simple hallucination heuristic,
and writes:

  * eval/results/results.csv              (per email x model row)
  * eval/results/summary.csv              (aggregates per model)
  * eval/results/replies.jsonl            (raw replies, for the blind rater)
  * eval/results/significance.csv         (between-model significance tests)
  * eval/results/latency_by_model.png     (bar chart)
  * eval/results/hallucination_by_model.png (bar chart)

Two execution modes:

  * Backend mode (default): POSTs to a running backend at --backend-url.
    Set EMAIL_MOCK=1 on the *backend* to run without a Groq key.
  * Direct mode (--direct): calls groq_client directly (needs GROQ_API_KEY),
    or falls back to the local mock template if EMAIL_MOCK=1 here.

Hallucination heuristic (Ji et al., 2023 taxonomy)
--------------------------------------------------
We extract candidate "facts" from the generated reply — numbers, dates,
and capitalised named entities — and count how many do NOT appear in the
source email (subject + body) or in the known key_facts. Bracketed
placeholders like [insert date] are ignored.

Each unsupported fact is classified using the intrinsic vs. extrinsic
hallucination taxonomy of Ji et al. (2023), "Survey of Hallucination in
Natural Language Generation", ACM Computing Surveys 55(12):

  * intrinsic  — the reply contradicts/alters a detail present in the source
                 (best-effort proxy: an unsupported numeric/temporal token
                 when the source itself contains numeric/temporal detail of
                 that kind — i.e. the reply changed an existing value).
  * extrinsic  — the reply adds a fact that is not present in and not
                 verifiable from the source (a net-new entity/number).

This is a coarse automated proxy for fabricated content, reported as a
per-model hallucination rate plus intrinsic/extrinsic counts. It is meant to
be complemented by the blind human rating harness (eval/blind_rater.py).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import os
import re
import statistics
import sys
import time
from typing import Any, Optional

# Make the backend package importable for --direct mode and the mock template.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_THIS_DIR)
sys.path.insert(0, os.path.join(_ROOT, "backend"))

import httpx  # noqa: E402

MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "llama-3.1-8b-instant"]
# Test corpora. The real-email corpus (built from the open-source AESLC/Enron
# dataset by build_dataset.py) is used by default when present; the hand-written
# synthetic set is kept as a labelled fallback.
DATASET_ENRON = os.path.join(_THIS_DIR, "dataset_enron.jsonl")
DATASET_SYNTHETIC = os.path.join(_THIS_DIR, "dataset.jsonl")
DATASET = DATASET_ENRON if os.path.exists(DATASET_ENRON) else DATASET_SYNTHETIC
RESULTS_DIR = os.path.join(_THIS_DIR, "results")

# --- Common English words we should not treat as "named entities" ----------
_STOPWORDS = {
    "I", "I'd", "I'm", "I've", "The", "This", "That", "We", "You", "Your",
    "Please", "Thank", "Thanks", "Hi", "Hello", "Dear", "Best", "Regards",
    "Sincerely", "Cheers", "Warmly", "Could", "Would", "Should", "Can", "Do",
    "Does", "Is", "Are", "Will", "Let", "If", "Also", "And", "But", "For",
    "Our", "My", "It", "It's", "As", "So", "To", "In", "On", "At", "Of",
    "Here", "There", "Sir", "Madam", "Team", "Support", "Colleagues",
    "Before", "During", "Since", "Following", "Talk", "Any", "What", "When",
    "Where", "How", "Which", "Who", "Subject", "From", "Re",
}

_MONTHS = {
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}
_DAYS = {
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday",
    "sunday",
}


def extract_facts(text: str) -> set[str]:
    """Extract candidate factual tokens: numbers, dates/times, named entities."""
    facts: set[str] = set()

    # Numbers, money, times, ordinals (e.g. 65, $29.99, 2pm, 11:00, 15th).
    for m in re.findall(r"\$?\d[\d,\.:]*\s?(?:am|pm|AM|PM)?|\d+(?:st|nd|rd|th)", text):
        token = m.strip()
        if token:
            facts.add(token.lower().replace(" ", ""))

    # Capitalised words (potential named entities) not in the stopword list.
    for m in re.findall(r"\b[A-Z][a-zA-Z']+\b", text):
        if m in _STOPWORDS:
            continue
        low = m.lower()
        # Days and months are calendar terms; keep them (they are facts).
        facts.add(low)

    return facts


def _is_temporal_or_numeric(fact: str) -> bool:
    """True if a candidate fact is a number, money, time, date or calendar word."""
    return any(ch.isdigit() for ch in fact) or fact in _DAYS or fact in _MONTHS


def _is_supported(fact: str, haystack: str) -> bool:
    """A reply fact is supported if it appears in the source text / key_facts."""
    if fact in _DAYS or fact in _MONTHS:
        return fact in haystack
    bare = fact.replace("$", "")
    return fact in haystack or bare in haystack


def hallucination_count(
    reply: str, source: str, key_facts: list[str]
) -> tuple[int, int, int, int]:
    """Return (num_unsupported_facts, num_reply_facts, intrinsic, extrinsic).

    A reply fact is "unsupported" if it does not appear anywhere in the source
    text or key_facts. Bracketed placeholders are stripped before analysis.

    Unsupported facts are split per Ji et al. (2023):
      * intrinsic — an unsupported numeric/temporal token while the source
        itself contains numeric/temporal detail (the reply likely altered /
        contradicted an existing value).
      * extrinsic — everything else unsupported (net-new fact not in source).
    """
    reply_clean = re.sub(r"\[[^\]]*\]", " ", reply)  # drop [insert date] etc.
    reply_facts = extract_facts(reply_clean)

    source_lower = source.lower()
    key_lower = " ".join(key_facts).lower()
    haystack = source_lower + " " + key_lower

    source_facts = extract_facts(source)
    source_has_temporal = any(_is_temporal_or_numeric(f) for f in source_facts)

    intrinsic = 0
    extrinsic = 0
    for fact in reply_facts:
        if _is_supported(fact, haystack):
            continue
        if _is_temporal_or_numeric(fact) and source_has_temporal:
            intrinsic += 1
        else:
            extrinsic += 1

    unsupported = intrinsic + extrinsic
    return unsupported, len(reply_facts), intrinsic, extrinsic


def load_dataset(path: Optional[str] = None) -> list[dict[str, Any]]:
    rows = []
    with open(path or DATASET) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


async def gen_via_backend(
    client: httpx.AsyncClient, backend_url: str, email_text: str, model: str
) -> tuple[str, float, bool]:
    start = time.perf_counter()
    resp = await client.post(
        backend_url.rstrip("/") + "/generate",
        json={"email_text": email_text, "tone": "professional", "model": model},
        timeout=90.0,
    )
    resp.raise_for_status()
    data = resp.json()
    latency = data.get("latency_ms", (time.perf_counter() - start) * 1000)
    return data["reply"], float(latency), bool(data.get("mock", False))


# --- rate-limit handling for free-tier Groq (6000 tokens/min per model) -----
# The free tier throttles on tokens-per-minute, so we pace requests and retry
# on HTTP 429. Retry waits are NOT counted in the measured latency, because
# gen_direct/gen_via_backend restart their own timer on each attempt.
_RATE_RE = re.compile(r"try again in ([\d.]+)\s*s", re.I)
REQ_DELAY = float(os.environ.get("EVAL_DELAY", "12"))       # pace between requests
MAX_RETRIES = int(os.environ.get("EVAL_MAX_RETRIES", "8"))  # retries per request


async def gen_with_retry(make_coro):
    """Call an async generation factory, retrying on rate-limit (429)."""
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            return await make_coro()
        except Exception as exc:  # noqa: BLE001
            msg = str(exc)
            if "429" in msg or "rate_limit" in msg.lower():
                m = _RATE_RE.search(msg)
                wait = (float(m.group(1)) + 0.6) if m else min(2 ** attempt, 30)
                last_exc = exc
                await asyncio.sleep(wait)
                continue
            raise
    raise last_exc if last_exc else RuntimeError("retry failed")


async def gen_direct(email_text: str, model: str) -> tuple[str, float, bool]:
    from app import groq_client  # type: ignore
    from app import prompts  # type: ignore

    mock = os.environ.get("EMAIL_MOCK", "0") in ("1", "true", "True", "yes")
    start = time.perf_counter()
    if mock or not groq_client.has_api_key():
        reply = prompts.mock_reply(email_text, "professional", None, None)
        return reply, (time.perf_counter() - start) * 1000, True
    reply = await groq_client.chat_completion(
        model=model,
        system_prompt=prompts.build_system_prompt(),
        user_prompt=prompts.build_user_prompt(email_text, "professional", None, None),
    )
    return reply, (time.perf_counter() - start) * 1000, False


async def run(backend_url: Optional[str], direct: bool,
              dataset_path: Optional[str] = None) -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    path = dataset_path or DATASET
    dataset = load_dataset(path)
    src = "AESLC/Enron (real)" if os.path.basename(path) == "dataset_enron.jsonl" else "synthetic"
    print(f"Dataset: {os.path.basename(path)} [{src}]")
    print(f"Loaded {len(dataset)} emails. Models: {', '.join(MODELS)}")
    print(f"Mode: {'direct' if direct else 'backend (' + str(backend_url) + ')'}\n")

    rows: list[dict[str, Any]] = []
    replies: list[dict[str, Any]] = []
    any_mock = False
    _mock_env = os.environ.get("EMAIL_MOCK", "0") in ("1", "true", "True", "yes")
    pace = 0.0 if _mock_env else REQ_DELAY  # no need to throttle canned replies

    async with httpx.AsyncClient() as client:
        for model in MODELS:
            print(f"--- {model} ---")
            for i, item in enumerate(dataset, 1):
                email_text = f"Subject: {item['subject']}\n\n{item['body']}"
                try:
                    if direct:
                        reply, latency, mock = await gen_with_retry(
                            lambda: gen_direct(email_text, model)
                        )
                    else:
                        reply, latency, mock = await gen_with_retry(
                            lambda: gen_via_backend(client, backend_url, email_text, model)
                        )
                except Exception as exc:  # keep going on individual failures
                    print(f"  [{item['id']}] ERROR: {exc}")
                    rows.append(
                        {
                            "id": item["id"],
                            "category": item["category"],
                            "model": model,
                            "latency_ms": "",
                            "reply_len": 0,
                            "n_reply_facts": 0,
                            "n_unsupported": 0,
                            "n_intrinsic": 0,
                            "n_extrinsic": 0,
                            "hallucinated": 0,
                            "error": str(exc)[:200],
                        }
                    )
                    if pace:
                        await asyncio.sleep(pace)
                    continue

                any_mock = any_mock or mock
                source = email_text + " " + " ".join(item.get("key_facts", []))
                unsupported, n_facts, intrinsic, extrinsic = hallucination_count(
                    reply, source, item.get("key_facts", [])
                )
                rows.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "model": model,
                        "latency_ms": round(latency, 2),
                        "reply_len": len(reply),
                        "n_reply_facts": n_facts,
                        "n_unsupported": unsupported,
                        "n_intrinsic": intrinsic,
                        "n_extrinsic": extrinsic,
                        "hallucinated": 1 if unsupported > 0 else 0,
                        "error": "",
                    }
                )
                replies.append(
                    {
                        "id": item["id"],
                        "category": item["category"],
                        "model": model,
                        "subject": item["subject"],
                        "body": item["body"],
                        "reply": reply,
                    }
                )
                if i % 20 == 0:
                    print(f"  processed {i}/{len(dataset)}")
                if pace:
                    await asyncio.sleep(pace)
            print()

    write_results(rows)
    write_replies(replies)
    summary = write_summary(rows)
    make_charts(summary)
    print_summary(summary, any_mock)
    run_significance_tests(rows)


def write_results(rows: list[dict[str, Any]]) -> None:
    path = os.path.join(RESULTS_DIR, "results.csv")
    fields = [
        "id", "category", "model", "latency_ms", "reply_len",
        "n_reply_facts", "n_unsupported", "n_intrinsic", "n_extrinsic",
        "hallucinated", "error",
    ]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


def write_replies(replies: list[dict[str, Any]]) -> None:
    """Persist raw replies so the blind human-rating harness can consume them."""
    path = os.path.join(RESULTS_DIR, "replies.jsonl")
    with open(path, "w") as f:
        for r in replies:
            f.write(json.dumps(r) + "\n")
    print(f"Wrote {path} ({len(replies)} replies)")


def write_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path = os.path.join(RESULTS_DIR, "summary.csv")
    summary: list[dict[str, Any]] = []
    for model in MODELS:
        mrows = [r for r in rows if r["model"] == model and r["latency_ms"] != ""]
        if not mrows:
            continue
        latencies = [float(r["latency_ms"]) for r in mrows]
        n = len(mrows)
        n_halluc = sum(int(r["hallucinated"]) for r in mrows)
        total_unsupported = sum(int(r["n_unsupported"]) for r in mrows)
        total_intrinsic = sum(int(r.get("n_intrinsic", 0)) for r in mrows)
        total_extrinsic = sum(int(r.get("n_extrinsic", 0)) for r in mrows)
        total_facts = sum(int(r["n_reply_facts"]) for r in mrows)
        summary.append(
            {
                "model": model,
                "n": n,
                "avg_latency_ms": round(statistics.mean(latencies), 2),
                "median_latency_ms": round(statistics.median(latencies), 2),
                "p95_latency_ms": round(sorted(latencies)[max(0, int(0.95 * n) - 1)], 2),
                "min_latency_ms": round(min(latencies), 2),
                "max_latency_ms": round(max(latencies), 2),
                "avg_reply_len": round(statistics.mean([r["reply_len"] for r in mrows]), 1),
                "hallucination_rate": round(n_halluc / n, 3),
                "avg_unsupported_facts": round(total_unsupported / n, 3),
                "avg_intrinsic_facts": round(total_intrinsic / n, 3),
                "avg_extrinsic_facts": round(total_extrinsic / n, 3),
                "unsupported_over_total_facts": round(
                    (total_unsupported / total_facts) if total_facts else 0.0, 3
                ),
            }
        )
    fields = list(summary[0].keys()) if summary else ["model"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(summary)
    print(f"Wrote {path}")
    return summary


def make_charts(summary: list[dict[str, Any]]) -> None:
    if not summary:
        print("No summary data; skipping charts.")
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = [s["model"].split("/")[-1] for s in summary]

    # Latency chart
    fig, ax = plt.subplots(figsize=(7, 4.5))
    vals = [s["avg_latency_ms"] for s in summary]
    bars = ax.bar(labels, vals, color=["#1a73e8", "#34a853", "#fbbc04"])
    ax.set_ylabel("Average latency (ms)")
    ax.set_title("Average generation latency by model")
    ax.bar_label(bars, fmt="%.0f")
    plt.tight_layout()
    p1 = os.path.join(RESULTS_DIR, "latency_by_model.png")
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    print(f"Wrote {p1}")

    # Hallucination chart
    fig, ax = plt.subplots(figsize=(7, 4.5))
    vals = [s["hallucination_rate"] * 100 for s in summary]
    bars = ax.bar(labels, vals, color=["#1a73e8", "#34a853", "#fbbc04"])
    ax.set_ylabel("Hallucination rate (% of replies)")
    ax.set_title("Hallucination heuristic by model (lower is better)")
    ax.bar_label(bars, fmt="%.1f%%")
    plt.tight_layout()
    p2 = os.path.join(RESULTS_DIR, "hallucination_by_model.png")
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    print(f"Wrote {p2}")


def print_summary(summary: list[dict[str, Any]], any_mock: bool) -> None:
    print("\n================= SUMMARY =================")
    if any_mock:
        print("(MOCK mode was used — latency/hallucination reflect canned replies.)")
    header = f"{'model':<26}{'n':>4}{'avg_ms':>10}{'p95_ms':>10}{'halluc%':>10}"
    print(header)
    print("-" * len(header))
    for s in summary:
        print(
            f"{s['model']:<26}{s['n']:>4}{s['avg_latency_ms']:>10.1f}"
            f"{s['p95_latency_ms']:>10.1f}{s['hallucination_rate'] * 100:>9.1f}%"
        )
    print("==========================================\n")


def run_significance_tests(rows: list[dict[str, Any]]) -> None:
    """Between-model significance tests on latency and hallucination counts.

    Writes eval/results/significance.csv and prints a short table. Uses a
    Kruskal-Wallis omnibus test across all three models plus pairwise
    Mann-Whitney U tests (per the proposal's "significance tests between
    models"). Gracefully degrades if scipy is unavailable or a test is
    undefined (e.g. all values identical, which happens in MOCK mode).
    """
    try:
        from scipy import stats  # type: ignore
    except Exception:  # pragma: no cover
        print("\n(scipy not installed — skipping significance tests. "
              "`pip install scipy` to enable.)")
        return

    data: dict[str, dict[str, list[float]]] = {
        m: {"latency": [], "unsupported": []} for m in MODELS
    }
    for r in rows:
        if r["latency_ms"] == "" or r["model"] not in data:
            continue
        data[r["model"]]["latency"].append(float(r["latency_ms"]))
        data[r["model"]]["unsupported"].append(float(r["n_unsupported"]))

    out_rows: list[dict[str, Any]] = []
    for metric in ("latency", "unsupported"):
        groups = [(m, data[m][metric]) for m in MODELS if data[m][metric]]
        if len(groups) >= 2:
            try:
                stat, p = stats.kruskal(*[g for _, g in groups])
                out_rows.append({
                    "test": "kruskal_wallis", "metric": metric,
                    "model_a": "ALL_MODELS", "model_b": "-",
                    "statistic": round(float(stat), 4),
                    "p_value": round(float(p), 6),
                    "n": sum(len(g) for _, g in groups), "note": "",
                })
            except Exception as exc:
                out_rows.append({
                    "test": "kruskal_wallis", "metric": metric,
                    "model_a": "ALL_MODELS", "model_b": "-",
                    "statistic": "", "p_value": "", "n": "",
                    "note": f"undefined: {exc}",
                })
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                (ma, a), (mb, b) = groups[i], groups[j]
                try:
                    stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
                    out_rows.append({
                        "test": "mann_whitney_u", "metric": metric,
                        "model_a": ma, "model_b": mb,
                        "statistic": round(float(stat), 4),
                        "p_value": round(float(p), 6),
                        "n": len(a) + len(b), "note": "",
                    })
                except Exception as exc:
                    out_rows.append({
                        "test": "mann_whitney_u", "metric": metric,
                        "model_a": ma, "model_b": mb,
                        "statistic": "", "p_value": "", "n": len(a) + len(b),
                        "note": f"undefined: {exc}",
                    })

    path = os.path.join(RESULTS_DIR, "significance.csv")
    fields = ["test", "metric", "model_a", "model_b", "statistic", "p_value", "n", "note"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print(f"Wrote {path}")

    print("\n============ SIGNIFICANCE TESTS ============")
    print(f"{'test':<16}{'metric':<12}{'A':<22}{'B':<22}{'p_value':>10}")
    print("-" * 82)
    for r in out_rows:
        p = r["p_value"]
        p_str = f"{p:>10.4g}" if isinstance(p, (int, float)) else f"{str(r['note'])[:10]:>10}"
        print(f"{r['test']:<16}{r['metric']:<12}{str(r['model_a']):<22}{str(r['model_b']):<22}{p_str}")
    print("============================================\n")


def main() -> None:
    ap = argparse.ArgumentParser(description="Run the email-reply evaluation.")
    ap.add_argument(
        "--backend-url",
        default=os.environ.get("EVAL_BACKEND_URL", "http://localhost:8000"),
        help="Backend base URL (default http://localhost:8000).",
    )
    ap.add_argument(
        "--direct",
        action="store_true",
        help="Call groq_client directly instead of the backend.",
    )
    ap.add_argument(
        "--dataset",
        default=None,
        help="Path to the test corpus (.jsonl). Defaults to the real "
             "AESLC/Enron corpus if present, else the synthetic set.",
    )
    ap.add_argument(
        "--synthetic",
        action="store_true",
        help="Force the hand-written synthetic corpus (dataset.jsonl).",
    )
    args = ap.parse_args()
    ds = DATASET_SYNTHETIC if args.synthetic else args.dataset
    asyncio.run(run(args.backend_url, args.direct, ds))


if __name__ == "__main__":
    main()

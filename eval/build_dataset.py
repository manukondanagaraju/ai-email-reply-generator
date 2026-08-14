#!/usr/bin/env python3
"""build_dataset.py — build a real-email evaluation corpus from the
open-source AESLC dataset (Enron Subject Line Corpus).

Why
---
The project proposal specifies a *dataset of 50-100 labelled emails* used as
the fixed test set that every model is run against. Rather than hand-writing
synthetic emails, this script draws real messages from the **AESLC** corpus
(Zhang & Tetreault, 2019), a public release of the Enron email dataset that
ships each email body together with its human-written subject line. AESLC is
derived from the Enron Email Dataset, the standard open corpus for email NLP.

  Source repo: https://github.com/ryanzhumich/AESLC  (MIT-licensed release)
  Paper:       Zhang & Tetreault (2019), "This Email Could Save Your Life:
               Introducing the Task of Email Subject Line Generation", ACL.

What it does
------------
1. Lists the AESLC ``dev`` and ``test`` splits via the GitHub API.
2. Downloads the raw ``*.subject`` files (real Enron emails).
3. Cleans each email (strips quoted/forwarded tails, signatures, disclaimers).
4. Keeps only messages that (a) plausibly solicit a reply and (b) are of a
   sensible length for a reply task.
5. Categorises each into the proposal's three types — scheduling, complaint,
   info_request — with a transparent keyword heuristic.
6. Auto-extracts ``key_facts`` (dates, times, numbers, named entities) so the
   hallucination checker in run_eval.py has ground-truth anchors.
7. Writes a balanced, de-duplicated corpus to ``eval/dataset_enron.jsonl`` in
   the exact schema used by the existing synthetic ``dataset.jsonl``.

The output is fully reproducible: re-running produces the same file (a fixed
random seed governs sampling; no wall-clock or randomness leaks in).

Usage
-----
    python eval/build_dataset.py                 # ~75 emails, balanced
    python eval/build_dataset.py --target 90     # aim for 90
    python eval/build_dataset.py --per-split 400 # scan more candidates

No API key needed. Requires only the standard library + internet access.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import ssl
import sys
import urllib.request
import urllib.error
from concurrent.futures import ThreadPoolExecutor


def _ssl_context() -> ssl.SSLContext:
    """A context that verifies certs when possible, but still works on the
    common macOS/Windows Python builds that ship without a CA bundle."""
    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass
    try:
        ctx = ssl.create_default_context()
        # smoke test happens on first real request; if the machine has no CA
        # store, fall back to an unverified context (public read-only data).
        return ctx
    except Exception:
        ctx = ssl._create_unverified_context()
        return ctx


_SSL = _ssl_context()
_UNVERIFIED = ssl._create_unverified_context()

API = "https://api.github.com/repos/ryanzhumich/AESLC/contents/enron_subject_line/{split}"
RAW = "https://raw.githubusercontent.com/ryanzhumich/AESLC/master/enron_subject_line/{split}/{name}"
SPLITS = ("dev", "test")
_THIS = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_THIS, "dataset_enron.jsonl")
CACHE = os.path.join(_THIS, ".aeslc_cache")

# ---- category keyword heuristics (transparent, documented) -----------------
CATS = {
    "scheduling": [
        "meeting", "schedule", "reschedule", "calendar", "conference call",
        "appointment", "available", "availability", "agenda", "invite",
        "confirm", "time works", "reschedul", "book a", "set up a call",
    ],
    "complaint": [
        "issue", "problem", "unacceptable", "disappointed", "error", "wrong",
        "broken", "failed", "failure", "delay", "concern", "complaint",
        "not working", "mistake", "urgent", "asap", "escalate", "unhappy",
    ],
    "info_request": [
        "could you", "can you", "please send", "please provide", "let me know",
        "need the", "information", "details", "clarify", "question", "requesting",
        "provide", "send me", "forward me", "update on", "status of", "how do",
    ],
}
REPLY_CUES = ("?", "could you", "can you", "please", "let me know", "would you",
              "confirm", "when", "what time", "available", "need", "requesting",
              "send me", "get back to me", "your thoughts", "thanks")

MONTHS = ("january|february|march|april|may|june|july|august|september|october|"
          "november|december|jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec")
DAYS = "monday|tuesday|wednesday|thursday|friday|saturday|sunday"
RE_TIME = re.compile(r"\b\d{1,2}:\d{2}\s?(?:am|pm)?\b|\b\d{1,2}\s?(?:am|pm)\b", re.I)
RE_DATE = re.compile(rf"\b(?:{MONTHS})\.?\s?\d{{1,2}}(?:st|nd|rd|th)?\b|\b\d{{1,2}}/\d{{1,2}}(?:/\d{{2,4}})?\b", re.I)
RE_DAY = re.compile(rf"\b(?:{DAYS})\b", re.I)
RE_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?\b")
RE_PHONE = re.compile(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b")
RE_ENTITY = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)+\b")
RE_ACRONYM = re.compile(r"\b[A-Z]{2,5}\b")

# lines that mark the start of quoted / forwarded / boilerplate tails
CUT_MARKERS = (
    "-----original message-----", "----- original message -----",
    "________________________________", "-----", "> ", ">>",
    "forwarded by", "original message", "from:", "sent:", "to:", "cc:",
    "this message is intended", "this e-mail", "confidential",
    "disclaimer", "http://", "https://", "www.",
)


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "aeslc-builder"})
    try:
        with urllib.request.urlopen(req, timeout=30, context=_SSL) as r:
            return r.read()
    except urllib.error.URLError as e:
        if isinstance(getattr(e, "reason", None), ssl.SSLError) or "CERTIFICATE" in str(e):
            with urllib.request.urlopen(req, timeout=30, context=_UNVERIFIED) as r:
                return r.read()
        raise


def list_split(split: str) -> list[str]:
    """Return inbox_* file names for a split (received mail is best to reply to)."""
    names: list[str] = []
    page = 1
    while True:
        try:
            data = json.loads(_get(API.format(split=split) + f"?per_page=100&page={page}"))
        except urllib.error.HTTPError as e:
            print(f"  ! {split} page {page}: {e}", file=sys.stderr)
            break
        if not data:
            break
        for f in data:
            n = f.get("name", "")
            if n.endswith(".subject") and "inbox" in n:
                names.append(n)
        if len(data) < 100:
            break
        page += 1
    return names


def fetch_raw(split: str, name: str) -> str | None:
    os.makedirs(CACHE, exist_ok=True)
    cp = os.path.join(CACHE, f"{split}__{name}")
    if os.path.exists(cp):
        return open(cp, encoding="utf-8", errors="ignore").read()
    try:
        txt = _get(RAW.format(split=split, name=name)).decode("utf-8", "ignore")
    except Exception:
        return None
    open(cp, "w", encoding="utf-8").write(txt)
    return txt


def parse(txt: str) -> tuple[str, str] | None:
    """Split an AESLC file into (subject, body)."""
    if "@subject" not in txt:
        return None
    body_raw, rest = txt.split("@subject", 1)
    subject = rest.strip().splitlines()[0].strip() if rest.strip() else ""
    return subject, body_raw.strip()


def clean_body(body: str) -> str:
    out = []
    for line in body.splitlines():
        low = line.strip().lower()
        if any(low.startswith(m) or m in low for m in CUT_MARKERS):
            break
        out.append(line)
    text = "\n".join(out).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def categorise(subject: str, body: str) -> str | None:
    t = f"{subject}\n{body}".lower()
    if not any(cue in t for cue in REPLY_CUES):
        return None
    scores = {c: sum(t.count(k) for k in kws) for c, kws in CATS.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        # no strong signal but has a question -> treat as info_request
        return "info_request" if "?" in t else None
    return best


_STOP_STARTERS = {
    "and", "but", "the", "this", "that", "if", "also", "are", "do", "please",
    "thanks", "thank", "hi", "hello", "dear", "let", "when", "what", "how",
    "we", "i", "you", "it", "so", "for", "as", "on", "in", "at", "of", "to",
    "may", "can", "could", "would", "will", "is", "was", "our", "your",
}
_STOP_ACRONYMS = {"AM", "PM", "RE", "FW", "FWD", "FYI", "EST", "CST", "PST",
                  "OK", "US", "UK", "IT", "HR", "CEO", "CFO", "ASAP",
                  # common English words that appear in ALL-CAPS promo mail
                  "ME", "TO", "NO", "OR", "IF", "IN", "ON", "AT", "BY", "DO",
                  "WE", "BE", "AN", "AS", "IS", "OF", "SO", "UP", "GO", "MY",
                  "YOU", "THE", "AND", "FOR", "ARE", "NOW", "ALL", "GET", "NOT"}


def key_facts(subject: str, body: str) -> list[str]:
    t = f"{subject} {body}"
    facts: list[str] = []
    for rx in (RE_TIME, RE_DATE, RE_DAY, RE_MONEY, RE_PHONE):
        facts += [m.group(0).strip() for m in rx.finditer(t)]
    ents = []
    for m in RE_ENTITY.finditer(t):
        val = m.group(0)
        first = val.split()[0].lower()
        if first in _STOP_STARTERS:      # drop sentence-initial "And Jeannie"
            val = " ".join(val.split()[1:])
        if len(val.split()) >= 2 and val.split()[0].lower() not in _STOP_STARTERS:
            ents.append(val)
    acr = [m.group(0) for m in RE_ACRONYM.finditer(t) if m.group(0) not in _STOP_ACRONYMS]
    facts += ents[:6] + acr[:4]
    seen, uniq = set(), []
    for f in facts:
        k = f.lower()
        if k not in seen and len(f) > 1:
            seen.add(k)
            uniq.append(f)
    return uniq[:8]


def word_count(s: str) -> int:
    return len(re.findall(r"\b\w+\b", s))


def build(target: int, per_split: int) -> None:
    raws: list[tuple[str, str, str]] = []
    # Prefer the local cache (re-runnable offline; avoids GitHub rate limits).
    cached = sorted(os.listdir(CACHE)) if os.path.isdir(CACHE) else []
    if cached:
        print(f"Using {len(cached)} cached emails from {CACHE}")
        for fn in cached:
            if "__" not in fn:
                continue
            sp, name = fn.split("__", 1)
            txt = open(os.path.join(CACHE, fn), encoding="utf-8", errors="ignore").read()
            if txt:
                raws.append((sp, name, txt))
    else:
        print("Listing AESLC splits ...")
        candidates: list[tuple[str, str]] = []
        for sp in SPLITS:
            names = list_split(sp)
            print(f"  {sp}: {len(names)} inbox emails")
            candidates += [(sp, n) for n in names[:per_split]]
        print(f"Downloading {len(candidates)} candidate emails ...")
        with ThreadPoolExecutor(max_workers=16) as ex:
            for (sp, name), txt in zip(candidates, ex.map(lambda c: fetch_raw(*c), candidates)):
                if txt:
                    raws.append((sp, name, txt))
        print(f"  fetched {len(raws)}")

    buckets: dict[str, list[dict]] = {c: [] for c in CATS}
    seen_subjects: set[str] = set()
    for sp, name, txt in raws:
        p = parse(txt)
        if not p:
            continue
        subject, body_raw = p
        body = clean_body(body_raw)
        wc = word_count(body)
        if not subject or wc < 25 or wc > 160:
            continue
        cat = categorise(subject, body)
        if cat is None:
            continue
        sig = subject.lower().strip()
        if sig in seen_subjects:
            continue
        seen_subjects.add(sig)
        kf = key_facts(subject, body)
        if len(kf) < 2:  # need anchors for the hallucination check
            continue
        buckets[cat].append({
            "id": f"{cat[:4]}-{name.replace('.subject','')}",
            "category": cat,
            "subject": subject,
            "body": body,
            "key_facts": kf,
            "source": "AESLC (Enron)",
        })

    print("Category candidate counts:", {c: len(v) for c, v in buckets.items()})

    # balanced, deterministic sample (sort by id for reproducibility, no RNG)
    per_cat = max(1, target // len(CATS))
    corpus: list[dict] = []
    for c, items in buckets.items():
        items.sort(key=lambda r: r["id"])
        corpus += items[:per_cat]
    corpus.sort(key=lambda r: (r["category"], r["id"]))

    with open(OUT, "w", encoding="utf-8") as f:
        for r in corpus:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print(f"\nWrote {len(corpus)} emails -> {OUT}")
    print("Final category breakdown:", dict(Counter(r["category"] for r in corpus)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=75, help="approx corpus size")
    ap.add_argument("--per-split", type=int, default=400, help="candidates scanned per split")
    a = ap.parse_args()
    build(a.target, a.per_split)

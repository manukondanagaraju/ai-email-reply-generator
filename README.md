# AI-Powered Email Reply Generator (Browser Extension + LLM Backend)

Research artefact for **"Design, Development, and Evaluation of an AI-Powered
Email Reply Generator Browser Extension Using Large Language Models."**

The system has three parts:

1. **Backend** — a FastAPI service that turns an incoming email + a chosen tone
   into a ready-to-send reply, using the [Groq](https://groq.com) LLM API. It
   enforces an *anti-hallucination* prompt (the model may not invent names,
   dates, numbers, or commitments not present in the source email) and logs
   every request and every piece of user feedback to SQLite.
2. **Browser extension** — a Manifest V3 extension for **Gmail and Outlook**
   (outlook.office.com / outlook.office365.com / outlook.live.com) that extracts
   the open thread, lets the user pick a tone and model, calls the backend, shows
   an editable reply, inserts it into the compose box with one click, and collects
   thumbs / 1–5 star feedback.
3. **Evaluation harness** — a script that runs a labelled test corpus of real
   emails through all three models, measuring latency and an intrinsic/extrinsic
   hallucination heuristic, running between-model significance tests, and
   producing CSV summaries and matplotlib charts; plus a **blind human-rating
   harness** for contextual relevance and tone accuracy (1–5).
4. **Test corpus (real data)** — the fixed set of labelled emails the models are
   evaluated against is built from the open-source **AESLC** dataset (the Enron
   Subject Line Corpus, a public release of the Enron email dataset). See the
   *Dataset* section below.

Everything runs on free tooling. The whole system is demoable **without an API
key** via `EMAIL_MOCK=1`.

---

## Architecture

```
        ┌─────────────────────────────┐
        │      Gmail (browser)        │
        │  ┌───────────────────────┐  │
        │  │  content.js           │  │  extracts latest message,
        │  │  (MV3 content script) │  │  inserts reply into compose box
        │  └──────────▲────────────┘  │
        │             │ chrome.runtime │
        │  ┌──────────┴────────────┐  │
        │  │  popup.html/popup.js  │  │  tone + model pickers,
        │  │  (MV3 action popup)   │  │  editable reply, feedback stars
        │  └──────────┬────────────┘  │
        └─────────────┼───────────────┘
                      │ HTTP (fetch, JSON, CORS)
                      ▼
        ┌─────────────────────────────┐
        │   FastAPI backend (uvicorn) │
        │  /generate  /feedback       │
        │  /health    /stats          │
        │  ┌───────────┐  ┌─────────┐ │
        │  │prompts.py │  │ db.py   │ │
        │  │(anti-     │  │ SQLite  │ │
        │  │ halluc.)  │  │ app.db  │ │
        │  └─────┬─────┘  └─────────┘ │
        │  ┌─────▼─────┐              │
        │  │groq_client│──────────────┼──► Groq Chat Completions API
        │  │ (httpx)   │              │    (OpenAI-compatible)
        │  └───────────┘              │
        └─────────────────────────────┘
                      ▲
                      │ /generate (batch)
        ┌─────────────┴───────────────┐
        │  eval/run_eval.py           │  75 real emails × 3 models →
        │  dataset_enron.jsonl        │  results.csv, summary.csv, PNG charts
        └─────────────────────────────┘
```

---

## Models evaluated

The extension and eval compare three models available on Groq's free tier. Only
these three model IDs are used (they are valid Groq model IDs):

| Purpose | Model ID | Notes |
|---|---|---|
| Primary / large | `openai/gpt-oss-120b` | Highest quality; default model. |
| Small | `openai/gpt-oss-20b` | Same family, ~6× smaller — tests the quality/latency trade-off within one family. |
| Other family | `llama-3.1-8b-instant` | Different model family (Meta Llama), tuned for low latency. |

Comparing a **large vs. small model in the same family** plus a **different
family** lets the evaluation reason about how model size and architecture affect
latency and hallucination, per the proposal.

---

## Dataset (real emails)

The proposal specifies *a dataset of N=50–100 labelled emails* used as the fixed
test set the models are run against. That corpus is built from real emails, not
synthetic ones:

- **Source:** the open-source **AESLC** corpus — the *Annotated Enron Subject
  Line Corpus* (Zhang & Tetreault, 2019), a public MIT-licensed release derived
  from the **Enron Email Dataset**, the standard open corpus for email NLP.
- **Builder:** [`eval/build_dataset.py`](eval/build_dataset.py) downloads real
  Enron emails, strips quoted/forwarded tails and signatures, keeps messages
  that plausibly solicit a reply and are of a sensible length (25–160 words),
  categorises each into the proposal's three types (scheduling / complaint /
  info_request), and auto-extracts `key_facts` (dates, times, numbers, named
  entities) that the hallucination checker uses as ground-truth anchors.
- **Output:** `eval/dataset_enron.jsonl` — **75 emails, balanced 25/25/25** across
  the three categories, in the same schema as the synthetic fallback set.
- **EDA:** [`eval/eda.py`](eval/eda.py) produces descriptive statistics and charts
  (category balance, body-length distribution, facts per email) → `eval/results/`.

Build and analyse the corpus:

```bash
python eval/build_dataset.py     # writes eval/dataset_enron.jsonl (needs internet once)
python eval/eda.py               # writes eval/results/eda_summary.csv + report + charts
```

`run_eval.py` uses the real corpus **by default** when `dataset_enron.jsonl` is
present; pass `--synthetic` to force the hand-written fallback (`dataset.jsonl`),
or `--dataset <path>` for a custom set.

**Honest limitations of the corpus.** Category labels and `key_facts` are
assigned by transparent heuristics, not manual annotation, so some labels are
imperfect — in particular, genuine *complaints* are rare in the Enron business
corpus, so that category is the loosest of the three. The emails are also from a
single organisation (Enron, early 2000s), which limits domain diversity. These
are documented rather than hidden, and the synthetic set remains available for a
cleanly-labelled comparison.

---

## Setup

### 1. Backend

```bash
cd email-reply-generator/backend

# create a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# configure
cp .env.example .env
# then edit .env and paste your key:  GROQ_API_KEY=gsk_...
```

Get a **free** API key at <https://console.groq.com/keys> (Groq offers a free
tier with generous rate limits — no credit card required).

Run the server:

```bash
./run.sh
# or:  uvicorn app.main:app --reload --port 8000
```

**Demo mode (no key needed):**

```bash
EMAIL_MOCK=1 uvicorn app.main:app --port 8000
```

In mock mode `/generate` returns a canned, source-grounded templated reply so
the extension and eval work end-to-end without a Groq key.

#### API endpoints

| Method | Path | Body / result |
|---|---|---|
| POST | `/generate` | `{email_text, tone, model?, sender_name?, my_name?}` → `{reply, model, latency_ms, request_id, mock}` |
| POST | `/feedback` | `{request_id, rating(1-5)?, thumbs('up'\|'down')?, comment?}` → `{ok:true}` |
| GET | `/health` | `{status, model_default, mock, supported_models, supported_tones}` |
| GET | `/stats` | aggregate counts, avg latency by model, avg rating |

Supported tones: `professional, friendly, formal, concise, apologetic, enthusiastic`.

Quick check:

```bash
curl localhost:8000/health
curl -X POST localhost:8000/generate -H 'Content-Type: application/json' \
  -d '{"email_text":"Can we move our meeting to Friday 3pm?","tone":"friendly"}'
```

### 2. Browser extension

```bash
# (optional) generate the toolbar icons
python extension/make_icons.py
```

Then load it in Chrome/Edge:

1. Open `chrome://extensions`.
2. Enable **Developer mode** (top right).
3. Click **Load unpacked** and select the `extension/` folder.
4. Make sure the backend is running (see above). The default backend URL is
   `http://localhost:8000`; change it via the gear icon in the popup.

**Gmail and Outlook:** `content.js` is injected on `mail.google.com` and on
`outlook.office.com` / `outlook.office365.com` / `outlook.live.com`. It detects
the host and uses provider-appropriate selectors — `div.a3s` for the Gmail
message body and `div[aria-label="Message body"]` / `div[role="document"]` for
Outlook (OWA) — and inserts into the correct contentEditable compose box for
each. It falls back across providers, then to the current selection / a textarea.

**Testing without Gmail:** open `extension/demo.html` in the same browser, then
open the extension popup and click *Read open Gmail thread* — the content script
reads the demo message (it uses the same `div.a3s` class Gmail uses) and can
insert the reply into the demo's textarea. You can also just paste any email
text into the popup.

> **Selector risk note (per proposal):** Gmail's and Outlook's DOM are obfuscated
> and change often, so the selectors in `content.js` are best-effort and may need
> tuning. The code degrades gracefully — it falls back to the current text
> selection or a textarea for extraction, and to the clipboard for insertion.

### 3. Evaluation

The eval calls the backend, so start the backend first. To run without a key,
start the backend in mock mode:

```bash
# terminal 1
cd backend && EMAIL_MOCK=1 uvicorn app.main:app --port 8000

# terminal 2
cd email-reply-generator
python eval/run_eval.py                      # uses http://localhost:8000
```

Or skip the server entirely and call the client directly:

```bash
EMAIL_MOCK=1 python eval/run_eval.py --direct     # mock, no key
python eval/run_eval.py --direct                  # real, needs GROQ_API_KEY
```

Outputs (in `eval/results/`):

- `results.csv` — one row per email × model (latency, reply length, fact counts, intrinsic/extrinsic counts, hallucinated flag).
- `summary.csv` — per-model aggregates (avg/median/p95 latency, hallucination rate, avg intrinsic/extrinsic facts, etc.).
- `replies.jsonl` — the raw generated replies (consumed by the blind rater).
- `significance.csv` — between-model significance tests (see below).
- `latency_by_model.png`, `hallucination_by_model.png` — bar charts.

**Hallucination heuristic (Ji et al., 2023 taxonomy):** for each reply we extract
candidate facts (numbers, dates/times, capitalised named entities), drop bracketed
placeholders like `[insert date]`, and count how many facts do **not** appear in
the source email or its labelled `key_facts`. Each unsupported fact is then split
using the *intrinsic vs. extrinsic* hallucination taxonomy of Ji et al. (2023),
*"Survey of Hallucination in Natural Language Generation"*, ACM Computing Surveys
55(12):

- **intrinsic** — the reply contradicts/alters a detail present in the source
  (best-effort proxy: an unsupported numeric/temporal token when the source
  itself contains numeric/temporal detail — i.e. an existing value was changed).
- **extrinsic** — the reply adds a fact not present in and not verifiable from the
  source (a net-new entity/number).

The per-model *hallucination rate* is the fraction of replies containing at least
one unsupported fact. This is a coarse automated proxy, intended to be
complemented by the blind human rating below, not a ground-truth measure.

**Significance tests (between models):** after the descriptive summary,
`run_eval.py` runs a Kruskal-Wallis omnibus test across the three models plus
pairwise Mann-Whitney U tests (scipy) on **latency** and on **unsupported-fact
counts**, writing `eval/results/significance.csv` and printing a short table. In
MOCK mode some tests are undefined (identical distributions) and are reported as
such rather than fabricated.

### 4. Blind human rating (contextual relevance & tone accuracy)

The proposal evaluates contextual relevance and tone accuracy by **blind human
rating on a 1–5 scale**. `eval/blind_rater.py` loads the raw replies from
`eval/results/replies.jsonl`, shuffles them and assigns anonymous codes (R001…)
so the rater cannot tell which model produced each reply, then presents them one
at a time for a 1–5 contextual-relevance rating and a 1–5 tone-accuracy rating.

```bash
python eval/blind_rater.py            # interactive rating
python eval/blind_rater.py --auto     # non-interactive smoke test (dummy ratings)
python eval/blind_rater.py --limit 5  # rate only the first 5 shuffled replies
```

Outputs (in `eval/results/`):

- `human_ratings.csv` — one row per rated reply (`anon_code, id, category, model, relevance, tone_accuracy`).
- `human_ratings_summary.csv` — mean relevance & tone accuracy per model.
- `human_ratings.db` — the same rows in SQLite (table `human_ratings`).

---

## Repository layout

```
email-reply-generator/
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py          # FastAPI app + endpoints
│   │   ├── groq_client.py   # async Groq (httpx) client
│   │   ├── prompts.py       # anti-hallucination + tone prompts, mock reply
│   │   └── db.py            # SQLite init + insert/stats helpers
│   ├── data/                # app.db created here at runtime
│   ├── requirements.txt
│   ├── .env.example
│   └── run.sh
├── extension/
│   ├── manifest.json        # MV3 (Gmail + Outlook host permissions/matches)
│   ├── content.js           # Gmail + Outlook extraction + compose insertion
│   ├── popup.html / popup.js / styles.css
│   ├── make_icons.py        # generates icons/icon{16,48,128}.png
│   ├── icons/
│   └── demo.html            # test the popup without Gmail
├── eval/
│   ├── dataset.jsonl        # 60 labelled emails (scheduling/complaint/info)
│   ├── run_eval.py          # latency + intrinsic/extrinsic halluc. + significance
│   ├── blind_rater.py       # blind 1-5 human rating (relevance + tone)
│   └── results/             # generated CSVs, JSONL, SQLite + PNGs
├── README.md
└── .gitignore
```

---

## Notes & caveats

- **Mock mode** makes the whole pipeline runnable offline, but latency and
  hallucination figures in mock mode reflect the canned template, not real model
  behaviour. Use a real `GROQ_API_KEY` for meaningful evaluation numbers.
- The hallucination heuristic is intentionally simple and can over- or
  under-count (e.g. it treats any unfamiliar capitalised word as a candidate
  entity). Treat it as a screening signal alongside human feedback.
- Gmail DOM selectors may require maintenance over time.

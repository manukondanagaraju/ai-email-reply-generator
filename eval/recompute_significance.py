#!/usr/bin/env python3
"""Repeated-measures significance for the model comparison.

Each of the 75 emails is answered by all three models, so the observations are
paired (a within-subjects / repeated-measures design). The earlier analysis used
Kruskal-Wallis + Mann-Whitney U, which assume independent samples and ignore the
pairing. This script uses the correct paired tests:

  * latency, unsupported-fact count (continuous / count) -> Friedman omnibus,
    Wilcoxon signed-rank post-hoc (Holm-corrected across the 3 pairs).
  * hallucinated (binary per email)                      -> Cochran's Q omnibus,
    exact McNemar post-hoc (Holm-corrected).

Runs fully offline from results/results.csv. Writes significance_repeated.csv.
"""
from __future__ import annotations
import os
import itertools
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results", "results.csv")
OUT = os.path.join(HERE, "results", "significance_repeated.csv")

df = pd.read_csv(RES)
# keep only rows that succeeded, then keep emails answered by every model
df = df[df["error"].isna() | (df["error"].astype(str).str.len() == 0)]
models = sorted(df["model"].unique())


def paired(metric):
    """Return a wide frame indexed by email id, one column per model, complete cases only."""
    wide = df.pivot_table(index="id", columns="model", values=metric, aggfunc="first")
    return wide.dropna(axis=0, how="any")


def holm(pairs):
    """Holm-Bonferroni correction. pairs = list of (label, p)."""
    order = sorted(pairs, key=lambda kv: kv[1])
    m = len(order)
    out, prev = [], 0.0
    for i, (lab, p) in enumerate(order):
        adj = min(1.0, (m - i) * p)
        adj = max(adj, prev)  # enforce monotonicity
        prev = adj
        out.append((lab, p, adj))
    return out


def cochran_q(mat):
    """Cochran's Q for binary repeated measures. mat: rows=subjects, cols=treatments."""
    mat = np.asarray(mat, dtype=float)
    k = mat.shape[1]
    Gj = mat.sum(axis=0)      # per-treatment totals
    Li = mat.sum(axis=1)      # per-subject totals
    T = mat.sum()
    denom = (k * Li.sum() - (Li ** 2).sum())
    if denom == 0:
        return 0.0, 1.0, k - 1
    Q = (k - 1) * (k * (Gj ** 2).sum() - T ** 2) / denom
    p = stats.chi2.sf(Q, k - 1)
    return Q, p, k - 1


def mcnemar_exact(a, b):
    """Exact McNemar on two binary paired vectors."""
    a = np.asarray(a, dtype=int); b = np.asarray(b, dtype=int)
    n01 = int(((a == 0) & (b == 1)).sum())
    n10 = int(((a == 1) & (b == 0)).sum())
    n = n01 + n10
    if n == 0:
        return n01, n10, 1.0
    p = min(1.0, 2 * stats.binom.cdf(min(n01, n10), n, 0.5))
    return n01, n10, p


rows = []

# ---- continuous / count measures: Friedman + Wilcoxon -----------------------
for metric in ["latency_ms", "n_unsupported"]:
    w = paired(metric)
    cols = [w[m].values for m in w.columns]
    chi, p = stats.friedmanchisquare(*cols)
    rows.append({"test": "friedman", "metric": metric, "model_a": "ALL", "model_b": "-",
                 "statistic": round(float(chi), 4), "p_value": round(float(p), 6),
                 "p_holm": "", "n": len(w),
                 "note": f"repeated-measures omnibus over {list(w.columns)}"})
    pairs = []
    for ma, mb in itertools.combinations(w.columns, 2):
        stat, pp = stats.wilcoxon(w[ma].values, w[mb].values)
        pairs.append((f"{ma}|{mb}", float(pp), float(stat)))
    holmed = holm([(lab, p) for lab, p, _ in pairs])
    stat_by = {lab: s for lab, _, s in pairs}
    for lab, p, adj in holmed:
        ma, mb = lab.split("|")
        rows.append({"test": "wilcoxon_signed_rank", "metric": metric, "model_a": ma,
                     "model_b": mb, "statistic": round(stat_by[lab], 4),
                     "p_value": round(p, 6), "p_holm": round(adj, 6), "n": len(w),
                     "note": "paired post-hoc"})

# ---- binary measure: Cochran's Q + McNemar ----------------------------------
wb = paired("hallucinated")
Q, p, dfree = cochran_q(wb.values)
rows.append({"test": "cochran_q", "metric": "hallucinated", "model_a": "ALL", "model_b": "-",
             "statistic": round(Q, 4), "p_value": round(p, 6), "p_holm": "", "n": len(wb),
             "note": f"repeated-measures binary omnibus, df={dfree}"})
pairs = []
for ma, mb in itertools.combinations(wb.columns, 2):
    n01, n10, pp = mcnemar_exact(wb[ma].values, wb[mb].values)
    pairs.append((f"{ma}|{mb}", pp, (n01, n10)))
holmed = holm([(lab, p) for lab, p, _ in pairs])
cnt_by = {lab: c for lab, _, c in pairs}
for lab, p, adj in holmed:
    ma, mb = lab.split("|")
    n01, n10 = cnt_by[lab]
    rows.append({"test": "mcnemar_exact", "metric": "hallucinated", "model_a": ma,
                 "model_b": mb, "statistic": f"b={n10},c={n01}", "p_value": round(p, 6),
                 "p_holm": round(adj, 6), "n": len(wb), "note": "paired post-hoc"})

out = pd.DataFrame(rows)
out.to_csv(OUT, index=False)
pd.set_option("display.width", 140, "display.max_columns", 20)
print(out.to_string(index=False))
print(f"\nwrote {OUT}")

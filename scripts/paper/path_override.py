"""path_override: does letting strong KG paths override the time-valid CF+KG's ranking help? (E2, after the 12/10
reviews). Validation only.

The report's first fix (Section 8) says: let strong 1-hop and via-artist paths override CF's rank, because on test the
path scores alone put 99.7% of the answers with a 1-hop path in the top ten, against 92.1% for CF+KG. Reviewer R1 (12/10)
asked to test it before proposing it. This script tests it on validation, with the time-valid CF+KG (the report's main
method) as the base, and chooses the rule by nested 5-fold cross-validation, so the result is not tuned on the questions
it is scored on.

Base: the time-valid CF+KG's out-of-fold score of every validation candidate (common.oof_scores: the folds, seeds and
settings of cf_kg_ltr_tune.py; its top ten is checked against the committed cf_kg_ltr_clean_kg_match_no_undated_cv_val.jsonl).
Rule (needs no training): a candidate is "strong" when one of its stored paths (data/inputs/kg_paths_val.parquet, the
validation cut) is of a kind in K and has a path score >= t. The m strongest candidates of a question (best such path
score, ties by md5) are put into the top ten:
  top     they go first, in strength order, then the base ranking
  insert  the ones already in the base top ten stay where they are; the others take the last places of the top ten
          (a strong candidate is never pushed out)
Grid: K in {1-hop, 1-hop or via artist}; t in {any, the 50th, 75th, 90th percentile of those path scores over all
validation candidates (no answers used)}; m in {1, 2, 3, 5, 10}; placement in {top, insert}: 80 rules, plus "no
override" (the base itself, preferred on ties). The rule as Section 8 words it is (1-hop or via artist, any, 10, top).
Nested choice (README 3.6 rules): outer folds kg_match.fold_of; for outer fold k the rule with the best HR@10, then
NDCG@10, on the other 4 folds is applied to fold k. Reported: the nested result minus the base (paired bootstrap, 2,000,
seed 2026, as eval_subset.py); the pick of every fold and on all validation; the best rules on all validation (chosen
and scored on the same questions: optimistic); and, for the base, the rule chosen on all validation, the Section 8 rule
and KG-only, HR@10 by the kind of the answer's best path.
Reads data/answer_key/answers_val.jsonl, never test. Writes reports/paper/path_override_val.md (+ .json).
usage, from the repository root: python -X utf8 scripts/paper/path_override.py
"""
import hashlib
import json
import math
import os

import duckdb
import numpy as np

from common import OUT, ROOT, answers, fmt_ci, oof_scores, paired_ci, predictions, questions, write

import kg_match as km  # noqa: E402  (scripts/ is on the path through common)

BASE = "clean_kg_match_no_undated"
KINDS = {"1-hop": ("direct",), "1-hop or via artist": ("direct", "artist")}
PCTS = [None, 50, 75, 90]                # None = any path of the kind
MS = [1, 2, 3, 5, 10]
PLACES = ["top", "insert"]
SECTION8 = ("1-hop or via artist", None, 10, "top")
NONE = ("no override",)


def md5(c, qid):
    return hashlib.md5((c + qid).encode()).hexdigest()


def label(rule, cuts):
    if rule == NONE:
        return "no override (base)"
    k, p, m, place = rule
    t = "any" if p is None else f">= {cuts[k][p]:.3g} (p{p})"
    return f"{k}, score {t}, at most {m}, {place}"


def top_ten(rule, base, strong, cuts):
    """the new top ten of one question"""
    if rule == NONE:
        return base[:10]
    k, p, m, place = rule
    t = -math.inf if p is None else cuts[k][p]
    S = [c for s, c in strong[k] if s >= t][:m]
    if place == "top":
        Sset = set(S)
        return (S + [c for c in base if c not in Sset])[:10]
    keep, out = list(base[:10]), [c for c in S if c not in base[:10]]
    Sset = set(S)
    while len(keep) + len(out) > 10:                        # drop the last base item that is not strong
        i = max(j for j, c in enumerate(keep) if c not in Sset)
        keep.pop(i)
    return keep + out


def main():
    qs, ans = questions("val"), answers("val")
    qids = list(qs)
    fold = np.array([km.fold_of(q) for q in qids])
    sc = oof_scores(BASE)
    base = {q: sorted(qs[q]["candidates"], key=lambda c: (-sc[(q, c)], md5(c, q))) for q in qids}
    committed = predictions(f"cf_kg_ltr_{BASE}", "val")
    same = sum(base[q][:10] == committed[q] for q in qids)

    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    paths = con.execute(f"SELECT qid, candidate, via, max(score) FROM read_parquet('{ROOT}/data/inputs/kg_paths_val.parquet') "
                        "GROUP BY 1, 2, 3").fetchall()
    best = {}                                               # (qid, candidate) -> {via: best score}
    for q, c, via, s in paths:
        best.setdefault((q, c), {})[via] = s
    strong = {q: {k: [] for k in KINDS} for q in qids}
    values = {k: [] for k in KINDS}
    for (q, c), d in best.items():
        if q not in strong:
            continue
        for k, vias in KINDS.items():
            s = max((d[v] for v in vias if v in d), default=None)
            if s is not None:
                strong[q][k].append((s, c))
                values[k].append(s)
    for q in qids:
        for k in KINDS:
            strong[q][k].sort(key=lambda t: (-t[0], md5(t[1], q)))
    cuts = {k: {p: float(np.percentile(values[k], p)) for p in PCTS if p is not None} for k in KINDS}
    kind = {q: ("1-hop" if "direct" in best.get((q, ans[q]["positive"]), {}) else
                "via artist" if "artist" in best.get((q, ans[q]["positive"]), {}) else
                "via label" if "label" in best.get((q, ans[q]["positive"]), {}) else "no path") for q in qids}

    rules = [NONE] + [(k, p, m, pl) for k in KINDS for p in PCTS for m in MS for pl in PLACES]
    H, N = {}, {}
    for r in rules:
        h, n = np.zeros(len(qids)), np.zeros(len(qids))
        for i, q in enumerate(qids):
            top = top_ten(r, base[q], strong[q], cuts)
            a = ans[q]["positive"]
            if a in top:
                h[i], n[i] = 1.0, 1 / math.log2(top.index(a) + 2)
        H[r], N[r] = h, n

    def pick(mask):
        return max(rules, key=lambda r: (round(H[r][mask].mean(), 10), round(N[r][mask].mean(), 10), -rules.index(r)))

    picks, nh, nn = {}, np.zeros(len(qids)), np.zeros(len(qids))
    for k in range(km.FOLDS):
        r = pick(fold != k)
        picks[k] = r
        nh[fold == k], nn[fold == k] = H[r][fold == k], N[r][fold == k]
    every = np.ones(len(qids), bool)
    all_pick = pick(every)
    d_h = paired_ci(list(nh), list(H[NONE]))
    d_n = paired_ci(list(nn), list(N[NONE]))

    L = ["# Strong KG paths overriding the time-valid CF+KG (validation, 3,743 questions, E2)", "",
         "Base: time-valid CF+KG, out-of-fold scores (folds of cf_kg_ltr_tune.py). Rule: the m candidates with the strongest "
         "path of kind K (score >= t) go into the top ten, first (top) or in the last places (insert). 80 rules plus no "
         "override; the rule is chosen by nested 5-fold CV on the folds of kg_match.fold_of (best HR@10, then NDCG@10, on the "
         "other 4 folds; ties: no override, then grid order). Differences: paired bootstrap (2,000, seed 2026).", "",
         f"Check: the base's top ten equals outputs/predictions/cf_kg_ltr_{BASE}_cv_val.jsonl for {same} of {len(qids)} questions.",
         "Path-score cuts (percentiles over all validation candidates with such a path): " +
         "; ".join(f"{k}: p50 {cuts[k][50]:.3g}, p75 {cuts[k][75]:.3g}, p90 {cuts[k][90]:.3g} ({len(values[k]):,} candidates)"
                   for k in KINDS) + ".", "",
         "| | HR@10 | NDCG@10 |", "|---|---|---|",
         f"| base: time-valid CF+KG | {H[NONE].mean():.4f} | {N[NONE].mean():.4f} |",
         f"| nested choice of the rule (honest) | {nh.mean():.4f} | {nn.mean():.4f} |",
         f"| nested - base [95% CI] | {fmt_ci(*d_h, 4)} | {fmt_ci(*d_n, 4)} |", "",
         "| outer fold | questions | rule chosen on the other 4 folds |", "|---|---|---|"]
    for k in range(km.FOLDS):
        L.append(f"| {k} | {int((fold == k).sum())} | {label(picks[k], cuts)} |")
    L += ["", f"Chosen on all validation: {label(all_pick, cuts)}.", "",
          "Best 10 rules on all validation (chosen and scored on the same questions, so optimistic), and the Section 8 rule:", "",
          "| rule | HR@10 | NDCG@10 | HR@10 - base [95% CI] | questions changed |", "|---|---|---|---|---|"]
    order = sorted(rules, key=lambda r: (-H[r].mean(), -N[r].mean(), rules.index(r)))
    shown = order[:10] + ([SECTION8] if SECTION8 not in order[:10] else [])
    out_rules = {}
    for r in shown:
        changed = int(sum(top_ten(r, base[q], strong[q], cuts) != base[q][:10] for q in qids))
        d = paired_ci(list(H[r]), list(H[NONE]))
        tag = " (Section 8)" if r == SECTION8 else ""
        L.append(f"| {label(r, cuts)}{tag} | {H[r].mean():.4f} | {N[r].mean():.4f} | {fmt_ci(*d, 4)} | {changed} |")
        out_rules[label(r, cuts)] = {"HR@10": round(H[r].mean(), 4), "NDCG@10": round(N[r].mean(), 4),
                                     "HR@10_minus_base": round(d[0], 4), "ci95": [round(x, 4) for x in d[1]],
                                     "questions_changed": changed}

    kg_only = predictions("kg_only", "val")
    ko = np.array([1.0 if ans[q]["positive"] in kg_only[q] else 0.0 for q in qids])
    cols = [("base", H[NONE]), ("chosen on all val", H[all_pick]), ("Section 8 rule", H[SECTION8]), ("KG-only", ko)]
    L += ["", "HR@10 by the kind of the answer's best stored path:", "",
          "| answer's best path | n | " + " | ".join(n for n, _ in cols) + " | chosen - base [95% CI] | Section 8 - base [95% CI] |",
          "|---|---|" + "---|" * len(cols) + "---|---|"]
    slices = {}
    for kd in ("1-hop", "via artist", "via label", "no path"):
        sel = np.array([kind[q] == kd for q in qids])
        g1 = paired_ci(list(H[all_pick][sel]), list(H[NONE][sel]))
        g2 = paired_ci(list(H[SECTION8][sel]), list(H[NONE][sel]))
        L.append(f"| {kd} | {int(sel.sum()):,} | " + " | ".join(f"{h[sel].mean():.3f}" for _, h in cols)
                 + f" | {fmt_ci(*g1)} | {fmt_ci(*g2)} |")
        slices[kd] = {"n": int(sel.sum()), **{n: round(float(h[sel].mean()), 4) for n, h in cols}}
    gained = int(((H[all_pick] == 1) & (H[NONE] == 0)).sum())
    lost = int(((H[all_pick] == 0) & (H[NONE] == 1)).sum())
    L += ["", f"Rule chosen on all validation vs. base: {gained} answers gained, {lost} lost."]
    write("path_override_val.md", "\n".join(L))
    data = {"base": BASE, "base_same_top_ten": same, "cuts": cuts,
            "base_result": {"HR@10": round(H[NONE].mean(), 4), "NDCG@10": round(N[NONE].mean(), 4)},
            "nested": {"HR@10": round(nh.mean(), 4), "NDCG@10": round(nn.mean(), 4),
                       "HR@10_minus_base": round(d_h[0], 4), "HR@10_ci95": [round(x, 4) for x in d_h[1]],
                       "NDCG@10_minus_base": round(d_n[0], 4), "NDCG@10_ci95": [round(x, 4) for x in d_n[1]],
                       "picks": {k: label(r, cuts) for k, r in picks.items()}},
            "all_pick": label(all_pick, cuts), "rules": out_rules, "slices": slices,
            "all_pick_gained_lost": [gained, lost]}
    with open(os.path.join(OUT, "path_override_val.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1)


if __name__ == "__main__":
    main()

"""Shared helpers for the nested 5-fold cross-validation of README 3.6 (experiment 16). Validation only.

Every script in scripts/nested/ follows the same rules (README 3.6):
  - folds: kg_match.fold_of, the same 5 folds for every method;
  - outer fold k: a setting is chosen on the other 4 folds only and scored on fold k;
  - learned models: the inner score of outer k, inner j comes from a model trained on the 3 other folds
    (pair_models below: each pair {k, j} is trained once and shared by outer k and outer j);
  - ties: the rule of the original script, then the current setting, then the earlier setting in the grid.
Nothing here reads test answers or writes model files, predictions or anything outside reports/nested/ and
work/nested_cache/.
"""
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.dirname(HERE)
ROOT = os.path.dirname(SCRIPTS).replace("\\", "/")   # DuckDB paths on Windows
sys.path.insert(0, SCRIPTS)
import cf_kg_hybrid_tune as ht  # noqa: E402  (paired bootstrap of eval_subset.py)
import kg_match as km  # noqa: E402
import rank_data as rd  # noqa: E402

FOLDS = km.FOLDS
PAIRS = list(itertools.combinations(range(FOLDS), 2))
CACHE = os.path.join(ROOT, "work", "nested_cache")
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f} s]", *a, flush=True)


def out_dir(quick):
    d = os.path.join(ROOT, "reports", "nested", "quick") if quick else os.path.join(ROOT, "reports", "nested")
    os.makedirs(d, exist_ok=True)
    return d


def cache_path(name):
    os.makedirs(CACHE, exist_ok=True)
    return os.path.join(CACHE, name)


class Val:
    """validation questions in file order, the answer's position, the tie order and the fold of every question"""

    def __init__(self):
        self.qs = rd.load_questions(ROOT, "val")
        with open(f"{ROOT}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
            self.answer = {r["qid"]: r["positive"] for r in map(json.loads, f)}
        self.qids = [q["qid"] for q in self.qs]
        self.n = len(self.qs)
        self.pos = np.array([q["candidates"].index(self.answer[q["qid"]]) for q in self.qs])
        # ties by md5(candidate || qid), as kg_only_rank.py, kg_match_tune.py and cf_kg_hybrid_rank.tie
        self.tie = np.array([[int(hashlib.md5((c + q["qid"]).encode()).hexdigest()[:13], 16) for c in q["candidates"]]
                             for q in self.qs], dtype=float)
        self.fold = np.array([km.fold_of(q) for q in self.qids])

    def answer_rank(self, S):
        """S: questions x 100 scores (candidates in file order) -> rank of the answer, ties by md5 (smaller first)"""
        idx = np.arange(len(S))
        s, t = S[idx, self.pos][:, None], self.tie[idx, self.pos][:, None]
        return 1 + ((S > s) | ((S == s) & (self.tie < t))).sum(axis=1)

    def answer_rank_rows(self, S, rows):
        """the same for a subset of questions (rows = their indices)"""
        s, t = S[np.arange(len(rows)), self.pos[rows]][:, None], self.tie[rows, self.pos[rows]][:, None]
        return 1 + ((S > s) | ((S == s) & (self.tie[rows] < t))).sum(axis=1)


def hit_ndcg(r):
    r = np.asarray(r)
    return (r <= 10).astype(float), np.where(r <= 10, 1 / np.log2(r + 1), 0.0)


def m4(x):
    return round(float(np.mean(x)), 4) if len(x) else None


def select(configs, score, current):
    """the best config: highest score(c) (a tuple, the original rule), then the current config, then grid order"""
    return max(configs, key=lambda c: (score(c), c == current, -configs.index(c)))


def nested_rule_based(val, perq, score_on, current):
    """settings that need no training. perq: {config: (hit, ndcg)} over all questions.
    score_on(hit, ndcg, mask, config) -> tuple to maximise on the questions in mask.
    Returns the pick of every outer fold, the nested out-of-fold (hit, ndcg) and the pick on all validation."""
    configs = list(perq)
    picks, hit, nd = {}, np.zeros(val.n), np.zeros(val.n)
    for k in range(FOLDS):
        inner, outer = val.fold != k, val.fold == k
        p = select(configs, lambda c: score_on(*perq[c], inner, c), current)
        picks[k] = p
        hit[outer], nd[outer] = perq[p][0][outer], perq[p][1][outer]
    every = np.ones(val.n, bool)
    all_pick = select(configs, lambda c: score_on(*perq[c], every, c), current)
    return picks, (hit, nd), all_pick


def hr_then_ndcg(h, n, mask, c=None):
    return (m4(h[mask]), m4(n[mask]))


def ndcg_only(h, n, mask, c=None):
    return (m4(n[mask]),)


def compare(nested, current):
    """paired bootstrap of nested minus current (lists over all validation questions)"""
    return ht.paired(*([float(x) for x in a] for a in (nested[0], nested[1], current[0], current[1])))


def environment():
    try:
        import lightgbm
        lgb_version = lightgbm.__version__
    except ImportError:
        lgb_version = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "lightgbm": lgb_version,
            "numpy": np.__version__, "folds": "kg_match.fold_of", "seconds": round(time.time() - T0)}


def fmt(c):
    if isinstance(c, dict):
        return ", ".join(f"{k}={v}" for k, v in c.items())
    if isinstance(c, (tuple, list)):
        return ", ".join("all" if x is None else str(x) for x in c)
    return str(c)


def summary_lines(title, val, picks, nested, current_perq, current, all_pick, extra=None):
    """the common part of every report: picks per fold, nested vs current, the pick on all validation"""
    d = compare(nested, current_perq)
    L = [f"# {title}", "",
         "Nested 5-fold cross-validation on validation (README 3.6). Each question is scored by a setting chosen on the "
         "other 4 folds. Folds: kg_match.fold_of.", "",
         "| outer fold | questions | setting chosen on the other 4 folds | same as now |", "|---|---|---|---|"]
    for k in range(FOLDS):
        L.append(f"| {k} | {int((val.fold == k).sum())} | {fmt(picks[k])} | {'yes' if picks[k] == current else '**no**'} |")
    L += ["", f"Current setting: {fmt(current)}. Chosen on all validation: {fmt(all_pick)} "
              f"({'same as now' if all_pick == current else '**differs from now**'}).", "",
          "| | HR@10 | NDCG@10 |", "|---|---|---|",
          f"| nested (honest) | {m4(nested[0]):.4f} | {m4(nested[1]):.4f} |",
          f"| current setting, same questions | {m4(current_perq[0]):.4f} | {m4(current_perq[1]):.4f} |",
          f"| nested - current [95% CI] | {d['HR@10_diff']:+.4f} {d['HR@10_diff_ci95']} | "
          f"{d['NDCG@10_diff']:+.4f} {d['NDCG@10_diff_ci95']} |"]
    if extra:
        L += [""] + extra
    return L, d


def write(path_md, lines, path_json=None, data=None):
    with open(path_md, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    if path_json:
        with open(path_json, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=1, ensure_ascii=False, default=str)
    log(f"-> {os.path.relpath(path_md, ROOT)}")


def fold_mean_sd(val, x):
    """mean and standard deviation (ddof 1) of the 5 per-fold means of x"""
    m = np.array([x[val.fold == k].mean() for k in range(FOLDS)])
    return float(m.mean()), float(m.std(ddof=1))


def cv_table(val, items, metric_note):
    """the 5-fold table of every setting. items: [(label, hit, ndcg, is_final, is_current)], in the order to show.
    Pooled = all questions together (the score the selection rule of README 3.6 uses); per fold = mean +- sd of the
    5 fold means."""
    L = ["5-fold cross-validation of every setting. The final setting is the one with the best pooled score "
         f"({metric_note}; README 3.6). Pooled = the 5 folds' questions together; per fold = mean ± sd of the 5 fold means.",
         "", "| setting | HR@10 pooled | HR@10 per fold | NDCG@10 pooled | NDCG@10 per fold | |", "|---|---|---|---|---|---|"]
    for label, h, n, final, cur in items:
        (hm, hs), (nm, ns) = fold_mean_sd(val, h), fold_mean_sd(val, n)
        tags = ", ".join(t for t, on in (("**final**", final), ("current", cur)) if on)
        L.append(f"| {label} | {m4(h):.4f} | {hm:.4f} ± {hs:.4f} | {m4(n):.4f} | {nm:.4f} ± {ns:.4f} | {tags} |")
    return L


def pair_of(k, j):
    return (min(k, j), max(k, j))


def inner_rows(val, k):
    """for outer fold k: {inner fold j: indices of its questions}"""
    return {j: np.where(val.fold == j)[0] for j in range(FOLDS) if j != k}


def lgb_rank_mean(val, S_rows, rows):
    """(hit, ndcg) of a block of scores"""
    return hit_ndcg(val.answer_rank_rows(S_rows, rows))


def round_math(x):
    return float(x) if not (isinstance(x, float) and math.isnan(x)) else None

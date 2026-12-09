"""n8_transe: nested 5-fold cross-validation of TransE (README 3.6 rules, item 8; written 12/09 before the run). Validation only.

TransE (scripts/transe_train.py) learns from the KG triples alone and never sees an answer. So, as for KG-only, every
setting scores every validation question once, and only the choice of setting uses answers.
Grid, 120 settings: dim {64, 128} x margin {1, 2} x epoch {10, 20, ..., 100} x scoring {centroid, knn10, wmean}.
Rule: HR@10, then NDCG@10, then the default setting (dim 128, margin 1, epoch 100, centroid), then grid order.
Outer fold k: the setting is chosen on the other 4 folds and scores fold k (common.nested_rule_based). Final setting:
the best pooled 5-fold score, which for a method without training is the score on all validation (README 3.6). The
default plays the part of "the current setting" in the common report.
Also reported:
  - the nested TransE against the committed validation predictions of KG-only, KG match and B4 (paired bootstrap as
    eval_subset.py; KG-only and B4 use settings chosen on all validation, KG match is out-of-fold)
  - the same on the first 1,000 questions (rank_data.select_questions), the subset of the LLM runs
  - answers vs wrong options without a vector (no kept edge: ranked last; README section 7, known issue 8)
Reads work/transe/val_d*_m*/ (python scripts/transe_train.py --split val --grid) and data/answer_key/ (this is an
evaluation script). Writes reports/nested/transe_val.md / .json; the json has the final setting for transe_rank.py.
usage: python -X utf8 scripts/nested/n8_transe.py [--quick]
  --quick reads work/transe_quick/ (transe_train.py --quick, 200 questions) and writes reports/nested/quick/
"""
import argparse
import glob
import json
import os

import numpy as np

import common as C
import eval_subset as es
import rank_data as rd

SCORINGS = ("centroid", "knn10", "wmean")
DEFAULT = (128, 1.0, 100, "centroid")
COMPARE = {"KG-only": "kg_only_val.jsonl", "KG match": "kg_match_val.jsonl", "B4": "b4_val.jsonl"}


def label(c):
    return f"dim {c[0]}, margin {c[1]:g}, epoch {c[2]}, {c[3]}"


class Sub:
    """the first n validation questions (only for --quick)"""

    def __init__(self, val, n):
        self.qs, self.qids, self.n, self.answer = val.qs[:n], val.qids[:n], n, val.answer
        self.pos, self.tie, self.fold = val.pos[:n], val.tie[:n], val.fold[:n]
        self.answer_rank = lambda S: C.Val.answer_rank(self, S)


def load_scores(val, base):
    """{setting: (hit, ndcg)} in grid order, the run metadata, and the score arrays of every setting's file"""
    found, metas = {}, {}
    for run in sorted(glob.glob(os.path.join(base, "val_d*_m*"))):
        with open(os.path.join(run, "meta.json"), encoding="utf-8") as f:
            m = json.load(f)
        if not m.get("complete"):
            C.log(f"not complete, skipped: {run}")
            continue
        metas[(m["dim"], float(m["margin"]))] = m
        for ep in m["checkpoints"]:
            found[(m["dim"], float(m["margin"]), ep)] = os.path.join(run, f"scores_ep{ep:03d}.npz")
    assert found, f"no finished run in {base}: run scripts/transe_train.py --split val --grid first"
    perq, files = {}, {}
    for d, mg, ep in sorted(found):
        z = np.load(found[(d, mg, ep)])
        assert [str(x) for x in z["qids"]] == val.qids, "the scores are not in the order of questions_val.jsonl"
        for s in SCORINGS:
            S = z[s].astype(np.float64)
            perq[(d, mg, ep, s)] = C.hit_ndcg(val.answer_rank(S))
            files[(d, mg, ep, s)] = found[(d, mg, ep)]
    return perq, metas, files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    val = C.Val()
    base = os.path.join(C.ROOT, "work", "transe_quick" if args.quick else "transe")
    if args.quick:
        val = Sub(val, 200)
    perq, metas, files = load_scores(val, base)
    configs = list(perq)
    default = DEFAULT if DEFAULT in perq else configs[-1]
    if default != DEFAULT:
        C.log(f"the default {label(DEFAULT)} was not run; using {label(default)} instead")
    picks, nested, all_pick = C.nested_rule_based(val, perq, C.hr_then_ndcg, default)
    L, d = C.summary_lines("TransE (relations only): nested 5-fold cross-validation", val, picks, nested,
                           perq[default], default, all_pick)
    L += ["", f"A setting is (dim, margin, epoch, scoring). There is no committed TransE setting, so \"current\" is the "
              f"default registered before the run: {label(default)}. Selection: HR@10, then NDCG@10."]

    # every (dim, margin, scoring) at its best pooled epoch, then the epochs of the final one
    items, seen = [], set()
    for c in configs:
        key = (c[0], c[1], c[3])
        if key in seen:
            continue
        seen.add(key)
        best = max((x for x in configs if (x[0], x[1], x[3]) == key),
                   key=lambda x: (C.m4(perq[x][0]), C.m4(perq[x][1])))
        items.append((label(best), *perq[best], best == all_pick, best == default))
    if label(default) not in {i[0] for i in items}:
        items.append((label(default), *perq[default], default == all_pick, True))
    L += ["", "## Every setting", "", "Each dimension, margin and scoring at its best epoch (all 120 settings are in "
          "the json)."] + [""] + C.cv_table(val, items, "HR@10, then NDCG@10")
    curve = [x for x in configs if (x[0], x[1], x[3]) == (all_pick[0], all_pick[1], all_pick[3])]
    L += ["", "Epochs of the final dimension, margin and scoring (all validation):", "",
          "| epoch | HR@10 | NDCG@10 |", "|---|---|---|"]
    L += [f"| {x[2]} | {C.m4(perq[x][0]):.4f} | {C.m4(perq[x][1]):.4f} |" for x in curve]

    # against other methods: nested TransE vs their committed validation predictions
    cands = {q["qid"]: set(q["candidates"]) for q in val.qs}
    dev = {q["qid"] for q in rd.select_questions(val.qs, 1000)} if not args.quick else set(val.qids)
    dev_mask = np.array([q in dev for q in val.qids])
    rows, comp = [], {}
    rows.append(("TransE, nested", nested[0], nested[1]))
    for name, fn in COMPARE.items():
        path = os.path.join(C.ROOT, "outputs", "predictions", fn)
        if not os.path.exists(path):
            C.log(f"missing {path}, not compared")
            continue
        preds, _ = es.load_preds(path, cands)
        h, n = (np.array(x) for x in es.per_question(preds, val.answer, val.qids))
        rows.append((name, h, n))
        fl = lambda x: [float(v) for v in x]
        comp[name] = {"all": C.ht.paired(fl(nested[0]), fl(nested[1]), fl(h), fl(n)),
                      "first_1000": C.ht.paired(fl(nested[0][dev_mask]), fl(nested[1][dev_mask]),
                                                fl(h[dev_mask]), fl(n[dev_mask]))}
    L += ["", "## Against other methods", "",
          "Their committed validation predictions: KG-only and B4 use settings chosen on all validation (their nested "
          "results are in kg_only_val.md and b4_val.md), KG match is out-of-fold. The first 1,000 questions are the "
          "subset of the LLM runs (rank_data.select_questions).", "",
          "| method | HR@10 | NDCG@10 | HR@10, first 1,000 | NDCG@10, first 1,000 |", "|---|---|---|---|---|"]
    for name, h, n in rows:
        L.append(f"| {name} | {C.m4(h):.4f} | {C.m4(n):.4f} | {C.m4(h[dev_mask]):.4f} | {C.m4(n[dev_mask]):.4f} |")
    L += ["", "| TransE (nested) minus | HR@10 [95% CI] | NDCG@10 [95% CI] |", "|---|---|---|"]
    for name, r in comp.items():
        a = r["all"]
        L.append(f"| {name} | {a['HR@10_diff']:+.4f} {a['HR@10_diff_ci95']} | {a['NDCG@10_diff']:+.4f} {a['NDCG@10_diff_ci95']} |")

    # candidates without a vector are ranked last; do answers lose their vector more often?
    S = np.load(files[all_pick])[all_pick[3]]
    has_user = np.isfinite(S).any(axis=1)
    novec = ~np.isfinite(S)
    is_ans = np.zeros_like(novec)
    is_ans[np.arange(val.n), val.pos] = True
    a_rate = float(novec[has_user][is_ans[has_user]].mean())
    w_rate = float(novec[has_user][~is_ans[has_user]].mean())
    m0 = metas[(all_pick[0], all_pick[1])]
    L += ["", "## Coverage", "",
          f"- KG of the run: {m0['entities']:,} entities ({m0['artists']:,} artists, {m0['labels']:,} labels), "
          f"{len(m0['relations'])} relations, {m0['triples']:,} triples; {sum(m0['seconds']):,.0f} s of training on {m0['device']}.",
          f"- Liked artists with a vector: {m0['liked_with_vector']:.1%}. Users with none: {int((~has_user).sum())} questions "
          "(every candidate gets -inf, so md5 order).",
          f"- Candidates without a vector (no kept edge, ranked last): answers {a_rate:.1%}, wrong options {w_rate:.1%}. "
          "Strict filtering removes answers' edges more often (README section 7, known issue 8), so this works against TransE."]

    out = C.out_dir(args.quick)
    data = {"final": {"dim": all_pick[0], "margin": all_pick[1], "epoch": all_pick[2], "scoring": all_pick[3]},
            "default": list(default), "picks": {k: list(v) for k, v in picks.items()},
            "nested": {"HR@10": C.m4(nested[0]), "NDCG@10": C.m4(nested[1]),
                       "first_1000": {"HR@10": C.m4(nested[0][dev_mask]), "NDCG@10": C.m4(nested[1][dev_mask])}},
            "nested_minus_default": d, "compare": comp,
            "settings": {label(c): {"HR@10": C.m4(perq[c][0]), "NDCG@10": C.m4(perq[c][1])} for c in configs},
            "no_vector": {"answers": a_rate, "wrong_options": w_rate},
            "runs": {f"dim {k[0]}, margin {k[1]:g}": {x: v[x] for x in ("entities", "triples", "loss", "seconds", "device", "torch")}
                     for k, v in metas.items()},
            "environment": C.environment()}
    C.write(os.path.join(out, "transe_val.md"), L, os.path.join(out, "transe_val.json"), data)
    print("\n".join(L))


if __name__ == "__main__":
    main()

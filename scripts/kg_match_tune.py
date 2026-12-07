"""kg_match_tune: train and check the KG match ranker (kg_match.py) on validation. Never touches test.

Model: LightGBM LambdaRank on the 16 features of kg_match.py, one group of 100 candidates per question, every feature
constrained to be monotone (a higher value never lowers the score). The only answers it reads are answers_val.
  1. 5 fold models. The fold of a question is md5("fold|" + qid) % 5; each model is trained on the other 4 folds and
     scores its own fold, so every validation question is scored by a model that never saw its answer (out-of-fold).
     These fold models are what kg_match.py uses on validation.
  2. The number of trees is the same for all models. It is the one with the best out-of-fold NDCG@10 on the 2,743
     questions OUTSIDE the first 1,000 (rank_data.select_questions); the first 1,000 only check it.
  3. The final model for test is trained on all 3,743 questions with that number of trees.
  4. One temperature turns scores into chances (softmax over the 100 candidates): the one that makes the out-of-fold
     answers most likely. The report shows whether the chances can be trusted.
Other hyper-parameters are those of cf_kg_ltr_tune.py (README experiment 12) and were not searched.

--ablation repeats step 1 for parts of the method, for the claims a report would make about it, and for controls.

Outputs: reports/kg_match_model_<fold0..fold4|final>.txt, reports/kg_match_tuning_val.json / .md
Then run:  python scripts/kg_match.py --split val

usage:
  python scripts/kg_match_tune.py                # about 2 minutes on a laptop CPU
  python scripts/kg_match_tune.py --ablation     # about 8 minutes
"""
import argparse
import hashlib
import json
import os
import sys
import time

import lightgbm as lgb
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cf_kg_hybrid_tune as ht  # noqa: E402  (paired bootstrap, same as eval_subset.py)
import kg_match as km  # noqa: E402
import rank_data as rd  # noqa: E402

PARAMS = dict(objective="lambdarank", learning_rate=0.03, num_leaves=15, min_data_in_leaf=200, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, lambdarank_truncation_level=20, seed=2026,
              monotone_constraints_method="advanced", deterministic=True, force_row_wise=True, num_threads=4, verbose=-1)
ROUNDS = [50, 100, 150, 200, 300, 400, 500, 600, 800, 1000]


class Val:
    """the validation questions, their answers and the KG-only baseline"""

    def __init__(self, root):
        self.root, self.qs = root, rd.load_questions(root, "val")
        with open(f"{root}/data/answer_key/answers_val.jsonl", encoding="utf-8") as f:
            answer = {r["qid"]: r["positive"] for r in map(json.loads, f)}
        self.n = np.arange(len(self.qs))
        self.pos = np.array([q["candidates"].index(answer[q["qid"]]) for q in self.qs])
        self.tie = np.array([[int(hashlib.md5((c + q["qid"]).encode()).hexdigest()[:13], 16) for c in q["candidates"]]
                             for q in self.qs], dtype=float)
        self.fold = np.array([km.fold_of(q["qid"]) for q in self.qs])
        first = {q["qid"] for q in rd.select_questions(self.qs, 1000)}
        self.first = np.array([q["qid"] in first for q in self.qs])
        ps = rd.load_path_scores(root, "val", [q["qid"] for q in self.qs])
        self.kg_only = np.array([[ps.get((q["qid"], c), 0.0) for c in q["candidates"]] for q in self.qs])

    def rank(self, S):
        """rank of the answer, ties by md5(candidate || qid) as in kg_only_rank.py"""
        s, t = S[self.n, self.pos][:, None], self.tie[self.n, self.pos][:, None]
        return 1 + ((S > s) | ((S == s) & (self.tie < t))).sum(axis=1)

    def summary(self, S):
        r = self.rank(S)
        h, n = hit_ndcg(r)
        bh, bn = hit_ndcg(self.rank(self.kg_only))
        part = {"all": slice(None), "first_1000": self.first}
        return {name: {"HR@10": round(h[x].mean(), 4), "NDCG@10": round(n[x].mean(), 4),
                       "HR@30": round((r[x] <= 30).mean(), 4),
                       "vs_kg_only": ht.paired(*(y[x].tolist() for y in (h, n, bh, bn)))}
                for name, x in part.items()}


def hit_ndcg(r):
    return (r <= 10).astype(float), np.where(r <= 10, 1 / np.log2(r + 1), 0.0)


def train(X, pos, rounds):
    y = np.zeros(X.shape[:2])
    y[np.arange(len(pos)), pos] = 1
    params = dict(PARAMS, monotone_constraints=[1] * X.shape[2])
    return lgb.train(params, lgb.Dataset(X.reshape(-1, X.shape[2]), y.ravel(), group=[X.shape[1]] * len(X)), rounds)


def predict(model, X, rounds=None):
    return model.predict(X.reshape(-1, X.shape[2]), num_iteration=rounds).reshape(X.shape[:2])


def crossval(v, X, rounds):
    """out-of-fold scores with `rounds` trees"""
    S = np.zeros(X.shape[:2])
    for k in range(km.FOLDS):
        m = v.fold == k
        S[m] = predict(train(X[~m], v.pos[~m], rounds), X[m])
    return S


def fit_temperature(S, pos):
    """the softmax temperature that makes the answers most likely"""
    def loss(t):
        s = S / t
        m = s.max(axis=1, keepdims=True)
        return float((np.log(np.exp(s - m).sum(axis=1)) + m[:, 0] - s[np.arange(len(pos)), pos]).mean())
    grid = np.round(np.exp(np.linspace(np.log(0.1), np.log(10), 400)), 4)
    return float(min(grid, key=loss))


def reliability(S, pos, temperature):
    """do the chances mean what they say? candidates grouped by their chance: mean chance vs share that is the answer"""
    P = np.array([km.chances(s, temperature) for s in S])
    y = np.zeros(S.shape, bool)
    y[np.arange(len(pos)), pos] = True
    edges = [0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01]
    return [{"chance_from": a, "chance_to": min(b, 1.0), "candidates": int(x.sum()), "mean_chance": round(float(P[x].mean()), 4),
             "share_answers": round(float(y[x].mean()), 4)}
            for a, b in zip(edges, edges[1:]) for x in [(P >= a) & (P < b)] if x.any()]


def ablations(v, kg, ls, X, rounds):
    """name -> (what it answers, out-of-fold or untrained scores)"""
    f = {name: j for j, name in enumerate(km.FEATURES)}
    links = [j for name, j in f.items() if name.startswith("link")]
    match = [j for name, j in f.items() if not name.startswith("link")]
    yield "no training: sum of the 9 genre, area and era features", X[:, :, [f[f"{k}_{s}"] for k in ("genre", "area", "era")
                                                                           for s in ("own", "nb", "lab")]].sum(axis=2)
    yield "links only (3 features)", crossval(v, X[:, :, links], rounds)
    yield "facts only (13 features: genre, area, era, script, type)", crossval(v, X[:, :, match], rounds)
    undated = [f[x] for x in ("genre_own", "area_own", "era_own", "type_own")]
    yield ("without undated facts about the candidate itself (README section 7, known issue 5)",
           crossval(v, X[:, :, [j for j in f.values() if j not in undated]], rounds))
    yield "without artist popularity (listeners weighted by plays only)", crossval(
        v, km.features(kg, km.Listeners(v.root, kg, v.qs, niche=0.0)), rounds)
    kg2 = km.KG(v.root, "val", co_credits=False)
    yield ("without co-credit edges (they come from all ListenBrainz users' listens)",
           crossval(v, km.features(kg2, km.Listeners(v.root, kg2, v.qs)), rounds))
    other = np.random.default_rng(0).permutation(len(v.qs))
    swapped = [dict(q, user_id=v.qs[o]["user_id"]) for q, o in zip(v.qs, other)]
    yield ("control: every question gets another question's listener (chance is 0.10)",
           crossval(v, km.features(kg, km.Listeners(v.root, kg, swapped)), rounds))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", nargs="?", default=".")
    ap.add_argument("--ablation", action="store_true", help="also cross-validate parts of the method and controls")
    args = ap.parse_args()
    R, t0 = args.root, time.time()
    v = Val(R)
    kg = km.KG(R, "val")
    ls = km.Listeners(R, kg, v.qs)
    X = km.features(kg, ls)
    print(f"features ready ({time.time() - t0:.0f} s)", flush=True)

    # fold models with the maximum number of trees; any smaller number is the same model cut short
    models = [train(X[v.fold != k], v.pos[v.fold != k], ROUNDS[-1]) for k in range(km.FOLDS)]
    curve = []
    for n_trees in ROUNDS:
        S = np.zeros(X.shape[:2])
        for k, m in enumerate(models):
            S[v.fold == k] = predict(m, X[v.fold == k], n_trees)
        h, n = hit_ndcg(v.rank(S))
        curve.append({"rounds": n_trees, "HR@10_other_2743": round(h[~v.first].mean(), 4),
                      "NDCG@10_other_2743": round(n[~v.first].mean(), 4), "HR@10_first_1000": round(h[v.first].mean(), 4),
                      "NDCG@10_first_1000": round(n[v.first].mean(), 4)})
    rounds = max(curve, key=lambda c: (c["NDCG@10_other_2743"], -c["rounds"]))["rounds"]
    S = np.zeros(X.shape[:2])
    for k, m in enumerate(models):
        S[v.fold == k] = predict(m, X[v.fold == k], rounds)
        m.save_model(km.model_path(R, f"fold{k}"), num_iteration=rounds)
    final = train(X, v.pos, rounds)
    final.save_model(km.model_path(R, "final"))
    temperature = fit_temperature(S, v.pos)
    gain = final.feature_importance("gain")
    out = {"settings": {"params": PARAMS, "niche": km.NICHE, "kappa": km.KAPPA, "label_size": km.LABEL_SIZE,
                        "folds": km.FOLDS, "lightgbm": lgb.__version__},
           "features": km.FEATURES, "rounds": rounds, "temperature": temperature,
           "gain_share": {n: round(float(g / gain.sum()), 4) for n, g in sorted(zip(km.FEATURES, gain), key=lambda t: -t[1])},
           "out_of_fold": v.summary(S), "rounds_curve": curve, "chances": reliability(S, v.pos, temperature),
           "kg_only": {"all": dict(zip(("HR@10", "NDCG@10"), (round(x.mean(), 4) for x in hit_ndcg(v.rank(v.kg_only))))),
                       "first_1000": dict(zip(("HR@10", "NDCG@10"),
                                              (round(x[v.first].mean(), 4) for x in hit_ndcg(v.rank(v.kg_only)))))},
           "ablation": {}}
    a = out["out_of_fold"]["all"]
    print(f"{rounds} trees, out-of-fold HR@10 {a['HR@10']} NDCG@10 {a['NDCG@10']} HR@30 {a['HR@30']}, "
          f"temperature {temperature} ({time.time() - t0:.0f} s)", flush=True)
    if args.ablation:
        for name, scores in ablations(v, kg, ls, X, rounds):
            out["ablation"][name] = v.summary(scores)
            print(f"ablation | {name}: {out['ablation'][name]['all']['HR@10']} ({time.time() - t0:.0f} s)", flush=True)
    with open(f"{R}/reports/kg_match_tuning_val.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    write_md(R, out)
    print(f"-> reports/kg_match_tuning_val.json and .md, reports/kg_match_model_*.txt ({time.time() - t0:.0f} s)\n"
          f"next: python scripts/kg_match.py --split val")


def write_md(R, out):
    def line(name, r):
        d = r["all"]["vs_kg_only"]
        return (f"| {name} | {r['all']['HR@10']:.4f} | {r['all']['NDCG@10']:.4f} | {r['all']['HR@30']:.4f} | "
                f"{r['first_1000']['HR@10']:.4f} | {d['HR@10_diff']:+.4f} {d['HR@10_diff_ci95']} |")
    b = out["kg_only"]
    L = ["# KG match ranker on validation", "",
         "Written by `scripts/kg_match_tune.py`. Out-of-fold = every question is scored by a model that never saw its answer "
         "(5 folds over all 3,743 questions). Only validation answers are used; test is never touched.", "",
         "## 1. Result", "",
         "| version | HR@10 | NDCG@10 | HR@30 | HR@10 first 1,000 | HR@10 vs KG-only [95% CI] |", "|---|---|---|---|---|---|",
         f"| KG-only (stored paths) | {b['all']['HR@10']:.4f} | {b['all']['NDCG@10']:.4f} | — | {b['first_1000']['HR@10']:.4f} | — |",
         line("**KG match, 16 features**", out["out_of_fold"])]
    L += [line(name, r) for name, r in out["ablation"].items()]
    L += ["", f"## 2. Number of trees (chosen: {out['rounds']})", "",
          "Chosen by NDCG@10 on the 2,743 questions outside the first 1,000.", "",
          "| trees | HR@10 other 2,743 | NDCG@10 other 2,743 | HR@10 first 1,000 | NDCG@10 first 1,000 |", "|---|---|---|---|---|"]
    L += [f"| {c['rounds']} | {c['HR@10_other_2743']:.4f} | {c['NDCG@10_other_2743']:.4f} | {c['HR@10_first_1000']:.4f} | "
          f"{c['NDCG@10_first_1000']:.4f} |" for c in out["rounds_curve"]]
    L += ["", "## 3. Can the chances be trusted?", "",
          f"Softmax over the 100 candidates with temperature {out['temperature']}. Candidates grouped by their chance.", "",
          "| chance | candidates | mean chance | share that is the answer |", "|---|---|---|---|"]
    L += [f"| {c['chance_from']:.1%}–{c['chance_to']:.1%} | {c['candidates']:,} | {c['mean_chance']:.2%} | {c['share_answers']:.2%} |"
          for c in out["chances"]]
    L += ["", "## 4. Share of the split gain in the final model", "",
          ", ".join(f"{n} {g:.0%}" for n, g in out["gain_share"].items())]
    with open(f"{R}/reports/kg_match_tuning_val.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()

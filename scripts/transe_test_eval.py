"""transe_test_eval: score TransE on test with 6 seeds (1, 2, 3, 4, 5, 2026) and compare it with KG-only, KG match and B4.

Evaluation script: reads data/answer_key/answers_test.jsonl. Run it once, after scripts/run_transe_test.sh has written
the 6 prediction files (transe_test.jsonl for seed 2026, transe_test_s<seed>.jsonl for the others).
The setting is the final one chosen on validation (reports/nested/transe_val.json); only the seed changes, which
changes the random start and the random corrupted triples. Seed 2026 is the seed of the validation run. No seed is
picked by its test score: the report gives every seed, their mean and standard deviation (ddof 1), and compares the
per-question mean over the 6 seeds with the other methods' committed test predictions (paired bootstrap over
questions, 2,000 resamples, seed 2026, as eval_subset.py). Scoring rules as 06_evaluate.py / eval_subset.py.
usage: python scripts/transe_test_eval.py
outputs: reports/transe_test.md / .json
"""
import json
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import eval_subset as es  # noqa: E402

SEEDS = [1, 2, 3, 4, 5, 2026]
OTHERS = {"KG-only": "kg_only_test.jsonl", "KG match": "kg_match_test.jsonl", "B4": "b4_test.jsonl"}
PRED = os.path.join(ROOT, "outputs", "predictions")


def paired(h1, n1, h2, n2, resamples=2000):
    """this minus other, 95% bootstrap interval over questions (same procedure as eval_subset.py --compare)"""
    dh = [a - b for a, b in zip(h1, h2)]
    dn = [a - b for a, b in zip(n1, n2)]
    rng, m = random.Random(2026), len(dh)
    bh, bn = [], []
    for _ in range(resamples):
        idx = [rng.randrange(m) for _ in range(m)]
        bh.append(sum(dh[i] for i in idx) / m)
        bn.append(sum(dn[i] for i in idx) / m)
    bh.sort()
    bn.sort()
    lo, hi = int(0.025 * resamples), int(0.975 * resamples) - 1
    return {"HR@10_diff": round(sum(dh) / m, 4), "HR@10_diff_ci95": [round(bh[lo], 4), round(bh[hi], 4)],
            "NDCG@10_diff": round(sum(dn) / m, 4), "NDCG@10_diff_ci95": [round(bn[lo], 4), round(bn[hi], 4)]}


def main():
    with open(os.path.join(ROOT, "data", "inputs", "questions_test.jsonl"), encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    cands = {q["qid"]: set(q["candidates"]) for q in qs}
    qids = [q["qid"] for q in qs]
    with open(os.path.join(ROOT, "data", "answer_key", "answers_test.jsonl"), encoding="utf-8") as f:
        answers = {a["qid"]: a["positive"] for a in map(json.loads, f)}
    with open(os.path.join(ROOT, "reports", "nested", "transe_val.json"), encoding="utf-8") as f:
        val = json.load(f)
    final = val["final"]

    per_seed, H, N = {}, [], []
    for s in SEEDS:
        path = os.path.join(PRED, "transe_test.jsonl" if s == 2026 else f"transe_test_s{s}.jsonl")
        if not os.path.exists(path):
            raise SystemExit(f"missing {path}: run scripts/run_transe_test.sh first")
        preds, problems = es.load_preds(path, cands)
        assert len(preds) == len(qids) and not any(problems.values()), f"{path}: {len(preds)} questions, {problems}"
        h, n = es.per_question(preds, answers, qids)
        H.append(h)
        N.append(n)
        per_seed[s] = {"HR@10": round(sum(h) / len(h), 4), "NDCG@10": round(sum(n) / len(n), 4)}
    hr = [per_seed[s]["HR@10"] for s in SEEDS]
    nd = [per_seed[s]["NDCG@10"] for s in SEEDS]
    mean_h = [sum(x) / len(SEEDS) for x in zip(*H)]   # per question, mean over the seeds
    mean_n = [sum(x) / len(SEEDS) for x in zip(*N)]

    comp = {}
    for name, fn in OTHERS.items():
        path = os.path.join(PRED, fn)
        if not os.path.exists(path):
            print(f"missing {path}, not compared")
            continue
        preds, _ = es.load_preds(path, cands)
        h, n = es.per_question(preds, answers, qids)
        comp[name] = {"HR@10": round(sum(h) / len(h), 4), "NDCG@10": round(sum(n) / len(n), 4),
                      "transe_mean_minus_this": paired(mean_h, mean_n, h, n),
                      "transe_seed2026_minus_this": paired(H[SEEDS.index(2026)], N[SEEDS.index(2026)], h, n)}

    sd = lambda x: statistics.stdev(x)
    L = ["# TransE on test, 6 seeds", "",
         "Written by `scripts/transe_test_eval.py`. Setting: the final one chosen on validation "
         f"(`reports/nested/transe_val.json`): dim {final['dim']}, margin {float(final['margin']):g}, epoch {final['epoch']}, "
         f"{final['scoring']}. The test KG is cut at 2025-07-01 (`ok_strict`). Only the seed changes; no seed is picked by "
         "its test score. Seed 2026 is the seed of the validation run.", "",
         f"Validation, for reference: nested 5-fold HR@10 {val['nested']['HR@10']:.4f}, NDCG@10 {val['nested']['NDCG@10']:.4f}.", "",
         "| seed | HR@10 | NDCG@10 |", "|---|---|---|"]
    L += [f"| {s} | {per_seed[s]['HR@10']:.4f} | {per_seed[s]['NDCG@10']:.4f} |" for s in SEEDS]
    L += [f"| **mean ± sd** | **{statistics.mean(hr):.4f} ± {sd(hr):.4f}** | **{statistics.mean(nd):.4f} ± {sd(nd):.4f}** |",
          f"| min–max | {min(hr):.4f}–{max(hr):.4f} | {min(nd):.4f}–{max(nd):.4f} |", "",
          "## Against other methods (test)", "",
          "TransE = per question, the mean over the 6 seeds (seed 2026 alone in the last column), minus the other method's "
          "committed test predictions; 95% CI: bootstrap over questions (2,000 resamples, seed 2026).", "",
          "| method | its HR@10 | its NDCG@10 | TransE mean minus it: HR@10 [95% CI] | NDCG@10 [95% CI] | seed 2026 minus it: HR@10 [95% CI] |",
          "|---|---|---|---|---|---|"]
    for name, r in comp.items():
        a, b = r["transe_mean_minus_this"], r["transe_seed2026_minus_this"]
        L.append(f"| {name} | {r['HR@10']:.4f} | {r['NDCG@10']:.4f} | {a['HR@10_diff']:+.4f} {a['HR@10_diff_ci95']} | "
                 f"{a['NDCG@10_diff']:+.4f} {a['NDCG@10_diff_ci95']} | {b['HR@10_diff']:+.4f} {b['HR@10_diff_ci95']} |")
    data = {"setting": final, "seeds": SEEDS, "per_seed": per_seed,
            "mean": {"HR@10": round(statistics.mean(hr), 4), "NDCG@10": round(statistics.mean(nd), 4)},
            "sd": {"HR@10": round(sd(hr), 4), "NDCG@10": round(sd(nd), 4)},
            "per_question_mean_over_seeds": {"HR@10": round(sum(mean_h) / len(mean_h), 4),
                                             "NDCG@10": round(sum(mean_n) / len(mean_n), 4)},
            "compare": comp, "validation_nested": val["nested"]}
    with open(os.path.join(ROOT, "reports", "transe_test.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(ROOT, "reports", "transe_test.json"), "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print("\n".join(L))


if __name__ == "__main__":
    main()

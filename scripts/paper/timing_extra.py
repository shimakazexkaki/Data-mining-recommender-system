"""Wall-clock time to score every validation question with the two methods that timing.py does not cover:
the time-valid KG match (README 3.7) and TransE (README 3.6 item 8).

timing.py runs committed scripts in a sandbox checkout because they write files. These two are scored here and
nothing is written but the report. Each one runs in its own Python process, so imports and loading the inputs are
inside the time, as in timing.py:
  KG match time-valid  the 6 dated features with the chosen constants (kg_match_dated.features), the 5 fold models that
                       kg_match_dated.py --split val saved (reports/kg_match_dated_model_fold<k>.txt), the ranking and
                       the links texts of the 40 best candidates, as kg_match_dated.py makes them. Its top ten must equal
                       outputs/predictions/kg_match_dated_val.jsonl.
  TransE               scoring only: the time-cut graph and the questions are loaded as transe_train.py does, every
                       candidate is scored with the final scoring of reports/nested/transe_val.json and ranked as
                       transe_rank.py does. transe_train.py keeps only the scores, not the trained vectors, so this uses
                       random unit vectors of the trained size: the time is the same, the ranking is not, so there is no
                       top-ten check. Uses torch on the CPU when it is installed, else numpy (written in the report).
                       Training time (GPU) is added from work/transe/val_d<dim>_m<margin>/meta.json when that folder is
                       on this machine.
Does not read data/answer_key/. Like timing.py, one run per method and all CPU threads (no thread limit). Times
measured on different days differed by 22-34% (scripts/paper/README.md), so they are approximate.
usage, from the repository root: python -X utf8 scripts/paper/timing_extra.py
writes reports/paper/timing_extra_val.md
"""
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
RUNS = [("KG match time-valid (6 dated features + links texts)", "kg_match_dated"),
        ("TransE (scoring only, final setting)", "transe")]


def one_kg_match_dated():
    import lightgbm as lgb

    import kg_match as km
    import kg_match_dated as kd
    import rank_data as rd
    s, rounds = kd.chosen()
    qs = rd.load_questions(kd.ROOT, "val")
    kg, ls, X = kd.features("val", qs, s)
    fold = np.array([km.fold_of(q["qid"]) for q in qs])
    S = np.zeros(X.shape[:2])
    for k in range(km.FOLDS):
        path = kd.model_path(f"fold{k}")
        if not os.path.exists(path):
            sys.exit(f"{path} is missing: run python -X utf8 scripts/kg_match_dated.py --split val first")
        with open(path, encoding="utf-8") as f:        # text mode: git may have changed the line endings
            model = lgb.Booster(model_str=f.read())
        if model.num_trees() > rounds:   # fewer is possible: LightGBM stops when no leaf can be split
            sys.exit(f"{path} has {model.num_trees()} trees, the chosen setting {rounds}: rerun kg_match_dated.py --split val")
        sel = fold == k
        S[sel] = model.predict(X[sel].reshape(-1, X.shape[2])).reshape(-1, X.shape[1])
    with open(os.path.join(ROOT, "outputs", "predictions", "kg_match_dated_val.jsonl"), encoding="utf-8") as f:
        ref = {r["qid"]: r["ranking"] for r in map(json.loads, f) if r}
    same = with_text = 0
    for k, q in enumerate(qs):
        order = km.rank_order(q, S[k])
        dense = [M[k].toarray().ravel() for M in (ls.weight, ls.plays, ls.via_artist, ls.via_label)]
        for r, j in enumerate(order[:km.N_FACTS], 1):
            text = km.links_text(kg, ls, k, ls.candidates[k, j], *dense)
            with_text += bool(r <= 10 and text)
        same += [q["candidates"][j] for j in order[:10]] == ref.get(q["qid"])
    return {"questions": len(qs), "same": f"{same}/{len(ref)}",
            "note": f"setting {s}, {rounds} trees; top-ten items with a links text: {with_text} of {10 * len(qs)}"}


def one_transe():
    try:
        import torch
    except ImportError:   # transe_train imports torch at the top but needs it only for training: a stub is enough here
        import types
        torch = None
        stub, nn, fn = types.ModuleType("torch"), types.ModuleType("torch.nn"), types.ModuleType("torch.nn.functional")
        stub.nn, nn.functional, stub.no_grad = nn, fn, lambda: (lambda f: f)
        sys.modules.update({"torch": stub, "torch.nn": nn, "torch.nn.functional": fn})
    import transe_train as tt
    with open(os.path.join(ROOT, "reports", "nested", "transe_val.json"), encoding="utf-8") as f:
        final = json.load(f)["final"]
    dim, scoring = int(final["dim"]), final["scoring"]
    ids, n_art, rel_names, triples, tail_label = tt.load_graph("val")
    index = {m: i for i, m in enumerate(ids)}
    qids, cands, lk, lw, _ = tt.load_questions("val", index)
    with open(os.path.join(ROOT, "data", "inputs", "questions_val.jsonl"), encoding="utf-8") as f:
        qs = [json.loads(line) for line in f if line.strip()]
    rng = np.random.default_rng(2026)
    E = rng.uniform(-1, 1, (len(ids), dim)).astype(np.float32)
    E /= np.linalg.norm(E, axis=1, keepdims=True)     # unit length like the trained vectors (values do not change the time)
    if torch is not None:
        Et, backend = torch.as_tensor(E), f"torch {torch.__version__}, CPU"
    else:
        backend = "numpy (torch is not installed here)"

    def scores(i):
        """the final scoring of transe_train.score_all, for one question; -inf without a vector"""
        out = np.full(100, -np.inf, dtype=np.float32)
        has = cands[i] >= 0
        if len(lk[i]) == 0 or not has.any():
            return out
        if torch is not None:
            C, L, w = Et[torch.as_tensor(cands[i][has])], Et[torch.as_tensor(lk[i])], torch.as_tensor(lw[i])
            if scoring == "centroid":
                s = -(C - (w[:, None] * L).sum(0)).abs().sum(1)
            else:
                D = torch.cdist(C, L, p=1)
                s = (-D.topk(min(10, L.shape[0]), dim=1, largest=False).values.mean(1) if scoring == "knn10"
                     else -(D * w[None, :]).sum(1))
            out[has] = s.float().numpy()
        else:
            C, L, w = E[cands[i][has]], E[lk[i]], lw[i]
            if scoring == "centroid":
                s = -np.abs(C - (w[:, None] * L).sum(0)).sum(1)
            else:
                D = np.abs(C[:, None, :] - L[None, :, :]).sum(2)
                s = (-np.sort(D, axis=1)[:, :min(10, L.shape[0])].mean(1) if scoring == "knn10"
                     else -(D * w[None, :]).sum(1))
            out[has] = s
        return out

    for i, q in enumerate(qs):
        assert q["qid"] == qids[i]
        s = scores(i)
        order = sorted(range(100), key=lambda j: (-float(s[j]), hashlib.md5((q["candidates"][j] + q["qid"]).encode()).hexdigest()))
        _ = [q["candidates"][j] for j in order[:10]]
    train = "trained elsewhere (work/transe/ is not on this machine)"
    meta = os.path.join(ROOT, "work", "transe", f"val_d{dim}_m{float(final['margin']):g}", "meta.json")
    if os.path.exists(meta):
        with open(meta, encoding="utf-8") as f:
            m = json.load(f)
        train = f"training {sum(m['seconds']) / 60:.1f} min for {len(m['seconds'])} epochs on {m['device']}"
    return {"questions": len(qs), "same": "n/a (random vectors: time only)",
            "note": f"{len(ids):,} entities x {dim}, scoring {scoring}, {backend}; {train}"}


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--one":
        res = {"kg_match_dated": one_kg_match_dated, "transe": one_transe}[sys.argv[2]]()
        print("RESULT " + json.dumps(res))
        return
    lines = ["# Time to score all validation questions: the methods timing.py does not cover", "",
             "One run each in its own process (imports and loading the inputs are inside the time), all CPU threads, "
             "as scripts/paper/timing.py. No file is written but this one; data/answer_key/ is not read.", "",
             f"CPU: {platform.processor()} | Python {platform.python_version()} | {time.strftime('%Y-%m-%d %H:%M')}", "",
             "| method | seconds | ms per question | same top ten as committed | notes |", "|---|---|---|---|---|"]
    failed = []
    for name, key in RUNS:
        print(f"== {name}", flush=True)
        t0 = time.perf_counter()
        r = subprocess.run([sys.executable, "-X", "utf8", os.path.abspath(__file__), "--one", key], cwd=ROOT,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        dt = time.perf_counter() - t0
        res = [json.loads(x[7:]) for x in r.stdout.splitlines() if x.startswith("RESULT ")]
        if r.returncode or not res:
            msg = (r.stderr.strip() or r.stdout.strip()).splitlines()[-1:] or ["no output"]
            print(r.stdout[-3000:], r.stderr[-3000:])
            lines.append(f"| {name} | FAILED | | | {msg[0]} |")
            failed.append(name)
        else:
            x = res[-1]
            lines.append(f"| {name} | {dt:.1f} | {1000 * dt / x['questions']:.1f} | {x['same']} | {x['note']} |")
        print(lines[-1], flush=True)
    text = "\n".join(lines)
    print(text)
    os.makedirs(os.path.join(ROOT, "reports", "paper"), exist_ok=True)
    with open(os.path.join(ROOT, "reports", "paper", "timing_extra_val.md"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if failed:
        print(f"\nWARNING: {', '.join(failed)} failed (see above). The report keeps the failed rows; delete "
              "reports/paper/timing_extra_val.md and run again after fixing.")


if __name__ == "__main__":
    main()

"""fam03: score an LLM's answers from fam02 against MusicBrainz and write the familiarity report.

For each probe artist the LLM either says it does not know the artist, or claims to know it and gives facts.
A claim counts as verified knowledge only if the LLM names at least one real release title of that artist or at
least one artist really related to it in MusicBrainz. Generic titles ('Greatest Hits', 'Live') and titles equal to
the artist's own name do not count, because they can be guessed without knowing the artist.
Country, type, begin year and genre are also checked, but they can partly be guessed from the name (a German-looking
name, a band-like name), so each is shown next to a chance level: the same answers scored against the facts of a
different artist from the same group. The gap between the real score and the chance level is the knowledge.

Outputs: reports/llm_familiarity_<tag>.md and .json, data/analysis/llm_familiarity/scored_<tag>.parquet
(one row per probe artist; later used to split evaluation results by "the LLM knows this artist").
usage: python scripts/fam03_score.py [root] <tag>      (fam02 calls this automatically when it finishes)
"""
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter, defaultdict

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from famlib import (GENERIC_TITLES, as_bool, as_list, genre_tokens, match_any, norm, norm_name,  # noqa: E402
                    norm_title, parse_countries, parse_type, parse_year, unswap_sort_name)

COLD_BINS = [(3, 5), (6, 9), (10, 14), (15, 22)]
HOT_BINS = [(23, 99), (100, 299), (300, 10**9)]
ATTRS = [("country_ok", "國家"), ("type_ok", "個人／團體"), ("year_ok", "出生或成立年（±2 年）"), ("genre_ok", "類型（有共同字）")]


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def pct(k, n, digits=1):
    return "–" if not n else f"{100 * k / n:.{digits}f}%"


def load(root):
    D = f"{root}/data/analysis/llm_familiarity"
    probes = pq.read_table(f"{D}/probe_artists.parquet").to_pylist()
    pairs = pq.read_table(f"{D}/probe_pairs.parquet").to_pylist()
    truth = {r["artist"]: r for r in pq.read_table(f"{D}/truth.parquet").to_pylist()}
    titles, related = defaultdict(set), defaultdict(set)
    for r in pq.read_table(f"{D}/truth_titles.parquet").to_pylist():
        t = norm_title(r["title"])
        if t:
            titles[r["artist"]].add(t)
    for r in pq.read_table(f"{D}/truth_related.parquet", columns=["artist", "related_name", "related_sort_name"]).to_pylist():
        for n in (r["related_name"], unswap_sort_name(r["related_sort_name"])):
            if norm(n):
                related[r["artist"]].add(norm(n))
    lookup = {r["key"]: r["code"] for r in pq.read_table(f"{D}/country_lookup.parquet").to_pylist()}
    return D, probes, pairs, truth, titles, related, lookup


def load_responses(D, tag):
    resp = {}
    with open(f"{D}/responses_{tag}.jsonl", encoding="utf-8") as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get("error") is None or r["probe_id"] not in resp:  # the last successful answer wins
                resp[r["probe_id"]] = r
    return resp


def score_one(parsed, queried_name, art, K):
    """Check the LLM's answer about `queried_name` against the MusicBrainz facts of `art`.
    (They are the same artist, except for the chance level, where `art` is a different artist.)"""
    truth, titles, related, lookup = K
    p = parsed or {}
    s = dict(parse_ok=parsed is not None, claim=as_bool(p.get("known")), verified=False, title_hit=None,
             related_hit=None, country_ok=None, type_ok=None, year_ok=None, genre_ok=None)
    t = truth.get(art) if art else None
    if not s["claim"] or t is None:
        return s
    qn = norm(queried_name)
    given_titles = [x for x in map(norm_title, as_list(p.get("releases"))) if x and x not in GENERIC_TITLES and x != qn]
    given_rel = [x for x in map(norm_name, as_list(p.get("related_artists"))) if x and x != qn]
    s["title_hit"] = match_any(given_titles, titles.get(art, set()))
    s["related_hit"] = match_any(given_rel, related.get(art, set()))
    s["verified"] = bool(s["title_hit"] or s["related_hit"])
    if t["country_code"]:
        s["country_ok"] = t["country_code"] in parse_countries(p.get("country"), lookup)
    if t["type_norm"]:
        s["type_ok"] = parse_type(p.get("type")) == t["type_norm"]
    if t["begin_year"]:
        y = parse_year(p.get("begin_year"))
        s["year_ok"] = y is not None and abs(y - t["begin_year"]) <= 2
    if t["genres"]:
        s["genre_ok"] = bool(genre_tokens(as_list(p.get("genres"))) & genre_tokens(t["genres"].split("|")))
    return s


def summarize(rows):
    n = len(rows)
    out = {"n": n, "claim": sum(r["claim"] for r in rows), "verified": sum(r["verified"] for r in rows),
           "title": sum(bool(r["title_hit"]) for r in rows), "related": sum(bool(r["related_hit"]) for r in rows),
           "parse_fail": sum(not r["parse_ok"] for r in rows), "verifiable": sum(r.get("verifiable", False) for r in rows)}
    out["verified_ci"] = wilson(out["verified"], n)
    for key, _ in ATTRS:
        v = [r[key] for r in rows if r[key] is not None]
        out[key] = [sum(v), len(v)]
    return out


def chance_level(group, resp, K):
    """Score each answer against the facts of the next artist in a fixed random order of the same group."""
    group = sorted(group, key=lambda p: hashlib.md5(f"fam-perm|{p['probe_id']}".encode()).hexdigest())
    rows = []
    for i, p in enumerate(group):
        q = group[(i + 1) % len(group)]
        rows.append(score_one(resp[p["probe_id"]].get("parsed"), p["name"], q["artist"], K))
    return summarize(rows) if len(group) > 1 else None


def score(root, tag, expected=None, dropped=None):
    D, probes, pairs, truth, titles, related, lookup = load(root)
    K = (truth, titles, related, lookup)
    resp = load_responses(D, tag)
    answered = [p for p in probes if p["probe_id"] in resp and resp[p["probe_id"]].get("error") is None]
    failed = [p for p in probes if p["probe_id"] in resp and resp[p["probe_id"]].get("error") is not None]
    def verifiable(p):  # does MusicBrainz hold at least one fact that could verify this artist?
        qn = norm(p["name"])
        return bool(titles.get(p["artist"], set()) - GENERIC_TITLES - {qn}) or bool(related.get(p["artist"], set()) - {qn})
    S = {p["probe_id"]: {**score_one(resp[p["probe_id"]].get("parsed"), p["name"], p["artist"], K),
                         "verifiable": verifiable(p)} for p in answered}
    by_grp = defaultdict(list)
    for p in answered:
        by_grp[p["grp"]].append(p)

    res = {"tag": tag, "n_probes": len(probes), "n_answered": len(answered), "n_failed": len(failed),
           "model": next((r.get("model") for r in resp.values()), None),
           "prompt_version": next((r.get("prompt_version") for r in resp.values()), None),
           "dropped_params": dropped or [], "groups": {}, "chance": {}, "bins": {}, "pairs": None, "ambiguity": {}}
    for g in ("cold", "hot", "fake"):
        if by_grp[g]:
            res["groups"][g] = summarize([S[p["probe_id"]] for p in by_grp[g]])
            if g != "fake":
                res["chance"][g] = chance_level(by_grp[g], resp, K)
    for g, bins in (("cold", COLD_BINS), ("hot", HOT_BINS)):
        for lo, hi in bins:
            rows = [S[p["probe_id"]] for p in by_grp[g] if lo <= (p["listeners_2024"] or 0) <= hi]
            if rows:
                res["bins"][f"{g} {lo}-{hi}" if hi < 10**9 else f"{g} {lo}+"] = summarize(rows)
    for g in ("cold", "hot"):
        for amb, label in ((False, "unique"), (True, "shared")):
            rows = [S[p["probe_id"]] for p in by_grp[g] if (truth[p["artist"]]["same_name_artists"] > 1) == amb]
            if rows:
                res["ambiguity"][f"{g} {label}"] = summarize(rows)

    # answers vs wrong options of the same validation questions (same popularity by construction)
    byq = defaultdict(lambda: {"answer": [], "negative": []})
    for pr in pairs:
        s = S.get(f"m:{pr['artist']}")
        if s:
            byq[pr["qid"]][pr["role"]].append(s)
    full = [v for v in byq.values() if v["answer"] and v["negative"]]
    if full:
        def mean(x):
            return sum(x) / len(x)
        out = {"n_questions": len(full)}
        for key in ("verified", "claim", "verifiable"):
            a = [mean([s[key] for s in v["answer"]]) for v in full]
            n = [mean([s[key] for s in v["negative"]]) for v in full]
            d = [x - y for x, y in zip(a, n)]
            rng = random.Random(2026)
            boots = sorted(mean(rng.choices(d, k=len(d))) for _ in range(2000))
            out[key] = {"answer": mean(a), "negative": mean(n), "diff": mean(d), "ci": [boots[49], boots[1949]]}
        res["pairs"] = out

    usage = Counter()
    lat = [r["latency_s"] for r in resp.values() if r.get("latency_s") is not None]
    for r in resp.values():
        for k, v in (r.get("usage") or {}).items():
            if isinstance(v, (int, float)):
                usage[k] += v
    res["usage"] = dict(usage)
    res["mean_latency_s"] = round(sum(lat) / len(lat), 2) if lat else None

    rows = []
    for p in probes:
        s = S.get(p["probe_id"])
        r = resp.get(p["probe_id"], {})
        rows.append({"probe_id": p["probe_id"], "grp": p["grp"], "artist": p["artist"], "name": p["name"],
                     "listeners_2024": p["listeners_2024"], "answered": s is not None,
                     "claim": s["claim"] if s else None, "verified": s["verified"] if s else None,
                     "title_hit": s["title_hit"] if s else None, "related_hit": s["related_hit"] if s else None,
                     "country_ok": s["country_ok"] if s else None, "type_ok": s["type_ok"] if s else None,
                     "year_ok": s["year_ok"] if s else None, "genre_ok": s["genre_ok"] if s else None,
                     "parse_ok": s["parse_ok"] if s else None, "verifiable": s["verifiable"] if s else None,
                     "answer_text": r.get("text")})
    pq.write_table(pa.Table.from_pylist(rows), f"{D}/scored_{tag}.parquet", compression="zstd")
    os.makedirs(f"{root}/reports", exist_ok=True)
    with open(f"{root}/reports/llm_familiarity_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    md = report_md(res, answered, resp, S, truth, expected or len(probes))
    with open(f"{root}/reports/llm_familiarity_{tag}.md", "w", encoding="utf-8") as f:
        f.write(md)
    print("\n".join(md.splitlines()[:12]))
    print(f"\nreport: reports/llm_familiarity_{tag}.md, per-artist labels: data/analysis/llm_familiarity/scored_{tag}.parquet")
    return res


def report_md(res, answered, resp, S, truth, expected):
    G, C = res["groups"], res["chance"]
    L = [f"# LLM 認識冷門歌手的比例：{res['model']}", "",
         "由 `scripts/fam02_probe_llm.py` 與 `scripts/fam03_score.py` 產生。題組在 `data/analysis/llm_familiarity/`。",
         "「驗證為認識」＝模型說得出至少一個真的作品名（不算 Greatest Hits 這類通用名稱，也不算和歌手同名的專輯），"
         "或至少一位在 MusicBrainz 上真的和他有關係的歌手。只說「認識」不算。", ""]
    if res["n_answered"] < expected:
        L += [f"> **只有 {res['n_answered']}／{expected} 位有回答，以下數字只供檢查流程，不能當結論。**", ""]
    cold, hot, fake = G.get("cold"), G.get("hot"), G.get("fake")
    L += ["## 重點", ""]
    if cold:
        lo, hi = cold["verified_ci"]
        ch = C.get("cold")
        L.append(f"- 冷門候選：說認識 {pct(cold['claim'], cold['n'])}，**驗證為認識 {pct(cold['verified'], cold['n'])}**"
                 f"（95% 信賴區間 {100 * lo:.1f}–{100 * hi:.1f}%）；隨機配對的機率基準 "
                 f"{pct(ch['verified'], ch['n']) if ch else '–'}。")
    if hot:
        L.append(f"- 熱門歌手（對照組）：驗證為認識 {pct(hot['verified'], hot['n'])}。")
    if fake:
        L.append(f"- 假名字：{pct(fake['claim'], fake['n'])} 被說認識（越低越好）。")
    if res["pairs"]:
        v = res["pairs"]["verified"]
        L.append(f"- 同一題的答案 vs 錯誤選項：驗證為認識 {100 * v['answer']:.1f}% vs {100 * v['negative']:.1f}%，"
                 f"差 {100 * v['diff']:+.1f} 個百分點（95% CI {100 * v['ci'][0]:+.1f} 到 {100 * v['ci'][1]:+.1f}）。")
    L += ["", "## 1. 三組總覽", "",
          "| 組別 | 題數 | 說認識 | 驗證為認識 | 機率基準 | 可查證上限 | 靠作品名 | 靠相關歌手 | 說認識但查無佐證 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for g, label in (("cold", "冷門候選"), ("hot", "熱門"), ("fake", "假名字")):
        s = G.get(g)
        if not s:
            continue
        ch = C.get(g)
        L.append(f"| {label} | {s['n']} | {pct(s['claim'], s['n'])} | {pct(s['verified'], s['n'])} | "
                 f"{pct(ch['verified'], ch['n']) if ch else '–'} | {pct(s['verifiable'], s['n']) if g != 'fake' else '–'} | "
                 f"{pct(s['title'], s['n'])} | "
                 f"{pct(s['related'], s['n'])} | "
                 f"{pct(s['claim'] - s['verified'], s['claim']) + ' 的「說認識」' if g != 'fake' else '–'} |")
    L += ["", "「可查證上限」＝MusicBrainz 上至少有一個可用來驗證的作品名或相關歌手的比例，就算模型全知，驗證為認識也不會超過它。",
          "「說認識但查無佐證」包含兩種情況：模型真的有點印象但說不出可查證的細節，或是編造。第 6 節有例子。", "",
          "## 2. 越熱門越認識嗎？（依 2024 年聽眾數）", "", "| 區間 | 題數 | 說認識 | 驗證為認識 |", "|---|---|---|---|"]
    for k, s in res["bins"].items():
        g, rng = k.split(" ")
        L.append(f"| {'冷門' if g == 'cold' else '熱門'} {rng} 位聽眾 | {s['n']} | {pct(s['claim'], s['n'])} | "
                 f"{pct(s['verified'], s['n'])} |")
    if res["pairs"]:
        p = res["pairs"]
        L += ["", "## 3. 答案和錯誤選項，模型認識的程度一樣嗎？", "",
              f"同一題的答案和錯誤選項，2024 年聽眾數完全相同、播放量在同一個四分位。共 {p['n_questions']} 題。"
              "如果模型比較認識答案，只給歌手名的 B1 就能靠「認不認識」猜答案，這是熱門度配對擋不掉的捷徑。", "",
              "| | 答案 | 錯誤選項 | 差（百分點） | 95% CI |", "|---|---|---|---|---|"]
        for key, label in (("verified", "驗證為認識"), ("claim", "說認識"), ("verifiable", "可查證上限（和模型無關）")):
            v = p[key]
            L.append(f"| {label} | {100 * v['answer']:.1f}% | {100 * v['negative']:.1f}% | {100 * v['diff']:+.1f} | "
                     f"{100 * v['ci'][0]:+.1f} 到 {100 * v['ci'][1]:+.1f} |")
    L += ["", "## 4. 說認識的時候，基本資料對不對？", "",
          "只算模型說認識、而且 MusicBrainz 有這項資料的歌手。機率基準＝同一批回答拿去對另一位歌手的資料。", "",
          "| 項目 | 冷門 | 冷門機率基準 | 熱門 | 熱門機率基準 |", "|---|---|---|---|---|"]
    for key, label in ATTRS:
        cells = []
        for g in ("cold", "hot"):
            s, ch = G.get(g), C.get(g)
            cells += [f"{pct(*s[key])}（{s[key][1]}）" if s else "–", pct(*ch[key]) if ch else "–"]
        L.append(f"| {label} | " + " | ".join(cells) + " |")
    if res["ambiguity"]:
        L += ["", "## 5. 名字和別的歌手撞名時", "",
              "MusicBrainz 上有不只一位歌手叫這個名字時，模型可能講的是另一位，這種情況會被算成不認識（保守）。", "",
              "| 組別 | 題數 | 驗證為認識 |", "|---|---|---|"]
        for k, s in res["ambiguity"].items():
            g, a = k.split(" ")
            L.append(f"| {'冷門' if g == 'cold' else '熱門'}，{'名字唯一' if a == 'unique' else '有同名歌手'} | {s['n']} | "
                     f"{pct(s['verified'], s['n'])} |")
    L += ["", "## 6. 例子", ""]
    ex = {"verified": [], "unsupported": [], "fake": []}
    for p in sorted(answered, key=lambda p: hashlib.md5(f"fam-ex|{p['probe_id']}".encode()).hexdigest()):
        s = S[p["probe_id"]]
        if p["grp"] == "cold" and s["verified"]:
            ex["verified"].append(p)
        elif p["grp"] == "cold" and s["claim"]:
            ex["unsupported"].append(p)
        elif p["grp"] == "fake" and s["claim"]:
            ex["fake"].append(p)
    for key, title in (("verified", "冷門、驗證為認識"), ("unsupported", "冷門、說認識但查無佐證"), ("fake", "假名字卻說認識")):
        L += [f"**{title}**（共 {len(ex[key])} 位，列前 4 位）", ""]
        for p in ex[key][:4]:
            s, t = S[p["probe_id"]], truth.get(p["artist"]) or {}
            ans = (resp[p["probe_id"]].get("text") or "").replace("\n", " ")[:260]
            hit = f"；命中：{s['title_hit'] or s['related_hit']}" if s["verified"] else ""
            mb = f"；MusicBrainz：{t.get('mb_type')}, {t.get('country_name')}, {t.get('begin_year')}" if t else ""
            L.append(f"- {p['name']}{mb}{hit}<br>模型回答：`{ans}`")
        L.append("")
    u = res["usage"]
    L += ["## 7. 執行資訊", "",
          f"- 模型：`{res['model']}`，prompt 版本 `{res['prompt_version']}`，temperature 0",
          f"- 有回答 {res['n_answered']}／{expected}，呼叫失敗 {res['n_failed']}，JSON 解析失敗 "
          f"{sum(g['parse_fail'] for g in G.values())}",
          f"- 平均每題 {res['mean_latency_s']} 秒；token：輸入 {u.get('prompt_tokens', '–')}，輸出 {u.get('completion_tokens', '–')}"]
    if res["dropped_params"]:
        L.append(f"- 伺服器不接受而被拿掉的參數：{', '.join(res['dropped_params'])}")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    try:  # a Windows console that cannot show a character prints '?' instead of crashing
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    a = sys.argv[1:]
    score(a[0] if len(a) > 1 else ".", a[-1])

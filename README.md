# Who Should I Listen to Next? Discovering Niche Artists

NYCU Data Mining HW3 · Team G14

給一位 ListenBrainz 使用者 2024 年的收聽紀錄，從 100 位他沒聽過的冷門歌手裡選出 10 位，看他之後會不會真的去聽。我們把 MusicBrainz 處理成依時間切割的知識圖譜（KG），比較它單獨使用、以及疊在協同過濾（CF）上時的效果。

## 任務

| 項目 | 定義 |
|---|---|
| 使用者 | 5,000 位 ListenBrainz 使用者，從 2024 年聽過至少 30 位歌手的 21,303 位中抽出 |
| 候選 | 每題 100 位沒聽過的冷門歌手（2024 年在這 5,000 人中只有 3–22 人聽過）：1 位答案 + 99 位聽眾數相同的負例 |
| 答案 | 下一個半年開始聽、且播放至少 5 次的歌手 |
| 切分 | 2024 年是歷史；validation 是 2025 上半年（3,743 題）；test 是 2025 下半年（3,656 題，只跑一次） |
| 指標 | HR@10、NDCG@10；信賴區間用以題目為單位的 paired bootstrap（2,000 次，種子 2026） |

## 主要結果（test HR@10）

| 方法 | KG | CF | HR@10 | 預測檔（`outputs/predictions/`） |
|---|---|---|---|---|
| Random | | | 0.099 | `random_test.jsonl` |
| MostPop | | | 0.109 | `b5_mostpop_test.jsonl` |
| KG-only：路徑分數 | ✓ | | 0.339 | `kg_only_test.jsonl` |
| TransE | ✓ | | 0.266 | `transe_test.jsonl` |
| KG match（time-valid） | ✓ | | 0.443 | `kg_match_dated_test.jsonl` |
| CF：調好的 item-kNN | | ✓ | 0.656 | `b4_test.jsonl` |
| **CF+KG（time-valid，主方法）** | ✓ | ✓ | **0.681** | `cf_kg_ltr_clean_kg_match_no_undated_test.jsonl` |

CF+KG 比 CF 多 +0.025，95% CI [0.016, 0.034]，6 個隨機種子的 CI 都在 0 以上。

敏感度分析（用到沒有日期的資料，不算 time-valid）：KG match 16 個特徵 0.552、再加 Llama-3.1-8B 0.523；CF+KG 49 個特徵 0.695；主方法加 Llama 0.684。

每個方法的評分在 `reports/eval_<方法>_test.json`，配對比較在 `reports/eval_subset_*_vs_*.json`。

## 資料夾

| 路徑 | 內容 |
|---|---|
| `data/inputs/` | 方法唯一能讀的資料：考卷 `questions_{val,test}.jsonl`、使用者、2024 年收聽紀錄、熱門度、KG（`kg/`）和每題的路徑 `kg_paths_*.parquet` |
| `data/answer_key/` | 答案和 2025 年的播放紀錄，只有評分和分析程式會讀 |
| `data/analysis/`、`data/interim/`、`data/processed/` | LLM 熟悉度題組、KG 節點度數、方法產生的中間檔 |
| `scripts/` | 所有程式，見下方「重現」 |
| `scripts/nested/` | 巢狀 5-fold 交叉驗證 → `reports/nested/` |
| `scripts/paper/` | 報告裡的切片、案例、證據稽核、計時 → `reports/paper/`（說明在 `scripts/paper/README.md`） |
| `outputs/predictions/` | 每個方法每題的前十名；`seeds/` 是 6 個種子的 test 預測 |
| `outputs/llm_runs/` | Llama 的原始回答 |
| `reports/` | 評分結果、調參紀錄、存好的模型（`*_model*.txt`） |
| `kaggle/` | 在 Kaggle T4 ×2 上跑 Llama 的 notebook |
| `config/manifest.json` | 資料版本和時間切分 |

## 環境

Python 3.10 以上：

```
pip install -r requirements.txt
```

TransE 另外需要 PyTorch 和 GPU；LLM 需要 OpenAI 相容的伺服器（例如 vLLM）或 Kaggle notebook。以下指令都在 repo 根目錄執行，Windows 請加 `-X utf8`。

## 重現

`data/` 已經建好並凍結，平常不需要重建。test 每個方法只跑過一次，預測檔都已經在 `outputs/predictions/`。

**1. 評分預測檔**

```
python -X utf8 scripts/06_evaluate.py . test outputs/predictions/cf_kg_ltr_clean_kg_match_no_undated_test.jsonl cf_kg_ltr_clean_kg_match_no_undated
python -X utf8 scripts/eval_subset.py . test outputs/predictions/cf_kg_ltr_clean_kg_match_no_undated_test.jsonl main --compare outputs/predictions/b4_test.jsonl
```

**2. 在 validation 上重跑方法**

| 方法 | 指令 |
|---|---|
| MostPop、Random | `python -X utf8 scripts/b5_mostpop_random.py . val` |
| CF | `python -X utf8 scripts/b4_tune_on_validation.py .`，再 `python -X utf8 scripts/b4_cf_rank.py --split val` |
| KG-only | `python -X utf8 scripts/kg_only_rank.py --split val` |
| KG match | `python -X utf8 scripts/kg_match.py --split val`；time-valid 版 `python -X utf8 scripts/kg_match_dated.py --split val` |
| CF+KG | `python -X utf8 scripts/cf_kg_ltr_tune.py . --ablation`（交叉驗證、訓練最終模型） |
| TransE | `bash scripts/run_transe.sh`（需要 GPU） |
| LLM | `kaggle/llama_match_kaggle.ipynb`，再 `python -X utf8 scripts/llm_stack.py --split val --llm <名稱>` |

test 的指令寫在各程式開頭的說明裡。

**3. 巢狀交叉驗證和報告的分析表**

```
python -X utf8 scripts/nested/run_all.py
python -X utf8 scripts/kg_match.py --split val
python -X utf8 scripts/kg_match.py --split test
python -X utf8 scripts/paper/run_all.py
```

**4. 從頭建資料（約 1 小時，要下載約 23 GB）**

依序執行：`01_extract_listens.py` → `02_build_base.py` → `kg01_mb_artist_dump.py` → `03_freeze_tables.py` → `04_build_questions.py` → `download_ranges.py`（MusicBrainz `mbdump.tar.bz2`）→ `kg02_mb_tables.py` → `kg03_build_edges.py` → `kg06_tune_on_validation.py` → `kg04_find_paths.py` → `kg05_check_kg.py` → `05_check_questions.py`。每支程式的參數寫在它開頭的說明裡；大檔案放在 `work/`，不進 git。

## 資料來源

- [ListenBrainz](https://listenbrainz.org) full dump `listenbrainz-dump-2789-20261115-000003-full`
- [MusicBrainz](https://musicbrainz.org) 資料庫 dump `fullexport/20261128-002205`、歌手 JSON dump `json-dumps/20261128-001001`

## 實驗紀錄

完整的實驗紀錄和事先登記的 test 判準，在舊版 README（[commit ea4c3e7](https://github.com/shimakazexkaki/Data-mining-recommender-system/blob/ea4c3e7/README.md)）。程式註解裡的「README section / experiment N」都是指那一份。`scripts/run_remaining.py` 是 12/10 用來跑剩餘步驟的指令，它的 test 步驟都已經跑完。

## 組員

張筠傑（315552059）、孟令桓（315551094）、林緯傑（315551186）、詹閏鈞（315551132）、林奕澄（315554014）、林宏儒（315554047）、詹景棠（315554049）

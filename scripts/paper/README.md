# 報告用的分析程式（`scripts/paper/`）

報告裡有一部分數字不是主流程的輸出，是這個資料夾的程式算的：切片和信賴區間、證據文字稽核、敏感度檢查、test 之後的分析、計時。結果寫在 `reports/paper/`。

## 規則

- 這些是評估程式，會讀 `data/answer_key/`。方法的程式不能 import 它們。
- 它們只描述已經凍結的方法。不會因為這裡的數字去改方法、特徵或設定。
- 讀 validation 解答的是 `slices.py val`、`val_extra.py`、`pool.py`、`paths_allk.py`、`test_extra.py`、`path_override.py`。
- 讀 test 解答的是 `slices.py test`、`test_extra.py`、`cases.py` 和 `loss_cases.py`。2026-12-09 團隊同意為了報告讀 test 解答，分析凍結的方法。time-valid KG match 只在它登記的 test 跑完（README 3.7）以後才會出現在這些表裡。
- `faithfulness.py`、`timing.py` 和 `timing_extra.py` 不讀解答。
- 信賴區間和 `scripts/eval_subset.py` 一樣，是以題目為單位的 paired bootstrap，重抽 2,000 次，種子是 `random.Random(2026)`。所以重算的區間和 `reports/` 裡的一致。

## 怎麼跑

在 repo 根目錄執行。

1. 產生 KG match 的排名和文字證據。`data/processed/` 不在 git 裡，所以要先跑這兩行，每行約 2 分鐘：

   ```
   python -X utf8 scripts/kg_match.py --split val
   python -X utf8 scripts/kg_match.py --split test
   ```

   這兩行也會重寫 `outputs/predictions/kg_match_<split>.jsonl`。內容會完全一樣，`git status` 不會出現變動。

2. 跑全部分析。第一次在筆電上約 12 分鐘，之後有快取會快一些：

   ```
   python -X utf8 scripts/paper/run_all.py
   ```

3. 計時要在另一份 checkout 裡跑，才不會寫到這一份：

   ```
   git worktree add --detach ../hw3_timing HEAD
   python -X utf8 scripts/paper/timing.py ../hw3_timing
   git worktree remove --force ../hw3_timing
   ```

   每個方法只跑一次。2026-12-08 和 12-09 兩次量測，每個方法差了 22–34%，所以時間只是約略值。

   time-valid KG match 和 TransE 的計時用 `timing_extra.py`，它不寫任何預測檔，所以不用另一份 checkout：

   ```
   python -X utf8 scripts/paper/timing_extra.py
   ```

   `scripts/run_remaining.py` 會在 time-valid KG match 的 validation 跑完以後自動跑它；`slices.py test` 和 `cases.py` 則在 time-valid KG match 的 test 跑完以後自動重跑。

## 程式

| 程式 | 算什麼 | 寫到 `reports/paper/` |
|---|---|---|
| `common.py` | 共用的讀檔、HR@10、NDCG@10、paired bootstrap。另外算 B4 對全部 100 位候選的排名，和 CF＋KG 每位候選的交叉驗證分數 | 不寫 |
| `slices.py val`、`slices.py test` | 依答案的證據種類、答案的 2024 聽眾數、B4 給答案的名次、使用者聽得多或少，把題目切開算 HR@10。每一片都附上和 B4 差距的 95% 區間。time-valid KG match 的預測檔存在時，多一欄「KG match t.v.」（報告表 5） | `slices_val.md`、`slices_test.md` |
| `cases.py` | 報告表 6 的案例：每個方法把答案排第幾（前十名以外寫 -；B4 寫完整名次，兩個 KG match 寫到第 40 名）、使用者最常聽的歌手、答案的連結文字。預設是報告的 4 題 test，也可以自己給題號 | `cases_test.md`（`--split val` 時 `cases_val.md`） |
| `val_extra.py` | 只用 validation。答案帶哪一種 KG 理由；正例門檻（答案在 2025H1 播放 5–9、10–19、20 次以上）；B4 的設定改成不看前 1,000 題來選，結果會不會變；每個錯誤選項的分桶裡有多少冷門歌手 | `val_extra.md` |
| `pool.py` | 每題的候選從 100 位減到 50 或 20 位，方法的高低順序還在不在 | `pool_val.md` |
| `paths_allk.py` | KG-only 每位候選留幾條路徑、關係權重全部一樣時，成績怎麼變 | `paths_allk_val.md` |
| `faithfulness.py` | 從 test 的前十名抽 50 段文字證據，每一句都從原始資料重新核對。預設抽 time-valid 版本的前十名，加參數 `CF+KG` 改抽 full 版本 | `faithfulness_test.md`、`faithfulness_test.jsonl`；加 `CF+KG` 時檔名結尾是 `_full` |
| `test_extra.py` | test 上的分析。time-valid 和 clean 的差距；命中、贏過 B4、輸給 B4 的答案帶什麼理由；B4 排在 11–100 名的答案被救回幾成；2025H1 有聽歌的使用者；validation 到 test 為什麼下降 | `test_extra.md` |
| `timing.py` | 每個方法跑完全部 validation 題目的時間 | `timing_val.md` |
| `timing_extra.py` | time-valid KG match（用 `kg_match_dated.py --split val` 存的 5 個 fold 模型，前十名要和預測檔一樣）和 TransE（只算打分：訓練好的向量沒有存，用同樣大小的隨機單位向量，時間一樣但排名不同，所以不比前十名）的時間 | `timing_extra_val.md` |
| `path_override.py` | E2（12/10 評審 R1）：讓強的 1-hop／via-artist 路徑蓋過 time-valid CF＋KG 的排名，有沒有幫助。80 條規則加「不蓋過」，用巢狀 5-fold 在 validation 上選，只讀 validation 解答 | `path_override_val.md`（+ `.json`） |
| `loss_cases.py` | E3（12/10 評審 R2）：每個方法對案例答案的完整名次（用凍結的模型重新打分，前十名要和 commit 的預測檔一樣），以及一題 CF 中、time-valid CF＋KG 沒中的案例，用程式裡寫死的規則挑，不是看過才挑 | `loss_cases_test.md`（+ `.json`） |
| `run_all.py` | 依序跑兩支計時程式以外的全部 | 同上 |

## 輸出裡的名稱

| 名稱 | 預測檔 | 是什麼 |
|---|---|---|
| time-valid、`CF+KG no undated` | `cf_kg_ltr_clean_kg_match_no_undated_*` | clean 加上有時間戳記的 6 個 KG match 特徵。2026-12-09 起是報告的主結果 |
| CF+KG、full | `cf_kg_ltr_clean_kg_match_*` | 再加上 10 個沒有時間戳記的 KG match 特徵（曲風、地區、年代、類型），是敏感度分析 |
| clean | `cf_kg_ltr_clean_*` | 沒有 KG match 特徵 |

validation 上這三個版本都用 `_cv_val` 預測檔。那是 5-fold 交叉驗證，每題都由沒看過它答案的模型打分。

## 快取

`work/paper_cache/` 不在 git 裡，存三種要算好幾分鐘的中間結果：

- `b4_ranks_<split>.json`：B4 對每位候選的排名。
- `b4_grid_val.json`：62 組 B4 設定在每一題的命中。
- `cf_kg_ltr_<版本>_oof_val.parquet`：CF＋KG 每位候選的交叉驗證分數。程式用 `cf_kg_ltr_tune.py` 的 fold 和設定重新訓練 5 個模型，不寫任何模型檔。

B4 的排名和 CF＋KG 的分數排出來的前十名，都要和 commit 的預測檔一模一樣，不一樣程式就會停下來。刪掉 `work/paper_cache/` 就會全部重算。

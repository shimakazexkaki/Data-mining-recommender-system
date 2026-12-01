# HW3：推薦沒聽過的冷門歌手（ListenBrainz + MusicBrainz KG + LLM）

根據使用者的聽歌紀錄，推薦他沒聽過的冷門歌手，並比較「把 MusicBrainz 歌手關係 KG 交給 LLM」和其他資料處理方式，在 LLM 不熟的冷門歌手上效果差多少。

## 進度

| 步驟 | 狀態 |
|---|---|
| 可行性檢查 | 完成 |
| 01–05 建測試題 | 完成：validation 3,743 題、test 3,656 題，檢查全數通過 |
| 06 評分程式＋B5 MostPop／Random | 完成 |
| kg01–kg06 建 KG、找路徑、檢查、調門檻 | 完成：21.8% 的候選至少有 1 條路徑 |
| LLM 認識冷門歌手的比例 | 題組、標準答案、程式完成（fam01–fam03）；選定模型後在本機跑 fam02 |
| 方法：B1–B4、主方法 | 待做 |
| 評估、切片、幻覺檢查、ablation | 待做 |

## 最重要的規則：方法只能讀 `data/inputs/`

`data/answer_key/` 只給出題、檢查和評分程式用，裡面有 2025 年的播放紀錄和每題的答案。方法的程式讀到它，就等於偷看答案。`data/analysis/` 也不能讀：裡面的 LLM 熟悉度題組是用 validation 的答案挑出來的。KG 和路徑都放在 `data/inputs/`，因為它們只用到 2025-07-01 以前就存在的資訊。

## 資料夾結構

```
HW3/
├─ README.md、requirements.txt
├─ config/manifest.json          所有定義、凍結的數字、出題規則、KG 設定
├─ data/
│  ├─ inputs/                    ← 方法可以讀
│  │  ├─ users.parquet、user_history_2024/、artist_popularity_2024.parquet
│  │  ├─ questions_val.jsonl、questions_test.jsonl
│  │  ├─ kg/                        KG 本體
│  │  └─ kg_paths_val.parquet 等     每題每位候選的路徑
│  ├─ answer_key/                ← 方法不能讀
│  ├─ analysis/llm_familiarity/  ← 方法不能讀：LLM 熟悉度測試的題組、標準答案、模型回答
│  └─ interim/                   中間檔，只給檢查程式用
├─ scripts/                      所有程式
├─ reports/                      檢查與評分結果
└─ outputs/predictions/          各方法的預測檔
```

資料夾形式的資料（`user_history_2024/`、`user_artist_periods/`、`kg/edges_artist/` 等）都是同一張表拆成多個小檔，因為單檔不能超過 25 MB。直接整個資料夾讀就好：`duckdb.read_parquet("data/inputs/kg/edges_artist/*.parquet")`，或 `pandas.read_parquet("data/inputs/kg/edges_artist")`。

## 檔案對照表：用途、怎麼來的、由誰產生

產生順序：`01` → `02` → `kg01` → `03` → `04` → `05` → `b5` → `06`；KG 的部分是 `download_ranges` → `kg02` → `kg03` → `kg06` → `kg04` → `kg05`。`01`、`02`、`kg01`、`kg02` 的產出很大，留在建置的機器上，不在這個資料夾裡。LLM 熟悉度測試是 `fam01`（建題組，雲端跑）→ `fam02`（問 LLM，在能連到模型的電腦上跑，結束時自動呼叫 `fam03` 評分）。

### `config/`
| 檔案 | 用途 | 由誰產生 |
|---|---|---|
| `manifest.json` | 所有定義和凍結的數字：時間切分、冷門門檻、出題規則、KG 設定、LLM 熟悉度題組 | `03` 寫入定義，`04` 補上出題規則，`kg04` 補上 KG 設定，`fam01` 補上熟悉度題組 |

### `data/inputs/`（方法可以讀）
| 檔案 | 用途 | 怎麼來的 | 由誰產生 |
|---|---|---|---|
| `users.parquet` | 抽中的 5,000 人；`eligible` = 能不能出題 | 從 21,303 位符合條件的使用者中抽出 | `03` |
| `user_history_2024/` | 每人 2024 年以主唱身分聽了哪些歌手、幾次。方法用來找「喜歡的歌手」（≥ 5 次） | 「使用者 × 歌手 × 期間」表中只取 2024 年 | `03` |
| `artist_popularity_2024.parquet` | 每位歌手 2024 年的聽眾數、播放數、熱門／冷門分類、名字 | 這 5,000 人 2024 年的紀錄；名字來自 MusicBrainz 歌手 dump | `03` |
| `questions_val.jsonl`、`questions_test.jsonl` | 考卷：`qid`、`user_id`、打亂後的 100 位候選 | 依出題規則抽出答案和 99 個錯誤選項 | `04` |
| `kg/edges_artist/` | 歌手對歌手的關係，正反方向各一列：`src`、`dst`、`rel`、`phrase`、`ok_date`、`ok_strict` | MusicBrainz 資料庫 dump 的歌手關係，加上 ListenBrainz 2024 年以前的共同掛名 | `kg03` |
| `kg/edges_label/` | 歌手對廠牌：`artist`、`label`、`rel`（`released_on` 或 `label_relation`）、發行數、`ok_date`、`ok_strict` | MusicBrainz 的發行作品與廠牌，只算 2025-07-01 以前發行的 | `kg03` |
| `kg/labels.parquet` | 每個廠牌的名字和旗下歌手數（用來判斷樞紐廠牌） | 從 `edges_label` 統計 | `kg03` |
| `kg/nodes/` | KG 裡每個節點（歌手、廠牌）的名字，給路徑文字用 | MusicBrainz 資料庫 dump | `kg03` |
| `kg/artist_attributes.parquet` | 每位歌手的類型（個人／團體）、地區、出道年、genres、主要廠牌、邊數。主方法和 B2 用 | MusicBrainz 歌手 dump ＋ 發行廠牌 | `kg03` |
| `kg_paths_val.parquet`、`kg_paths_test.parquet` | 主方法用的路徑：每題每位候選最多 3 條，含可直接放進 prompt 的 `path_text` | 從使用者所有喜歡的歌手出發，在 KG 上找 2 跳以內的路徑 | `kg04`（嚴格過濾） |
| `kg_paths_val_date.parquet`、`kg_paths_test_date.parquet` | 同上，但只用日期過濾，給敏感度分析 | 同上 | `kg04`（日期過濾） |

### `data/answer_key/`（方法不能讀）
| 檔案 | 用途 | 由誰產生 |
|---|---|---|
| `answers_val.jsonl`、`answers_test.jsonl` | 每題的答案（`positive`）和答案的聽眾數 | `04` |
| `user_artist_periods/` | 每人對每位歌手，在四個期間的播放次數。`plays_*` 是以主唱身分，`feat_*` 是以客串身分。含 2025 年資料 | `03` |

### `data/analysis/llm_familiarity/`（方法不能讀）
| 檔案 | 用途 | 怎麼來的 | 由誰產生 |
|---|---|---|---|
| `probe_artists.parquet` | 749 個要問 LLM 的名字：`grp` 是 cold（599）、hot（100）、fake（50） | cold：200 題 validation 的答案＋各 2 個錯誤選項（有一位歌手出現在兩題）；hot：依聽眾數分三層抽；fake：拿兩位冷門歌手的名字拼成、MusicBrainz 查無此人 | `fam01` |
| `probe_pairs.parquet` | 每位 cold 歌手來自哪一題、是答案還是錯誤選項 | 同上 | `fam01` |
| `truth.parquet` | 每位歌手在 MusicBrainz 上的類型、國家、出生／成立年、genres、作品數、相關歌手數、同名歌手數 | MusicBrainz 資料庫 dump＋歌手 JSON dump；地區沿著 area 階層往上找到國家（area JSON dump） | `fam01` |
| `truth_titles.parquet` | 每位歌手名下所有發行作品的名稱，用來驗證 LLM 說的作品名 | 資料庫 dump 的 `release` 表 | `fam01` |
| `truth_related.parquet` | 每位歌手的相關歌手名字（MusicBrainz 關係＋一起掛名），用來驗證 LLM 說的相關歌手 | 資料庫 dump，不做時間過濾 | `fam01` |
| `country_lookup.parquet` | 各國名稱（多國語言）、州或省名 → 國家代碼，用來讀懂 LLM 回答的國家 | area JSON dump | `fam01` |
| `responses_<模型>.jsonl` | LLM 的原始回答，一位歌手一行；重跑時已回答的會跳過 | 呼叫 LLM | `fam02` |
| `scored_<模型>.parquet` | 每位歌手的判定：`claim`（說認識）、`verified`（驗證為認識）、各項基本資料對不對。之後用來把評估結果切成「LLM 認識答案歌手／不認識」 | 回答對照 MusicBrainz | `fam03` |

### `data/interim/`
| 檔案 | 用途 | 由誰產生 |
|---|---|---|
| `kg_degree.parquet` | 每位歌手在 KG 上有幾條邊，給 `05` 的 KG-rich 公平性檢查用 | `kg03` |
| `kg_degree_interim.parquet` | 舊版，已經被 `kg_degree.parquet` 取代，可以刪除 | 早期的臨時指令 |

### `reports/`
| 檔案 | 內容 | 由誰產生 |
|---|---|---|
| `question_checks.md` / `.json` | 考卷的五項正確性檢查和公平性檢查 | `05` |
| `question_stats.json` | 每個 split 的題數、各熱門度區間的題數 | `04` |
| `eval_<方法>_<split>.json` | 某個方法的 HR@10、NDCG@10、格式錯誤數 | `06` |
| `kg_checks.md` / `.json` | KG 覆蓋率、時間洩漏、路徑覆蓋率，以及 validation 上答案 vs 錯誤選項的比較 | `kg05` |
| `kg_path_examples.md` | 隨機 15 條路徑，給人看合不合理 | `kg05` |
| `kg_tuning_strict.json` | 樞紐門檻在 validation 上的調整結果 | `kg06` |
| `llm_familiarity_<模型>.md` / `.json` | 某個 LLM 認識冷門歌手的比例、和熱門／假名字的對照、答案 vs 錯誤選項、例子 | `fam03` |

### `outputs/predictions/`
| 檔案 | 內容 | 由誰產生 |
|---|---|---|
| `b5_mostpop_*.jsonl`、`random_*.jsonl` | 兩條基準線的預測，也可以當預測檔格式的範例 | `b5_mostpop_random.py` |

### `scripts/`
| 程式 | 做什麼 | 讀什麼 → 寫什麼 |
|---|---|---|
| `01_extract_listens.py` | 用 HTTP Range 從 ListenBrainz spark dump 只抓 4 個欄位並計數 | 網路 → 聽歌聚合檔（約 5 GB） |
| `rangeio.py`、`probe_times.py`、`probe_tar.py`、`member_time_range.py` | 跳著讀網路上的大檔案；找某個日期在 dump 裡的位移 | 給 `01` 用 |
| `02_build_base.py` | 聚合成資料庫：主唱表 `uap`、客串表 `uap_feat`、使用者統計 | 聚合檔 → `base.duckdb`（約 1 GB） |
| `kg01_mb_artist_dump.py` | 讀 MusicBrainz 歌手 JSON dump：名字、地區、genres | 網路 → `artists.parquet` 等 |
| `03_freeze_tables.py` | 凍結抽樣名單、熱門度表、聽歌紀錄 | `base.duckdb` → `inputs`、`answer_key/user_artist_periods`、manifest |
| `04_build_questions.py` | 出題 | `inputs` ＋ `answer_key` → 考卷、解答 |
| `05_check_questions.py` | 檢查考卷 | 考卷、解答、`kg_degree` → `question_checks` |
| `b5_mostpop_random.py` | 兩條基準線 | 考卷、熱門度表 → `outputs/predictions` |
| `06_evaluate.py` | 評分 | 預測檔 ＋ 解答 → `reports/eval_*.json` |
| `download_ranges.py` | 分段下載大檔案，斷線只重抓失敗的那一段 | 網路 → 本機檔案 |
| `kg02_mb_tables.py` | 從 MusicBrainz 資料庫 dump 只解出 11 張表，轉成 parquet | `mbdump.tar.bz2` → 11 個 parquet |
| `kg03_build_edges.py` | 建邊表、廠牌表、節點名字、歌手屬性 | MusicBrainz 表 ＋ `base.duckdb` → `inputs/kg/`、`interim/kg_degree` |
| `kg04_find_paths.py` | 替每題每位候選找最多 3 條路徑（不讀 `answer_key`） | 考卷、聽歌紀錄、KG → `kg_paths_*.parquet` |
| `kg05_check_kg.py` | 檢查 KG 和路徑 | KG、路徑、validation 解答 → `kg_checks`、`kg_path_examples` |
| `kg06_tune_on_validation.py` | 在 validation 上調樞紐門檻 | 反覆呼叫 `kg04` → `kg_tuning_strict.json` |
| `fam01_build_probe_set.py` | 建 LLM 熟悉度題組和 MusicBrainz 標準答案 | validation 考卷與解答、MusicBrainz dump → `analysis/llm_familiarity/` |
| `fam02_probe_llm.py` | 只給歌手名，問 LLM 認不認識、知道什麼；結束時呼叫 `fam03` | 題組 → `responses_<模型>.jsonl` |
| `fam03_score.py` | 把回答對照 MusicBrainz 評分，並和「隨機配對」的機率基準比較 | 回答、標準答案 → `scored_<模型>.parquet`、`reports/llm_familiarity_<模型>.*` |
| `llm_client.py` | 所有程式共用的 LLM 呼叫方式（OpenAI 相容介面：Ollama、OpenAI、Gemini 都能用；temperature 0、固定 seed、自動重試） | 給 `fam02` 和之後的 LLM 方法用 |
| `famlib.py` | 名稱正規化、比對、解析國家／年份等小工具 | 給 `fam01`、`fam03` 用 |

## 給寫方法的人

**考卷**：`questions_*.jsonl`，每行一題。用 `user_id` 到 `user_history_2024/` 查這個人喜歡的歌手（≥ 5 次），prompt 放播放次數前 20 名。

**歌手資料**：名字在 `artist_popularity_2024.parquet`；類型、地區、genres、主要廠牌在 `kg/artist_attributes.parquet`。

**主方法的路徑**：`kg_paths_*.parquet`，欄位如下：

| 欄位 | 意思 |
|---|---|
| `qid`、`candidate` | 哪一題、哪位候選 |
| `path_rank` | 這位候選的第幾條路徑（1–3，分數高的在前） |
| `via` | `direct`（1 跳直連）、`artist`（經過另一位歌手）、`label`（經過廠牌） |
| `start_artist`、`mid` | 路徑起點（使用者喜歡的歌手）、中間節點 |
| `rel1`、`rel2` | 兩段關係的類別 |
| `score` | 路徑分數 |
| `n_paths_all` | 這位候選篩選前總共找到幾條路徑 |
| `path_text` | 可以直接放進 prompt 的文字，例如 `Vanilla Sky --[has member]--> Jacopo Volpe --[supporting instrumentalist for]--> Post Malone` |

沒有出現在路徑檔裡的候選，就是找不到路徑，只能用屬性。

**預測檔格式**：每題一行。

```json
{"qid": "test-00001", "ranking": ["<MBID>", "...最多 10 個，最推薦的放第一"], "reasons": ["...", "..."]}
```

評分：`python scripts/06_evaluate.py . val outputs/predictions/<檔案>.jsonl <方法名>`。只算前 10 個，必須是該題的候選、不能重複；沒有預測的題目算答錯。**調整方法時只看 validation**，test 留到所有設計都決定後只跑一次。

## 目前的基準線

| 方法 | val HR@10 | test HR@10 |
|---|---|---|
| Random | 0.103 | 0.099 |
| B5 MostPop | 0.110 | 0.109 |
| 只用 KG 路徑分數排序（不用 LLM） | 0.358 | 留到最後 |

MostPop 接近亂猜，代表熱門度沒有洩漏答案。「只用路徑排序」是一條很強的非 LLM 基準線：LLM 方法要贏過它，才能說 LLM 帶來了額外的價值。

## 出題重點

完整規則在 `config/manifest.json`。

- **時間切分**：history 是 2024 年，validation 是 2025 上半年，test 是 2025 下半年。2023 年的資料只用來確認答案真的是新歌手。
- **冷門**：2024 年在 5,000 人中有 3–22 位聽眾；23 位以上算熱門（約前 10%）。
- **答案**：該期間以主唱身分聽了 ≥ 5 次，而且之前不論以主唱或客串身分都沒聽過。每人每個 split 出一題。
  - 加上「客串也算聽過」是因為檢查發現：約 3% 的答案其實之前就以 feat. 的身分被聽過，比例是錯誤選項的 30 倍，等於一條捷徑。
- **99 個錯誤選項**：使用者在任何期間（主唱或客串）都沒聽過的冷門歌手，而且和答案的 2024 年聽眾數完全相同、播放次數落在同一個四分位。
  - 這是試了三種做法、用 MostPop 檢查後才定下來的。只對齊聽眾數範圍時，MostPop 會拿到 12.8%。

## KG 重點

- **四種關係**：團員類（member of band、subgroup、is person 等）、合作類（collaboration、supporting musician、tribute）、共同掛名（2024 年以前有人聽過兩人一起掛名的歌）、廠牌（2025-07-01 以前在該廠牌發行過作品）。
- **時間過濾**：主版本用**嚴格過濾**——日期在 2025-07-01 以前，而且這筆資料在 MusicBrainz 上最後一次修改也在那之前。只看日期的版本另外存成 `*_date`，給敏感度分析用。
- **排除**：Various Artists 這類特殊歌手、`[no label]` 這類特殊廠牌；中間節點不能是樞紐（歌手鄰居超過 50 個、廠牌旗下歌手超過 500 位）。這兩個門檻是在 validation 上調出來的。
- **validation 上的觀察**：答案有路徑的比例是錯誤選項的 2.3 倍（48.9% vs 21.6%）。依路徑種類看：1 跳直連 9.8 倍、團員類 7.1 倍、共同掛名 3.5 倍、廠牌 1.9 倍。

## 已知問題與下一步

1. **廠牌路徑的雜訊**：佔了路徑的七成，但有些是經銷商、重發版或電台錄音廠牌（例如 BBC Transcription Services、Spectrum Music），連起來的歌手風格未必相近。可以改成只算每張專輯「最早那次發行」的廠牌，並排除經銷、重發類型的廠牌，再用 validation 驗證有沒有變好。
2. **LLM 認識冷門歌手的比例**：題組和程式已完成，選定模型後照下面「LLM 熟悉度測試怎麼跑」執行。主實驗（B1–B3、主方法）必須用同一個模型。
3. **實作方法**：B1–B4 和主方法，先在 validation 上調 prompt。

## LLM 熟悉度測試怎麼跑

在 HW3 資料夾裡執行。先用 `--limit 20` 試跑，確認連得上、回答格式正常，再拿掉 `--limit` 跑完 749 位。中斷了就再執行同一行指令，已回答的會跳過。

```powershell
# 本機 Ollama（免費）：先 ollama pull llama3.1:8b
python scripts/fam02_probe_llm.py --base-url http://localhost:11434/v1 --model llama3.1:8b --limit 20
python scripts/fam02_probe_llm.py --base-url http://localhost:11434/v1 --model llama3.1:8b

# OpenAI API：key 只放在環境變數，不要寫進任何檔案
$env:OPENAI_API_KEY = "<你的 key>"
python scripts/fam02_probe_llm.py --base-url https://api.openai.com/v1 --model gpt-4.1-mini-2025-04-14 --api-key-env OPENAI_API_KEY --workers 8
```

結果在 `reports/llm_familiarity_<模型>.md`。「驗證為認識」要說得出真的作品名或真的相關歌手才算，只說「認識」不算；國家、年份這類可以從名字猜的項目，會和「拿去對另一位歌手」的機率基準並列。

## 怎麼重跑

`data/` 裡已經是凍結好的結果，平常不需要重跑。要從頭重現的話，依序執行：

| 步驟 | 指令 | 時間 |
|---|---|---|
| 01 | `python scripts/01_extract_listens.py <spark_tar_url> <起點位移> work/spark 4` | 約 20 分鐘、下載約 15 GB |
| 02 | `python scripts/02_build_base.py work/spark/agg work/base.duckdb` | 約 10 分鐘 |
| kg01 | `python scripts/kg01_mb_artist_dump.py <artist.tar.xz_url> work/mb` | 約 6 分鐘 |
| 03 | `python scripts/03_freeze_tables.py work/base.duckdb . work/mb/artists.parquet` | 約 30 秒 |
| 04 | `python scripts/04_build_questions.py .` | 約 1 分鐘 |
| 下載 | `python scripts/download_ranges.py <fullexport>/<日期>/mbdump.tar.bz2 work/mbdump.tar.bz2 4` | 約 4 分鐘、7.8 GB；之後用官方的 SHA256SUMS 驗證 |
| kg02 | `python scripts/kg02_mb_tables.py work/mbdump.tar.bz2 work/mbraw work/mbparq` | 約 3 分鐘 |
| kg03 | `python scripts/kg03_build_edges.py work/mbparq work/mb/artists.parquet work/base.duckdb work/spark/agg .` | 約 2 分鐘 |
| kg06 | `python scripts/kg06_tune_on_validation.py . strict` | 約 9 分鐘（只在改 KG 定義時需要） |
| kg04 | `python scripts/kg04_find_paths.py . strict 50 500` 和 `python scripts/kg04_find_paths.py . date 50 500 "" _date` | 各約 30 秒 |
| kg05 | `python scripts/kg05_check_kg.py . "" _date` | 約 5 秒 |
| 05 | `python scripts/05_check_questions.py . data/interim/kg_degree.parquet` | 約 5 秒 |
| 06 | `python scripts/b5_mostpop_random.py . val`，再跑 `python scripts/06_evaluate.py . val outputs/predictions/b5_mostpop_val.jsonl b5_mostpop` | 幾秒 |
| fam01 | 先下載 `json-dumps/<日期>/area.tar.xz`（34 MB）解出 `mbdump/area`，再跑 `python scripts/fam01_build_probe_set.py . work/mbraw/mbdump work/mbparq work/mb_area/mbdump/area work/mb/artists.parquet` | 約 1 分鐘 |

安裝套件：`pip install -r requirements.txt`。所有隨機抽樣都用 md5 加固定種子，換電腦、換版本也會得到同樣的結果。

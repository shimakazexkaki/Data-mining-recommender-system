# HW3：推薦沒聽過的冷門歌手（ListenBrainz + MusicBrainz KG + LLM）

根據使用者 2024 年的聽歌紀錄，從 100 位冷門候選中選出 10 位他沒聽過、之後真的會去聽的歌手。比較「把 MusicBrainz 歌手關係 KG 交給 LLM」和其他資料處理方式，在 LLM 不熟的冷門歌手上效果差多少。

> 資料、考卷、KG 都已經建好並凍結在 `data/`，**不需要重跑**。接手的人從下面「現在要做的事」開始。

## 1. 先讀這段

### 現在要做的事

用 Llama-3.1-8B-Instruct 跑「LLM 認識冷門歌手的比例」：749 個名字，在 4090 上用 vLLM 跑只要幾分鐘。指令在第 2 節。

### 三條規則：違反任何一條，結果就不能用

1. **方法的程式只能讀 `data/inputs/`**（以及方法自己只從 `data/inputs/` 產生、放在 `data/processed/` 的檔案，例如 B3 的 wiki）。`data/answer_key/` 有每題的答案和 2025 年的播放紀錄，`data/analysis/` 的題組是用答案挑出來的。這兩個資料夾只給出題、檢查、評分的程式用。
2. **所有調整只看 validation。** prompt、路徑數、任何參數都在 validation 上決定；test 等全部設計定案後只跑一次。
3. **全專題用同一個 LLM 設定。** 熟悉度測試、B1–B3、主方法都用下表的設定。換了任何一項，所有 LLM 實驗都要重跑。

### 全專題的 LLM 設定

| 項目 | 設定 | 為什麼 |
|---|---|---|
| 模型 | `meta-llama/Llama-3.1-8B-Instruct` | 預訓練資料截止在 2023-12，早於 validation（2025 上半年）和 test（2025 下半年），模型不可能看過答案那段期間的資訊 |
| 精度 | BF16，不量化 | Ollama 預設的 `llama3.1:8b` 是 4-bit 量化版，算出來的結果和 BF16 不同，不能混用 |
| 伺服器 | vLLM（建議）；也可以用 Ollama，但模型要選 `llama3.1:8b-instruct-fp16` | 主實驗要呼叫上萬次，vLLM 能同時處理很多請求 |
| 解碼 | temperature 0、seed 2026、要求 JSON 輸出 | 已寫在 `scripts/llm_client.py`，所有方法都透過它呼叫 |
| context 長度 | 16,384 tokens | 主方法一題的 prompt 約 4–5k tokens。Ollama 的預設值可能只有 4,096，超過的部分會被截掉，所以一定要明確設定 |

## 2. 指令

### 2.0 第一次拿到 repo

```bash
git clone <repo 網址> HW3 && cd HW3
pip install -r requirements.txt          # Python 3.10 以上
python scripts/06_evaluate.py . val outputs/predictions/b5_mostpop_val.jsonl b5_mostpop
```

最後一行應該印出 `"HR@10": 0.1101`。數字對了，代表資料完整。

### 2.1 啟動 Llama（二選一，跑實驗時一直開著）

**vLLM（Linux，建議）**

```bash
pip install vllm
export HF_TOKEN=<你的 Hugging Face token>     # 先到 huggingface.co/meta-llama/Llama-3.1-8B-Instruct 申請存取權
vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 --max-model-len 16384 --port 8000
```

出現 `Uvicorn running on http://0.0.0.0:8000` 就是啟動好了。BF16 的 8B 模型權重約 16 GB，4090 的 24 GB 放得下。

**Ollama（Windows，或不想裝 vLLM）**

```bash
ollama pull llama3.1:8b-instruct-fp16
OLLAMA_CONTEXT_LENGTH=16384 ollama serve      # Windows：改在 Ollama App 的設定裡把 context length 調到 16k 以上
```

### 2.2 LLM 熟悉度測試

```bash
# 先試 20 個：會印出第一個回答，確認連得上、回答是 JSON
python scripts/fam02_probe_llm.py --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct --tag llama3.1-8b-vllm --workers 16 --limit 20

# 沒問題就跑全部 749 個（同一行拿掉 --limit）
python scripts/fam02_probe_llm.py --base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct --tag llama3.1-8b-vllm --workers 16
```

- 用 Ollama 的話，換成 `--base-url http://localhost:11434/v1 --model llama3.1:8b-instruct-fp16 --tag llama3.1-8b-ollama`，不用加 `--workers`。
- 中斷了就再執行同一行，已經回答過的會跳過。`--tag` 決定輸出檔名；不同的伺服器或模型請用不同的 tag，回答才不會混在同一個檔案裡。
- 跑完後把這三個檔案 commit 回 repo：
  - `reports/llm_familiarity_<tag>.md`：報告
  - `data/analysis/llm_familiarity/scored_<tag>.parquet`：每位歌手判定為認識或不認識
  - `data/analysis/llm_familiarity/responses_<tag>.jsonl`：模型的原始回答
- 選做，用 GPT-4.1-mini 當對照，約 US$0.2：
  - 參數：`--base-url https://api.openai.com/v1 --model gpt-4.1-mini-2025-04-14 --api-key-env OPENAI_API_KEY --workers 8`
  - key 只放在環境變數 `OPENAI_API_KEY` 裡，不要寫進任何檔案。

**報告怎麼看**：

| 節 | 內容 |
|---|---|
| 第 1 節 | 冷門候選裡「驗證為認識」的比例，也就是「LLM 不認識冷門歌手」這個前提的證據。只說「認識」不算數，要說得出真的作品名或真的相關歌手，才算驗證為認識 |
| 第 2 節 | 越熱門的歌手，模型是不是越認識 |
| 第 3 節 | 模型有沒有比較認識答案。如果有，B1 就能靠「認不認識」猜答案 |
| 第 4 節 | 國家、年份這類從名字就猜得出來的項目，和機率基準並列 |

### 2.3 評分一個方法

```bash
python scripts/06_evaluate.py . val outputs/predictions/<方法>_val.jsonl <方法>
```

預測檔格式見第 5 節。評分規則：
- 只算前 10 個。
- 不是該題候選的、重複的，都會被丟掉。
- 沒有預測的題目算錯。

### 2.4 B1–B3 和主方法

四個方法共用 `scripts/llm_rank.py`。prompt 的其他部分完全一樣（使用者播放次數前 20 名的歌手和次數、100 位候選、輸出格式），只差在每位候選後面附上什麼：

| `--method` | 候選附上的資訊 | prompt 長度（全部 validation，估計） |
|---|---|---|
| `b1` | 只有名字 | 約 800 tokens |
| `b2` | 名字＋MusicBrainz genres | 約 1,200 |
| `b3` | 名字＋LLM 寫的歌手簡介（要先跑 `b3_build_wiki.py`） | 看 `--wiki-words` |
| `attrs` | 名字＋類型、地區、出道年、genres、主要廠牌。也就是主方法拿掉路徑，給 ablation 用 | 約 2,800 |
| `main` | `attrs` 的內容＋最多 3 條 KG 路徑 | 約 3,700（最長約 7,000） |

```bash
B="--base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct"

# 0. 不呼叫 LLM，只組 prompt：印出長度，範例存到 outputs/llm_runs/<方法>_val.example_prompt.txt
#    加 --count-tokens 會請 vLLM 算前 50 題的精確 token 數
python scripts/llm_rank.py --method main --split val --dry-run --count-tokens $B

# 1. 先用 validation 的 1,000 題調。--limit 用固定雜湊挑題，每個方法拿到的是同一批題目
python scripts/llm_rank.py --method b1    --split val --limit 1000 $B
python scripts/llm_rank.py --method b2    --split val --limit 1000 $B
python scripts/llm_rank.py --method attrs --split val --limit 1000 $B
python scripts/llm_rank.py --method main  --split val --limit 1000 $B

# B3：先替這 1,000 題的候選生簡介（約 5.6 萬位歌手），再推薦
python scripts/b3_build_wiki.py --splits val --limit 1000 $B
python scripts/llm_rank.py --method b3 --split val --limit 1000 $B

# 2. 評分子集；--compare 對同一批題目做 paired bootstrap，看差距是不是顯著
python scripts/eval_subset.py . val outputs/predictions/main_val.jsonl main
python scripts/kg_only_rank.py --split val --limit 1000 --name kg_only1000
python scripts/eval_subset.py . val outputs/predictions/main_val.jsonl main --compare outputs/predictions/kg_only1000_val.jsonl
```

- 用 Ollama 的話，`B` 換成 `--base-url http://localhost:11434/v1 --model llama3.1:8b-instruct-fp16`，預設一次只送一題，會慢很多。
- **中斷了就再執行同一行**：已經回答、而且 prompt 沒變的題目會跳過。之後拿掉 `--limit` 跑完整 validation，前面那 1,000 題也會直接沿用。
- 改了 prompt 或參數、又想保留舊結果比較，請加 `--name <新名字>`。不加的話新舊回答會寫進同一個檔案，預測檔只會用目前 prompt 的回答。
- **主方法的兩個選項**（只對 `--method main` 有效，預設都關閉）：
  - `--hint`：在 prompt 加一段「怎麼用路徑」的說明：有路徑的候選比較可能是答案；1 跳、團員、合作的路徑比廠牌路徑強；多條路徑比一條強。
  - `--order kg`：候選依 KG 路徑分數排序（和 `kg_only_rank.py` 同一個分數），最強的放最前面，沒有路徑的照原本的隨機順序排在後面。
  - 不加 `--name` 時，輸出名稱會自動變成 `main_hint`、`main_kgorder` 或 `main_hint_kgorder`，不會蓋掉原本的 `main`。
- **診斷**：`python scripts/diagnose_picks.py . val b1 b2 b3 attrs main kg_only1000 b4_1000` 會列出每個方法選的 10 位裡有幾成有 KG 路徑、有沒有偏好排在前面的候選，以及「答案有路徑／沒有路徑」兩種題目各自的 HR@10。
- 模型沒選滿 10 個，或給了不存在、重複的 ID 時，用該題剩下的候選依顯示順序補滿；補了幾格記在報告的 `filled_slots`。
- **prompt 長度的公平性（±500 tokens）**：真正的 token 數看 `reports/llm_run_<name>_<split>.json` 的 `prompt_tokens`（伺服器回報的）。B3 用 `--wiki-words`（每段簡介留幾個字，預設 30）調到和主方法的平均差 500 以內。B1、B2、`attrs` 本來就比較短，因為它們手上只有名字或 genres，這是方法本身的差別，報告裡要寫明。
- **B3 的簡介**存在 `data/processed/wiki_<tag>.jsonl`（tag 預設由 `--model` 產生）。這是方法自己只從 `data/inputs/` 產生的檔案，方法可以讀。全部 validation＋test 有 102,706 位歌手，檔案會超過 50 MB，所以已加進 `.gitignore`，不 commit。
- **test 只跑一次**：所有設定在 validation 定案後，同樣的指令把 `--split val` 換成 `--split test`、拿掉 `--limit`，再用 `06_evaluate.py` 評分。B3 要先跑 `b3_build_wiki.py --splits test`。

輸出：

| 檔案 | 內容 |
|---|---|
| `outputs/llm_runs/<name>_<split>.jsonl` | 每題的完整回答、token 數、延遲、解析出的 ID 和理由。算幻覺率、看例子都從這裡拿 |
| `outputs/predictions/<name>_<split>.jsonl` | 預測檔，附推薦理由 |
| `reports/llm_run_<name>_<split>.json` | prompt／回答 token 數、延遲、JSON 讀不懂的題數、被 `--max-tokens` 截斷的題數、補位數、使用的設定 |

### 2.5 B4：協同過濾（不用 LLM、不用 KG）

只用 `user_history_2024/`：和這位使用者聽很多相同歌手的人，2024 年聽了哪些候選。不需要 GPU，幾秒就跑完。

```bash
python scripts/b4_tune_on_validation.py .      # 在 validation 上試 62 組設定，約 2 分鐘 → reports/b4_tuning_val.md
python scripts/b4_cf_rank.py --split val       # 用選出的設定 → outputs/predictions/b4_val.jsonl
python scripts/06_evaluate.py . val outputs/predictions/b4_val.jsonl b4
```

- **方法**：item-item 共同收聽。候選 c 的分數是「每位聽過 c 的人 v，和這位使用者共同聽過的歌手 a 的總和」，每個 a 除以 |a|^α（壓低很多人聽的歌手），每個 v 除以 |v|^β（壓低聽了上千位歌手的人）。另一種 `--algo userknn`（只看最像他的 k 個人）也在調參範圍內，結果比較差。
- **validation 選出的設定**：binary、α = 1.5、β = 2.0，HR@10 0.716、NDCG@10 0.480。這是拿來調參的分數，會稍微偏高；test 才是正式成績。
- **比 KG-only（0.358）高很多**：每位候選 2024 年都有 3–22 位聽眾，所以「和他口味像的人聽過誰」是很強的訊號。在 validation 上把 KG 路徑分數加到 B4 上，HR@10 只從 0.716 到 0.719。寫報告時要面對這一點，見第 3 節「接下來要做」。
- 要和 LLM 方法在同一批題目上比較：`python scripts/b4_cf_rank.py --split val --limit 1000 --name b4_1000`，再用 `eval_subset.py --compare`。

## 3. 進度

### 已完成

| 項目 | 結果 | 程式 |
|---|---|---|
| 可行性檢查 | 確認有足夠的冷門答案可以出題；嚴格過濾後，91.8% 的冷門歌手在 KG 裡至少有一種關係（團員、合作、廠牌或地區） | 提案 §3.4、`kg05` |
| 抽樣與資料凍結 | 5,000 位使用者、2024 年熱門度、聽歌紀錄 | `01`–`03` |
| 考卷 | validation 3,743 題、test 3,656 題；五項正確性檢查全部通過 | `04`、`05` |
| 評分程式與基準線 | HR@10（val／test）：Random 0.103／0.099、MostPop 0.110／0.109。MostPop 接近亂猜，代表熱門度沒有洩漏答案 | `06`、`b5` |
| KG | 歌手關係、共同掛名、廠牌；嚴格時間過濾後，沒有任何一條 2025 年以後的邊；樞紐門檻在 validation 上調過 | `kg01`–`kg03`、`kg06` |
| 路徑 | 每題每位候選最多 3 條、2 跳以內。21.8% 的候選有路徑；答案有路徑的比例是錯誤選項的 2.3 倍 | `kg04`、`kg05` |
| 非 LLM 的強基準線 | 只用路徑分數排序，val HR@10 0.358。LLM 方法要贏過它，才能說 LLM 帶來額外價值 | `kg05`、`kg_only_rank` |
| B4：協同過濾 | item-item 共同收聽，設定在 validation 上選：val HR@10 0.716、NDCG@10 0.480 | `b4_cf_rank`、`b4_tune_on_validation` |
| B1–B3、主方法的程式 | 已用假的 LLM 伺服器測過整條流程（解析、補位、續跑、評分） | `llm_rank`、`b3_build_wiki` |
| LLM 熟悉度測試的準備 | 749 個名字的題組、MusicBrainz 標準答案、呼叫和評分程式，已用假的 LLM 伺服器測過整條流程 | `fam01`–`fam03`、`llm_client.py` |

### 還沒做

| 項目 | 說明 |
|---|---|
| 跑 LLM 熟悉度測試 | 程式已經備好，等 Llama 跑 |
| B1：只給歌手名 | **程式已寫好，等 Llama 跑**（2.4 節）。同一個 LLM；prompt 裡只有使用者喜歡的歌手和 100 位候選的名字 |
| B2：只給類型 tags | **程式已寫好，等 Llama 跑**。候選附上 MusicBrainz genres（`kg/artist_attributes.parquet` 的 `genres`，冷門歌手只有約 35% 有） |
| B3：LLM 寫的歌手 Wiki | **程式已寫好，等 Llama 跑**（`b3_build_wiki.py` → `llm_rank.py --method b3`）。先替每位候選生一段簡介，再拿去推薦。總共要生約 10 萬段（val 93,278 位、test 92,667 位，合計 102,706 位不重複），用 vLLM 才跑得完 |
| 主方法 | **程式已寫好，等 Llama 跑**。候選附上屬性和 `kg_paths_*.parquet` 的路徑；另有拿掉路徑的 `attrs` 給 ablation |
| 評估與分析 | Coverage、推薦理由幻覺率（每種設定人工檢查 50 條）、切片分析、3 次 mean ± std 或 bootstrap 信賴區間、ablation（選做） |
| 廠牌路徑去雜訊 | 先擱置，見第 7 節 |

### 接下來要做（依順序）

1. **跑 Llama 熟悉度測試**（第 2.2 節），把結果 commit 回來。
2. **跑 B1–B3 和主方法**（第 2.4 節，程式已寫好）。
   - 都用 `scripts/llm_client.py` 呼叫模型，輸出成 `outputs/predictions/<方法>_val.jsonl`。
   - 四種 prompt 的長度差距要控制在 ±500 tokens 內，並記錄平均 token 數（提案 §4.2 的公平性要求）。
3. **B4 已完成**（第 2.5 節），test 等定案後和其他方法一起跑。B4 在 validation 上是 KG-only 的兩倍，LLM 方法很可能也贏不了它，報告的主軸要先想清楚：例如主方法改成「LLM 在 B4 的前幾名裡用 KG 路徑重排並給理由」，或把重點放在推薦理由的可解釋性與幻覺率，並如實報告 B4 的準確度最高。
4. **在 validation 上調 prompt。** 可以先用 1,000 題的子集加快速度，定案後再跑完整的 validation。
5. **test 只跑一次。** 所有方法、所有設定都定案後才跑。
6. **切片分析。**
   - 依「答案歌手在 KG 上有幾條邊」切開比較。
   - 依「LLM 認不認識答案歌手」切開比較。這一項要先對全部 validation 答案（3,743 位）跑一次熟悉度測試，所以 `fam01` 要擴充，產生這份名單。
7. **寫報告。**

## 4. 工具一覽（`scripts/`）

### 會用到的

| 程式 | 用途 | 讀 → 寫 |
|---|---|---|
| `llm_client.py` | 所有 LLM 呼叫的共用介面，接 OpenAI 相容的伺服器（vLLM、Ollama、OpenAI、Gemini）。固定 temperature 0、seed、JSON 輸出；遇到限流或伺服器錯誤會自動重試 | 給所有 LLM 方法 `import` |
| `fam02_probe_llm.py` | 只給歌手名，問 LLM 認不認識、知道什麼；跑完自動呼叫 `fam03` | 題組 → `responses_<tag>.jsonl` |
| `fam03_score.py` | 把回答對照 MusicBrainz 評分，並和「隨機配對」的機率基準比較 | → `scored_<tag>.parquet`、`reports/llm_familiarity_<tag>.*` |
| `06_evaluate.py` | 評分一個方法的預測檔 | 預測檔＋解答 → `reports/eval_<方法>_<split>.json` |
| `b5_mostpop_random.py` | MostPop 和 Random 兩條基準線，也可以當預測檔的範例 | 考卷、熱門度表 → `outputs/predictions/` |
| `llm_rank.py` | B1、B2、B3、`attrs`、主方法：組 prompt、呼叫 LLM、解析回答、寫預測檔 | `data/inputs/`（B3 另讀 wiki）→ `outputs/llm_runs/`、`outputs/predictions/`、`reports/llm_run_*` |
| `b3_build_wiki.py` | B3 的資料處理：請 LLM 替每位候選寫 2–3 句簡介 | `data/inputs/` → `data/processed/wiki_<tag>.jsonl` |
| `rank_data.py` | 方法共用的讀檔工具：考卷、喜歡的歌手、屬性、路徑、KG 鄰居、wiki；`--limit` 的挑題規則 | 給 `llm_rank`、`b3_build_wiki`、`kg_only_rank` `import` |
| `b4_cf_rank.py` | B4 協同過濾（item-item 或 user-user），預設是 validation 上選出的設定 | `user_history_2024/`、考卷 → `outputs/predictions/b4_<split>.jsonl` |
| `b4_tune_on_validation.py` | 在 validation 上選 B4 的設定（和 `kg06` 一樣會讀 validation 解答，只讀 val） | → `reports/b4_tuning_val.md`／`.json` |
| `kg_only_rank.py` | 只用路徑分數排序的非 LLM 基準線（和 `kg05` 同分），輸出成預測檔，才能逐題比較 | 考卷、路徑 → `outputs/predictions/kg_only_<split>.jsonl` |
| `diagnose_picks.py` | 分析每個方法選了什麼樣的候選（有沒有路徑、位置偏好、依答案有無路徑切開的 HR@10）。會讀解答，只用來分析 | 預測檔＋解答 → `reports/diagnose_picks_<split>.md` |
| `eval_subset.py` | 只評有預測的題目（給 `--limit` 的子集用），`--compare` 做 paired bootstrap | 預測檔＋解答 → `reports/eval_subset_*.json` |

### 建資料用的（已經跑完，不需要再跑）

| 程式 | 做什麼 | 讀 → 寫 |
|---|---|---|
| `01_extract_listens.py` | 用 HTTP Range 從 ListenBrainz spark dump 只抓 4 個欄位並計數 | 網路 → 聽歌聚合檔（約 5 GB） |
| `rangeio.py`、`probe_times.py`、`probe_tar.py`、`member_time_range.py` | 跳著讀網路上的大檔案；找某個日期在 dump 裡的位移 | 給 `01` 用 |
| `02_build_base.py` | 聚合成資料庫：主唱表 `uap`、客串表 `uap_feat`、使用者統計 | 聚合檔 → `base.duckdb`（約 1 GB） |
| `kg01_mb_artist_dump.py` | 讀 MusicBrainz 歌手 JSON dump：名字、地區、genres | 網路 → `artists.parquet` 等 |
| `03_freeze_tables.py` | 凍結抽樣名單、熱門度表、聽歌紀錄 | `base.duckdb` → `inputs`、`answer_key/user_artist_periods`、manifest |
| `04_build_questions.py` | 出題 | `inputs` ＋ `answer_key` → 考卷、解答 |
| `05_check_questions.py` | 檢查考卷 | 考卷、解答、`kg_degree` → `question_checks` |
| `download_ranges.py` | 分段下載大檔案，斷線只重抓失敗的那一段 | 網路 → 本機檔案 |
| `kg02_mb_tables.py` | 從 MusicBrainz 資料庫 dump 只解出 11 張表，轉成 parquet | `mbdump.tar.bz2` → 11 個 parquet |
| `kg03_build_edges.py` | 建邊表、廠牌表、節點名字、歌手屬性 | MusicBrainz 表 ＋ `base.duckdb` → `inputs/kg/`、`interim/kg_degree` |
| `kg04_find_paths.py` | 替每題每位候選找最多 3 條路徑（不讀 `answer_key`） | 考卷、聽歌紀錄、KG → `kg_paths_*.parquet` |
| `kg05_check_kg.py` | 檢查 KG 和路徑 | KG、路徑、validation 解答 → `kg_checks`、`kg_path_examples` |
| `kg06_tune_on_validation.py` | 在 validation 上調樞紐門檻 | 反覆呼叫 `kg04` → `kg_tuning_strict.json` |
| `fam01_build_probe_set.py` | 建 LLM 熟悉度題組和 MusicBrainz 標準答案 | validation 考卷與解答、MusicBrainz dump → `analysis/llm_familiarity/` |
| `famlib.py` | 名稱正規化、比對、解析國家和年份等小工具 | 給 `fam01`、`fam03` 用 |

## 5. 給寫方法的人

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

**呼叫 LLM**：

```python
from llm_client import ChatClient          # 在 scripts/ 底下
client = ChatClient("http://localhost:8000/v1", "meta-llama/Llama-3.1-8B-Instruct")
r = client.chat([{"role": "system", "content": "..."}, {"role": "user", "content": "..."}], max_tokens=800)
print(r["text"], r["usage"])
```

**預測檔格式**：每題一行。

```json
{"qid": "test-00001", "ranking": ["<MBID>", "...最多 10 個，最推薦的放第一"], "reasons": ["...", "..."]}
```

## 6. 資料夾與檔案

```
HW3/
├─ README.md、requirements.txt、.gitignore
├─ config/manifest.json          所有定義、凍結的數字、出題規則、KG 設定、熟悉度題組
├─ data/
│  ├─ inputs/                    ← 方法可以讀
│  │  ├─ users.parquet、user_history_2024/、artist_popularity_2024.parquet
│  │  ├─ questions_val.jsonl、questions_test.jsonl
│  │  ├─ kg/                        KG 本體
│  │  └─ kg_paths_val.parquet 等     每題每位候選的路徑
│  ├─ answer_key/                ← 方法不能讀
│  ├─ analysis/llm_familiarity/  ← 方法不能讀：熟悉度測試的題組、標準答案、模型回答
│  ├─ processed/                 方法自己從 inputs 產生的檔案（B3 的 wiki），方法可以讀
│  └─ interim/                   中間檔，只給檢查程式用
├─ scripts/                      所有程式
├─ reports/                      檢查與評分結果
├─ outputs/llm_runs/             LLM 方法每題的原始回答
└─ outputs/predictions/          各方法的預測檔
```

資料夾形式的資料（`user_history_2024/`、`user_artist_periods/`、`kg/edges_artist/` 等）都是同一張表拆成多個小檔，每個檔案都在 20 MB 以下。整個資料夾一起讀就好：`duckdb.read_parquet("data/inputs/kg/edges_artist/*.parquet")`，或 `pandas.read_parquet("data/inputs/kg/edges_artist")`。

產生順序：
- 主線：`01` → `02` → `kg01` → `03` → `04` → `05` → `b5` → `06`。
- KG：`download_ranges` → `kg02` → `kg03` → `kg06` → `kg04` → `kg05`。
- 熟悉度測試：`fam01` → `fam02` → `fam03`。

`01`、`02`、`kg01`、`kg02` 的產出很大，留在建置的機器上，不在 repo 裡。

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
| `responses_<tag>.jsonl` | LLM 的原始回答，一位歌手一行；重跑時已回答的會跳過 | 呼叫 LLM | `fam02` |
| `scored_<tag>.parquet` | 每位歌手的判定：`claim`（說認識）、`verified`（驗證為認識）、各項基本資料對不對。之後用來把評估結果切成「LLM 認識答案歌手／不認識」 | 回答對照 MusicBrainz | `fam03` |

### `data/interim/`
| 檔案 | 用途 | 由誰產生 |
|---|---|---|
| `kg_degree.parquet` | 每位歌手在 KG 上有幾條邊，給 `05` 的 KG-rich 公平性檢查用 | `kg03` |

### `reports/`
| 檔案 | 內容 | 由誰產生 |
|---|---|---|
| `question_checks.md` / `.json` | 考卷的五項正確性檢查和公平性檢查 | `05` |
| `question_stats.json` | 每個 split 的題數、各熱門度區間的題數 | `04` |
| `eval_<方法>_<split>.json` | 某個方法的 HR@10、NDCG@10、格式錯誤數 | `06` |
| `kg_checks.md` / `.json` | KG 覆蓋率、時間洩漏、路徑覆蓋率，以及 validation 上答案 vs 錯誤選項的比較 | `kg05` |
| `kg_path_examples.md` | 隨機 15 條路徑，給人看合不合理 | `kg05` |
| `kg_tuning_strict.json` | 樞紐門檻在 validation 上的調整結果 | `kg06` |
| `llm_familiarity_<tag>.md` / `.json` | 某個 LLM 認識冷門歌手的比例、和熱門／假名字的對照、答案 vs 錯誤選項、例子 | `fam03` |
| `diagnose_picks_<split>.md` | 各方法選的候選有幾成有路徑、位置偏好、依答案有無路徑切開的 HR@10 | `diagnose_picks` |
| `b4_tuning_val.md` / `.json` | B4 每組設定在 validation 上的 HR@10、NDCG@10，和選出的設定 | `b4_tune_on_validation` |
| `llm_run_<name>_<split>.json` | LLM 方法一次執行的 token 數、延遲、格式問題、設定 | `llm_rank` |
| `eval_subset_<name>_<split>[_vs_<other>].json` | 子集的 HR@10、NDCG@10，和另一個方法的 paired bootstrap 差距 | `eval_subset` |

### `outputs/predictions/`
| 檔案 | 內容 | 由誰產生 |
|---|---|---|
| `b5_mostpop_*.jsonl`、`random_*.jsonl` | 兩條基準線的預測，也可以當預測檔格式的範例 | `b5_mostpop_random.py` |
| `kg_only_*.jsonl` | 只用路徑分數排序的基準線 | `kg_only_rank.py` |
| `b4_*.jsonl` | B4 協同過濾的預測 | `b4_cf_rank.py` |
| `b1_*.jsonl`、`b2_*.jsonl`、`b3_*.jsonl`、`attrs_*.jsonl`、`main_*.jsonl` | LLM 方法的預測，附推薦理由 | `llm_rank.py` |

## 7. 出題、KG 與已知問題

完整規則在 `config/manifest.json`。

**出題**

- **時間切分**：history 是 2024 年，validation 是 2025 上半年，test 是 2025 下半年。2023 年的資料只用來確認答案真的是新歌手。
- **冷門**：2024 年在 5,000 人中有 3–22 位聽眾；23 位以上算熱門（約前 10%）。
- **答案**：該期間以主唱身分聽了 ≥ 5 次，而且之前不論以主唱或客串身分都沒聽過。每人每個 split 出一題。
  - 加上「客串也算聽過」是因為檢查發現：約 3% 的答案其實之前就以 feat. 的身分被聽過，比例是錯誤選項的 30 倍，等於一條捷徑。
- **99 個錯誤選項**：使用者在任何期間（主唱或客串）都沒聽過的冷門歌手，而且和答案的 2024 年聽眾數完全相同、播放次數落在同一個四分位。
  - 這是試了三種做法、用 MostPop 檢查後才定下來的。只對齊聽眾數範圍時，MostPop 會拿到 12.8%。

**KG**

- **四種關係**：
  - 團員類：member of band、subgroup、is person 等。
  - 合作類：collaboration、supporting musician、tribute。
  - 共同掛名：2024 年以前有人聽過兩人一起掛名的歌。
  - 廠牌：2025-07-01 以前在該廠牌發行過作品。
- **時間過濾**：主版本用**嚴格過濾**，日期要在 2025-07-01 以前，而且這筆資料在 MusicBrainz 上最後一次修改也要在那之前。只看日期的版本另外存成 `*_date`，給敏感度分析用。
- **排除**：Various Artists 這類特殊歌手、`[no label]` 這類特殊廠牌。中間節點不能是樞紐，也就是歌手鄰居超過 50 個、或廠牌旗下歌手超過 500 位的節點。這兩個門檻是在 validation 上調出來的。
- **validation 上的觀察**：答案有路徑的比例是錯誤選項的 2.3 倍（48.9% vs 21.6%）。依路徑種類看：1 跳直連 9.8 倍、團員類 7.1 倍、共同掛名 3.5 倍、廠牌 1.9 倍。

**已知問題**

1. **廠牌路徑的雜訊（先擱置）**：廠牌路徑佔了全部路徑的七成，但有些廠牌是經銷商、重發版或電台錄音廠牌（例如 BBC Transcription Services），連起來的歌手風格未必相近。可能的改法：只算每張專輯「最早那次發行」的廠牌，並排除經銷、重發類型的廠牌，再用 validation 驗證有沒有變好。
2. **用歌手很多的使用者**：喜歡的歌手很多的人，大部分候選都找得到路徑（例如喜歡 573 位的人，100 位候選中 53 位有路徑），路徑的鑑別力會下降。分析時要依「喜歡的歌手數」切開來看。
3. **沒有日期的關係**：MusicBrainz 只有約 21% 的歌手關係有開始日期，其餘只能靠「最後修改時間」過濾，要寫進 limitations。

## 8. 從頭重現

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

資料來源：[ListenBrainz](https://listenbrainz.org) 的聽歌紀錄 dump、[MusicBrainz](https://musicbrainz.org) 的資料庫與 JSON dump。

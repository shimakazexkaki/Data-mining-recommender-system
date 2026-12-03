# HW3：推薦沒聽過的冷門歌手（ListenBrainz + MusicBrainz KG + LLM）

根據使用者 2024 年的聽歌紀錄，從 100 位冷門候選中選出 10 位他沒聽過、之後真的會去聽的歌手。比較「把 MusicBrainz 歌手關係 KG 交給 LLM」和其他資料處理方式，在 LLM 不熟的冷門歌手上效果差多少。

> 資料、考卷、KG 都已經建好並凍結在 `data/`，**不需要重跑**。接手的人從下面「現在要做的事」開始。

## 1. 先讀這段

### 現在要做的事

LLM 熟悉度測試、B1–B4、主方法都已經在 validation 的前 1,000 題上跑過，實驗內容、結果和結論在**第 3 節**（2026-12-03 更新）。「只給 KG 前 30 名」和它的結構化 CoT 版本也跑完了，都沒有贏過 KG-only（3.1 實驗 7）。接下來是：組內確認主方法版本 → 跑完整 validation → test 跑一次 → 推薦理由幻覺率人工檢查 → 切片分析 → 寫報告。指令在 3.5 節。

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

| `--method` | 候選附上的資訊 | prompt 長度（val 前 1,000 題實測平均） |
|---|---|---|
| `b1` | 只有名字 | 1,075 tokens |
| `b2` | 名字＋MusicBrainz genres | 1,445 |
| `b3` | 名字＋LLM 寫的歌手簡介，每段截到 `--wiki-words 23` 個字（要先跑 `b3_build_wiki.py`） | 4,245 |
| `attrs` | 名字＋類型、地區、出道年、genres、主要廠牌。也就是主方法拿掉路徑，給 ablation 用 | 3,032 |
| `main` | `attrs` 的內容＋最多 3 條 KG 路徑 | 4,081（最長 6,906） |
| `main --hint --order kg` | 同上，再加路徑使用說明、候選依 KG 分數排序。**暫定的最終主方法**（3.1 實驗 6） | 4,179 |
| `main --hint --order kg --shortlist 30` | 同上，但只列出 KG-only 的前 30 名，不是全部 100 位。只拿來和 KG-only 比，見下面的選項說明；結果見 3.1 實驗 7（HR@10 0.294） | 2,351（實測） |
| `main --hint --order kg --shortlist 30 --cot` | 同上，再加結構化 CoT：先列出每位有路徑的候選、最強的是哪種路徑，再排名；結果見 3.1 實驗 7（HR@10 0.306） | 2,502（實測）；回答平均 985 tokens，6.2% 超過 2,000 上限被截斷 |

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
python scripts/llm_rank.py --method main  --split val --limit 1000 --hint --order kg $B   # -> main_hint_kgorder
python scripts/llm_rank.py --method main  --split val --limit 1000 --hint --order kg --shortlist 30 $B   # -> main_hint_kgorder_top30
python scripts/llm_rank.py --method main  --split val --limit 1000 --hint --order kg --shortlist 30 --cot $B   # -> main_hint_kgorder_top30_cot

# B3：先替這 1,000 題的候選生簡介（約 5.6 萬位歌手），再推薦。--wiki-words 23 是對齊主方法長度選出來的
python scripts/b3_build_wiki.py --splits val --limit 1000 $B
python scripts/llm_rank.py --method b3 --split val --limit 1000 --wiki-words 23 $B

# 2. 評分子集；--compare 對同一批題目做 paired bootstrap，看差距是不是顯著
python scripts/eval_subset.py . val outputs/predictions/main_val.jsonl main
python scripts/kg_only_rank.py --split val --limit 1000 --name kg_only1000
python scripts/eval_subset.py . val outputs/predictions/main_val.jsonl main --compare outputs/predictions/kg_only1000_val.jsonl
```

- 用 Ollama 的話，`B` 換成 `--base-url http://localhost:11434/v1 --model llama3.1:8b-instruct-fp16`，預設一次只送一題，會慢很多。
- **中斷了就再執行同一行**：已經回答、而且 prompt 沒變的題目會跳過。之後拿掉 `--limit` 跑完整 validation，前面那 1,000 題也會直接沿用。
- 改了 prompt 或參數、又想保留舊結果比較，請加 `--name <新名字>`。不加的話新舊回答會寫進同一個檔案，預測檔只會用目前 prompt 的回答。
- **主方法的四個選項**（只對 `--method main` 有效，預設都關閉）：
  - `--hint`：在 prompt 加一段「怎麼用路徑」的說明：有路徑的候選比較可能是答案；1 跳、團員、合作的路徑比廠牌路徑強；多條路徑比一條強。
  - `--order kg`：候選依 KG 路徑分數排序（和 `kg_only_rank.py` 同一個分數），最強的放最前面，沒有路徑的照原本的隨機順序排在後面。
  - `--shortlist N`：只列出 N 位候選，不是全部 100 位。這 N 位就是 KG-only 的前 N 名：同一個分數，同分時也和 `kg_only_rank.py` 一樣用 md5(候選 || qid) 排。沒列出的候選不會被推薦。
    - 加 `--order kg` 時，照 KG-only 的順序列出，所以 C001–C010 剛好是 KG-only 的前 10 名，LLM 照抄就會拿到和 KG-only 一樣的分數。不加的話，照題目原本的隨機順序列出。
    - **這個版本只拿來和 KG-only 比**：同一批候選，看 LLM 重新挑過之後有沒有比 KG 分數準。它看到的候選比 B1–B3 少，不能直接和它們比，±500 tokens 的長度規則也不適用。
    - 上限：validation 前 1,000 題裡，答案落在 KG-only 前 30 名的比例是 0.547（前 20 名 0.469；前 10 名就是 KG-only 的 0.360）。LLM 每題都挑對才會到 0.547。
  - `--cot`：結構化 chain of thought。回答要先寫 `"evidence"`：從上到下看過整份清單，每位有路徑的候選寫一筆，標出它最強的路徑是哪一種（`1 step`、`via artist`、`via label`）、連到哪位歌手；接著才寫 `"ranking"`。
    - 為什麼這樣設計：之前的診斷發現，LLM 看得懂路徑（理由 97% 都對得上自己的路徑），但不分輕重，最強的 1 跳候選有將近 6 成沒挑。逼它一位一位寫下證據，是要它看完整份清單、先把證據分類再挑。
    - 我們用 JSON 模式，回答從第一個字就是 JSON，所以「思考」放在排在 `ranking` 前面的 JSON 欄位裡。
    - 只用 `ranking` 評分。`evidence` 存在 `outputs/llm_runs/<name>_<split>.jsonl` 的 `evidence` 欄位，可以拿來檢查它分類得對不對。JSON 讀不懂時，只從 `"ranking"` 之後的文字找 C### 編號，不會誤拿 evidence 裡的編號。
    - 回答比較長，`--max-tokens` 預設改成 2,000（其他情況仍是 700）。報告多一欄 `cot_evidence_unreadable`，是讀不到 evidence 的題數。
  - 不加 `--name` 時，輸出名稱會自動變成 `main_hint`、`main_kgorder` 或 `main_hint_kgorder`；加了 `--shortlist 30` 會再接上 `_top30`，加了 `--cot` 會再接上 `_cot`，例如 `main_hint_kgorder_top30_cot`。都不會蓋掉原本的檔案。
- **診斷**：`python scripts/diagnose_picks.py . val b1 b2 b3 attrs main kg_only1000 b4_1000` 會列出每個方法選的 10 位裡有幾成有 KG 路徑、有沒有偏好排在前面的候選（只看前 10 位，看不出偏好後段，見 3.1 實驗 5 的更正），以及「答案有路徑／沒有路徑」兩種題目各自的 HR@10。
- 模型沒選滿 10 個，或給了不存在、重複的 ID 時，用該題剩下的候選依顯示順序補滿；補了幾格記在報告的 `filled_slots`。
- **prompt 長度的公平性（±500 tokens）**：真正的 token 數看 `reports/llm_run_<name>_<split>.json` 的 `prompt_tokens`（伺服器回報的）。B3 用 `--wiki-words`（每段簡介留幾個字，預設 30）調到和主方法的平均差 500 以內，**已選定 23**（3.1 的 prompt 長度表）。B1、B2、`attrs` 本來就比較短，因為它們手上只有名字或 genres，這是方法本身的差別，報告裡要寫明。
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
- **比 KG-only（0.358）高很多**：每位候選 2024 年都有 3–22 位聽眾，所以「和他口味像的人聽過誰」是很強的訊號。在 validation 上把 KG 路徑分數加到 B4 上，HR@10 只從 0.716 到 0.719。寫報告時要面對這一點，見 3.2 節。
- 要和 LLM 方法在同一批題目上比較：`python scripts/b4_cf_rank.py --split val --limit 1000 --name b4_1000`，再用 `eval_subset.py --compare`。

## 3. 進度與實驗結果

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
| LLM 熟悉度測試 | Llama 能「驗證為認識」的冷門歌手只有 9.0%（熱門 57.0%）；答案和錯誤選項的認識程度沒有顯著差別（3.1 實驗 1） | `fam01`–`fam03` |
| B4：協同過濾 | item-item 共同收聽，設定在完整 validation 上選：HR@10 0.716、NDCG@10 0.480（3.1 實驗 2） | `b4_cf_rank`、`b4_tune_on_validation` |
| B1–B3、attrs、主方法 | **只跑了 validation 前 1,000 題。** 主方法顯著勝過其他 LLM 方法，但輸給 KG-only 和 B4（3.1 實驗 3–6） | `llm_rank`、`b3_build_wiki` |
| 主方法 prompt 改版 | `--hint --order kg` 最好：HR@10 0.252、NDCG@10 0.170，仍顯著輸給 KG-only（3.1 實驗 6） | `llm_rank` |
| 只給 LLM KG 的前 30 名 | `--shortlist 30`：HR@10 0.294，比 0.252 好，但仍顯著輸給 KG-only 的 0.360（3.1 實驗 7） | `llm_rank` |
| 前 30 名＋結構化 CoT | `--shortlist 30 --cot`：HR@10 0.306，比沒有 CoT 多 0.012（不顯著），仍顯著輸給 KG-only（3.1 實驗 7） | `llm_rank` |

### 3.1 實驗紀錄（2026-12-02～03）

- 全部在 **validation** 上做，test 完全沒碰。
- LLM 方法都只跑了 **validation 前 1,000 題**（`--limit 1000`，每個方法、每個基準線都是同一批題目）。
- 模型與解碼設定見第 1 節（Llama-3.1-8B-Instruct、BF16、vLLM、temperature 0）。
- 每個數字在 `reports/` 都有對應的檔案，括號裡寫的就是檔名。

**實驗 1：LLM 熟悉度測試**（`reports/llm_familiarity_llama3.1-8b-vllm.md`）

目的：確認「LLM 不認識冷門歌手」這個前提。749 個名字只給名字，請 Llama 說出類型、國家、作品、相關歌手，再對照 MusicBrainz 驗證。說得出至少一個真的作品名或真的相關歌手，才算「驗證為認識」。

| 組別 | 題數 | 說認識 | 驗證為認識 |
|---|---|---|---|
| 冷門候選 | 599 | 59.8% | **9.0%**（95% CI 7.0–11.6%） |
| 熱門 | 100 | 83.0% | 57.0% |
| 假名字 | 50 | 12.0% | 0% |

- 冷門歌手「說認識」的回答中，84.9% 查不到佐證：說不出可查證的細節，或是編造。
- 越熱門越認識：冷門裡 3–5 位聽眾的只有 3.7%，15–22 位的 12.8%。
- 同一題的答案 vs 錯誤選項：驗證為認識 10.0% vs 8.5%，差 +1.5 個百分點，95% CI −3.2 到 +6.2，不顯著。所以 B1 沒辦法靠「認不認識」猜到答案。

**實驗 2：B4 調參**（`reports/b4_tuning_val.md`）

在完整 validation（3,743 題）上試了 62 組設定：item-kNN 50 組、user-kNN 12 組。

- 最好的是 item-kNN、binary、α 1.5、β 2.0：HR@10 0.716、NDCG@10 0.480。這個分數是拿來調參的，會稍微偏高。
- user-kNN 最好只有 0.625（用全部使用者）。
- 把 KG 路徑分數加到 B4 上，HR@10 只從 0.716 到 0.719。
- 依喜歡的歌手數把使用者分成三組，B4 在每一組都遠勝 KG-only（0.69–0.75 vs 0.33–0.39）。

**實驗 3：五個 LLM 方法 vs 基準線**（`reports/eval_subset_*_val.json`）

| 方法 | 候選附上的資訊 | HR@10 | NDCG@10 |
|---|---|---|---|
| Random（完整 val） | — | 0.103 | 0.046 |
| MostPop（完整 val） | — | 0.110 | 0.051 |
| B3 | LLM 寫的簡介（23 字） | 0.116 | 0.059 |
| B1 | 只有名字 | 0.132 | 0.067 |
| attrs | 類型、地區、年份、genres、廠牌 | 0.151 | 0.075 |
| B2 | genres | 0.174 | 0.094 |
| 主方法 `main` | attrs＋KG 路徑 | 0.214 | 0.119 |
| 主方法 `main_hint_kgorder` | 同上＋路徑說明＋依 KG 分數排序 | **0.252** | **0.170** |
| `main_hint_kgorder_top30` | 同上，但只列出 KG-only 的前 30 名（不能和 B1–B3 比，見實驗 7） | 0.294 | 0.189 |
| `main_hint_kgorder_top30_cot` | 同上，再加結構化 CoT（見實驗 7） | 0.306 | 0.204 |
| KG-only（不用 LLM） | 路徑分數加總排序 | 0.360 | 0.234 |
| B4（不用 LLM） | 協同過濾 | 0.721 | 0.482 |

1,000 題的 HR@10 95% 信賴區間約 ±0.02–0.03，所以方法之間要用下一個實驗的配對比較判斷。

**實驗 4：配對比較**（`reports/eval_subset_*_vs_*.json`）

做法是 paired bootstrap：同一批 1,000 題，重抽 2,000 次。信賴區間不包含 0，就代表差距不太可能是運氣。最後一欄是「這邊猜中、對方沒中」和「對方猜中、這邊沒中」的題數。

| 比較 | HR@10 差 | 95% CI | NDCG@10 差 | 這邊中／對方中 |
|---|---|---|---|---|
| main vs B1 | +0.082 | [0.053, 0.114] | +0.053 | 161／79 |
| main vs B2 | +0.040 | [0.011, 0.071] | +0.026 | 147／107 |
| main vs B3 | +0.098 | [0.071, 0.129] | +0.061 | 169／71 |
| main vs attrs（路徑的 ablation） | +0.063 | [0.034, 0.094] | +0.045 | 152／89 |
| B2 vs B1 | +0.042 | [0.015, 0.072] | +0.027 | 129／87 |
| B3 vs B1 | −0.016 | [−0.042, 0.011] | −0.008 | 85／101 |
| attrs vs B2 | −0.023 | [−0.049, 0.003] | −0.019（CI [−0.033, −0.005]） | 84／107 |
| main vs KG-only | −0.146 | [−0.179, −0.113] | −0.114 | 75／221 |
| main_hint_kgorder vs KG-only | −0.108 | [−0.138, −0.080] | −0.063 | 59／167 |
| main_hint_kgorder_top30 vs KG-only | −0.066 | [−0.093, −0.040] | −0.045 | 63／129 |
| main_hint_kgorder_top30_cot vs KG-only | −0.054 | [−0.078, −0.030] | −0.030 | 49／103 |
| main_hint_kgorder_top30_cot vs top30（CoT 的效果） | +0.012 | [−0.010, 0.035] | +0.015（CI [0.001, 0.029]） | 73／61 |
| main vs B4 | −0.507 | [−0.542, −0.470] | −0.362 | 47／554 |

**實驗 5：主方法為什麼輸給 KG-only**（`reports/diagnose_picks_val.md`）

| 版本 | HR@10 | 選的 10 位裡有路徑的比例 | 答案有路徑的題（496 題） | 答案沒路徑的題（504 題） |
|---|---|---|---|---|
| B1（對照） | 0.132 | 26% | 0.167 | 0.097 |
| main | 0.214 | 54% | 0.363 | 0.067 |
| main_hint | 0.219 | 59% | 0.393 | 0.048 |
| main_kgorder | 0.248 | 69% | 0.454 | 0.046 |
| main_hint_kgorder | 0.252 | 74% | 0.472 | 0.036 |
| main_hint_kgorder_top30 | 0.294 | 89% | 0.579 | 0.014 |
| main_hint_kgorder_top30_cot | 0.306 | 89% | 0.593 | 0.024 |
| KG-only | 0.360 | 92% | 0.714 | 0.012 |

- **原版主方法有將近一半的名額給了沒有路徑的候選。** 答案有路徑的題目它只猜中 0.363，KG-only 是 0.714，差距主要在這裡。
- **【更正】有明顯的位置偏好：模型偏好清單的後段。** 這裡原本寫「沒有位置偏好」，是錯的。當時只看了選中的候選落在前 10 位的比例（8%），沒有看整份清單。候選順序本來就是隨機打亂的，看完整份清單後：
  - 原版主方法選的 10 位裡，有 66% 來自最後 40 位（平均分布應該是 40%）。
  - 答案剛好排在最後 20 位時，主方法 HR@10 是 0.375，和 KG-only 差不多；排在前 60 位時只有 0.11–0.18。KG-only 在每個位置都約 0.36。
  - B1–B3、attrs 也有輕微的同樣傾向：選的人有 47–52% 來自最後 40 位。
  - `--order kg` 把最強的候選放在最前面，正好是模型最少看的區段。最終版選的人只有 42% 來自 C001–C010，KG-only 是 100%。
  - 這些數字是用 repo 裡 1,000 題的預測檔，依答案和選中候選在題目原始順序中的位置算出來的。
- **LLM 換掉 KG 的前 10 名，大多換錯。** 和 KG-only 的前 10 名比：

| 版本 | 每題換掉幾位 | 換進來的猜中 | 換出去的錯失 | 淨 |
|---|---|---|---|---|
| main | 7.0 | 75 題 | 221 題 | −146 |
| main_hint_kgorder | 5.8 | 59 題 | 167 題 | −108 |
| main_hint_kgorder_top30 | 4.9 | 63 題 | 129 題 | −66 |
| main_hint_kgorder_top30_cot | 4.1 | 49 題 | 103 題 | −54 |

  就算候選已經照 KG 分數排好、也告訴模型排序的意思，它每題還是換掉約 6 位，換錯的比換對的多將近 3 倍。

- 連只有名字的 B1，也是答案有路徑時比較容易猜中。有路徑的歌手可能和使用者聽的圈子比較近。

**實驗 6：主方法的 prompt 改版**（同一批 1,000 題，`reports/llm_run_main*_val.json`）

| 版本 | 改了什麼 | HR@10 | NDCG@10 |
|---|---|---|---|
| `main` | 原版：候選照題目的隨機順序 | 0.214 | 0.119 |
| `main_hint` | `--hint`：加一段怎麼用路徑的說明 | 0.219 | 0.128 |
| `main_kgorder` | `--order kg`：候選依 KG 分數排序，並說明排序的意思 | 0.248 | 0.170 |
| `main_hint_kgorder` | 兩個都加 | **0.252** | **0.170** |

- 說明本身幾乎沒用，排序有用。
- 暫定最終主方法是 `main_hint_kgorder`。報告要寫出這個調整過程；其他三版留著當 ablation，只需要 1,000 題的結果。

**實驗 7：只給 LLM KG 的前 30 名，以及結構化 CoT**（同一批 1,000 題；`reports/llm_run_main_hint_kgorder_top30*_val.json`、`reports/eval_subset_main_hint_kgorder_top30*_val*.json`）

- **目的**：實驗 5、6 顯示，LLM 會推翻 KG 的排序，而且 100 位候選的清單很長。這裡試兩件事：
  - **`--shortlist 30`**：只列出 KG-only 的前 30 名，照 KG 分數排好。C001–C010 就是 KG-only 的前 10 名，1,000 題都確認過一致。prompt 約短一半。
  - **`--cot`**：在同樣的 30 位上，再加結構化 chain of thought（組員設計，見 2.4 節）。先寫 `evidence`：每位有路徑的候選，標出最強的路徑種類和連到誰。再寫 `ranking`。
- **參考值**：
  - 照抄前 10 位：0.360，就是 KG-only。
  - 上限：0.547，也就是答案落在 KG 前 30 名的比例。
  - 在 30 位裡隨便挑 10 位：約 0.182（0.547 × 10／30）。

| 版本 | HR@10 | NDCG@10 | 選的 10 位裡有路徑 | 答案有路徑的題 | 答案沒路徑的題 | 選的人來自 C001–010／011–020／021–030 |
|---|---|---|---|---|---|---|
| main_hint_kgorder（100 位） | 0.252 | 0.170 | 74% | 0.472 | 0.036 | — |
| main_hint_kgorder_top30 | 0.294 | 0.189 | 89% | 0.579 | 0.014 | 51%／33%／16% |
| main_hint_kgorder_top30_cot | 0.306 | 0.204 | 89% | 0.593 | 0.024 | 59%／30%／11% |
| KG-only | 0.360 | 0.234 | 92% | 0.714 | 0.012 | 100%／0%／0% |

| 配對比較 | HR@10 差 | 95% CI | NDCG@10 差 | 95% CI | 這邊中／對方中 |
|---|---|---|---|---|---|
| top30 vs KG-only | −0.066 | [−0.093, −0.040] | −0.045 | [−0.063, −0.029] | 63／129 |
| top30_cot vs KG-only | −0.054 | [−0.078, −0.030] | −0.030 | [−0.044, −0.017] | 49／103 |
| top30_cot vs top30（CoT 的效果） | +0.012 | [−0.010, 0.035] | +0.015 | [0.001, 0.029] | 73／61 |

- **CoT 回答的截斷**：
  - 回答平均 985 tokens，沒有 CoT 時是 279。
  - 62 題（6.2%）寫到 2,000 tokens 的上限被截斷，大多還停在 `evidence`。
  - 被截斷的題，程式會用 KG 排序補滿：37 題 10 格全部補、13 題部分補。結果有 38 題的推薦和 KG-only 完全相同。
  - 所以要把被截斷的題分開算，確認 CoT 的進步不是補位撐出來的：

| | 題數 | CoT HR@10 | top30 HR@10 | KG-only HR@10 | CoT NDCG@10 | top30 NDCG@10 | KG-only NDCG@10 |
|---|---|---|---|---|---|---|---|
| 沒被截斷 | 938 | 0.305 | 0.293 | 0.362 | 0.200 | 0.185 | 0.232 |
| 被截斷 | 62 | 0.323 | 0.306 | 0.323 | 0.256 | 0.244 | 0.261 |

  排除被截斷的題，CoT 還是比 top30 多 0.012，所以這個小幅進步不是補位造成的。截斷分析和「選的人來自哪幾位」的數字，是用預測檔和記錄檔直接算的，沒有對應的報告檔。

- **解讀**：
  - 縮短名單有幫助：0.252 → 0.294。
  - CoT 在這之上再多 0.012。HR@10 不顯著；NDCG@10 勉強顯著，區間下限只有 0.001。只能說「可能有小幅幫助」。
  - CoT 讓模型更常照 KG 的前 10 名挑：51% → 59%。每題換掉 KG 前 10 名的人數，從 4.9 位降到 4.1 位。但換的時候，換錯的仍約是換對的兩倍（103 題 vs 49 題）。
  - 兩個版本都比「在 30 位裡隨便挑」（0.182）好很多。代表 LLM 有在用資訊，只是判斷不如路徑分數。
  - CoT 的代價：回答長了 3.5 倍，平均延遲從 11.5 秒變成 17.7 秒，還有 6.2% 被截斷。
- **決定**：照 3.5 節的規則，「都沒有贏過 KG-only」→ 主方法維持 `main_hint_kgorder`。
  - 這兩個版本只當補充實驗：看到的候選比 B1–B3 少，prompt 也短了約 1,700–1,800 tokens，不能和 B1–B3 比，±500 tokens 的規則也不適用。
  - 它們不用跑完整 validation 和 test。

**prompt 長度與執行狀況**（`reports/llm_run_*_val.json`，伺服器回報的 token 數）

| name | 平均 prompt tokens | 平均回答 tokens | JSON 讀不懂 | 沒選滿 10 個的題數／補的格數 | 平均延遲（16 題同時送） |
|---|---|---|---|---|---|
| b1 | 1,075 | 287 | 3 | 9／25 | 7.8 秒 |
| b2 | 1,445 | 267 | 3 | 15／35 | 8.8 秒 |
| b3 | 4,245 | 298 | 3 | 15／45 | 23.0 秒 |
| attrs | 3,032 | 264 | 2 | 19／59 | 14.4 秒 |
| main | 4,081 | 275 | 6 | 87／242 | 20.2 秒 |
| main_hint | 4,155 | 267 | 7 | 113／340 | 20.3 秒 |
| main_kgorder | 4,105 | 273 | 3 | 14／32 | 20.8 秒 |
| main_hint_kgorder | 4,179 | 265 | 13 | 13／27 | 19.7 秒 |
| main_hint_kgorder_top30 | 2,351 | 279 | 4 | 21／44 | 11.5 秒 |
| main_hint_kgorder_top30_cot | 2,502 | 985 | 63 | 119／583 | 17.7 秒 |

- **±500 tokens 公平性**：B3（4,245）和主方法 `main_hint_kgorder`（4,179）只差 66。B3 的 `--wiki-words 23` 是用 vLLM 的精確 token 數試 21／23／25 字後選出來的。
- B1、B2、attrs 本來就比較短，因為它們手上只有名字、genres 或屬性。這是方法本身的差別，報告裡要寫明。
- **JSON 讀不懂的回答，幾乎都是超過上限被截斷的。** 沒有 CoT 的版本上限是 700 tokens，最多 1.3%。CoT 版的上限是 2,000，有 6.2% 被截斷，見實驗 7。
- **prompt 長度已經用 Llama 的 tokenizer 核對過**（`scripts/check_tokens.py`）：val-00533 的 B1 prompt，自己算是 1,086 tokens，和伺服器回報的一樣。這個數字包含 Llama 3.1 自動加的對話格式，例如系統訊息開頭的 `Cutting Knowledge Date: December 2023`、`Today Date: 26 Jul 2024` 兩行，那不是我們寫的。
- **原版 `main` 和 `main_hint` 有 9–11% 的題目沒選滿 10 個有效的 ID。** 程式用剩下的候選照顯示順序補滿，等於隨機補了 2.4–3.4% 的格子。依 KG 排序之後降到約 1.4%。
- B3 的簡介：1,000 題的 56,441 位候選中，56,435 位有簡介；沒有的 6 位在 prompt 裡只顯示名字。

### 3.2 目前的結論（寫報告用）

1. **Llama-3.1-8B 幾乎不認識冷門歌手。** 驗證為認識只有 9%，只給名字（B1）或 LLM 自己寫的簡介（B3）都只比亂猜好一點；B3 甚至沒有比 B1 好。
2. **在 LLM 方法之間，把 KG 路徑交給 LLM 是最好的資料處理方式。** 主方法顯著勝過 B1、B2、B3、attrs；拿掉路徑（attrs）會顯著變差（−0.063）。
3. **但 8B 的 LLM 用路徑的效果，不如直接加總路徑分數。** 它太少選有路徑的候選，而且常推翻 KG 的排序。說明怎麼用、幫它排好序都有幫助，最好的版本仍顯著輸給 KG-only（0.252 vs 0.360）。就算只讓它在 KG 的前 30 名裡重新挑（0.294），再加上結構化 CoT（0.306），也都顯著輸給 KG-only。原因之一是**位置偏好**：在 100 位候選的清單裡，模型主要從後段挑人（3.1 實驗 5 的更正）。
4. **有其他使用者的聽歌紀錄時，協同過濾（B4）遠勝所有方法**，KG 加到 B4 上幾乎沒有幫助。主方法的價值要放在兩點：不需要其他使用者的紀錄，以及能給推薦理由（幻覺率還沒檢查）。
5. **genres 有幫助**（B2 顯著勝過 B1）。多給類型、地區、廠牌（attrs）並沒有比只給 genres 好：HR@10 的差距不顯著，NDCG@10 顯著較差。小模型可能被不相關的欄位干擾。

### 3.3 組員要知道的事

- **目前所有 LLM 結果都只是 validation 前 1,000 題。** 還沒有完整 validation，也還沒有 test；報告的主表要等這兩個跑完。
- **B3 一律用 `--wiki-words 23`。** 這是為了讓 B3 和主方法的 prompt 長度對齊選出來的，換了就要重新對齊。
- **最終主方法暫定 `--hint --order kg`**，輸出名稱是 `main_hint_kgorder`，請組內確認。原版 `main` 要跑完整 validation 和 test，因為 `attrs` vs `main` 是路徑的 ablation；`main_hint`、`main_kgorder` 只需要 1,000 題的結果。
- **B3 的簡介檔不在 git 裡**（`data/processed/wiki_*.jsonl`，太大，在 GPU server 上）。在別台機器跑 B3，要先重跑 `b3_build_wiki.py`，1,000 題約 5.6 萬段。
- **不要拿 test 調任何東西。** test 等所有設定定案後一次跑完。
- **方法的程式只讀 `data/inputs/` 和 `data/processed/`**：`llm_rank`、`b3_build_wiki`、`b4_cf_rank`、`kg_only_rank`、`rank_data`。
- **會讀解答的只有評分和分析程式**：`06_evaluate`、`eval_subset`、`diagnose_picks`、`b4_tune_on_validation`（只讀 val 的解答）。
- **做新版本時一定加 `--name`**（`--hint`／`--order` 會自動改名），否則會蓋掉舊的預測檔。
- **同一個 `--name` 不要同時在兩台機器上跑。** dhlab4、dhlab6 的家目錄是同一個 NAS，兩邊同時寫同一個記錄檔可能互相蓋掉。
  - `main_hint_kgorder_top30_cot_val.jsonl` 的第 807、810 行就壞掉了：一行全是 `\x00`，一行寫到一半。原因可能是兩邊同時寫，或寫入時被中斷。
  - `llm_rank.py` 會略過讀不懂的行。缺的題用同一行指令再跑一次就會補上，預測和評分不受影響。
  - 自己寫程式讀 `outputs/llm_runs/*.jsonl` 時，也要用 try／except 略過讀不懂的行。
- **`--cot` 的回答被截斷時，會用 KG 排序補滿**，那題就等於 KG-only 的答案。看 CoT 的結果時，要一起看報告的 `cut_off_by_max_tokens` 和 `filled_slots`（實驗 7 有分開算）。
- **`B="--base-url ..."` 這個變數只在設定它的終端機有效。** 換 tmux 視窗或換機器都要重設。`localhost:8000` 指的是現在這台機器，vLLM 要開在同一台；`Connection refused` 就是這台沒有 vLLM。
- **`run-llm` 分支兩邊都會 push**：Windows 改程式、GPU server 推結果。push 前先 `git pull`。
- **在 tmux 裡 `git push` 會失敗**，因為 VS Code 的登入連線已經過期。在 VS Code 新開的終端機 push，或用 Personal Access Token。不要用 `credential.helper store`，token 會用明文存在 NAS 上的家目錄。

### 3.4 還沒做

| 項目 | 說明 |
|---|---|
| 完整 validation | B1、B2、B3、attrs、main、main_hint_kgorder 六個 LLM 方法，以及 KG-only。B3 要先補寫約 3.7 萬段簡介（val 共 93,278 位候選） |
| test（只跑一次） | 上面七個方法加上 B4；MostPop、Random 已經有了 |
| 推薦理由幻覺率 | 每個 LLM 方法人工檢查 50 條理由，對照 MusicBrainz 看說的事實對不對。理由在 `outputs/llm_runs/<name>_<split>.jsonl` 的 `reasons` |
| 切片分析 | 依答案有無 KG 路徑（`diagnose_picks.py` 已經有）、依喜歡的歌手數、依 LLM 認不認識答案歌手（`fam01` 要擴充到全部 val 答案） |
| 廠牌路徑去雜訊 | 先擱置，見第 7 節 |

### 3.5 接下來要做（依順序）

1. **組內確認主方法版本和報告主軸**（3.2 節）。
2. **（已完成）先跑 KG 前 30 名的版本和它的結構化 CoT 版本（各 1,000 題），再決定主方法。** 結果是「都沒有贏過 KG-only」（3.1 實驗 7），照原計畫進行，主方法維持 `main_hint_kgorder`。以下留著當紀錄。
   ```bash
   B="--base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct"
   python scripts/llm_rank.py --method main --split val --limit 1000 --hint --order kg --shortlist 30 $B
   python scripts/llm_rank.py --method main --split val --limit 1000 --hint --order kg --shortlist 30 --cot $B
   python scripts/eval_subset.py . val outputs/predictions/main_hint_kgorder_top30_val.jsonl main_hint_kgorder_top30 \
       --compare outputs/predictions/kg_only1000_val.jsonl
   python scripts/eval_subset.py . val outputs/predictions/main_hint_kgorder_top30_cot_val.jsonl main_hint_kgorder_top30_cot \
       --compare outputs/predictions/main_hint_kgorder_top30_val.jsonl
   ```
   - 第一個比較：縮短名單之後，LLM 有沒有贏過 KG-only（0.360，看 `--compare` 的 95% 區間）。第二個比較：同樣的名單，加上 CoT 有沒有比較好。
   - 有任何版本顯著贏過 KG-only：代表 LLM 在 KG 之上有加分，下面第 3、4 步也要多跑那個版本。
   - 都沒有贏：照原計畫進行，報告裡寫成「縮短候選名單、加上 CoT 都沒有幫助」，並附上 CoT 的 `evidence` 分析。
   - 參考上限：同樣的資訊交給公式，KG 路徑加上 genres 在這 1,000 題上是 0.384；前 30 名名單裡有答案的比例是 0.547。
3. **跑完整 validation。** 已經跑過的 1,000 題會沿用，每個 LLM 方法約再跑 40–60 分鐘。
   ```bash
   B="--base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct"
   python scripts/b3_build_wiki.py --splits val $B
   for m in b1 b2 attrs main; do python scripts/llm_rank.py --method $m --split val $B; done
   python scripts/llm_rank.py --method main --split val --hint --order kg $B
   python scripts/llm_rank.py --method b3 --split val --wiki-words 23 $B
   python scripts/kg_only_rank.py --split val
   for m in b1 b2 b3 attrs main main_hint_kgorder b4 kg_only; do python scripts/06_evaluate.py . val outputs/predictions/${m}_val.jsonl $m; done
   ```
4. **test 只跑一次**，所有設定都不再改之後：
   ```bash
   python scripts/b3_build_wiki.py --splits test $B
   for m in b1 b2 attrs main; do python scripts/llm_rank.py --method $m --split test $B; done
   python scripts/llm_rank.py --method main --split test --hint --order kg $B
   python scripts/llm_rank.py --method b3 --split test --wiki-words 23 $B
   python scripts/b4_cf_rank.py --split test
   python scripts/kg_only_rank.py --split test
   for m in b1 b2 b3 attrs main main_hint_kgorder b4 kg_only; do python scripts/06_evaluate.py . test outputs/predictions/${m}_test.jsonl $m; done
   ```
5. **推薦理由幻覺率**：人工檢查，每個 LLM 方法 50 條。
6. **切片分析。**
7. **報告和簡報。**
   - **報告**：12/14（一）23:59 截止，ACL 格式，最多 6 頁。第一頁標題下方一定要放 GitHub 連結，沒放報告 0 分。
   - **檔名**：`HW3_<TeamID>_report.pdf`、`HW3_<TeamID>_presentation.pptx`（或 `.pdf`）、`HW3_<TeamID>.zip`。檔名錯了扣 5 分。
   - **簡報**：12/15（二），8 分鐘。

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
| `check_tokens.py` | 用 Llama 的 tokenizer 重組 val-00533 的 B1 prompt，印出模型實際讀到的文字，並核對 token 數和伺服器回報的一樣。要在有 `transformers` 和 `HF_TOKEN` 的 server 上跑 | → 印在畫面上 |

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
| `kg_only*.jsonl` | 只用路徑分數排序的基準線（`kg_only1000_val.jsonl` 是 val 前 1,000 題） | `kg_only_rank.py` |
| `b4*.jsonl` | B4 協同過濾的預測（`b4_1000_val.jsonl` 是 val 前 1,000 題） | `b4_cf_rank.py` |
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

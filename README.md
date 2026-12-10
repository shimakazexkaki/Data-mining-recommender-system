# HW3：推薦沒聽過的冷門歌手（ListenBrainz + MusicBrainz KG + LLM）

根據使用者 2024 年的聽歌紀錄，從 100 位冷門候選中選出 10 位他沒聽過、之後真的會去聽的歌手。比較「把 MusicBrainz 歌手關係 KG 交給 LLM」和其他資料處理方式，在 LLM 不熟的冷門歌手上效果差多少。

> 資料、考卷、KG 都已經建好並凍結在 `data/`，**不需要重跑**。接手的人從下面「現在的狀況與下一步」開始。

## 1. 先讀這段

### 現在的狀況與下一步（12/08 更新）

這份 README 放指令、每次實驗的紀錄和接下來的步驟。另外有兩份說明：

- [專案說明](docs/專案說明.md)：任務、KG 怎麼建、每個方法的算式、一題完整的例子、目前的成績和限制。**第一次接觸這個專題，先讀這份。**
- [資料長相](docs/資料長相.md)：每個資料檔的列數、欄位和真實的一列。

實驗內容、結果和結論在**第 3 節**；3.1 開頭有每個實驗的一句話摘要。

- **KG 的新用法**：KG match 拿候選和使用者 2024 年聽過的所有歌手比，不只看 3 條路徑。validation 的 HR@10 從 KG-only 的 0.346 變成 **0.588**（實驗 13）；test 是 **0.552**，KG-only 是 0.339（實驗 14）。`llm_rank.py --method match` 把它的前 30 名和文字證據寫進 prompt。**`match` 在 Llama 上沒有贏過 KG match：test 0.523 vs 0.552（實驗 15，FP16）。**
- **LLM 方法**：熟悉度測試、B1–B3、attrs、主方法都在 validation 前 1,000 題上跑過（實驗 1–7）。後來修正了兩個時間洩漏，所以 `main` 系列和 `attrs` 都要在 1,000 題上重跑：12/04 把 validation 的 KG 改用 2025-01-01 截止，KG-only 從 0.358 降到 0.346（實驗 8）；12/05 把 prompt 裡的主要廠牌也改用同一個截止日（第 7 節已知問題 4）。
- **不用 LLM 的方法**：KG-only、B4（12/04）和 KG match、CF＋KG 排序模型（12/08）的 test 都已經跑完，設定從此不能再改（實驗 9、14）。用公式把 KG 加到 B4 上沒有幫助（實驗 10）。**改用學出來的排序模型，在 validation 上顯著勝過 B4**（實驗 12）。**12/09 起，報告的主結果是 time-valid 版本 `clean_kg_match_no_undated`**：它只用 KG match 裡有時間戳記的 6 個特徵，不用沒有時間戳記的 genres、地區、年代、類型（已知問題 5）。test HR@10 0.656 → **0.681**（+0.025 [0.016, 0.035]）；5-fold 交叉驗證 0.716 → 0.735，換 6 種分組方式平均比 B4 多 0.018，每次都顯著。加上那些屬性的 `clean_kg_match` 是 test 0.695（+0.039 [0.029, 0.049]）、交叉驗證 0.746，報告改當敏感度分析。12/08 的 test 照 3.5 節第 4 步事先寫好的判準跑，當時的主版本是 `clean_kg_match`；四個版本都顯著勝過 B4（實驗 14）。主版本是看過 test 以後換的：12/08 的評審指出主結果用了沒有時間戳記的屬性，所以換成分數較低、但每個特徵在截止日以前就知道的版本，兩個都寫進報告。不加 KG match 特徵的 `clean` 是 0.672（交叉驗證 0.728）。
- **12/08–09**：組內借不到 GPU，Llama 改在 Kaggle 的 T4 ×2 上跑，精度是 FP16。跑了 `match` 的 validation 和 test，再把 Llama 的選擇和 CF＋KG 排序模型合起來（實驗 15）。**Llama 沒有讓任何一個方法變好**：報告主版本加上它，test HR@10 0.681 → 0.684（+0.0025 [−0.0068, +0.0118]，不顯著）。做法和 test 的判準在 3.5 節第 5 步。
- **12/10–11（評審之後的補充分析，3.9 節，實驗 19–21）**：都不改任何方法，也沒有新的 test 成績。同一個 LambdaRank 只換證據時，KG match 的 6 個特徵比 KG-only 的 18 個路徑特徵多 **0.092 [0.078, 0.106]**（validation，實驗 19）。讓強路徑蓋過報告主版本的排名**沒有幫助**：巢狀選出的規則 −0.002 [−0.0035, −0.0005]，報告 §8 原本寫的「路徑優先」掉 0.144（實驗 20）。凍結方法在案例題上的完整名次，以及用固定規則挑出的一題主版本輸給 B4 的案例 test-00759（實驗 21）。
- **接下來**：重跑 `main` 系列和 `attrs` → 組內確認 LLM 的主方法 → 跑完整 validation → LLM 方法跑一次 test → 人工檢查推薦理由 → 切片分析 → 寫報告。指令在 3.5 節。

### 三條規則：違反任何一條，結果就不能用

1. **方法的程式只能讀 `data/inputs/`**（以及方法自己只從 `data/inputs/` 產生、放在 `data/processed/` 的檔案，例如 B3 的 wiki）。`data/answer_key/` 有每題的答案和 2025 年的播放紀錄，`data/analysis/` 的題組是用答案挑出來的。這兩個資料夾只給出題、檢查、評分的程式用。
2. **所有調整只看 validation。** prompt、路徑數、任何參數都在 validation 上決定；test 等全部設計定案後只跑一次。
3. **全專題用同一個 LLM 設定。** 熟悉度測試、B1–B3、主方法都用下表的設定。換了任何一項，所有 LLM 實驗都要重跑。

### 全專題的 LLM 設定

| 項目 | 設定 | 為什麼 |
|---|---|---|
| 模型 | `meta-llama/Llama-3.1-8B-Instruct` | 預訓練資料截止在 2023-12，早於 validation（2025 上半年）和 test（2025 下半年），模型不可能看過答案那段期間的資訊 |
| 精度 | BF16，不量化。Kaggle 的 T4 沒有 BF16，在那裡改用 FP16，輸出名稱會多 `_Llama-3.1-8B-Instruct-fp16`（3.5 節第 5 步） | Ollama 預設的 `llama3.1:8b` 是 4-bit 量化版，算出來的結果和 BF16 不同，不能混用。FP16 和 BF16 的結果也不放在同一個比較裡 |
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

**Kaggle（沒有 GPU 時）**：用 `kaggle/llama_match_kaggle.ipynb`，步驟在 3.5 節第 5 步。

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

### 2.4 用 LLM 的方法：B1–B3、attrs、main、match

這些方法共用 `scripts/llm_rank.py`。B1–B3、`attrs`、`main` 的 prompt 其他部分完全一樣（使用者播放次數前 20 名的歌手和次數、100 位候選、輸出格式），只差在每位候選後面附上什麼。`match` 只列 30 位候選，前面多一段口味摘要。

| `--method` | 候選附上的資訊 | prompt 長度（val 前 1,000 題實測平均） |
|---|---|---|
| `b1` | 只有名字 | 1,075 tokens |
| `b2` | 名字＋MusicBrainz genres | 1,445 |
| `b3` | 名字＋LLM 寫的歌手簡介，每段截到 `--wiki-words 23` 個字（要先跑 `b3_build_wiki.py`） | 4,245 |
| `attrs` | 名字＋類型、地區、出道年、genres、主要廠牌。也就是主方法拿掉路徑，給 ablation 用 | 3,032 |
| `main` | `attrs` 的內容＋最多 3 條 KG 路徑 | 4,081（最長 6,906） |
| `main --hint --order kg` | 同上，再加路徑使用說明、候選依 KG 分數排序。**暫定的最終主方法**（3.1 實驗 6），`match` 的成績出來以後再決定 | 4,179 |
| `main --hint --order kg --shortlist 30` | 同上，但只列出 KG-only 的前 30 名，不是全部 100 位。只拿來和 KG-only 比，見下面的選項說明；結果見 3.1 實驗 7（HR@10 0.294） | 2,351（實測） |
| `main --hint --order kg --shortlist 30 --cot` | 同上，再加結構化 CoT：先列出每位有路徑的候選、最強的是哪種路徑，再排名；結果見 3.1 實驗 7（HR@10 0.306） | 2,502（實測）；回答平均 985 tokens，6.2% 超過 2,000 上限被截斷 |
| `match --order kg --anchor` | KG match 的前 30 名。有資料的候選附上屬性、和使用者聽過的歌手的連結、周圍最常見的 genres 和地區，並標出哪些值在他聽的歌手裡特別常見或特別少見（3.1 實驗 13） | 2,642（用 Llama 的 tokenizer 自己算的，最長 4,381）；**還沒在 Llama 上跑** |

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

# match：先產生 KG match 的排名和文字證據（不用 GPU，約 2 分鐘），再推薦
python scripts/kg_match.py --split val
python scripts/llm_rank.py --method match --split val --limit 1000 --order kg --anchor $B   # -> match_kgorder_top30_anchor

# 2. 評分子集；--compare 對同一批題目做 paired bootstrap，看差距是不是顯著
python scripts/eval_subset.py . val outputs/predictions/main_val.jsonl main
python scripts/kg_only_rank.py --split val --limit 1000 --name kg_only1000
python scripts/eval_subset.py . val outputs/predictions/main_val.jsonl main --compare outputs/predictions/kg_only1000_val.jsonl
```

- 用 Ollama 的話，`B` 換成 `--base-url http://localhost:11434/v1 --model llama3.1:8b-instruct-fp16`，預設一次只送一題，會慢很多。
- **中斷了就再執行同一行**：已經回答、而且 prompt 沒變的題目會跳過。之後拿掉 `--limit` 跑完整 validation，前面那 1,000 題也會直接沿用。
- 改了 prompt 或參數、又想保留舊結果比較，請加 `--name <新名字>`。不加的話新舊回答會寫進同一個檔案，預測檔只會用目前 prompt 的回答。
- **`main` 的選項**（預設都關閉。`--order` 和 `--shortlist` 在 `match` 的意思不同，見下一點）：
  - `--hint`：在 prompt 加一段「怎麼用路徑」的說明：有路徑的候選比較可能是答案；1 跳、團員、合作的路徑比廠牌路徑強；多條路徑比一條強。
  - `--order kg`：候選依 KG 路徑分數排序（和 `kg_only_rank.py` 同一個分數），最強的放最前面，沒有路徑的照原本的隨機順序排在後面。
  - `--shortlist N`：只列出 N 位候選，不是全部 100 位。這 N 位就是 KG-only 的前 N 名：同一個分數，同分時也和 `kg_only_rank.py` 一樣用 md5(候選 || qid) 排。沒列出的候選不會被推薦。
    - 加 `--order kg` 時，照 KG-only 的順序列出，所以 C001–C010 剛好是 KG-only 的前 10 名，LLM 照抄就會拿到和 KG-only 一樣的分數。不加的話，照題目原本的隨機順序列出。
    - **這個版本只拿來和 KG-only 比**：同一批候選，看 LLM 重新挑過之後有沒有比 KG 分數準。它看到的候選比 B1–B3 少，不能直接和它們比，±500 tokens 的長度規則也不適用。
    - 上限：validation 前 1,000 題裡，答案落在 KG-only 前 30 名的比例是 0.524（前 20 名 0.450；前 10 名就是 KG-only 的 0.345）。LLM 每題都挑對才會到 0.524。實驗 7 用的是修正前的路徑，當時是 0.547、0.469、0.360。
  - `--cot`：結構化 chain of thought。回答要先寫 `"evidence"`：從上到下看過整份清單，每位有路徑的候選寫一筆，標出它最強的路徑是哪一種（`1 step`、`via artist`、`via label`）、連到哪位歌手；接著才寫 `"ranking"`。
    - 為什麼這樣設計：之前的診斷發現，LLM 看得懂路徑（理由 97% 都對得上自己的路徑），但不分輕重，最強的 1 跳候選有將近 6 成沒挑。逼它一位一位寫下證據，是要它看完整份清單、先把證據分類再挑。
    - 我們用 JSON 模式，回答從第一個字就是 JSON，所以「思考」放在排在 `ranking` 前面的 JSON 欄位裡。
    - 只用 `ranking` 評分。`evidence` 存在 `outputs/llm_runs/<name>_<split>.jsonl` 的 `evidence` 欄位，可以拿來檢查它分類得對不對。JSON 讀不懂時，只從 `"ranking"` 之後的文字找 C### 編號，不會誤拿 evidence 裡的編號。
    - 回答比較長，`--max-tokens` 預設改成 2,000（其他情況仍是 700）。報告多一欄 `cot_evidence_unreadable`，是讀不到 evidence 的題數。
  - `--path-strength`：每條路徑前面標上強度，例如 `weak, x2`。倍數是在前 1,000 題以外的 2,743 題上量的（`kg07_edge_strength.py`）。還沒在 Llama 上跑。
  - 不加 `--name` 時，輸出名稱會自動變成 `main_hint`、`main_kgorder` 或 `main_hint_kgorder`；加了 `--shortlist 30` 會再接上 `_top30`，加了 `--cot` 會再接上 `_cot`，例如 `main_hint_kgorder_top30_cot`。都不會蓋掉原本的檔案。
- **`match` 的選項**（要先執行 `kg_match.py`）：
  - `--order kg`：照 KG match 的順序列，C001–C010 就是 KG match 的前 10 名，並印出每位的估計機率。不加的話，照題目原本的隨機順序列，也不印機率。
  - `--anchor`：要和 `--order kg` 一起用。告訴模型從 C001–C010 出發，最多換掉 3 位。模型換超過 3 位時，程式丟掉多換的，再用 C001–C010 補滿。模型原本的選擇留在 `outputs/llm_runs/`。
  - `--shortlist N`：列幾位候選，預設 30，最多 40。
  - `--no-facts`：候選一樣，但不印事實、連結和口味摘要。理由的規則也改回其他方法用的那一句。
  - **要量文字證據的效果，兩邊都不要加 `--order kg`**，也就是比 `match_top30` 和 `match_top30_nofacts`。加了 `--order kg`，模型照抄清單的順序就有 KG match 的成績，看不出文字有沒有用。
  - 輸出名稱會接上選項，例如 `match_kgorder_top30_anchor`、`match_top30_nofacts`。
  - **`match` 要和 KG match 比**，用 `eval_subset.py ... --compare outputs/predictions/kg_match_val.jsonl`。再用 `diagnose_match.py` 看它有沒有 KG match 不知道的資訊（3.5 節第 1 步）。它只看到 30 位候選，不能直接和 B1–B3 比，±500 tokens 的長度規則也不適用。
- **診斷**：`python scripts/diagnose_picks.py . val b1 b2 b3 attrs main kg_only1000 b4_1000` 會列出每個方法選的 10 位裡有幾成有 KG 路徑、有沒有偏好排在前面的候選（只看前 10 位，看不出偏好後段，見 3.1 實驗 5 的更正），以及「答案有路徑／沒有路徑」兩種題目各自的 HR@10。
- 模型沒選滿 10 個，或給了不存在、重複的 ID 時，用該題剩下的候選依顯示順序補滿；補了幾格記在報告的 `filled_slots`。
- **prompt 長度的公平性（±500 tokens）**：真正的 token 數看 `reports/llm_run_<name>_<split>.json` 的 `prompt_tokens`（伺服器回報的）。B3 用 `--wiki-words`（每段簡介留幾個字，預設 30）調到和主方法的平均差 500 以內，**已選定 23**（3.1 的 prompt 長度表）。B1、B2、`attrs` 本來就比較短，因為它們手上只有名字或 genres，這是方法本身的差別，報告裡要寫明。
- **B3 的簡介**存在 `data/processed/wiki_<tag>.jsonl`（tag 預設由 `--model` 產生）。這是方法自己只從 `data/inputs/` 產生的檔案，方法可以讀。全部 validation＋test 有 102,706 位歌手，檔案會超過 50 MB，所以已加進 `.gitignore`，不 commit。
- **test 只跑一次**：所有設定在 validation 定案後，同樣的指令把 `--split val` 換成 `--split test`、拿掉 `--limit`，再用 `06_evaluate.py` 評分。B3 要先跑 `b3_build_wiki.py --splits test`，`match` 要先跑 `kg_match.py --split test`。

輸出：

| 檔案 | 內容 |
|---|---|
| `outputs/llm_runs/<name>_<split>.jsonl` | 每題的完整回答、token 數、延遲、解析出的 ID 和理由。算幻覺率、看例子都從這裡拿 |
| `outputs/predictions/<name>_<split>.jsonl` | 預測檔，附推薦理由 |
| `reports/llm_run_<name>_<split>.json` | prompt／回答 token 數、延遲、JSON 讀不懂的題數、被 `--max-tokens` 截斷的題數、補位數、使用的設定 |

### 2.5 不用 LLM 的方法：KG match、B4 協同過濾、CF＋KG

**KG match**（3.1 實驗 13）：用 KG 判斷候選和這個人的口味合不合。它輸出一份排名，也輸出 `match` 要用的文字證據。不需要 GPU。

```bash
python scripts/kg_match.py --split val          # 約 2 分鐘 → data/processed/kg_match_val.parquet、kg_match_taste_val.parquet、outputs/predictions/kg_match_val.jsonl
python scripts/eval_subset.py . val outputs/predictions/kg_match_val.jsonl kg_match --compare outputs/predictions/kg_only_val.jsonl

# 模型已經 commit，改了特徵才需要重新訓練。這行會覆蓋 reports/kg_match_*
python scripts/kg_match_tune.py --ablation      # 約 8 分鐘。不加 --ablation 約 2 分鐘，但報告裡不會有每一部分的貢獻和對照
```

- validation 的每一題都由沒看過它答案的模型打分，所以分數可以直接比較，排名也可以交給 `match` 用。test 用另一個以全部 validation 訓練的模型。
- `data/processed/kg_match_*.parquet` 約 17 MB，不在 git 裡。每台機器要自己執行一次 `kg_match.py`。
- **test 已經在 12/08 跑過**（HR@10 0.552，實驗 14），KG match 的設定、模型檔和 `kg_match.py` 從此不能再改。
- 算式和一題完整的例子在[專案說明 7.3 節](docs/專案說明.md#73-kg-match拿候選和他聽過的所有歌手比)。

**B4：協同過濾**（不用 KG）。只用 `user_history_2024/`：和這位使用者聽很多相同歌手的人，2024 年聽了哪些候選。不需要 GPU，幾秒就跑完。

```bash
python scripts/b4_tune_on_validation.py .      # 在 validation 上試 62 組設定，約 2 分鐘 → reports/b4_tuning_val.md
python scripts/b4_cf_rank.py --split val       # 用選出的設定 → outputs/predictions/b4_val.jsonl
python scripts/06_evaluate.py . val outputs/predictions/b4_val.jsonl b4
```

- **方法**：item-item 共同收聽。候選 c 的分數是「每位聽過 c 的人 v，和這位使用者共同聽過的歌手 a 的總和」，每個 a 除以 |a|^α（壓低很多人聽的歌手），每個 v 除以 |v|^β（壓低聽了上千位歌手的人）。另一種 `--algo userknn`（只看最像他的 k 個人）也在調參範圍內，結果比較差。
- **validation 選出的設定**：binary、α = 1.5、β = 2.0，HR@10 0.716、NDCG@10 0.480。這是拿來調參的分數，會稍微偏高；test 才是正式成績。
- **比 KG-only（validation 0.346，修正前 0.358）高很多**：每位候選 2024 年都有 3–22 位聽眾，所以「和他口味像的人聽過誰」是很強的訊號。用公式把 KG 加到 B4 上，前 1,000 題的 HR@10 最多只從 0.721 到 0.724，不顯著（3.1 實驗 10）；改用學出來的排序模型和新的 KG 訊號，才有顯著的進步（實驗 12）。寫報告時要面對這一點，見 3.2 節。
- 要和 LLM 方法在同一批題目上比較：`python scripts/b4_cf_rank.py --split val --limit 1000 --name b4_1000`，再用 `eval_subset.py --compare`。

**CF＋KG：公式混合**（3.1 實驗 10）：用 B4 的分數和 KG-only 的路徑分數一起排序，同樣不用 LLM。

```bash
python scripts/cf_kg_hybrid_tune.py .     # 用 val 前 1,000 題以外的 2,743 題選參數、在前 1,000 題上檢查，約 30 秒 → reports/cf_kg_hybrid_tuning_val.md／.json
python scripts/cf_kg_hybrid_rank.py --split val --method fusion --limit 1000   # → outputs/predictions/cf_kg_fusion_val.jsonl
python scripts/eval_subset.py . val outputs/predictions/cf_kg_fusion_val.jsonl cf_kg_fusion --compare outputs/predictions/b4_1000_val.jsonl
```

- `--method`：`fusion`（分數相加）、`rrf`（名次融合）、`slots`（保留名額給 KG）、`logistic`（邏輯迴歸，權重讀 `reports/cf_kg_hybrid_tuning_val.json`，要先跑 tune）。
- 參數預設是 tune 選出來的（`cf_kg_hybrid_rank.py` 的 `DEFAULTS`），也可以用 `--lam`、`--w`、`--slots` 自己指定。
- 四種做法在 validation 上都沒有顯著勝過 B4，所以 test 還沒跑。

**CF＋KG：學出來的排序模型**（3.1 實驗 12）：從 B4 的排序出發，用 LightGBM 學「什麼時候該依 KG 的證據，把 B4 的排序改一點」。同樣不用 LLM，筆電的 CPU 就能跑。

```bash
pip install -r requirements.txt                 # 新增了 lightgbm
python scripts/cf_kg_ltr_tune.py . --ablation   # 只用 validation 的答案：交叉驗證、前 1,000 題檢查、每組訊號的貢獻、訓練最終模型，約 8 分鐘
python scripts/eval_subset.py . val outputs/predictions/cf_kg_ltr_clean_kg_match_cv_val.jsonl cf_kg_ltr_clean_kg_match_cv --compare outputs/predictions/b4_val.jsonl

# test：12/08 已經跑過（實驗 14），不要再跑。下面的指令只是紀錄
python scripts/cf_kg_ltr_rank.py --split test --features clean_kg_match   # → outputs/predictions/cf_kg_ltr_clean_kg_match_test.jsonl
```

- `cf_kg_ltr_tune.py` 的輸出：
  - `reports/cf_kg_ltr_tuning_val.md`／`.json`：所有數字和固定的超參數。不加 `--ablation` 會快約 4 分鐘，但實驗 12 第三張表（每組訊號的貢獻）的數字會從 json 裡清掉。
  - `reports/cf_kg_ltr_<版本>_model.txt`：test 用的最終模型。版本是 `clean_kg_match`、`clean`、`full`、`clean_kg_match_no_undated`。3,743 題裡，2,995 題用來訓練，748 題用來決定樹的數目。
  - `outputs/predictions/cf_kg_ltr_<版本>_cv_val.jsonl`：交叉驗證的預測，每一題都由沒看過它答案的模型打分。
  - `outputs/predictions/cf_kg_ltr_<版本>_1000_val.jsonl`：只用其餘 2,743 題訓練、評前 1,000 題。
- `--features clean_kg_match_no_undated` 是報告的主版本（12/09 起，time-valid）：`clean` 的 33 個特徵，加上 KG match 裡有時間戳記的 6 個特徵，共 39 個。這 6 個是 3 個連結特徵（KG 依 split 截止），和候選、KG 鄰居、廠牌夥伴的名字用哪種文字寫（名字在歌手建立時就有，不像 genres 等屬性可能是後來補的）。`clean_kg_match` 再加上 KG match 用到 genres、地區、年代、類型的 10 個特徵，共 49 個，12/05–12/08 是主版本，現在是敏感度分析。`clean` 是 B4 自己的特徵、KG 路徑特徵、三組新的 KG 訊號；`full` 是 clean 再加 2024 熱門度和 genres／地區的重疊，這兩個只當對照。`clean_kg_match` 和 `full` 用到沒有時間戳記的屬性（第 7 節已知問題 5）。`--features` 的預設值還是 `clean_kg_match`，跑主版本要寫明 `--features clean_kg_match_no_undated`。
- 模型檔已經 commit，test 直接用它，不需要重新訓練。**不要再重跑 `cf_kg_ltr_tune.py`**，它會覆蓋模型檔，而 test 已經用這些模型檔跑過（12/08，實驗 14）。現在的模型檔和數字是 12/05 在 Windows、lightgbm 4.7.0 上跑的（lightgbm 的版本記在 json 的 `settings`）。換平台，同樣的程式和種子也會長出不同的樹。clean 的交叉驗證在 Linux 上是 0.731，在 Windows 上是 0.728（實驗 12）。不小心覆蓋了，用 `git checkout -- "reports/cf_kg_ltr_*" "outputs/predictions/cf_kg_ltr_*"` 還原。
- `cf_kg_ltr_rank.py` 會比對 `kg_match.py` 算那 16 個特徵的程式和常數，和訓練時是否一樣（json 的 `settings.kg_match_code`）。那幾段程式只要有改，連註解也算，就拒絕執行，因為特徵可能已經變了。訓練時的版本用 `git log -p -- scripts/kg_match.py` 找。
- `cf_kg_ltr_rank.py --split val` 用的最終模型已經看過全部 validation 的答案，分數沒有意義，只能拿來確認程式能跑。validation 的成績一律看交叉驗證。
- 加 `--limit` 試跑時一定要給 `--name`，程式會擋下沒給的。否則幾題的試跑結果會蓋掉正式的 test 預測檔。
- 12/08 的 test 是在 Windows 上用 `scripts/run_test_kgmatch_cfkg.ps1` 一次跑完的：切到 `main`、裝 lightgbm 4.7.0、產生 KG match 和四個版本的 test 預測、評分、做 3.5 節第 4 步的配對比較，最後印出總表（也存到 `work/`）。test 的預測檔已經存在時它會停下來，不會重跑。

## 3. 進度與實驗結果

### 已完成

| 項目 | 結果 | 程式 |
|---|---|---|
| 可行性檢查 | 確認有足夠的冷門答案可以出題；嚴格過濾後，91.8% 的冷門歌手在 KG 裡至少有一種關係（團員、合作、廠牌或地區） | 提案 §3.4、`kg05` |
| 抽樣與資料凍結 | 5,000 位使用者、2024 年熱門度、聽歌紀錄 | `01`–`03` |
| 考卷 | validation 3,743 題、test 3,656 題；五項正確性檢查全部通過 | `04`、`05` |
| 評分程式與基準線 | HR@10（val／test）：Random 0.103／0.099、MostPop 0.110／0.109。MostPop 接近亂猜，代表熱門度沒有洩漏答案 | `06`、`b5` |
| KG | 歌手關係、共同掛名、廠牌；嚴格時間過濾，每個 split 用自己開始的那天截止（validation 2025-01-01、test 2025-07-01，12/04 修正，3.1 實驗 8）；樞紐門檻在 validation 上調過 | `kg01`–`kg03`、`kg06` |
| 路徑 | 每題每位候選最多 3 條、2 跳以內。有路徑的候選：validation 21.1%、test 21.8%；答案有路徑的比例是錯誤選項的 2.2 倍，validation 和 test 一致 | `kg04`、`kg05` |
| 非 LLM 的強基準線 | 只用路徑分數排序，HR@10：validation 0.346（修正前 0.358）、test 0.339。LLM 方法要贏過它，才能說 LLM 帶來額外價值 | `kg05`、`kg_only_rank` |
| LLM 熟悉度測試 | Llama 能「驗證為認識」的冷門歌手只有 9.0%（熱門 57.0%）；答案和錯誤選項的認識程度沒有顯著差別（3.1 實驗 1） | `fam01`–`fam03` |
| B4：協同過濾 | item-item 共同收聽，設定在完整 validation 上選：HR@10 validation 0.716、**test 0.656**（3.1 實驗 2、9） | `b4_cf_rank`、`b4_tune_on_validation` |
| B1–B3、attrs、主方法 | **只跑了 validation 前 1,000 題。** 主方法顯著勝過其他 LLM 方法，但輸給 KG-only 和 B4（3.1 實驗 3–6） | `llm_rank`、`b3_build_wiki` |
| 主方法 prompt 改版 | `--hint --order kg` 最好：HR@10 0.252、NDCG@10 0.170，仍顯著輸給 KG-only（3.1 實驗 6） | `llm_rank` |
| 只給 LLM KG 的前 30 名 | `--shortlist 30`：HR@10 0.294，比 0.252 好，但仍顯著輸給 KG-only 的 0.360（3.1 實驗 7） | `llm_rank` |
| 前 30 名＋結構化 CoT | `--shortlist 30 --cot`：HR@10 0.306，比沒有 CoT 多 0.012（不顯著），仍顯著輸給 KG-only（3.1 實驗 7） | `llm_rank` |
| 修正 KG 的時間洩漏 | validation 的 KG 改用 2025-01-01 截止，原本的欄位全部不變；KG-only validation 0.358 → 0.346（3.1 實驗 8） | `kg03`–`kg05`、`kg_verify_rebuild` |
| KG-only、B4 的 test | KG-only 0.339、B4 0.656。**兩者設定從此不能再改**（3.1 實驗 9） | `kg_only_rank`、`b4_cf_rank` |
| CF＋KG 公式混合 | 四種合併方式和 B4 單獨的差距都在 ±0.003 以內，都不顯著（3.1 實驗 10） | `cf_kg_hybrid_rank`、`cf_kg_hybrid_tune` |
| 答案沒有路徑的題目 | 佔 54%；放寬門檻、3 步路徑幫助很小；genres 重疊是有用的額外訊號，KG＋genres 的學習模型 0.381（3.1 實驗 11） | 分析程式未放進 repo |
| CF＋KG 學出來的排序模型 | 從 B4 出發的 LambdaRank，加上三組新的 KG 訊號和 KG match 的特徵。報告主版本 `clean_kg_match_no_undated`（12/09 起，time-valid）只用 KG match 裡有時間戳記的 6 個特徵：5-fold 交叉驗證 HR@10 0.716 → **0.735**（+0.019，95% CI [0.010, 0.028]），換 6 種分組方式平均 +0.018，每次都顯著；**test 0.656 → 0.681（+0.025 [0.016, 0.035]）**。敏感度分析 `clean_kg_match` 再加上沒有時間戳記的屬性（已知問題 5）：交叉驗證 0.746、test 0.695（+0.039 [0.029, 0.049]，達到 12/08 事先定的判準）。不加 KG match 的特徵（`clean`）是 0.728、test 0.672（3.1 實驗 12、14） | `cf_kg_ltr_tune`、`cf_kg_ltr_rank` |
| KG match 和 `match` prompt | 同一個 KG，改成拿候選和使用者聽過的所有歌手比：validation HR@10 0.346 → **0.588**（+0.242，95% CI [0.226, 0.258]），答案落在前 30 名的比例 52.6% → 81.6%。`--method match` 把前 30 名和文字證據寫進 prompt。KG match 的 test 是 0.552（KG-only 0.339）。**`match` 還沒在 Llama 上跑**（3.1 實驗 13、14） | `kg_match`、`kg_match_tune`、`llm_rank` |
| 修正 prompt 裡的主要廠牌 | 12/05 以前，validation 的 prompt 印的是 test 截止日的主要廠牌。現在每個 split 用自己的。`attrs` 和 `main` 系列要重跑（第 7 節已知問題 4） | `rank_data` |
| KG match、CF＋KG 排序模型的 test | KG match 0.552；CF＋KG 報告主版本 `clean_kg_match_no_undated` 0.681，比 B4 多 0.025；`clean_kg_match` 0.695，多 0.039；四個版本都顯著勝過 B4。**這些方法的設定從此不能再改**（3.1 實驗 14） | `run_test_kgmatch_cfkg.ps1`、`kg_match`、`cf_kg_ltr_rank` |
| 評審 12/10 之後的補充分析 | 同一個 ranker 只換證據：KG match 比路徑多 0.092；強路徑蓋過主版本：沒有幫助（−0.002），§8 的寫法 −0.144；凍結方法在案例題上的完整名次，和一題主版本輸給 B4 的案例（3.9 節，實驗 19–21） | `nested/n10_same_ranker`、`paper/path_override`、`paper/loss_cases` |

### 3.1 實驗紀錄（2026-12-02～09）

- LLM 方法的設計全部在 **validation** 上做。KG-only 和 B4 的 test 在 12/04 跑過（實驗 9），KG match 和 CF＋KG 排序模型的 test 在 12/08 跑過（實驗 14），Llama 的 `match` 和 CF＋KG＋LLM 的 test 在 12/09 跑過（實驗 15）。
- **實驗 3–7 用的是修正前的 KG 路徑**：validation 當時也用 test 的截止日（見實驗 8）。用到路徑的 LLM 版本（`main` 系列、`top30` 系列）的數字，要等重跑後更新。`attrs` 也要重跑，因為它印出的主要廠牌用了 test 的截止日（第 7 節已知問題 4）。B1、B2、B4 不受影響。
- LLM 方法都只跑了 **validation 前 1,000 題**（`--limit 1000`，每個方法、每個基準線都是同一批題目）。實驗 15 例外，跑了全部 3,743 題。
- 模型與解碼設定見第 1 節（Llama-3.1-8B-Instruct、BF16、vLLM、temperature 0）。實驗 15 在 Kaggle 上改用 FP16。
- 每個數字在 `reports/` 都有對應的檔案，括號裡寫的就是檔名。標明「程式未放進 repo」的，是直接用預測檔和資料算的分析數字。

| 實驗 | 內容 | 一句話結果 |
|---|---|---|
| 1 | LLM 熟悉度測試 | Llama 能「驗證為認識」的冷門歌手只有 9.0% |
| 2 | B4 調參 | item-kNN、binary、α 1.5、β 2：HR@10 0.716 |
| 3、4 | 五個 LLM 方法 vs 基準線、配對比較 | 主方法勝過 B1–B3、attrs，但輸給 KG-only 和 B4（修正前的路徑） |
| 5 | 主方法為什麼輸給 KG-only | 太少選有路徑的候選、常推翻 KG 的排序、偏好清單後段 |
| 6 | 主方法的 prompt 改版 | `--hint --order kg` 最好：0.252（修正前的路徑） |
| 7 | 只給 KG 前 30 名、結構化 CoT | 0.294、0.306，仍顯著輸給 KG-only（修正前的路徑） |
| 8 | 修正 KG 的時間洩漏 | validation 改用 2025-01-01 截止，KG-only 0.358 → 0.346 |
| 9 | KG-only、B4 的 test | 0.339、0.656，兩者設定從此不能再改 |
| 10 | CF＋KG 公式混合 | 四種公式和 B4 的差距都在 ±0.003 以內 |
| 11 | 答案沒有路徑的題目 | 佔 54%；genres 重疊是唯一明顯有用的額外訊號 |
| 12 | CF＋KG 學出來的排序模型 | 交叉驗證顯著勝過 B4。報告主版本 `clean_kg_match_no_undated`（time-valid）的 HR@10 多 0.019，換分組方式平均多 0.018。加上沒有時間戳記屬性的 `clean_kg_match` 多 0.030，換分組方式平均多 0.029。不加 KG match 特徵的 `clean` 多 0.012。只加舊的路徑特徵沒有穩定的進步 |
| 13 | KG match 和 `match` prompt | 拿候選和他聽過的所有歌手比，HR@10 0.346 → 0.588；`match` 在 Llama 上的成績見實驗 15 |
| 14 | KG match、CF＋KG 排序模型的 test | KG match 0.552（KG-only 0.339）；報告主版本 `clean_kg_match_no_undated` 0.681，比 B4 多 0.025；`clean_kg_match` 0.695，多 0.039，達到 12/08 事先定的判準；四個版本都顯著勝過 B4，順序和 validation 一樣 |
| 15 | Llama 的 `match` 和 CF＋KG＋LLM（Kaggle，FP16） | 都沒有變好。報告主版本加上 Llama，test 差距 +0.0025 [−0.0068, +0.0118]；`match` 比 KG match 少 0.029，顯著 |
| 16 | 巢狀 5-fold 交叉驗證（3.6 節） | validation 的數字幾乎不變：B4 每折選到同一組，KG-only 少 0.006，time-valid CF＋KG 少 0.003（不顯著）；在全部 validation 上重選，CF＋KG 會改成不從 B4 出發，照登記保留原設定 |
| 17 | KG match time-valid 版的 test（3.7 節） | test 0.443，比 KG-only 多 0.105 [0.091, 0.118]，達到登記的判準 |
| 18 | 6 個種子的 test（3.8 節） | 主版本比 B4 多 0.026 ± 0.002、time-valid KG match 比 KG-only 多 0.107 ± 0.002，6 個種子都顯著 |
| 19 | 同一個 ranker，只換證據（3.9 節，E1） | 同一個 LambdaRank 下，KG match 的 6 個特徵比 18 個路徑特徵多 0.092 [0.078, 0.106]；學習本身在路徑上只多 0.032 |
| 20 | 強路徑蓋過主版本的排名（3.9 節，E2） | 沒有幫助：巢狀選出的規則 −0.002 [−0.0035, −0.0005]；§8 的「路徑優先」−0.144 |
| 21 | 完整名次和一題輸給 B4 的案例（3.9 節，E3） | 主版本輸的 87 題大多是邊緣互換（主版本名次中位數 13）；固定規則挑出 test-00759（Fiva） |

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
| B1 | 只有名字 | 0.132 | 0.066 |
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
- **【12/05 補充】看不出 LLM 用到了路徑的內容。** 在有路徑的候選裡隨機挑 10 位，HR@10 的期望值就有 0.261。`main_hint_kgorder` 是 0.252，差 −0.009，95% CI [−0.032, 0.015]。只要偏好「有路徑的候選」，就能拿到這個成績。這是修正前的路徑，程式未放進 repo。
- **【12/05 補充】LLM 的理由會編造連結。** `main_hint_kgorder` 替沒有路徑的候選寫了 2,529 條理由，其中 18.5% 聲稱這位候選和使用者常聽的 20 位歌手之一有連結。`main_hint_kgorder_top30_cot` 是 740 條裡的 40.5%。人工檢查理由時要算這一項。程式未放進 repo。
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

**實驗 8：修正 KG 的時間洩漏**（12/04，`fix-KG` 分支；`reports/kg_checks.md`、`reports/kg_tuning_strict.json`、`reports/eval_subset_kg_only1000_valcut_val_vs_kg_only1000_val_old.json`）

- **問題**：原本 validation 和 test 的 KG 都用 2025-07-01（test 開始那天）截止。但 validation 的答案期間是 2025 上半年，所以 validation 的 KG 可能包含 2025 上半年才補進 MusicBrainz 的關係，例如某位冷門歌手開始紅之後，才有人補上他的團員資料。
- **做法**：
  - 重新下載同一份 MusicBrainz dump：fullexport `20261128-002205`，SHA256 和 manifest 一致；歌手 JSON dump `20261128-001001`。
  - `kg03` 在每張表最後多加 validation 用的欄位（`ok_date_val`、`ok_strict_val` 等，截止日 2025-01-01），原本的欄位完全不動。共同掛名邊直接沿用，因為它只用 2025 年以前的聽歌紀錄。
  - `kg04` 改成每個 split 用自己的截止日找路徑。
  - 用 `kg_verify_rebuild.py` 確認：重建後原本的每個欄位都和之前一模一樣，五張表都是。
- **樞紐門檻重新選**：還是 50／500（validation HR@10 0.346）。只用 validation 前 1,000 題以外的 2,743 題選，也是 50／500。
- **結果**：

| | 修正前 | 修正後 | test（參考） |
|---|---|---|---|
| validation 的截止日比 test 多拿掉的邊 | — | 歌手關係 5.3%、廠牌邊 6.9% | — |
| 有路徑的候選 | 21.8% | 21.1% | 21.8% |
| 答案有路徑 | 48.9% | 45.9% | 46.2% |
| 錯誤選項有路徑 | 21.6% | 20.9% | 21.6% |
| 倍數 | 2.26 | 2.20 | 2.14 |
| KG-only，完整 validation | 0.358（NDCG 0.226） | **0.346**（NDCG 0.220） | 0.339 |
| KG-only，validation 前 1,000 題 | 0.360（NDCG 0.234） | **0.345**（NDCG 0.228） | — |

- **解讀**：
  - 修正後，答案失去的路徑比錯誤選項多（−3.0 對 −0.7 個百分點）。2025 上半年補進去的關係，確實偏向那些之後被聽的歌手，原本的洩漏是真的。
  - 前 1,000 題上，KG-only 掉了 0.015，95% 信賴區間 [−0.026, −0.004]，顯著。
  - 修正後 validation 和 test 的路徑比例幾乎一樣，KG-only 也只差 0.007。validation 的 KG 現在和 test 一樣乾淨。
- **順便修的小問題**：原本 `kg04` 遇到兩條權重相同的邊（例如同一個廠牌既是「released on」又是「signed by」），每次重跑會隨機選一個片語，約 0.8% 的路徑文字每次都可能不同。現在依關係和片語固定排序：路徑的分數和結構完全不變，只有片語固定了，同分時會顯示「signed by」這類合約關係。
- **路徑強度（`kg07`）用新路徑重算**：四捨五入後的標籤都不變，例如 1 步團員關係 ×24.4 → ×23.9、同一個廠牌 ×1.9 → ×1.7。「廠牌：簽約、創立等」這組的答案從 27 個變成 45 個，就是上面的固定排序造成的。
- **後來補上的**：prompt 裡的主要廠牌在 12/05 也改用每個 split 自己的截止日。B3 的簡介還是用 test 的截止日，見第 7 節已知問題 4。

**實驗 9：KG-only 和 B4 的 test 成績**（`reports/eval_kg_only_test.json`、`reports/eval_b4_test.json`、`reports/eval_subset_b4_test_vs_kg_only_test.json`、`reports/eval_subset_kg_only_test_vs_b5_mostpop_test.json`）

這兩個方法的設定在 validation 上已經定案：B4 只用其餘 2,743 題重新選，參數也一樣。所以先跑 test。**從此不能再改它們的設定。**

| 方法 | validation | test | 差距 |
|---|---|---|---|
| Random | 0.103 | 0.099 | — |
| MostPop | 0.110 | 0.109 | — |
| KG-only | 0.346 | **0.339**（NDCG 0.211） | −0.007 |
| B4 | 0.716 | **0.656**（NDCG 0.418） | −0.060 |

- **配對比較（test 3,656 題）**：
  - KG-only vs MostPop：+0.230，[0.212, 0.249]。
  - B4 vs KG-only：+0.317，[0.298, 0.336]。
- **B4 在 test 掉比較多**，可能的原因：
  1. B4 用的是 2024 年的共同收聽。validation 的答案在那之後 0–6 個月，test 是 6–12 個月，時間越遠越不準。
  2. test 的答案在 2025 上半年也不能聽過，條件比較嚴。
  3. 參數是在 validation 上選的。
  
  KG-only 幾乎沒掉。【12/05 更正】這裡原本寫「因為歌手之間的關係不太會隨時間變」，不能這樣推論。test 的 KG 用到 2025-07-01 的關係，B4 還是只有 2024 年的聽歌紀錄（3.2 第 7 點）。
- **分組（test，程式未放進 repo）**：

| | 答案有路徑（1,688 題） | 答案沒有路徑（1,968 題） |
|---|---|---|
| KG-only | 0.719 | 0.013 |
| B4 | 0.735 | 0.588 |

  有 261 題只有 KG-only 猜中，1,421 題只有 B4 猜中。如果每題都能選對用哪一個，上限是 0.727。validation 也一樣：223 題只有 KG-only 猜中，上限 0.776。所以要做混合方法，可以完全在 validation 上設計，不用再碰 test。

**實驗 10：CF＋KG 混合**（validation；參數用前 1,000 題以外的 2,743 題選，在前 1,000 題上評；`scripts/cf_kg_hybrid_tune.py`、`reports/cf_kg_hybrid_tuning_val.md`）

| 做法（`--method`） | HR@10 | NDCG@10 | HR@10 和 B4 的差距 [95% 信賴區間] |
|---|---|---|---|
| B4 單獨 | 0.721 | 0.482 | — |
| KG-only 單獨 | 0.345 | 0.228 | −0.376 [−0.414, −0.339] |
| 分數相加（`fusion`）：B4 分數（除以該題最高分）＋ 0.02 × ln(1 ＋ KG 分數) | 0.724 | 0.482 | +0.003 [−0.003, 0.010] |
| 名次融合（`rrf`）：1 / (10 ＋ B4 名次) ＋ 0.1 / (10 ＋ KG 名次) | 0.719 | 0.483 | −0.002 [−0.009, 0.006] |
| 保留名額給 KG（`slots`）：選出來是 0 個名額，等於 B4 | 0.721 | 0.482 | 0（完全相同） |
| 學出來的模型（`logistic`）：邏輯迴歸，特徵是 B4 分數、各組路徑的條數、路徑分數 | 0.723 | 0.485 | +0.002 [−0.008, 0.013] |

- **合併幾乎沒有幫助**：四種做法和 B4 的差距都在 ±0.003 以內，信賴區間都包含 0。
  - 答案有路徑的題目，B4 本來就比 KG-only 好（完整 validation：0.785 對 0.736）。
  - 只有 KG 猜中的那些題，事前認不出來；把 KG 的候選往前推，也會推上很多有路徑但不是答案的候選。所以在其餘 2,743 題上選出來的 KG 權重都很小（λ = 0.02、保留 0 個名額）。
  - 依答案的聽眾數分成 4 組，混合方法在每一組和 B4 的差距都在 ±0.012 以內，沒有哪一組是 KG 補得上的。答案只有 3–5 位聽眾時，B4 仍有 0.722。
- **KG 可以拿來解釋 CF 的推薦**：B4 推薦的前 10 位中，36.6% 有 KG 路徑；B4 猜中的題目裡，50.8% 的答案有路徑（完整 validation：36.8%、50.3%）。所以「CF 負責排序、KG 負責解釋」是可行的方向。
- 怎麼跑見 2.5 節。因為在 validation 上沒有比 B4 好，test 沒有跑。為什麼公式行不通、改用學出來的模型之後怎樣，見實驗 12。

**實驗 11：答案沒有路徑的題目**（validation；程式未放進 repo）

- **有多少、為什麼**：validation 有 2,026 題（54.1%）的答案沒有路徑。
  - 其中 24.4% 的答案在 KG 裡完全沒有邊。
  - 75.6% 有邊，但 2 步內連不到他喜歡的歌手。
  - 這些答案只有 35.9% 有 genres，76.7% 有地區。
- **行不通的做法**：只看原本沒有路徑的候選，放寬後新長出路徑的比例

| 做法 | 答案 | 錯誤選項 | 倍數 | 結論 |
|---|---|---|---|---|
| 放寬樞紐門檻（300／2000） | 8.2% | 8.0% | 1.03 | 雜訊 |
| 改用只看日期的過濾 | 12.3% | 4.9% | 2.52 | 看似有用，但多放進來的正是洩漏的關係，**不能用** |
| 3 步路徑（只看歌手關係，中間點鄰居 ≤ 50，前 1,000 題） | 15.0% | 12.1% | 1.24 | 幾乎是雜訊 |
| 3 步路徑（中間點鄰居 ≤ 20，前 1,000 題） | 7.5% | 3.2% | 2.31 | 有一點訊號，但只涵蓋約 40 題，而且多半擠不進前 10 名，估計 HR@10 頂多 +0.01 |

  3 步路徑要改 `kg04`、`kg05`、`kg07`、`llm_rank.py`、`rank_data.py`，效果又小，**不建議做**。
- **genres 是有用的訊號**：在這 2,026 題上的 HR@10

| 排序方式 | HR@10 |
|---|---|
| 亂猜 | 0.100 |
| 同地區 | 0.121 |
| **genres 重疊**：候選的 genres 和他喜歡的歌手的 genres 重疊多少，依播放次數加權 | **0.179** |
| KG-only | 0.016 |
| B4（參考） | 0.657 |

- **只拿 genres 補空位，效果很小**：「有路徑的照 KG 分數排，沒有路徑的改用 genres 重疊排」，完整 validation 0.346 → 0.355，前 1,000 題 0.345 → 0.357。原因是平均每題約 22 位候選有路徑，全部排在前面，沒有路徑的答案擠不進前 10 名。要讓「genres 很對味」可以贏過「只有一條弱的廠牌路徑」，才會有明顯效果。
- **學出來的模型**（邏輯迴歸，用其餘 2,743 題訓練、前 1,000 題上評，修正後的路徑）：

| 特徵 | HR@10 | 和 KG-only（0.345）比 | 95% 信賴區間 |
|---|---|---|---|
| 各種路徑的條數、最高分、路徑總數 | 0.354 | +0.009 | [−0.007, 0.024]，不顯著 |
| **上面的特徵 ＋ genres 重疊** | **0.381** | **+0.036** | **[0.016, 0.057]，顯著** |

  修正前的路徑上，這兩個數字是 0.377 和 0.395，同樣被洩漏墊高了。gpt-6-luna 的 0.398 也是修正前的路徑，不能直接和 0.381 比。
- **可以做的方法**（第 1–3 項後來做成實驗 13，第 4 項還沒做）：
  1. **KG＋genres 混合打分**：權重用其餘 2,743 題選，當成新的非 LLM 基準線。工作量小。
  2. **把 genres 也當成 KG 的一種連結**：例如「候選 → genre『shoegaze』← 他喜歡的歌手」，越小眾的 genre 權重越高，沒有路徑的候選也能有理由寫進 prompt。
  3. **在主方法的 prompt 裡直接標出 genres 的吻合程度**：例如「genres 和你的 3 位常聽歌手相同：shoegaze」。
  4. **擴大 genres 的覆蓋率**：MusicBrainz 的使用者 tags 比正式 genres 多。要改 `kg01` 讀出 tags，並趁 JSON dump 還在時重讀一次。
- **限制**：這 2,026 題裡，有 24% 的答案在 KG 裡完全沒有邊，genres 也只有約三分之一有。B4 在這些題目上有 0.657。【12/05 更正】這裡原本寫「不用其他使用者的資料，這些題目的上限本來就低」。實驗 13 的 KG match 在這些題目上有 0.394，所以這句話不成立。genres 沒有時間戳記，見第 7 節已知問題 5。

**實驗 12：CF＋KG 學出來的排序模型**（12/04～05，validation；`scripts/cf_kg_ltr_tune.py`、`reports/cf_kg_ltr_tuning_val.md`／`.json`）

- **為什麼實驗 10 的公式沒用**：fusion、rrf、logistic 都是每一題、每一位候選用同一個權重把 KG 加上去。可是每題約有 21 位候選有路徑，大多不是答案；整體來看，把有路徑的候選往前推，推錯的比推對的多，所以選出來的權重都接近 0，結果就是 B4。要贏 B4，KG 必須「看情況」才加分：B4 很有把握的題目不要動；B4 沒把握、路徑又特別可信的時候才動。這種有條件的規則，要用能學交互作用的模型，例如決策樹。
- **模型**：LightGBM 的 LambdaRank。
  - 每題的 100 位候選是一組，模型直接最佳化每組的 NDCG@10，也就是答案排得越前面越好。
  - **從 B4 出發**：最後的分數 ＝ 2 ×（B4 分數在該題內的 z 分數）＋ 模型的輸出（LightGBM 的 `init_score`）。模型只學「要在 B4 上修正多少」；特徵沒有用的時候，修正量接近 0，排序就是 B4。
  - 超參數固定寫在程式裡，沒有搜尋：學習率 0.03、每棵樹最多 15 片葉子、每片葉子至少 200 位候選、L2 1.0。樹的數目用 early stopping 決定：訓練題目中固定的 20% 拿來看，100 輪沒有進步就停。最終模型的 clean 是 101 棵樹，clean_kg_match 是 262 棵。
- **特徵**：每位候選一列，全部來自 `data/inputs/`。KG 一律用該 split 自己的截止日：validation 用 `kg_paths_val` 和 `ok_strict_val`，test 用 `kg_paths_test` 和 `ok_strict`。

| 組 | 特徵 | 想抓什麼 |
|---|---|---|
| cf（6 個） | B4 分數（除以該題最高分、取 ln、題內名次、題內 z 分數）、該題第 1 名和第 2 名的分數比、分數分布的熵 | B4 對這題有多確定。很確定的題不要動 |
| kg（18 個） | 實驗 10 的路徑特徵（8 種路徑各幾條、路徑分數的總和與最高分、找到的路徑總數、有沒有路徑）、KG 名次、KG 分數除以題內最高分、題內有路徑的候選數、題內最高的 KG 分數、候選的歌手邊數和廠牌邊數 | 路徑本身，以及這題的路徑多不多 |
| **cf_over_kg（3 個，新）** | 候選在 KG 上 1 步的鄰居（團員、合作、共同掛名等），這位使用者的 CF 鄰居聽了多少：B4 對每位鄰居的分數 × 關係權重（團員 1.0、合作 0.9、共同掛名 0.8、其他 0.3），取總和與最大值（都除以題內最高的 B4 分數），以及有被聽到的鄰居數 | 冷門候選只有 3–22 位聽眾，B4 的共同收聽很稀疏。借用它在 KG 上鄰居的共同收聽，等於讓 CF 的訊號沿著 KG 擴散過來 |
| **endpoints（4 個，新）** | 路徑的起點（使用者喜歡的歌手）：起點 2024 年最少有幾位聽眾、使用者聽起點最多幾次（取 ln）、有沒有起點本身也是冷門歌手（3–22 位聽眾）、有幾個不同的起點 | 一樣是一條路徑，從「他常聽、很少人聽的歌手」連過來，比從「大家都聽的歌手」連過來有說服力。`kg04` 的路徑分數只用了播放次數，沒有用起點有多冷門 |
| **confirm（2 個，新）** | 每條路徑的兩端（候選和起點）在 2024 年有沒有共同聽眾：B4 對這一對歌手的共同收聽分數，取最大值（除以題內最高的 B4 分數），以及有共同聽眾的路徑比例 | KG 說有關係、聽眾也重疊，比較可信；同一個廠牌但沒有任何共同聽眾，多半是雜訊（第 7 節已知問題 1） |
| extra（8 個，只在 `full`） | 2024 年的聽眾數和播放數、他喜歡幾位歌手、genres 和他常聽歌手的重疊（依播放次數加權）、符合的 genres 數、有沒有 genres、同地區的喜歡歌手數、有沒有地區 | 熱門度和 genres。genres、地區沒有時間戳記（已知問題 5），所以不放進 clean |
| **kg_match（16 個，12/05 加入。`clean_kg_match` 全用，報告主版本 `clean_kg_match_no_undated` 只用有時間戳記的 6 個）** | KG match（實驗 13）的 16 個特徵：候選和他 2024 年聽過的所有歌手之間的連結（直接相連、連到同一位歌手、在同一個廠牌），以及候選自己、它的 KG 鄰居、它的廠牌夥伴的 genres、地區、年代、名字的文字，還有候選自己的類型（個人或團體），在他聽的歌手裡比隨機挑冷門歌手時常見幾倍（取 log） | 舊的路徑特徵只看每位候選最強的 3 條路徑，五分之四的候選沒有路徑。KG match 拿候選和他聽過的所有歌手比，大多數候選都有東西可以比。genres、地區、年代、類型沒有時間戳記（已知問題 5） |

  `clean` ＝ cf＋kg＋三組新訊號，共 33 個特徵；`full` ＝ clean＋extra，共 41 個；`clean_kg_match` ＝ clean＋kg_match，共 49 個，12/05–12/08 是主版本（3.5 節第 4 步），12/09 起是敏感度分析。`clean_kg_match_no_undated` ＝ clean_kg_match 拿掉用到 genres、地區、年代、類型的 10 個特徵（已知問題 5），共 39 個；12/08 是 test 的對照，12/09 起是報告的**主版本**（time-valid）。

- **怎麼評**：只用 validation 的答案，test 完全沒有碰。
  1. **5-fold 交叉驗證**，涵蓋全部 3,743 題：題目用固定種子 2026 分成 5 份，每次用 4 份訓練、評剩下那份。所以每一題都由沒看過這題答案的模型打分。
  2. **和實驗 10 一樣的檢查**：用前 1,000 題以外的 2,743 題訓練，前 1,000 題只評一次。
  3. **最終模型**用全部 3,743 題：2,995 題用來訓練，748 題用來決定樹的數目。存成 `reports/cf_kg_ltr_<版本>_model.txt`，test 用它。
  - 和 B4 的比較都用 paired bootstrap（2,000 次、種子 2026，和 `eval_subset.py` 相同）。用 `eval_subset.py --compare` 重算交叉驗證的預測檔，數字完全一樣。

- **結果：5-fold 交叉驗證**（全部 3,743 題）。最後一欄是「這邊中、B4 沒中」和「B4 中、這邊沒中」的題數。

| 版本 | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | 這邊中／B4 中 |
|---|---|---|---|---|---|
| B4 | 0.716 | 0.480 | — | — | — |
| clean | 0.728 | 0.491 | +0.012 [0.005, 0.020] | +0.011 [0.006, 0.017] | 131／85 |
| full | 0.732 | 0.495 | +0.016 [0.008, 0.024] | +0.015 [0.011, 0.021] | 141／81 |
| **clean_kg_match** | **0.746** | **0.503** | **+0.030** [0.020, 0.039] | **+0.024** [0.017, 0.030] | 244／133 |
| clean_kg_match_no_undated（12/09 起的報告主版本） | 0.735 | 0.497 | +0.019 [0.010, 0.028] | +0.017 [0.011, 0.023] | 182／112 |

- **這些數字是 12/05 在 Windows 上重新訓練的**，四個版本一起訓練。clean 的 33 個特徵，程式從 12/04 起沒有改過，後來只在最後加上 KG match 的欄位。12/04 的程式在 Linux 上，clean 是 0.731；同一份程式在這台 Windows 上是 0.728，12/05 的程式也是 0.728。所以差別來自平台（作業系統和套件），不是程式改了。是哪一步造成的，沒有追到；同一台機器上重跑，結果完全一樣。LightGBM 的結果對很小的擾動也會動。把每個特徵乘上 1 + 10⁻¹³ 等級的亂數，同一個種子的 clean 就在 0.726 到 0.729 之間（程式未放進 repo）。這只說明差別可以有多大，不說明換平台的原因。所以比較版本要看下面換種子的平均。

- **前 1,000 題的檢查**（用其餘 2,743 題訓練）：

| 版本 | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] | 這邊中／B4 中 |
|---|---|---|---|---|---|
| B4 | 0.721 | 0.482 | — | — | — |
| clean | 0.733 | 0.490 | +0.012 [0.001, 0.023] | +0.008 [0.001, 0.016] | 22／10 |
| full | 0.743 | 0.494 | +0.022 [0.008, 0.037] | +0.013 [0.003, 0.022] | 38／16 |
| clean_kg_match | 0.755 | 0.499 | +0.034 [0.013, 0.054] | +0.018 [0.005, 0.031] | 71／37 |
| clean_kg_match_no_undated（報告主版本） | 0.748 | 0.499 | +0.027 [0.009, 0.045] | +0.017 [0.006, 0.029] | 54／27 |

- **每組訊號的貢獻**（5-fold 交叉驗證，`--ablation`）：

| 特徵 | HR@10 | NDCG@10 | HR@10 vs B4 [95% CI] | NDCG@10 vs B4 [95% CI] |
|---|---|---|---|---|
| 只有 cf | 0.716 | 0.478 | −0.001 [−0.002, 0.001] | −0.002 [−0.004, −0.0002] |
| cf＋kg（舊的路徑特徵） | 0.720 | 0.482 | +0.004 [−0.002, 0.011] | +0.002 [−0.003, 0.007] |
| cf＋kg＋cf_over_kg | 0.719 | 0.485 | +0.003 [−0.004, 0.011] | +0.005 [0.000, 0.011] |
| cf＋kg＋endpoints | 0.725 | 0.489 | +0.009 [0.001, 0.016] | +0.009 [0.004, 0.014] |
| cf＋kg＋confirm | 0.723 | 0.486 | +0.007 [0.000, 0.015] | +0.006 [0.001, 0.011] |
| clean（三組都加） | 0.728 | 0.491 | +0.012 [0.005, 0.020] | +0.011 [0.006, 0.017] |
| full | 0.732 | 0.495 | +0.016 [0.008, 0.024] | +0.015 [0.011, 0.021] |
| cf＋kg_match（不用 kg 和三組新訊號） | 0.741 | 0.497 | +0.025 [0.015, 0.033] | +0.017 [0.011, 0.023] |
| clean_kg_match | 0.746 | 0.503 | +0.030 [0.020, 0.039] | +0.024 [0.017, 0.030] |
| clean_kg_match，不用候選自己的 genres、地區、年代、類型 | 0.742 | 0.501 | +0.026 [0.016, 0.035] | +0.021 [0.015, 0.028] |
| clean_kg_match，genres、地區、年代、類型都不用（連 KG 鄰居和廠牌夥伴的也不用） | 0.735 | 0.497 | +0.019 [0.010, 0.028] | +0.017 [0.011, 0.023] |

- **穩定度：換 5 種分組方式重做交叉驗證**（種子 1–5。分組和 early stopping 用的題目都換，LightGBM 自己的種子不變；12/05 在 Windows 上做，程式未放進 repo）。連同上面種子 2026 那次，共 6 次：

| 特徵 | HR@10 vs B4：平均（最小～最大） | 顯著的次數 | NDCG@10 vs B4：平均（最小～最大） | 顯著的次數 |
|---|---|---|---|---|
| cf＋kg（舊的路徑特徵） | +0.004（+0.002～+0.007） | 0／6 | +0.002（−0.001～+0.004） | 0／6 |
| clean | +0.011（+0.007～+0.013） | 6／6 | +0.010（+0.007～+0.012） | 6／6 |
| full | +0.011（+0.009～+0.016） | 6／6 | +0.012（+0.009～+0.015） | 6／6 |
| **clean_kg_match** | **+0.029（+0.027～+0.031）** | 6／6 | **+0.025（+0.022～+0.027）** | 6／6 |
| clean_kg_match，genres、地區、年代、類型都不用（`clean_kg_match_no_undated`，報告主版本） | +0.018（+0.015～+0.022） | 6／6 | +0.017（+0.012～+0.020） | 6／6 |

  - clean_kg_match 和 clean 用同樣的分組比，6 次都顯著比較好：HR@10 平均多 +0.018（+0.014～+0.022），NDCG@10 平均多 +0.015（+0.012～+0.020）。
  - 上面主表用的種子 2026，在 clean 和 clean_kg_match 都是六次裡的第 3 名，接近平均。
  - 用到沒有時間戳記屬性的 10 個特徵都不用時，6 次都顯著勝過 B4，也都比 clean 高（平均多 0.008）。clean_kg_match 比 B4 多出來的部分，要靠這些屬性的比例在 23% 到 45% 之間，平均 37%。
  - 特徵定義的小改動也會讓數字動 0.004–0.005。廠牌邊數原本算「不同的廠牌數」，為了和 `n_label_edges` 用同一個定義，改成算列數，clean 就從 0.726 變成 0.731（12/04，Linux）。換平台也一樣，見主表下面。所以各組訊號之間 ±0.005 以內的差別，不要拿來解讀。

- **模型改了什麼、改在哪裡**（交叉驗證的預測和 B4 比，程式未放進 repo）：

| | clean | clean_kg_match |
|---|---|---|
| 每題換掉 B4 前 10 名中的幾位 | 1.3 | 2.3 |
| 前 10 名完全沒動的題目 | 23% | 4% |
| 換進來的候選有 KG 路徑的比例 | 65% | 47% |
| 答案有路徑的 1,717 題（B4 0.785） | 0.825（多中 100、少中 32） | 0.838（多中 137、少中 46） |
| 答案沒有路徑的 2,026 題（B4 0.657） | 0.647（多中 31、少中 53） | 0.667（多中 107、少中 87） |
| 答案在 B4 第 11–20 名的 446 題，救回幾題 | 104 | 193 |
| 答案在 B4 第 21–30 名的 211 題，救回幾題 | 19 | 37 |
| 答案在 B4 第 31 名以後的 406 題，救回幾題 | 8 | 14 |
| 答案在 B4 前 10 名的 2,680 題，掉出去幾題 | 85 | 133 |

  - clean 只在答案有路徑的題目進步；答案沒有路徑的題目反而變差（0.657 → 0.647），這是它的代價。加上 KG match 的特徵以後，沒有路徑的題目不再變差（0.667）。KG match 拿候選和他聽過的所有歌手比，不需要路徑。
  - 最終模型的特徵重要度（split gain）：clean 裡 B4 自己的特徵佔 64%，三組新訊號合計 16%，其餘是舊的路徑特徵和邊數。單一特徵裡，KG 相關的前幾名是 KG 分數除以題內最高分 5%、起點最少聽眾數 4%、被聽到的 KG 鄰居數 4%、廠牌邊數 4%、KG 名次 3%、路徑兩端的共同收聽 3%。clean_kg_match 裡 B4 的特徵佔 44%，KG match 的 16 個特徵合計 36%，前三名是候選自己的 genres 4%、候選自己的地區 4%、廠牌夥伴的地區 4%。報告主版本 clean_kg_match_no_undated 裡 B4 的特徵佔 56%，KG match 的 6 個特徵合計 19%，路徑特徵和邊數 13%，三組新訊號 13%；KG 相關的前三名是同廠牌的連結 5%、經過同一位歌手的連結 5%、廠牌夥伴名字的文字 4%（`reports/cf_kg_ltr_tuning_val.json` 的 `gain_share`）。
  - 【12/05 更正】這裡原本寫「模型主要用 B4 的確定程度決定要不要動」，證據不夠。把題目依 B4 分數分布的熵分成五組，clean 在 B4 最沒把握的一組平均換 1.6 位，最有把握的一組也換 1.0 位。進步最多的是中間那組（+0.032），最沒把握的那組是 −0.001。
- **解讀**：
  - 只給 B4 自己的特徵，模型學不到東西（−0.001）。所以進步不是把 B4 的分數重新縮放來的，是 KG 特徵帶來的。
  - 只加舊的路徑特徵（實驗 10 用的那些），平均只多 0.004，6 次都不顯著，和實驗 10 一致：只知道「有幾條路徑、分數多高」不夠。
  - 三組新訊號各自加，進步都在 +0.003 到 +0.009 之間，彼此的差別在雜訊範圍內；三組一起加最多，而且換分組方式每次都顯著。它們回答的是同一件事的不同面向：**這條路徑可不可信**。起點是不是他真的常聽、很少人聽的歌手；路徑兩端有沒有共同聽眾；候選在 KG 上的鄰居有沒有被口味相近的人聽。
  - full 再加熱門度和 genres，在種子 2026 比 clean 多一點（HR@10 +0.004、NDCG@10 +0.004）。換 6 種分組方式，兩者的 HR@10 平均都比 B4 多 0.011，所以這點差別在雜訊範圍內。clean 不用 genres，因為 genres 沒有時間戳記。
  - **KG match 的特徵加得最多。** 只給 B4 的特徵加上 KG match 的 16 個特徵，就是 0.741，比 clean 的 0.728 還高。兩者一起，也就是 clean_kg_match，是 0.746；換 6 種分組方式，它每次都顯著勝過 clean。KG match 拿候選和他聽過的所有歌手比，舊的路徑特徵只看每位候選最強的 3 條路徑。不過 KG match 的特徵多出來的部分，大半靠沒有時間戳記的 genres、地區、年代、類型。用到它們的 10 個特徵都不用時是 0.735（見資料洩漏檢查）。
- **資料洩漏檢查**：
  - **找到一個洩漏，已修正**：最早的原型（雲端上的分析程式）裡，候選的歌手邊數、廠牌邊數直接讀 `kg/artist_attributes.parquet` 的 `n_artist_edges`、`n_label_edges`。這兩欄用的是 test 的截止日（2025-07-01），validation 用了，等於看得到 2025 上半年補進去的邊：兩種截止日算出來的邊數不一樣的，答案有 26.1%，錯誤選項只有 20.7%。
    - repo 版改成依 split 從邊表重算：定義相同，只換截止日。在 test 上重算的結果和那兩欄完全一樣（抽 200 題、17,193 位候選核對過）。
    - 影響：把有洩漏的邊數換回去、其他都不變，重跑交叉驗證，HR@10 −0.004 [−0.009, 0.001]、NDCG@10 −0.002 [−0.004, 0.001]，沒有被墊高。所以原型的結論不變，但數字以這裡為準。
  - **其他輸入逐項檢查過，沒有問題**：
    - 答案：只有 `cf_kg_ltr_tune.py` 會讀，只讀 `answers_val`，當訓練的標籤。交叉驗證的每一題都由沒看過它答案的模型打分。test 的答案完全沒有讀。
    - 聽歌紀錄、熱門度：只用 2024 年（`user_history_2024/`、`artist_popularity_2024.parquet`），早於 validation 和 test。
    - KG：路徑和邊都依 split 用自己的截止日。共同掛名邊來自 2024 年以前的聽歌紀錄，兩個截止日都適用。
    - 特徵裡沒有使用者 ID，模型記不住「這個人」。同一位使用者在 validation 的答案，也不會出現在他 test 題目的特徵裡，因為特徵只用 2024 年的資料。
    - KG match 的特徵（12/05 加入）：和 `kg_match.py` 用同一份程式算，只讀 `data/inputs/`，KG 依 split 用自己的截止日，不讀答案。16 個特徵裡，有 10 個用到沒有時間戳記的 genres、地區、年代、類型（已知問題 5）：候選自己的 4 個，以及 KG 鄰居和廠牌夥伴的 6 個。只拿掉候選自己的 4 個是 0.742。10 個都拿掉是 0.735，比 B4 多 +0.019 [0.010, 0.028]，比 clean 只多 0.006。所以 clean_kg_match 比 B4 多出來的 0.030 裡，約 0.011（三分之一）要靠這些屬性；KG match 的特徵比 clean 多出來的部分，大半靠它們。換 6 種分組方式，這兩個比例平均是 37% 和 58%（穩定度表下面）。最終模型裡，這 10 個特徵佔 split gain 的 25%。
  - **要寫進報告的限制**：
    - **validation 的數字會稍微偏樂觀。** 要不要加三組新訊號和 KG match 的特徵、「從 B4 出發」和它的倍數（試過不從 B4 出發、×2、×8，選 ×2），都是看過 validation 的交叉驗證結果才決定的；LightGBM 的超參數只設過一次、沒有搜尋。前 1,000 題也包含在設計時用的交叉驗證裡，不是獨立的保留集。真正的檢驗只有 test。
    - B4 的參數也是在完整 validation 上選的，兩邊都偏樂觀，比較還算公平。
    - genres、地區、年代、類型沒有時間戳記，用在 full 和 clean_kg_match。clean_kg_match 比 B4 多的 0.030 裡，約 0.011 要靠它們（見上面的資料洩漏檢查）。
- **test 的結果見實驗 14**（12/08，照 3.5 節第 4 步跑一次）。

**實驗 13：KG match，以及把它寫進 prompt 的 `match`**（12/04～05，validation；`scripts/kg_match_tune.py`、`reports/kg_match_tuning_val.md`／`.json`、`reports/eval_subset_kg_match_val_vs_kg_only_val.json`）

- **為什麼做**：KG-only 只看每位候選最強的 3 條路徑。79% 的候選沒有路徑，全部同分，54% 的答案也在裡面。而且路徑只說連得到，沒說口味合不合。實驗 11 已經看到 genres 有用，這裡把 KG 的其他資訊也一起用上。
- **做法**：拿候選和使用者 2024 年聽過的**所有**歌手比。算式和一題完整的例子在[專案說明 7.3 節](docs/專案說明.md#73-kg-match拿候選和他聽過的所有歌手比)。
  - 每位聽過的歌手有一個權重。播放次數越多、聽眾越少，權重越高。
  - 3 個特徵看連結：候選和他聽過的歌手有直接關係、經過另一位歌手相連、在同一個廠牌。
  - 13 個特徵看比對：候選的 genres、地區、年代、名字的文字、類型，在他聽過的歌手裡比一般冷門歌手常見幾倍。59% 的候選自己沒有 genres，所以前四種也看候選在 KG 上的相關歌手和同廠牌的歌手。
  - LightGBM 把 16 個特徵變成一個分數。每個特徵都加上單調限制：特徵變大，分數不會變低。這讓分數和印出來的證據方向一致，但擋不住「少了資料，分數反而變高」（第 7 節已知問題 8）。
- **怎麼評**：5-fold 交叉驗證，每一題都由沒看過它答案的模型打分。樹的數目（500）用前 1,000 題以外的 2,743 題選，其他超參數沿用實驗 12，沒有搜尋。test 完全沒有碰。

| 版本 | HR@10 | NDCG@10 | 答案在前 30 名 | 前 1,000 題的 HR@10 |
|---|---|---|---|---|
| KG-only | 0.346 | 0.220 | 0.526 | 0.345 |
| **KG match** | **0.588** | **0.381** | **0.816** | **0.589** |
| 不訓練，把 genres、地區、年代的 9 個特徵直接加起來 | 0.524 | 0.333 | 0.769 | 0.503 |
| 只用 3 個連結特徵 | 0.433 | 0.291 | 0.588 | 0.426 |
| 只用 13 個比對特徵 | 0.555 | 0.353 | 0.799 | 0.540 |
| 不用候選自己沒有時間戳記的屬性（已知問題 5） | 0.524 | 0.344 | 0.767 | 0.535 |
| 不用共同掛名的關係（已知問題 7） | 0.559 | 0.364 | 0.795 | 0.545 |
| 權重不除以聽眾數 | 0.548 | 0.351 | 0.787 | 0.531 |
| 對照：每題換成別人的聽歌紀錄 | 0.116 | 0.052 | 0.331 | 0.123 |

- **解讀**：
  - 和 KG-only 的差距是 +0.242，95% CI [0.226, 0.258]。KG-only 沒有訓練，KG match 有，所以也要看「不訓練」那一列。同一個 KG，直接加總就有 0.524。
  - 換成別人的聽歌紀錄以後只剩 0.116，接近亂猜。所以分數來自這個人的口味，不是某些歌手本來就容易當答案。
  - 以前沒有路徑可看的題目進步最多。B4 還是比較準，但兩者猜中的題目不完全相同：330 題只有 KG match 猜中，809 題只有 B4 猜中。

| HR@10 | 答案有路徑（1,717 題） | 答案沒有路徑（2,026 題） |
|---|---|---|
| KG-only | 0.736 | 0.016 |
| KG match | 0.817 | 0.394 |
| B4（參考） | 0.785 | 0.657 |

- **`match` prompt**（`llm_rank.py --method match`）：只列 KG match 的前 30 名。候選底下寫出事實、連結，以及周圍歌手最常見的 genres 和地區，符合和不符合口味的都寫。清單前面多一段口味摘要，而且規定理由只能用印出來的內容。真實的例子在[專案說明 8.4 節](docs/專案說明.md#84-match改給-kg-match-挑的-30-位和文字證據)。
  - **還沒在 Llama-3.1-8B 上跑。** 目前只用假的伺服器確認過 prompt 和解析正確。
  - 不是每位候選都有東西可以寫。前 30 名裡，57% 沒有連結，35% 沒有周圍的資料，7% 三種都沒有。三種都沒有的會寫明沒有資料。
  - 比較對象是同一批 1,000 題上的 KG match，HR@10 是 0.589。`match` 贏不過它的話，比較好的用法是由 KG match 排名，LLM 只寫理由。
- **`match` 要贏過 KG match 並不容易**（validation；`scripts/diagnose_match.py`、`reports/diagnose_match_val.md`）：
  - **換進來的人要比隨機準大約 2 倍，才不會輸。** KG match 的第 11–30 名還有 22.8% 的答案。換掉前 10 名的最後 3 位會失去 6.8% 的題目，從第 11–30 名隨機換 3 位進來只補回 3.4%。
  - **以前的 LLM 版本做不到。** 它們也會選到 KG match 第 11–30 名的人。選中答案的次數和隨機比，Llama 的 10 個版本是 0.8–1.3 倍，gpt-4.1-mini 是 1.2 倍，gpt-6-luna 是 1.4 倍。每個版本只選中 19–35 次，所以 1.4 倍也不能確定比隨機好。
  - **以前的 LLM 版本看不出有 KG match 不知道的資訊。** 把它們的排名加進 KG match，用交叉驗證學權重，HR@10 的變化是 −0.008 到 +0.001，沒有一個顯著進步。同樣的做法加 B4 是 +0.146，所以這個量法抓得到有用的資訊。
  - **只靠印出來的文字，不用模型也能到 0.506。** 做法是在同一批 1,000 題的前 30 名裡，不看順序和機率，把印出來的倍數和連結數加起來排名。亂挑 10 位是 0.272。
  - 這些版本都沒看過 `match` 的證據，所以 `match` 能不能贏還是要實際跑。
- **限制**：
  - 特徵的設計和兩個常數（平滑用的 1、聽眾數的平方根）都是看過 validation 的成績才決定的，所以 validation 的分數會稍微偏高。正式成績要看 test。
  - 候選自己的 genres、地區、年代、類型沒有時間戳記（已知問題 5）。不用它們時是 0.524。KG 鄰居和廠牌夥伴的同樣屬性也沒有時間戳記，這裡沒有拿掉。只用 3 個連結特徵（KG 的邊，都依截止日過濾）是 0.433。
  - 地區沒有合併成國家，例如瑞典的城市不會算成瑞典。

**實驗 14：KG match 和 CF＋KG 排序模型的 test**（12/08；`scripts/run_test_kgmatch_cfkg.ps1`、`reports/eval_kg_match_test.json`、`reports/eval_cf_kg_ltr_*_test.json`、`reports/eval_subset_kg_match_test_vs_kg_only_test.json`、`reports/eval_subset_cf_kg_ltr_*_test_vs_*_test.json`）

- **怎麼跑**：照 3.5 節第 4 步事先寫好的版本、主要指標和判準，在 Windows 上一次跑完。
  - 用 commit 好的模型檔，lightgbm 4.7.0，沒有重新訓練。
  - KG match 用以全部 validation 訓練的 `final` 模型。
  - test 共 3,656 題，每個方法都沒有缺題或格式錯誤。
- **從此不能再改**：這些方法的設定、模型檔、`kg_match.py` 和 `data/inputs/`。

| 方法 | validation HR@10 | test HR@10 | test NDCG@10 | validation → test |
|---|---|---|---|---|
| Random | 0.103 | 0.099 | 0.045 | −0.004 |
| MostPop | 0.110 | 0.109 | 0.048 | −0.001 |
| KG-only | 0.346 | 0.339 | 0.211 | −0.007 |
| **KG match** | 0.588 | **0.552** | **0.355** | −0.036 |
| B4 | 0.716 | 0.656 | 0.418 | −0.060 |
| clean | 0.728 | 0.672 | 0.431 | −0.056 |
| full | 0.732 | 0.675 | 0.435 | −0.057 |
| **clean_kg_match_no_undated（報告主版本，12/09 起）** | 0.735 | **0.681** | **0.438** | −0.054 |
| clean_kg_match（12/08 的主版本，現在是敏感度分析） | 0.746 | 0.695 | 0.450 | −0.051 |

validation 的數字：KG-only、B4 是直接評分（設定也在 validation 上選）；KG match 和 CF＋KG 是 5-fold 交叉驗證（種子 2026）。

- **配對比較**（test 3,656 題，paired bootstrap 2,000 次、種子 2026）：

| 比較 | test HR@10 差距 [95% CI] | test NDCG@10 差距 [95% CI] | 這邊中／對方中 | validation 的 HR@10 差距 |
|---|---|---|---|---|
| KG match vs KG-only | +0.213 [0.196, 0.230] | +0.145 [0.134, 0.156] | 964／185 | +0.242 [0.226, 0.258] |
| **clean_kg_match vs B4（事先定的判準）** | **+0.039 [0.029, 0.049]** | **+0.032 [0.025, 0.039]** | 266／124 | +0.030 [0.020, 0.039] |
| clean vs B4 | +0.016 [0.009, 0.024] | +0.013 [0.009, 0.018] | 128／70 | +0.012 [0.005, 0.020] |
| full vs B4 | +0.019 [0.011, 0.026] | +0.018 [0.013, 0.022] | 137／69 | +0.016 [0.008, 0.024] |
| **clean_kg_match_no_undated vs B4（12/09 起的報告主結果）** | **+0.025 [0.016, 0.035]** | **+0.021 [0.015, 0.026]** | 179／87 | +0.019 [0.010, 0.028] |
| clean_kg_match vs clean（KG match 的特徵加了多少） | +0.023 [0.014, 0.032] | +0.019 [0.013, 0.024] | 192／108 | +0.017 |
| clean_kg_match vs no_undated（沒有時間戳記的屬性加了多少） | +0.014 [0.006, 0.022] | +0.012 [0.007, 0.016] | 145／95 | +0.011 |
| no_undated vs clean（有時間戳記的 6 個 KG match 特徵加了多少，12/09 補算） | +0.009 [0.003, 0.016] | +0.007 [0.004, 0.011] | 89／55 | +0.006 |

  validation 欄是種子 2026 的交叉驗證；最後三列在 validation 上沒有做配對比較，只有差距。

- **解讀**：
  - **12/09 起，報告的主結果改用 `clean_kg_match_no_undated`。** 它比 B4 多 +0.025 [0.016, 0.035]，同一個判準也達到。換的原因是 12/08 的評審指出主結果用了沒有時間戳記的屬性。這是看過 test 以後的決定，所以換成分數較低的版本，兩個版本都寫進報告。
  - **事先定的判準達到了。** 12/08 的主版本 `clean_kg_match` 比 B4 多 +0.039，95% 信賴區間 [0.029, 0.049] 整個大於 0；NDCG@10 也顯著（+0.032）。三個對照版本也都顯著勝過 B4。
  - **進步在 test 上沒有縮小。**
    - 四個版本比 B4 多的幅度，都和 validation 差不多或更大：主版本 +0.030 → +0.039，clean +0.012 → +0.016。
    - 所以設計時看過 validation 造成的偏樂觀，看起來沒有灌水「比 B4 多多少」。
    - 絕對分數則和 B4 一起掉了 0.05–0.06：排序模型從 B4 出發，B4 在 test 上變弱，它也跟著變弱，但加上去的修正保留了下來。
    - 進步為什麼反而稍微變大，只有一次 test，不能下結論。一種可能是 test 離 2024 年的聽歌紀錄更遠，共同收聽的訊號比較弱，KG 的修正相對更有用。
  - **四個版本的順序和 validation 一樣**：clean < full < no_undated < clean_kg_match。
  - **KG match 的特徵是最主要的進步來源。** clean_kg_match 比 clean 多 +0.023 [0.014, 0.032]。
  - **沒有時間戳記的屬性**（已知問題 5）。
    - 主版本比不用它們的版本多 +0.014 [0.006, 0.022]，佔主版本比 B4 多出部分的 35%；validation 約 37%。
    - 不用它們的版本仍顯著勝過 B4（+0.025），也顯著勝過 clean（+0.009 [0.003, 0.016]，12/09 補算）。
    - 報告兩個都寫：主結果是不靠這些屬性的 +0.025，加上這些屬性的 +0.039 當敏感度分析（12/09 決定）。
  - **KG match**：
    - test 0.552，比 KG-only 多 +0.213 [0.196, 0.230]。964 題只有 KG match 猜中，185 題只有 KG-only 猜中。
    - 它是目前不用共同收聽矩陣的方法裡最好的（Llama 的 `match` 比它差，實驗 15）；但它用到了每位歌手的聽眾數和共同掛名邊，見已知問題 7。
    - 從 validation 到 test 掉了 0.036，比 KG-only 的 0.007 多。可能是 validation 偏樂觀：特徵和常數是看過 validation 才定的（實驗 13 的限制）。只有一次 test，分不出原因。
    - 和 B4 比仍低 0.104，但它不需要其他使用者的共同收聽。
- **注意**：
  - 這是這些方法唯一一次 test。之後不能依這些結果改任何設定，也不能依 test 的切片做設計上的決定（第 7 節已知問題 10）。
  - 切片分析可以做，但只能當描述，報告要寫明。例如依答案有沒有路徑切開。

**實驗 15：Llama 的 `match`，以及 CF＋KG＋LLM**（12/08～09，Kaggle；`kaggle/llama_match_kaggle.ipynb`、`scripts/llm_stack.py`、`reports/llm_run_match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16_*.json`、`reports/*_plus_match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16_val.json`、`reports/eval*match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16*_test*.json`、`reports/diagnose_match_val.md`、`reports/kaggle_run_info_match_fp16.json`）

- **怎麼跑**：做法、設定和事先寫好的 test 判準在 3.5 節第 5 步。
  - 組內借不到 GPU，Llama 在 Kaggle 的 T4 ×2 上跑。T4 沒有 BF16，所以用 FP16，其他照第 1 節。
  - 同一份 Llama 回答給兩個方法用。`match` 讓 Llama 看 KG match 的前 30 名，最多換掉前 10 名裡的 3 位。CF＋KG＋LLM 在排序模型的分數上加「Llama 有選它」和「它在 Llama 前 10 名的名次」，只學三個權重，排序模型不重新訓練。
  - validation 3,743 題、test 3,656 題都有回答。Kaggle 重新產生的 KG match 排名和已 commit 的逐題一樣。
  - 權重用全部 validation 學好就固定，每個 test 檔只評一次（12/09）。

| 比較 | validation HR@10 差距 [95% CI] | test HR@10 | test HR@10 差距 [95% CI] | test NDCG@10 差距 [95% CI] | 這邊中／對方中（test） |
|---|---|---|---|---|---|
| **no_undated＋Llama vs no_undated（報告主結果）** | −0.0011 [−0.0096, +0.0080] | 0.6835 vs 0.6811 | **+0.0025 [−0.0068, +0.0118]** | +0.0046 [−0.0006, +0.0099] | 154／145 |
| `match` vs KG match | −0.0315 [−0.0417, −0.0214] | 0.5230 vs 0.5517 | −0.0287 [−0.0391, −0.0186] | −0.0153 [−0.0197, −0.0111] | 150／255 |
| clean_kg_match＋Llama vs clean_kg_match | −0.0064 [−0.0136, +0.0008] | 0.6846 vs 0.6947 | −0.0101 [−0.0183, −0.0022] | −0.0055 [−0.0101, −0.0009] | 91／128 |

validation 欄：`match` 是全部 3,743 題直接評分；CF＋KG＋LLM 是 5-fold 交叉驗證，每題的權重都由其他 fold 學。配對比較都是 paired bootstrap 2,000 次、種子 2026。

- **解讀**：
  - **Llama 沒有讓任何一個方法變好。** 報告主結果加上 Llama 後，test 的 HR@10 差距信賴區間包含 0，沒有達到判準。
  - **`match` 在 validation 和 test 都顯著輸給 KG match。**
    - Llama 每題平均把前 10 名換掉 2.8 位，換進來的人命中率只有隨機挑的 1.2 倍。要 2.0 倍才不會虧（`reports/diagnose_match_val.md`）。
    - 約 73% 的題目 Llama 想換超過 3 位，程式只留前 3 位。
  - **加在 `clean_kg_match` 上，test 顯著變差；加在 time-valid 版上接近 0。** validation 上兩個都不顯著。只有一次 test，分不出原因。一種可能是 Llama 主要靠 genres 這類屬性挑人：`clean_kg_match` 已經有這些資訊，time-valid 版沒有。
  - **權重不是 0，HR@10 也沒有進步。** 5 個 fold 學到的 b、c 都在 0.29–0.58 之間，很穩定。學權重時最大化的是答案的機率，不是前 10 名有沒有中。
- **注意**：
  - 這兩個方法用 FP16，不是第 1 節的 BF16。報告要寫明，也不和 BF16 的結果放在同一個比較裡。
  - 加了 Llama 的版本都不算 time-valid。`match` 的 prompt 列出每位候選的 genres、地區、年代、類型，KG match 的排序也用到它們（已知問題 5）。
  - 執行狀況：prompt 平均 2,640 tokens，回答平均 275 tokens，16 題同時送，每題約 70 秒。validation 13 題、test 10 題的回答被 700 tokens 截斷，照規則從文字抓編號、用 KG match 的順序補。整份 notebook 9.3 小時（vLLM 0.35.0，`reports/kaggle_run_info_match_fp16.json`）。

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
3. **但 8B 的 LLM 用路徑的效果，不如直接加總路徑分數。** 它太少選有路徑的候選，而且常推翻 KG 的排序。說明怎麼用、幫它排好序都有幫助，最好的版本仍顯著輸給 KG-only（0.252 vs 0.360）。就算只讓它在 KG 的前 30 名裡重新挑（0.294），再加上結構化 CoT（0.306），也都顯著輸給 KG-only。在 100 位候選的版本裡，看不出它用到了路徑的內容：在有路徑的候選裡隨機挑 10 位，期望值就有 0.261（實驗 6 的補充）。原因之一是**位置偏好**：在 100 位候選的清單裡，模型主要從後段挑人（3.1 實驗 5 的更正）。
4. **有其他使用者的聽歌紀錄時，協同過濾（B4）遠勝所有 LLM 方法和 KG-only。** 主方法的價值要放在能給推薦理由，但理由要先通過人工檢查，因為它會編造連結（實驗 6 的補充）。報告不能寫「KG 方法不需要其他使用者的紀錄」：KG 裡 48.5% 的歌手關係是共同掛名，來自 ListenBrainz 所有使用者的播放紀錄（第 7 節已知問題 7）。
5. **genres 有幫助**（B2 顯著勝過 B1）。多給類型、地區、廠牌（attrs）並沒有比只給 genres 好：HR@10 的差距不顯著，NDCG@10 顯著較差。小模型可能被不相關的欄位干擾。
6. **validation 原本的 KG 有時間洩漏，已修正。** 2025 上半年才補進 MusicBrainz 的關係偏向那些之後被聽的歌手；修正後 validation 和 test 的路徑比例一致，KG-only 只差 0.007（0.346 vs 0.339）。第 2、3 點的 LLM 數字是修正前的，要重跑確認。
7. **CF 準很多。** B4 猜中的題目裡，約一半的答案有 KG 路徑，可以拿來解釋推薦。B4 從 validation 到 test 掉 0.060，KG-only 只掉 0.007，但這不能說明 CF 比 KG 更怕時間變化，因為兩邊拿到的資料不一樣新。test 的 KG 用到 2025-07-01 的關係，B4 還是只有 2024 年的聽歌紀錄。
8. **答案沒有路徑的題目（54%），路徑幫不上，KG 的其他資訊可以。** 更遠的連結大多是雜訊（實驗 11）。KG match 改成比對 genres、地區、年代、相關歌手和同廠牌的歌手，這些題目的 HR@10 從 0.016 到 0.394（實驗 13）。其中 24% 的答案在 KG 裡完全沒有邊，只能靠候選自己的屬性，是 0.358。
9. **KG 可以讓 CF 更準，但不能只看有沒有路徑。** 用同一個權重把 KG 加到 B4 上沒有用（實驗 10）。學出來的排序模型從 B4 出發，加上三組判斷路徑可不可信的訊號：路徑起點是不是他常聽、很少人聽的歌手，路徑兩端有沒有共同聽眾，候選的 KG 鄰居有沒有被口味相近的人聽。validation 交叉驗證 HR@10 0.716 → 0.728，換分組方式平均多 0.011，每次都顯著（實驗 12）。只加「有幾條路徑、分數多高」這類舊特徵，進步很小，換分組方式 6 次都不顯著。再加上 KG match 的 16 個特徵是 0.746，換分組方式平均比 B4 多 0.029、比 clean 多 0.018，每次都顯著；答案沒有路徑的題目也不再變差。不過比 B4 多的部分約三分之一靠沒有時間戳記的屬性，用到 genres、地區、年代、類型的 10 個特徵都不用時是 0.735（已知問題 5）。**test（12/08，只跑一次）也一樣**：報告主版本 `clean_kg_match_no_undated`（time-valid）HR@10 0.656 → 0.681（+0.025 [0.016, 0.035]）、NDCG@10 0.418 → 0.438；加上沒有時間戳記屬性的 `clean_kg_match` 是 0.695（+0.039 [0.029, 0.049]）；clean +0.016。都顯著，比 B4 多的幅度都不小於 validation（實驗 14）。報告不能寫「只在 B4 沒把握時才調整」：validation 上，clean 有 77% 的題目前 10 名有換人，主版本 89%，clean_kg_match 96%。
10. **以前的 KG 表現差，有兩個原因**（實驗 13）。第一，只看每位候選最強的 3 條路徑。KG-only 是 0.346，把候選和他聽過的所有歌手的連結都用上是 0.433。第二，沒有用 KG 裡的 genres、地區和年代。加上這些比對是 0.588，完全不訓練、只把比對的特徵加起來也有 0.524。test 上 KG match 是 0.552、KG-only 是 0.339（+0.213 [0.196, 0.230]，實驗 14）。把這些證據寫進 prompt 能不能讓 LLM 推薦得更準，要等 `match` 在 Llama 上跑完才知道。以前每個 LLM 版本的排名加進 KG match 都沒有幫助，所以報告不要預設 LLM 會贏過 KG match。
11. **同一個 ranker 下，KG match 的證據還是比路徑強**（實驗 19）。報告的 KG match vs KG-only 同時換了證據和 ranker。兩邊都用同一個 LambdaRank 時，6 個有時間戳記的 KG match 特徵比 18 個路徑特徵多 0.092 [0.078, 0.106]；同樣的路徑特徵，學習只比加總多 0.032。兩組合起來又多 0.032，但這是看過 validation 才知道的，只能寫成觀察，方法不改。
12. **讓強路徑直接蓋過 CF＋KG 的排名沒有用**（實驗 20）。報告 §8 原本提的修正，巢狀選出的規則反而少 0.002；照 §8 的寫法（所有 1-hop、via-artist 路徑優先）在 1-hop、via-artist 的答案上多 0.04–0.09，在 label 和沒有路徑的答案上各掉 0.2 以上，整體 −0.144。主版本在 validation 的 1-hop 答案已經有 95.7%，能補的很少。
13. **主版本輸給 B4 的 87 題大多是前十名邊緣的互換**（實驗 21）：57 題答案沒有路徑，B4 排第 8–10 名的有 56 題，主版本排在 11–20 名的有 76 題（中位數 13）。

### 3.3 組員要知道的事

- **目前所有 LLM 結果都只是 validation 前 1,000 題。** 還沒有完整 validation，也還沒有 test；報告的主表要等這兩個跑完。
- **B3 一律用 `--wiki-words 23`。** 這是為了讓 B3 和主方法的 prompt 長度對齊選出來的，換了就要重新對齊。
- **最終主方法暫定 `--hint --order kg`**，輸出名稱是 `main_hint_kgorder`，請組內確認。原版 `main` 要跑完整 validation 和 test，因為 `attrs` vs `main` 是路徑的 ablation；`main_hint`、`main_kgorder` 只需要 1,000 題的結果。`match` 的成績出來以後再定案（3.5 節第 3 步）。
- **B3 的簡介檔不在 git 裡**（`data/processed/wiki_*.jsonl`，太大，在 GPU server 上）。在別台機器跑 B3，要先重跑 `b3_build_wiki.py`，1,000 題約 5.6 萬段。
- **不要拿 test 調任何東西。** test 等所有設定定案後一次跑完。
- **方法的程式只讀 `data/inputs/` 和 `data/processed/`**：`llm_rank`、`b3_build_wiki`、`b4_cf_rank`、`kg_only_rank`、`kg_match`、`cf_kg_hybrid_rank`、`cf_kg_ltr_rank`、`rank_data`。`kg_match`、`cf_kg_hybrid_rank`、`cf_kg_ltr_rank` 另外讀 tune 程式存在 `reports/` 的權重或模型檔。
- **會讀解答的程式有三種**，方法的程式不能 `import` 它們：
  - 出題和檢查：`04`、`05`。
  - 評分和分析：`06_evaluate`、`eval_subset`、`diagnose_picks`。
  - 只讀 validation 的解答：`kg05`、`kg06`、`kg07`、`fam01`、`b4_tune_on_validation`、`cf_kg_hybrid_tune`、`cf_kg_ltr_tune`、`kg_match_tune`、`explain_question`、`diagnose_match`。
- **`kg/artist_attributes.parquet` 的 `n_artist_edges`、`n_label_edges`、`top_labels` 是用 test 的截止日算的。** 在 validation 上直接用，會看到 2025 上半年補進去的邊（實驗 12 的原型就踩到，已修正）。需要邊數時，從 `edges_artist`／`edges_label` 依 split 用 `ok_strict_val`／`ok_strict` 重算，寫法見 `cf_kg_ltr_rank.py`。主要廠牌用 `rank_data.load_attrs(root, artists, split)` 讀，它會依 split 選對的欄位。
- **CF＋KG 排序模型和 KG match 的 test 已在 12/08 照 3.5 節第 4 步跑完**（實驗 14）。特徵、模型檔、參數、`kg_match.py` 和 `data/inputs/` 從此都不能再改，也不要重跑 `cf_kg_ltr_tune.py`、`kg_match_tune.py`。
- **做新版本時一定加 `--name`**（`--hint`／`--order` 會自動改名），否則會蓋掉舊的預測檔。
- **同一個 `--name` 不要同時在兩台機器上跑。** dhlab4、dhlab6 的家目錄是同一個 NAS，兩邊同時寫同一個記錄檔可能互相蓋掉。
  - `main_hint_kgorder_top30_cot_val.jsonl` 的第 807、810 行就壞掉了：一行全是 `\x00`，一行寫到一半。原因可能是兩邊同時寫，或寫入時被中斷。
  - `llm_rank.py` 會略過讀不懂的行。缺的題用同一行指令再跑一次就會補上，預測和評分不受影響。
  - 自己寫程式讀 `outputs/llm_runs/*.jsonl` 時，也要用 try／except 略過讀不懂的行。
- **`--cot` 的回答被截斷時，會用 KG 排序補滿**，那題就等於 KG-only 的答案。看 CoT 的結果時，要一起看報告的 `cut_off_by_max_tokens` 和 `filled_slots`（實驗 7 有分開算）。
- **`B="--base-url ..."` 這個變數只在設定它的終端機有效。** 換 tmux 視窗或換機器都要重設。`localhost:8000` 指的是現在這台機器，vLLM 要開在同一台；`Connection refused` 就是這台沒有 vLLM。
- **同一個分支兩邊都會 push**（現在是 `fix-KG`，12/05 的修改在從它開出來的 `kg-match-prompt`）：Windows 改程式、GPU server 推結果。push 前先 `git pull`。
- **KG 在 `fix-KG` 分支重建過（12/04）**：validation 的路徑用 2025-01-01 截止。用到路徑的 LLM 版本都要重跑。`attrs` 也要重跑，因為 12/05 改了主要廠牌的截止日。B1–B3 的 prompt 沒變，不用重跑。
- **KG-only、B4、KG match、CF＋KG 排序模型的 test 都已經跑過**，這些方法的設定（樞紐門檻、權重、B4 參數、KG match 和排序模型的特徵與模型檔）從此不能再改，否則 test 就用了兩次。
- **Windows PowerShell 會丟掉空字串 `""`**，參數會往前錯位。`kg04` 的第 5 個參數（排除哪些關係）不要用 `""`，用 `none`；`kg05` 不帶參數，直接用預設值。也不要用 `,`，它在 PowerShell 是組陣列的符號。12/04 就因為這樣，date 版的路徑一度蓋掉了主版本的檔案。
- **`--path-strength` 只能在 validation 前 1,000 題和 test 上評**：它的強度數字是用其餘 2,743 題的答案算的。「1 步：家人或伴侶」的標籤 `medium, x3` 不是實測的（0 個答案），報告要註明或改掉。
- **在 tmux 裡 `git push` 會失敗**，因為 VS Code 的登入連線已經過期。在 VS Code 新開的終端機 push，或用 Personal Access Token。不要用 `credential.helper store`，token 會用明文存在 NAS 上的家目錄。

### 3.4 還沒做

| 項目 | 說明 |
|---|---|
| 在 Llama 上跑 `match` | validation 前 1,000 題，和 KG match 的 HR@10 0.589 比（3.5 節第 1 步） |
| 重跑 `main` 系列和 `attrs` | validation 1,000 題：`main`、`main_hint`、`main_kgorder`、`main_hint_kgorder`、`main_hint_kgorder_strength`、`attrs`；選做：`top30` 系列、GPT 版本（3.5 節第 2 步） |
| 完整 validation | B1、B2、B3、attrs、main、main_hint_kgorder，以及選出來的 `match` 版本。B3 要先補寫約 3.7 萬段簡介（val 共 93,278 位候選） |
| test（只跑一次） | 上面的 LLM 方法；KG-only、B4、MostPop、Random、KG match、CF＋KG 排序模型已經有了 |
| 推薦理由幻覺率 | 每個 LLM 方法人工檢查 50 條理由，對照 MusicBrainz 看說的事實對不對。理由在 `outputs/llm_runs/<name>_<split>.jsonl` 的 `reasons` |
| 切片分析 | 依答案有無 KG 路徑（`diagnose_picks.py` 已經有）、依喜歡的歌手數、依 LLM 認不認識答案歌手（`fam01` 要擴充到全部 val 答案） |
| 更強的協同過濾基準（選做） | ridge 迴歸一樣只用 2024 年的聽歌紀錄，完整 validation 是 HR@10 0.724、NDCG@10 0.491，B4 是 0.716、0.480。NDCG@10 的差距顯著，HR@10 的不顯著。程式未放進 repo |
| 補 genres 的覆蓋率（選做） | 3.1 實驗 11 的第 4 項：用 MusicBrainz 的使用者 tags。第 1–3 項已經做進實驗 13。**不能再做了**：會改到 KG match 和實驗 12 的特徵，而它們的 test 已經跑過（實驗 14） |
| 把地區合併成國家（選做） | KG match 現在把城市和國家當成不同的地區。要下載 MusicBrainz 的 `area.tar.xz`（34 MB）。**不能再做了**：理由同上 |
| B3 的簡介依 split 分開寫（選做） | 現在兩個 split 共用一份，材料用 test 的截止日（第 7 節已知問題 4） |
| 廠牌路徑去雜訊 | 先擱置，見第 7 節 |

### 3.5 接下來要做（依順序）

1. **【12/09 改在 Kaggle 用 FP16 跑完，結果見 3.1 實驗 15】在 Llama 上跑 `match`**（validation 前 1,000 題，3.1 實驗 13）。每個版本估計 12–15 分鐘。
   ```bash
   git fetch && git checkout kg-match-prompt && git pull
   pip install -r requirements.txt               # kg_match.py 要用 lightgbm
   python scripts/kg_match.py --split val        # 約 2 分鐘，不用 GPU。產生排名和文字證據
   B="--base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct"
   python scripts/llm_rank.py --method match --split val --limit 1000 --order kg --anchor $B   # 主要版本
   python scripts/llm_rank.py --method match --split val --limit 1000 --order kg $B            # 不限制換幾位
   python scripts/llm_rank.py --method match --split val --limit 1000 $B                       # 隨機順序，不印機率
   python scripts/llm_rank.py --method match --split val --limit 1000 --no-facts $B            # 隨機順序，只有名字
   for m in match_kgorder_top30_anchor match_kgorder_top30 match_top30 match_top30_nofacts; do
     python scripts/eval_subset.py . val outputs/predictions/${m}_val.jsonl $m --compare outputs/predictions/kg_match_val.jsonl
   done
   python scripts/eval_subset.py . val outputs/predictions/match_top30_val.jsonl match_top30 --compare outputs/predictions/match_top30_nofacts_val.jsonl
   python scripts/diagnose_match.py .            # 約 1 分鐘。outputs/predictions/ 裡每個 validation 預測檔都和 KG match 比
   ```
   - **判準先定好**：只看主要版本 `match_kgorder_top30_anchor` 和 KG match。同一批 1,000 題上，KG match 的 HR@10 是 0.589、NDCG@10 是 0.378。`eval_subset.py --compare` 印出的 HR@10 差距，95% 信賴區間整個大於 0 才算贏。
   - 時間不夠就只跑主要版本。另外三個是 ablation，不拿來挑最好的。如果其中一個比主要版本好，要跑完整 validation 再確認。
     - 「不限制換幾位」看模型自己會不會把好的排序改壞。
     - 「隨機順序」看模型只靠印出來的文字能不能排好。亂挑 10 位是 0.272，不用模型、只把印出來的倍數和連結數加起來是 0.506。
     - 「隨機順序」和「只有名字」的差，是文字證據的效果。`for` 後面那一行 `eval_subset.py` 就是比這兩個。
   - `diagnose_match.py` 的最後一張表看兩欄（實驗 13）：
     - `right, x random` 至少要到 2 左右，才可能贏過 KG match。
     - `combined` 的信賴區間整個大於 0，表示 LLM 有 KG match 不知道的資訊。就算 LLM 自己的排名比較差，也值得把兩個排名合起來。
   - 主要版本沒有贏過 KG match，合起來也沒有進步的話，由 KG match 排名，LLM 只負責寫理由。
2. **重跑 `main` 系列和 `attrs`**（validation 1,000 題）。路徑（3.1 實驗 8）和主要廠牌（第 7 節已知問題 4）都修正過。名稱照舊，prompt 變了會自動重問，舊結果在 git 紀錄裡。
   ```bash
   B="--base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct"
   python scripts/llm_rank.py --method main --split val --limit 1000 --hint --order kg $B
   python scripts/llm_rank.py --method main --split val --limit 1000 --hint --order kg --path-strength $B
   python scripts/llm_rank.py --method main --split val --limit 1000 $B
   python scripts/llm_rank.py --method main --split val --limit 1000 --hint $B
   python scripts/llm_rank.py --method main --split val --limit 1000 --order kg $B
   python scripts/llm_rank.py --method attrs --split val --limit 1000 $B
   ```
3. **組內確認主方法版本和報告主軸**（3.2 節），看第 1、2 步的成績決定。KG 前 30 名和結構化 CoT 的版本用修正前的路徑試過，都沒有贏過 KG-only（實驗 7）；它們的指令在 2.4 節。
4. **【12/08 已完成，結果見 3.1 實驗 14】CF＋KG 排序模型：照下面的決定跑 test 一次**（3.1 實驗 12）。不需要 GPU，四個版本各約 3 分鐘。跑完之後，特徵、模型和參數都不能再改。下面的決定都在跑 test 以前寫好：
   - **主版本是 `clean_kg_match`**（12/05 決定加入 KG match 的 16 個特徵）。validation 交叉驗證 HR@10 0.746，比 B4 多 +0.030 [0.020, 0.039]；換 6 種分組方式平均多 +0.029，每次都顯著。
   - **12/09 補記（test 以後）**：報告的主結果改用 `clean_kg_match_no_undated`，原因是評審指出主結果用了沒有時間戳記的屬性。這一步的其他決定是 test 以前寫的，保留原樣；判準不變，兩個版本都達到。
   - **主要指標是 HR@10**，和全專案一樣。NDCG@10 照樣報告。
   - **比較對象**：B4 的 test（HR@10 0.656、NDCG@10 0.418）。
   - **「勝過 B4」的判準**：`eval_subset.py --compare` 的 HR@10 差距，95% 信賴區間整個大於 0。
   - `clean`、`full` 和 `clean_kg_match_no_undated` 也跑、也報告，只當對照，不拿來換主版本。clean 和主版本的差距，就是 KG match 的特徵在 test 上的效果。
   - `clean_kg_match_no_undated` 完全不用沒有時間戳記的屬性（第 7 節已知問題 5）。用同一個判準看它有沒有勝過 B4，結果寫進報告。它和主版本的差距，就是這些屬性在 test 上加了多少。
   - 不管 test 的結果如何，都照實寫進報告。
   - **`kg_match.py` 和 `data/inputs/` 從現在到報告交出都不要改。** 特徵來自它們（KG、歌手屬性、聽歌紀錄）。改了，這一步的 test 就重現不了。3.4 節的「補 genres 的覆蓋率」和「把地區合併成國家」都會改到它們。
   - 真的要改，只能在這一步的 test 之前。改完先重跑 `python scripts/cf_kg_ltr_tune.py . --ablation`（只用 validation），更新實驗 12 的數字，再跑 test。`cf_kg_ltr_rank.py` 會擋下改過的 `kg_match.py`，擋不到 `data/inputs/` 的改動。
   ```bash
   pip install -r requirements.txt
   python scripts/cf_kg_ltr_rank.py --split test --features clean_kg_match
   python scripts/cf_kg_ltr_rank.py --split test --features clean
   python scripts/cf_kg_ltr_rank.py --split test --features full
   python scripts/cf_kg_ltr_rank.py --split test --features clean_kg_match_no_undated
   for m in cf_kg_ltr_clean_kg_match cf_kg_ltr_clean cf_kg_ltr_full cf_kg_ltr_clean_kg_match_no_undated; do
     python scripts/06_evaluate.py . test outputs/predictions/${m}_test.jsonl $m
     python scripts/eval_subset.py . test outputs/predictions/${m}_test.jsonl $m --compare outputs/predictions/b4_test.jsonl
   done
   python scripts/eval_subset.py . test outputs/predictions/cf_kg_ltr_clean_kg_match_test.jsonl cf_kg_ltr_clean_kg_match --compare outputs/predictions/cf_kg_ltr_clean_test.jsonl   # KG match 的特徵加了多少
   python scripts/eval_subset.py . test outputs/predictions/cf_kg_ltr_clean_kg_match_test.jsonl cf_kg_ltr_clean_kg_match --compare outputs/predictions/cf_kg_ltr_clean_kg_match_no_undated_test.jsonl   # 沒有時間戳記的屬性加了多少
   ```
   - Windows PowerShell 不能用上面的 `for`，把名字分開，各跑一次那兩行。
   - 12/08 實際是用 `scripts/run_test_kgmatch_cfkg.ps1` 跑的，它也包含 KG match 的 test 和 KG match vs KG-only 的比較。
5. **【12/09 已完成，結果見 3.1 實驗 15】沒有 GPU 時：在 Kaggle 跑 Llama 的 `match`，再和 CF＋KG 合起來（12/08 決定）。** Llama 的 validation 和 test 都在 Kaggle 跑。同一份 LLM 回答給兩個方法用：
   - **`match`（KG match＋LLM）**：LLM 看 KG match 的前 30 名，最多換掉前 10 名裡的 3 位。輸出名稱 `match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16`。
   - **CF＋KG＋LLM（`llm_stack.py`）**：每位候選的分數 = a × 排序模型的分數 + b × (LLM 有選它) + c × (11 − 它在 LLM 前 10 名的名次) / 10。排序模型不重新訓練，只學 a、b、c 三個數字，作法和 `diagnose_match.py` 的 combined 一樣。輸出名稱是排序模型的名字加上 `_plus_match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16`，例如 `clean_kg_match_plus_…` 和 time-valid 版的 `clean_kg_match_no_undated_plus_…`。
   - **設定**：Kaggle 的 GPU T4 ×2。T4 沒有 BF16，所以用 FP16，兩張卡各放一半的模型。其他照第 1 節：vLLM、temperature 0、seed 2026、JSON、context 16,384。伺服器上的模型名稱是 `Llama-3.1-8B-Instruct-fp16`，`llm_rank.py` 會把它加進輸出名稱，所以不會和 BF16 的結果混在一起。報告要寫明這兩個方法用的是 FP16。
   - **在 Kaggle 上**：照 `kaggle/llama_match_kaggle.ipynb` 開頭的說明跑。它固定用 main 的 4d30cb6，依序跑 validation 前 1,000 題、test 全部 3,656 題、validation 其餘 2,743 題。中途停了，把上一次的 output 加成 input 再跑一次，答過的題目會沿用。跑完下載 `/kaggle/working/results`，照裡面的資料夾放回 repo。它不讀 test 的答案。
   - **在筆電上**（不用 GPU）：排序模型的 test 分數用第 4 步已 commit 的模型，不讀答案。
   ```bash
   python scripts/cf_kg_ltr_scores.py --split val       # clean_kg_match 每位候選的 out-of-fold 分數，約 3 分鐘。前 10 名必須和已 commit 的 _cv_val 一樣
   python scripts/cf_kg_ltr_scores.py --split test      # 已 commit 的模型
   L=match_kgorder_top30_anchor_Llama-3.1-8B-Instruct-fp16
   python scripts/eval_subset.py . val outputs/predictions/${L}_val.jsonl $L --compare outputs/predictions/kg_match_val.jsonl
   python scripts/diagnose_match.py . $L                # 它只用列出的方法重寫 reports/diagnose_match_val.md，要留住原本的列就把那些名字也列上
   python scripts/llm_stack.py --split val --llm $L     # 學 a、b、c，印出 5-fold 交叉驗證和 clean_kg_match 的比較
   python scripts/llm_stack.py --split test --llm $L    # 套用學好的 a、b、c，不讀答案
   # time-valid 版本（12/09 加）
   python scripts/cf_kg_ltr_scores.py --split val --features clean_kg_match_no_undated
   python scripts/cf_kg_ltr_scores.py --split test --features clean_kg_match_no_undated
   python scripts/llm_stack.py --split val --llm $L --features clean_kg_match_no_undated
   python scripts/llm_stack.py --split test --llm $L --features clean_kg_match_no_undated
   ```
   - **test 的判準**（跑 test 之前寫好）：
     - 主要指標是 HR@10，NDCG@10 照樣報告。「贏」的意思是 `eval_subset.py --compare` 的 HR@10 差距，95% 信賴區間整個大於 0。
     - CF＋KG＋LLM 和 `clean_kg_match` 的 test 比。a、b、c 用全部 3,743 題 validation 學，學完不再改。validation 的 5-fold 結果不管好壞都照寫，test 也照跑、照報告。
     - `match` 和 KG match 的 test 比。
     - 12/09 主結果改成 time-valid 的 `clean_kg_match_no_undated`，所以多比一組，在評任何 test 之前寫下：`clean_kg_match_no_undated_plus_$L` 和 `cf_kg_ltr_clean_kg_match_no_undated` 的 test 比，判準同上，a、b、c 一樣用全部 validation 學。LLM 的回答和上面是同一份。LLM 的 prompt 列出 genres、地區、年代、類型，KG match 的排序也用到它們，所以這一組加上 LLM 後就不算 time-valid。報告要寫明。
     - LLM 沒答到的 test 題目：CF＋KG＋LLM 用 `clean_kg_match` 的排名，`match` 算沒中（`06_evaluate.py` 的 `missing_predictions`）。題數寫進報告。
     - 每個 test 預測檔只評分一次，評完不再改設定。
   ```bash
   S=clean_kg_match_plus_$L
   python scripts/06_evaluate.py . test outputs/predictions/${L}_test.jsonl $L
   python scripts/eval_subset.py . test outputs/predictions/${L}_test.jsonl $L --compare outputs/predictions/kg_match_test.jsonl
   python scripts/06_evaluate.py . test outputs/predictions/${S}_test.jsonl $S
   python scripts/eval_subset.py . test outputs/predictions/${S}_test.jsonl $S --compare outputs/predictions/cf_kg_ltr_clean_kg_match_test.jsonl
   T=clean_kg_match_no_undated_plus_$L
   python scripts/06_evaluate.py . test outputs/predictions/${T}_test.jsonl $T
   python scripts/eval_subset.py . test outputs/predictions/${T}_test.jsonl $T --compare outputs/predictions/cf_kg_ltr_clean_kg_match_no_undated_test.jsonl
   ```
   - 12/08–09 在 Kaggle 跑完，整份 notebook 9.3 小時：test 3,656 題 271 分鐘，validation 其餘 2,743 題 200 分鐘，一題平均約 70 秒，16 題同時跑。Kaggle 每週約有 30 小時 GPU，一次最多 12 小時。
   - 做完這一步，第 7 步的 `match` 就不用再跑。
6. **跑完整 validation。** 已經跑過的 1,000 題會沿用，每個 LLM 方法約再跑 40–60 分鐘。`match` 的選項用第 3 步決定的版本。
   ```bash
   B="--base-url http://localhost:8000/v1 --model meta-llama/Llama-3.1-8B-Instruct"
   python scripts/b3_build_wiki.py --splits val $B
   for m in b1 b2 attrs main; do python scripts/llm_rank.py --method $m --split val $B; done
   python scripts/llm_rank.py --method main --split val --hint --order kg $B
   python scripts/llm_rank.py --method match --split val --order kg --anchor $B
   python scripts/llm_rank.py --method b3 --split val --wiki-words 23 $B
   for m in b1 b2 b3 attrs main main_hint_kgorder match_kgorder_top30_anchor kg_match b4 kg_only; do python scripts/06_evaluate.py . val outputs/predictions/${m}_val.jsonl $m; done
   ```
7. **LLM 方法的 test 只跑一次**，所有設定都不再改之後。KG match 的 test 已在 12/08 跑過（實驗 14），不要再評分。`match` 需要 `data/processed/kg_match_test.parquet`，它不在 git 裡：在 GPU server 上跑下面第一行產生，它也會重寫 `outputs/predictions/kg_match_test.jsonl`，跑完用 `git checkout -- outputs/predictions/kg_match_test.jsonl` 還原 12/08 的版本：
   ```bash
   python scripts/kg_match.py --split test
   python scripts/b3_build_wiki.py --splits test $B
   for m in b1 b2 attrs main; do python scripts/llm_rank.py --method $m --split test $B; done
   python scripts/llm_rank.py --method main --split test --hint --order kg $B
   python scripts/llm_rank.py --method match --split test --order kg --anchor $B
   python scripts/llm_rank.py --method b3 --split test --wiki-words 23 $B
   # KG-only、B4 的 test 已在 12/04 跑過（3.1 實驗 9），KG match、CF＋KG 排序模型在 12/08 跑過（實驗 14），都不要再跑
   for m in b1 b2 b3 attrs main main_hint_kgorder match_kgorder_top30_anchor; do python scripts/06_evaluate.py . test outputs/predictions/${m}_test.jsonl $m; done
   ```
8. **推薦理由幻覺率**：人工檢查，每個 LLM 方法 50 條。
9. **切片分析。**
10. **報告和簡報。**
   - **報告**：12/14（一）23:59 截止，ACL 格式，最多 6 頁。第一頁標題下方一定要放 GitHub 連結，沒放報告 0 分。
   - **檔名**：`HW3_<TeamID>_report.pdf`、`HW3_<TeamID>_presentation.pptx`（或 `.pdf`）、`HW3_<TeamID>.zip`。檔名錯了扣 5 分。
   - **簡報**：12/15（二），8 分鐘。

### 3.6 巢狀 5-fold 交叉驗證（實驗 16，12/09 跑之前登記）

**為什麼**：12/08 的評審（R3）指出，B4 的設定和 hub 門檻是在全部 validation 上選的，之後又在同一份 validation 上訓練、做交叉驗證，所以 validation 的數字偏樂觀。這裡把每一個「看過 validation 答案才決定」的設定都放進巢狀交叉驗證：每題的分數，都來自一個沒有看過這題答案的「選設定＋訓練」流程。

**共同規則**（下面每一項都一樣，跑之前寫好，看到結果以後不改）：

- **只讀 validation，不讀 test。** 已 commit 的模型、預測檔和設定都不改。全部 validation 上重新選出來的設定如果和現在不同，照實寫進報告，凍結的方法和 test 數字不動。
- **fold**：全部用 `kg_match.fold_of`（qid 的 md5 除以 5 的餘數），每一項都是同一組 5 個 fold，配對比較才是在同一批題目上。原本 `cf_kg_ltr_tune.py` 的交叉驗證用的是 `random.Random(2026)` 洗牌的 fold，所以這裡會用新的 fold 重算一次「現在的設定」，和巢狀的結果放在同一張表比。
- **外層**：每個 fold k，只看另外 4 個 fold 選設定，再到 fold k 評分。5 個 fold 的分數合起來就是巢狀的 out-of-fold 成績。
- **內層**：規則式的方法（B4、hub 門檻、KG-only、公式混合）不需要訓練，每題的分數直接算一次，選設定時只取另外 4 個 fold 的題目。要訓練的方法（KG match、CF＋KG）在內層用「留出兩個 fold」的模型：外層 k、內層 j 的分數，來自只用另外 3 個 fold 訓練的模型。每一對 {k, j} 只訓練一次（10 個模型），外層 k 和外層 j 共用。
- **同分**：照原本程式的規則；還是同分時，選現在的設定，再來是網格裡較前面的。
- **報告**：每一項寫出每個 fold 選到的設定、巢狀的 HR@10／NDCG@10、現在的設定在同一組 fold 上的成績、兩者的配對差距（paired bootstrap 2,000 次、種子 2026），以及「全部 validation 上重新選」會選到什麼。
- **最終設定用 5-fold 選**（12/09 補寫法，規則不變）：每一項都列出每組設定的 5-fold 成績，包括 5 折題目合起來的平均，和每折平均的平均 ± 標準差。最終設定是「合起來的平均」最好的那一組，同分照上面的規則。不需要訓練的方法（B4、hub 門檻、KG-only、公式混合），合起來的 5-fold 成績就等於全部 validation 的成績；要訓練的方法（KG match、CF＋KG）用 out-of-fold 的成績。巢狀的外層只用來評分，不用來選最終設定。
- **上游的設定也巢狀**（12/09 補）：CF＋KG 的特徵用到 B4、hub 門檻、KG-only 的路徑設定和 KG match 的常數。第 6 項的外層 fold k，用第 1–5 項在同一個 fold k（同樣只看另外 4 個 fold）選到的設定重建那一折的特徵：路徑用 `kg04` 的同一個查詢重找（`n2_kg_only.kept_paths`），KG match 的常數 `clean_kg_match` 用第 4 項、`clean_kg_match_no_undated` 用第 5 項的選擇，clean 和 full 用不到。用現在的設定重建出來的路徑和特徵，必須和 `data/inputs/kg_paths_val.parquet`、`cf_kg_ltr_rank.Context` 算的完全一樣（每次都檢查）。`--fixed-upstream` 可以改回全部用現在的上游設定，當對照。
- **平台**：lightgbm 版本和作業系統寫在每份 json 裡。Windows 和 Linux 會長出不同的樹（實驗 12），比較只在同一台機器跑出來的數字之間做。

**網格**（* 是現在的值）：

| # | 方法 | 候選 | 選的標準（同原本的程式） |
|---|---|---|---|
| 1 | B4 | `b4_tune_on_validation.py` 的 62 組：itemknn {binary, log} × α {0, 0.5, 1, 1.5*, 2} × β {0, 0.5, 1, 1.5, 2*}，userknn {binary, log} × k {20, 50, 100, 200, 500, 全部} | HR@10，再比 NDCG@10 |
| 2 | hub 門檻 | `kg06` 的 15 組：歌手鄰居上限 {50*, 100, 300} × 廠牌大小上限 {50, 100, 200, 500*, 2000}；KG-only 照現在的算法（人工權重、每位候選最多 3 條路徑） | NDCG@10，同分選較小的廠牌上限、再選較小的歌手上限 |
| 3 | KG-only | 用那一折選到的 hub 門檻；每位候選留的路徑數 {1, 2, 3*, 5, 10, 全部} × 關係權重 {人工*, 全部一樣, 全部一樣但廠牌路徑 0.6}，共 18 組 | NDCG@10 |
| 4 | KG match（16 個特徵） | 一次只改一個，其他固定在現在的值：`NICHE` {0, 0.25, 0.5*, 1}、`KAPPA` {0.5, 1*, 2}、`LABEL_SIZE` 上限 {200, 500*, 2000}、`num_leaves` {7, 15*, 31}、`min_data_in_leaf` {50, 200*, 500}、`lambdarank_truncation_level` {10, 20*, 50}，共 14 組；樹的數量照原本從 {50, 100, …, 1000} 一起選 | NDCG@10，同分選較少的樹 |
| 5 | KG match time-valid（新） | 同第 4 項，只用有時間戳記的 6 個特徵：3 個連結和 3 個名字文字（`script_own`、`script_nb`、`script_lab`） | 同第 4 項 |
| 6 | CF＋KG 排序模型：clean、full、clean_kg_match、clean_kg_match_no_undated | 一次只改一個：`INIT_SCALE` {0（不從 B4 出發）, 2*, 8}、`num_leaves` {7, 15*, 31}、`min_data_in_leaf` {50, 200*, 500}、`lambdarank_truncation_level` {10, 20*, 50}，共 9 組；early stopping 照舊在訓練資料裡切 20% | NDCG@10 |
| 7 | 公式混合（實驗 10） | 原本的網格：fusion λ {0, 0.02*, 0.05, 0.1, 0.2, 0.3, 0.5, 1}、rrf w {0, 0.1*, 0.2, 0.3, 0.5, 1}、slots {0*, 1, 2, 3}；邏輯迴歸在另外 4 個 fold 上訓練 | HR@10，再比 NDCG@10 |

**沒辦法放進巢狀的**：KG match 的特徵怎麼設計、CF＋KG 有哪些特徵組、LightGBM 沒列在網格裡的參數（learning rate 0.03、feature／bagging fraction 0.8、lambda_l2 1），都是看過全部 validation 才定的。報告要寫明。

**指令**（在 repo 根目錄，Windows 用 `python -X utf8`）。結果寫到 `reports/nested/`，中間結果快取在 `work/nested_cache/`（不在 git 裡）。一次跑完用 `run_all.py`，它依序跑下面每一步、把輸出存到 `work/nested_logs/`，最後印出總表：

```bash
python -X utf8 scripts/nested/run_all.py                               # 全部
python -X utf8 scripts/nested/run_all.py --steps b4 kg_only hybrid     # 只跑快的三步（1、2、3、7）
python -X utf8 scripts/nested/run_all.py --quick                       # 很小的網格，只確認程式能跑完
```

也可以一支一支跑：

```bash
python -X utf8 scripts/nested/n1_b4.py                  # 1：約 2–3 分鐘
python -X utf8 scripts/nested/n2_kg_only.py             # 2、3：約 5 分鐘（第一次要找路徑）
python -X utf8 scripts/nested/n4_kg_match.py            # 4：16 個特徵，約 1–2 小時（14 組 × 15 個模型）
python -X utf8 scripts/nested/n4_kg_match.py --dated    # 5：time-valid 的 6 個特徵，約 1 小時
python -X utf8 scripts/nested/n6_cf_kg.py               # 6：四個版本，約 2–3 小時；--versions 可以只跑其中幾個
                                                        #    要在 1–5 之後跑：它讀那些結果，依每一折的上游設定重建特徵
python -X utf8 scripts/nested/n7_hybrid.py              # 7：約 1 分鐘
python -X utf8 scripts/nested/n9_rankers.py             # 補充（12/10）：同樣的 CF＋KG 特徵換成 binary LightGBM、logistic regression，和 LambdaRank 比（5-fold，validation），約 5 分鐘
```

每支程式都有 `--quick`：只跑很小的網格，用來確認程式能跑完，結果寫到 `reports/nested/quick/`（不進 git），不能當結果用。中途停掉再跑一次，已經訓練好的設定會從快取接著用；改了程式要先刪 `work/nested_cache/`。

### 3.7 KG match time-valid 版的 test（實驗 17，12/10 組內同意後登記，test 跑之前）

**為什麼**：12/09 起 CF＋KG 的主結果是 time-valid 版（只用有時間戳記的特徵）。報告裡 KG match 自己的結果（validation 0.588、test 0.552、比 KG-only 多 0.213）還用到沒有時間戳記的 genres、地區、年代、類型（已知問題 5），所以 KG match 也換成 time-valid 版，原本的 KG match 改當敏感度分析。這個決定在看到 time-valid KG match 的 test 結果以前做出。

**方法**：`scripts/kg_match_dated.py`。只用 KG match 裡有時間戳記的 6 個特徵：3 個連結（KG 依 split 截止）和 3 個名字的文字。特徵程式就是 `kg_match.py`（不改它）。特徵常數和 LightGBM 設定、樹的數目，用第 5 項巢狀交叉驗證在全部 validation 上選到的（`reports/nested/kg_match_dated_val.json` 的 `all_pick_setting` 和 `all_pick`）。validation 用 5 個 fold 模型 out-of-fold 排名；test 用全部 validation 訓練的一個模型，只排一次。證據文字只寫連結（`kg_match.links_text`），不寫候選自己和周圍的屬性。

**判準**（test，跑之前寫好，之後不改）：time-valid KG match 減 KG-only 的 HR@10，配對 bootstrap（`eval_subset.py`，2,000 次、種子 2026）的 95% 信賴區間整個大於 0，就說「time-valid KG match 勝過 KG-only」。另外照實報告、不當判準的：和 B4、和原本 KG match 的差距，以及 NDCG@10。

**步驟**（第 5 項跑完以後）：

```bash
python -X utf8 scripts/kg_match_dated.py --split val                  # 5 個 fold 模型，validation out-of-fold
python -X utf8 scripts/06_evaluate.py . val outputs/predictions/kg_match_dated_val.jsonl kg_match_dated
# 以下是 test，只跑一次：
python -X utf8 scripts/kg_match_dated.py --split test --registered    # 只跑一次；已經有 test 預測檔就拒絕
python -X utf8 scripts/06_evaluate.py . test outputs/predictions/kg_match_dated_test.jsonl kg_match_dated
python -X utf8 scripts/eval_subset.py . test outputs/predictions/kg_match_dated_test.jsonl kg_match_dated --compare outputs/predictions/kg_only_test.jsonl
python -X utf8 scripts/eval_subset.py . test outputs/predictions/kg_match_dated_test.jsonl kg_match_dated --compare outputs/predictions/b4_test.jsonl
python -X utf8 scripts/eval_subset.py . test outputs/predictions/kg_match_dated_test.jsonl kg_match_dated --compare outputs/predictions/kg_match_test.jsonl
```

`--check` 是不寫任何檔案的小試跑（600 題 validation 訓練、100 題 test 排名，不讀 test 解答），只用來確認程式能跑。

### 3.8 6 個種子的 test（實驗 18，12/10 組內同意後登記，test 跑之前）

**為什麼**：12/08 的評審（R3）指出每個方法只有一次結果。這裡把每個要訓練的方法（TransE 除外，它另外處理）在 test 上各用 6 個種子重訓、評分，看結論會不會因為訓練的隨機性改變。

**種子**：2026、1、2、3、4、5，和實驗 12 在 validation 上換分組方式的 6 次一樣。

**主結果不變**：每個方法在報告主表裡的數字，仍是已登記的種子 2026（已 commit 的 test 預測檔；time-valid KG match 是 3.7 節那一次）。種子 1–5 只當穩健性分析，不拿來換主結果。

**換什麼**：訓練裡所有隨機的地方一起換：LightGBM 的 `seed`（bagging、feature fraction 的種子由它決定）；CF＋KG 另外換挑 20% early stopping 題目的洗牌種子。其他全部照凍結的方法：同樣的特徵、設定、樹的數目（KG match 500 棵；time-valid KG match 用第 5 項選到的）、同樣用全部 3,743 題 validation 訓練。

| 方法 | 種子 1–5 怎麼訓練 | 種子 2026 |
|---|---|---|
| KG match | `kg_match_tune.py` 的最終模型 | `kg_match_test.jsonl` |
| KG match time-valid | `kg_match_dated.py --split test` | `kg_match_dated_test.jsonl`（3.7 節） |
| CF＋KG 四個版本 | `cf_kg_ltr_tune.py` 的最終模型 | `cf_kg_ltr_<版本>_test.jsonl` |
| Random | md5（候選＋qid＋"random"＋種子） | `random_test.jsonl` |

MostPop、KG-only、B4 沒有隨機的部分，只有一個結果，比較時直接用。

**要報告的比較**（`eval_subset.py` 的配對 bootstrap，2,000 次、種子 2026；兩邊都有種子時，同一個種子對同一個種子）：KG match 對 KG-only、time-valid KG match 對 KG-only、CF＋KG 四個版本各對 B4、time-valid CF＋KG 對 clean、clean_kg_match 對 time-valid CF＋KG。每一個比較報 6 個差距、平均 ± 標準差、最小到最大，以及「6 個裡有幾個信賴區間整個大於 0」。

**檢查**：程式也會用種子 2026 重訓一次（不拿來用），和已 commit 的預測比。在訓練原本模型的那台電腦上，前十名應該完全一樣。

**步驟**（3.7 節的 test 跑完以後）：

```bash
python -X utf8 scripts/seeds_test.py --check         # 試跑：600 題訓練、100 題 test，不寫檔、不讀 test 解答
python -X utf8 scripts/seeds_test.py --registered    # 正式跑，約 15–30 分鐘 → reports/seeds_test.md／.json、outputs/predictions/seeds/
```

**一次跑完 3.6–3.8**：`python -X utf8 scripts/run_remaining.py`。它依序跑巢狀交叉驗證、time-valid KG match 的 validation、多種子的試跑；3.7、3.8 兩節的登記 commit 了（標題沒有「草稿」）、`kg_match_dated.py` 和 `seeds_test.py` 沒有沒 commit 的修改，才會往下跑 test。已經有結果的步驟會跳過，所以 commit 完再執行同一行就會接著跑。`--dry-run` 只列出每一步的狀態。`--only E1 E2 E3` 只跑 3.9 節的三個補充分析。

### 3.9 評審 12/10 之後的三個補充分析（實驗 19–21，E1–E3）

**為什麼**：12/10 的 LLM 評審（評的是 12/10 早上還有空格的草稿）提了三件要用數字回答的事：KG match vs KG-only 同時換了證據和 ranker（R2）；報告 §8 提的修正「讓強的 1-hop、via-artist 路徑蓋過 CF 的名次」沒有驗證過（R1）；案例表沒有主版本輸給基準線的例子，而且大部分方法只有前十名的名次（R2）。

**範圍**：三項都不改任何方法，也沒有新的 test 成績。E1、E2 只讀 validation 的解答。E3 只用凍結的模型重算 91 題 test 的分數，讀 test 解答做分析（12/09 團隊同意的那種分析，見 `scripts/paper/README.md`），挑案例的規則寫死在程式裡。這三項是 12/10 晚上寫好、跑完以後才補寫進 README 的，沒有事先登記；因為沒有 test 成績，也沒有拿結果去改方法，已登記的判準都不受影響。

**指令**（repo 根目錄，約 6–8 分鐘；E2 第一次要先算 CF＋KG 每位候選的 out-of-fold 分數，存在 `work/paper_cache/`）：

```bash
python -X utf8 scripts/run_remaining.py --only E1 E2 E3
```

也可以一支一支跑：`scripts/nested/n10_same_ranker.py`（E1）、`scripts/paper/path_override.py`（E2）、`scripts/paper/loss_cases.py`（E3）。

- **git checkout／pull 之後，檔案的修改時間是 checkout 的時間。** `run_remaining.py` 用「比較新」判斷的步驟（time-valid KG match 的 validation、計時）可能被誤判成還沒做而重跑，計時的數字會跟著變。先用 `--dry-run` 看狀態；只想跑這三項就用 `--only`。

**實驗 19（E1）：同一個 ranker，只換證據**（`reports/nested/same_ranker_val.md`／`.json`）

做法：每一組都用同一個 LightGBM LambdaRank（`kg_match_tune.PARAMS`；設定和 400 棵樹照 time-valid KG match 在 3.6 節第 5 項選到的），不從 B4 出發，也不加 monotone constraints（KG rank 這類路徑特徵是越小越好，沒辦法對每一組設成一樣）。fold 是 `kg_match.fold_of`，每題由沒看過它的模型打分。

| 方法 | 特徵數 | 同一個 ranker | HR@10 | NDCG@10 |
|---|---|---|---|---|
| KG-only 規則（路徑分數加總） | 1 | 否 | 0.3460 | 0.2200 |
| 路徑（CF＋KG 的 18 個 `kg` 特徵） | 18 | 是 | 0.3775 | 0.2485 |
| KG match（6 個有時間戳記的特徵） | 6 | 是 | 0.4694 | 0.3109 |
| 兩組合起來 | 24 | 是 | 0.5017 | 0.3395 |
| KG match time-valid（凍結的，有 monotone constraints） | 6 | 否 | 0.4552 | 0.3062 |

| 比較 | 看的是什麼 | HR@10 差距 [95% CI] | NDCG@10 差距 [95% CI] |
|---|---|---|---|
| KG match − 路徑 | 只換證據 | **+0.0919 [0.0777, 0.1061]** | +0.0624 [0.0527, 0.0719] |
| 路徑 − KG-only 規則 | 同樣的證據，學習多了多少 | +0.0315 [0.0211, 0.0414] | +0.0285 [0.0230, 0.0339] |
| 兩組合起來 − KG match | 路徑還能不能補 KG match | +0.0323 [0.0216, 0.0427] | +0.0286 [0.0227, 0.0347] |
| KG match − 凍結的 KG match | 拿掉 monotone constraints | +0.0142 [0.0061, 0.0227] | +0.0047 [−0.0000, 0.0092] |

- 檢查：從特徵重建的 KG-only 規則，3,743 題的前十名都和 `kg_only_val.jsonl` 一樣。Windows、LightGBM 4.7.0。
- **解讀**：報告的 KG match − KG-only（validation +0.109、test +0.105）大部分來自證據本身：換成同一個 ranker 還差 0.092，學習在路徑上只多 0.032。
- **不能做的事**：「兩組合起來」和「拿掉 constraints」都比凍結的 KG match 好，但這是看過 validation 才知道的。方法不改，報告只寫成觀察。

**實驗 20（E2）：讓強路徑蓋過主版本的排名**（`reports/paper/path_override_val.md`／`.json`）

做法：以報告主版本（time-valid CF＋KG）的 out-of-fold 分數為底（`cf_kg_ltr_tune.py` 的 fold；前十名和 `_cv_val` 一樣）。候選有一條 K 類的路徑、分數 ≥ t，就算「強」；每題最強的 m 位放進前十名，放最前面（top），或補在前十名的最後幾位（insert）。網格：K ∈ {1-hop, 1-hop 或 via artist}、t ∈ {不限, 第 50／75／90 百分位}、m ∈ {1, 2, 3, 5, 10}、兩種放法，共 80 條，再加「不蓋過」。巢狀 5-fold（`kg_match.fold_of`）：每一折用另外 4 折的 HR@10、NDCG@10 選規則。§8 原本的寫法是（1-hop 或 via artist、不限、10 位、top）。

| | HR@10 | NDCG@10 |
|---|---|---|
| 主版本（out-of-fold） | 0.7347 | 0.4969 |
| 巢狀選出的規則 | 0.7328 | 0.4963 |
| 巢狀 − 主版本 [95% CI] | **−0.0019 [−0.0035, −0.0005]** | −0.0005 [−0.0010, −0.0002] |
| §8 的寫法 | 0.5912 | 0.3227 |
| §8 的寫法 − 主版本 [95% CI] | **−0.1435 [−0.1568, −0.1309]** | |

依答案最強的路徑切開（HR@10）：

| 答案最強的路徑 | 題數 | 主版本 | §8 的寫法 | KG-only |
|---|---|---|---|---|
| 1-hop | 391 | 0.957 | 1.000 | 1.000 |
| via artist | 542 | 0.836 | 0.926 | 0.878 |
| via label | 784 | 0.776 | 0.545 | 0.505 |
| 沒有路徑 | 2,026 | 0.649 | 0.441 | 0.016 |

- 5 折裡有 3 折選「不蓋過」，在全部 validation 上選到的也是「不蓋過」。
- **解讀**：強路徑本身很準，但每題有強路徑的候選很多，放進前十名就擠掉主版本原本排對的答案。主版本在 1-hop 的答案已經有 95.7%，能補的很少。報告 §8 的 first fix 要改寫：照寫的做法沒有幫助。

**實驗 21（E3）：每個方法的完整名次，和一題主版本輸給 B4 的案例**（`reports/paper/loss_cases_test.md`／`.json`）

做法：用凍結的模型重算 91 題 test（報告的 4 個案例、主版本輸給 B4 的 87 題）每位候選的分數，前十名必須和 commit 的預測檔一樣（全部一樣）。TransE 和 LLM 的分數沒有存，不在表裡。挑案例的規則寫在程式裡：87 題裡答案沒有路徑的有 57 題（最常見），挑 B4 排最前面的一題，同分看題號。

| 題目 | 答案（聽眾；最強路徑） | KG-only | KG match t.v. | KG match（16） | B4 | 主版本 | CF＋KG（49） |
|---|---|---|---|---|---|---|---|
| test-00801 | Tape Arcade（3；1-hop） | **1** | **1** | **1** | 22 | **1** | **1** |
| test-00492 | Riskee and The Ridicule（6；沒有路徑） | 84 | 55 | 13 | **2** | **8** | 11 |
| test-01511 | Jack Lee（8；via artist） | **3** | **2** | **2** | 59 | 32 | 25 |
| test-00223 | The Firm（4；via label） | **1** | 83 | 37 | 79 | 81 | 77 |
| test-00759（挑出的案例） | Fiva（15；沒有路徑） | 62 | **4** | 15 | **4** | 26 | 35 |

- test-00759：KG match t.v. 從使用者只聽過 1 次的 Curse 找到共同掛名，排第 4；B4 也排第 4。主版本把答案排到 26，前十名換進來的是 Bullet Tooth（via artist）、Nicole Millar（via label）兩位有弱路徑的候選，和兩位沒有路徑的。
- 87 題的分布：答案沒有路徑 57、via label 18、via artist 11、1-hop 1；B4 的名次 1–3 有 4 題、4–7 有 27 題、8–10 有 56 題；主版本的名次 11–20 有 76 題、21–50 有 11 題，中位數 13。大多是前十名邊緣的互換。

## 4. 工具一覽（`scripts/`）

### 會用到的

| 程式 | 用途 | 讀 → 寫 |
|---|---|---|
| `llm_client.py` | 所有 LLM 呼叫的共用介面，接 OpenAI 相容的伺服器（vLLM、Ollama、OpenAI、Gemini）。固定 temperature 0、seed、JSON 輸出；遇到限流或伺服器錯誤會自動重試 | 給所有 LLM 方法 `import` |
| `fam02_probe_llm.py` | 只給歌手名，問 LLM 認不認識、知道什麼；跑完自動呼叫 `fam03` | 題組 → `responses_<tag>.jsonl` |
| `fam03_score.py` | 把回答對照 MusicBrainz 評分，並和「隨機配對」的機率基準比較 | → `scored_<tag>.parquet`、`reports/llm_familiarity_<tag>.*` |
| `06_evaluate.py` | 評分一個方法的預測檔 | 預測檔＋解答 → `reports/eval_<方法>_<split>.json` |
| `b5_mostpop_random.py` | MostPop 和 Random 兩條基準線，也可以當預測檔的範例 | 考卷、熱門度表 → `outputs/predictions/` |
| `llm_rank.py` | B1、B2、B3、`attrs`、`main`、`match`：組 prompt、呼叫 LLM、解析回答、寫預測檔 | `data/inputs/`（B3 另讀 wiki，`match` 另讀 `kg_match` 的輸出）→ `outputs/llm_runs/`、`outputs/predictions/`、`reports/llm_run_*` |
| `b3_build_wiki.py` | B3 的資料處理：請 LLM 替每位候選寫 2–3 句簡介 | `data/inputs/` → `data/processed/wiki_<tag>.jsonl` |
| `rank_data.py` | 方法共用的讀檔工具：考卷、喜歡的歌手、屬性（主要廠牌依 split 用自己的截止日）、路徑、KG 鄰居、wiki；`--limit` 的挑題規則 | 給所有方法的程式 `import` |
| `kg_match.py` | KG match（實驗 13）：拿候選和使用者 2024 年聽過的所有歌手比。算 16 個特徵，用存好的模型排名，替前 40 名寫出文字證據 | `data/inputs/`、`reports/kg_match_*` → `data/processed/kg_match_<split>.parquet`、`kg_match_taste_<split>.parquet`、`outputs/predictions/kg_match_<split>.jsonl` |
| `kg_match_tune.py` | 訓練 KG match 的模型，選樹的數目和溫度；`--ablation` 算每一部分的貢獻和對照。會讀 validation 解答，只讀 val | → `reports/kg_match_tuning_val.md`／`.json`、`reports/kg_match_model_*.txt` |
| `explain_question.py` | 把 KG-only、KG match、B4 在一題 validation 上的算分過程印出來，專案說明的例子就是它的輸出。會讀 validation 解答，只用來分析 | → 印在畫面上 |
| `b4_cf_rank.py` | B4 協同過濾（item-item 或 user-user），預設是 validation 上選出的設定 | `user_history_2024/`、考卷 → `outputs/predictions/b4_<split>.jsonl` |
| `b4_tune_on_validation.py` | 在 validation 上選 B4 的設定（和 `kg06` 一樣會讀 validation 解答，只讀 val） | → `reports/b4_tuning_val.md`／`.json` |
| `kg_only_rank.py` | 只用路徑分數排序的非 LLM 基準線（和 `kg05` 同分），輸出成預測檔，才能逐題比較 | 考卷、路徑 → `outputs/predictions/kg_only_<split>.jsonl` |
| `cf_kg_hybrid_rank.py` | CF＋KG 混合：`fusion`、`rrf`、`slots`、`logistic` 四種，預設是 validation 上選出的設定 | `user_history_2024/`、考卷、路徑 → `outputs/predictions/cf_kg_<method>_<split>.jsonl` |
| `cf_kg_hybrid_tune.py` | 用 val 前 1,000 題以外的題目選混合的參數、訓練邏輯迴歸，再在前 1,000 題上和 B4 做 paired bootstrap。會讀 validation 解答，只讀 val | → `reports/cf_kg_hybrid_tuning_val.md`／`.json` |
| `cf_kg_ltr_rank.py` | CF＋KG 學出來的排序模型（實驗 12）：算每位候選的特徵，包括 `kg_match.py` 的 16 個（KG 依 split 用自己的截止日），用存好的模型打分 | `data/inputs/`、`reports/cf_kg_ltr_<features>_model.txt` → `outputs/predictions/cf_kg_ltr_<features>_<split>.jsonl` |
| `cf_kg_ltr_tune.py` | 在 validation 上訓練和檢查排序模型：5-fold 交叉驗證、前 1,000 題檢查、`--ablation` 各組訊號、訓練最終模型。會讀 validation 解答，只讀 val | → `reports/cf_kg_ltr_tuning_val.md`／`.json`、模型檔、交叉驗證的預測檔 |
| `run_test_kgmatch_cfkg.ps1` | Windows PowerShell：一次跑完 KG match 和 CF＋KG 排序模型四個版本的 test、評分和事先定好的配對比較（12/08 用過，實驗 14）。test 的預測檔已經存在時會停下來 | → `outputs/predictions/*_test.jsonl`、`reports/eval*_test*.json`、`work/test_summary_<時間>.txt` |
| `cf_kg_ltr_scores.py` | 排序模型對每題 100 位候選的分數，給 `llm_stack.py` 用（實驗 15）。val 是 out-of-fold，算法和 `cf_kg_ltr_tune.py` 一樣，不寫模型檔，前 10 名必須和已 commit 的 `_cv_val` 一樣；test 用已 commit 的模型 | `data/inputs/`、模型檔（val 另讀 validation 解答）→ `outputs/scores/cf_kg_ltr_<features>_<cv_val｜test>.parquet` |
| `llm_stack.py` | CF＋KG＋LLM（實驗 15）：把 LLM 的前 10 名加到排序模型的分數上，只學 a、b、c 三個權重。`--features` 選排序模型（預設 `clean_kg_match`）。`--split val` 學權重、做 5-fold 交叉驗證；`--split test` 套用，不讀答案 | `outputs/scores/`、LLM 的預測檔 → `reports/<name>_val.json`、`outputs/predictions/<name>_<cv_val｜test>.jsonl` |
| `kg07_edge_strength.py` | 量每種路徑的強度，也就是 `--path-strength` 印的倍數。用前 1,000 題以外的題目。會讀 validation 解答，只讀 val | → `reports/kg07_edge_strength_val.json` |
| `diagnose_picks.py` | 分析每個方法選了什麼樣的候選（有沒有路徑、位置偏好、依答案有無路徑切開的 HR@10）。會讀解答，只用來分析 | 預測檔＋解答 → `reports/diagnose_picks_<split>.md` |
| `diagnose_match.py` | 拿別的方法的排名和 KG match 比：換掉前 10 名的代價、從第 11–30 名選的人比隨機準幾倍、兩個排名合起來有沒有進步。會讀 validation 解答，只用來分析 | 預測檔、`data/processed/kg_match_val.parquet`、validation 解答 → `reports/diagnose_match_val.md` |
| `eval_subset.py` | 只評有預測的題目（給 `--limit` 的子集用），`--compare` 做 paired bootstrap | 預測檔＋解答 → `reports/eval_subset_*.json` |
| `paper/`（資料夾） | 報告裡分析數字的來源：切片和信賴區間、證據文字稽核、敏感度檢查、test 之後的分析、計時。只描述已凍結的方法，會讀解答（test 也讀，12/09 團隊同意）。說明在 `scripts/paper/README.md` | 預測檔、解答、`data/processed/kg_match_*` → `reports/paper/` |
| `paper/dated_evidence.py` | time-valid CF＋KG 前十名的證據文字只留連結（有時間戳記的理由），重算覆蓋率並逐句稽核（12/10） | 凍結的 test 預測、test 截止的 KG → `data/processed/cf_kg_dated_evidence_test.parquet`、`reports/paper/dated_evidence_test.md` |
| `nested/`（資料夾） | 巢狀 5-fold 交叉驗證（3.6 節，實驗 16）：B4、hub 門檻、KG-only、KG match（含 time-valid 版）、CF＋KG、公式混合。只讀 validation 解答，不寫模型和預測檔 | 考卷、KG、validation 解答 → `reports/nested/` |
| `nested/n10_same_ranker.py` | 實驗 19（E1）：KG-only 的路徑特徵和 KG match 的 6 個特徵，用同一個 LambdaRank 比（5-fold，validation） | `work/nested_cache/` 的特徵、validation 解答 → `reports/nested/same_ranker_val.md`／`.json` |
| `paper/path_override.py` | 實驗 20（E2）：強路徑蓋過主版本的排名，80 條規則用巢狀 5-fold 選（validation） | 主版本的 out-of-fold 分數、路徑、validation 解答 → `reports/paper/path_override_val.md`／`.json` |
| `paper/loss_cases.py` | 實驗 21（E3）：用凍結的模型重算案例題的完整名次，用固定規則挑一題主版本輸給 B4 的案例 | 凍結的模型和預測檔、test 解答 → `reports/paper/loss_cases_test.md`／`.json` |
| `run_remaining.py` | 一次跑完 3.6–3.9 還沒做的步驟，已經有結果的會跳過；`--dry-run` 只看狀態，`--only E1 E2 E3` 只跑 3.9 節 | → 各步驟的輸出、`work/run_logs/` |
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
| `kg03_build_edges.py` | 建邊表、廠牌表、節點名字、歌手屬性。每張表都有兩組時間過濾欄位：`ok_*`（test 截止日）和 `ok_*_val`（validation 截止日）。第 3、4 個參數寫 `reuse -` 時，直接沿用現有的共同掛名邊，不需要 ListenBrainz 的檔案 | MusicBrainz 表 ＋ `base.duckdb`（或 `reuse`）→ `inputs/kg/`、`interim/kg_degree` |
| `kg04_find_paths.py` | 替每題每位候選找最多 3 條路徑（不讀 `answer_key`）。每個 split 用自己的截止日；`strict_testcut` 模式可以重現修正前的做法。同分時依關係和片語固定排序，重跑結果完全一樣 | 考卷、聽歌紀錄、KG → `kg_paths_*.parquet` |
| `kg05_check_kg.py` | 檢查 KG 和路徑 | KG、路徑、validation 解答 → `kg_checks`、`kg_path_examples` |
| `kg06_tune_on_validation.py` | 在 validation 上調樞紐門檻 | 反覆呼叫 `kg04` → `kg_tuning_strict.json` |
| `kg_verify_rebuild.py` | 比對重建前後的 KG：原本的每個欄位都要一模一樣 | 舊的 KG 資料夾、新的 KG 資料夾 → 印在畫面上 |
| `fam01_build_probe_set.py` | 建 LLM 熟悉度題組和 MusicBrainz 標準答案 | validation 考卷與解答、MusicBrainz dump → `analysis/llm_familiarity/` |
| `famlib.py` | 名稱正規化、比對、解析國家和年份等小工具 | 給 `fam01`、`fam03` 用 |

## 5. 給寫方法的人

**考卷**：`questions_*.jsonl`，每行一題。用 `user_id` 到 `user_history_2024/` 查這個人喜歡的歌手（≥ 5 次），prompt 放播放次數前 20 名。

**歌手資料**：名字在 `artist_popularity_2024.parquet`；類型、地區、genres、主要廠牌在 `kg/artist_attributes.parquet`。這個檔案的 `top_labels`、`n_artist_edges`、`n_label_edges` 是用 test 的截止日算的：validation 上主要廠牌要用 `top_labels_val`（`rank_data.load_attrs` 會依 split 選），邊數要從邊表依 split 重算（第 7 節已知問題 6）。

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
├─ docs/                         專案說明.md（方法和成績）、資料長相.md（每個檔案的欄位和真實的一列）
├─ config/manifest.json          所有定義、凍結的數字、出題規則、KG 設定、熟悉度題組
├─ data/
│  ├─ inputs/                    ← 方法可以讀
│  │  ├─ users.parquet、user_history_2024/、artist_popularity_2024.parquet
│  │  ├─ questions_val.jsonl、questions_test.jsonl
│  │  ├─ kg/                        KG 本體
│  │  └─ kg_paths_val.parquet 等     每題每位候選的路徑
│  ├─ answer_key/                ← 方法不能讀
│  ├─ analysis/llm_familiarity/  ← 方法不能讀：熟悉度測試的題組、標準答案、模型回答
│  ├─ processed/                 方法自己從 inputs 產生的檔案（B3 的 wiki、KG match 的證據），方法可以讀，不在 git 裡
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
- KG match：`kg_match_tune` → `kg_match` → `llm_rank --method match`。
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
| `kg/edges_artist/` | 歌手對歌手的關係，正反方向各一列：`src`、`dst`、`rel`、`phrase`、`ok_date`、`ok_strict`，以及 validation 用的 `ok_date_val`、`ok_strict_val` | MusicBrainz 資料庫 dump 的歌手關係，加上 ListenBrainz 2024 年以前的共同掛名 | `kg03` |
| `kg/edges_label/` | 歌手對廠牌：`artist`、`label`、`rel`（`released_on` 或 `label_relation`）、發行數、`ok_date`、`ok_strict`，以及 validation 版的發行數和 `ok_date_val`、`ok_strict_val` | MusicBrainz 的發行作品與廠牌，只算 2025-07-01 以前發行的 | `kg03` |
| `kg/labels.parquet` | 每個廠牌的名字和旗下歌手數（用來判斷樞紐廠牌） | 從 `edges_label` 統計 | `kg03` |
| `kg/nodes/` | KG 裡每個節點（歌手、廠牌）的名字，給路徑文字用 | MusicBrainz 資料庫 dump | `kg03` |
| `kg/artist_attributes.parquet` | 每位歌手的類型（個人／團體）、地區、出道年、genres、主要廠牌、邊數。主方法和 B2 用。主要廠牌（`top_labels`）和邊數（`n_artist_edges`、`n_label_edges`）用 test 的截止日；`top_labels_val` 是用 validation 截止日算的主要廠牌，validation 的 prompt 用它 | MusicBrainz 歌手 dump ＋ 發行廠牌 | `kg03` |
| `kg_paths_val.parquet`、`kg_paths_test.parquet` | 主方法用的路徑：每題每位候選最多 3 條，含可直接放進 prompt 的 `path_text` | 從使用者所有喜歡的歌手出發，在 KG 上找 2 跳以內的路徑；validation 用 2025-01-01 截止、test 用 2025-07-01 截止 | `kg04`（嚴格過濾） |
| `kg_paths_val_date.parquet`、`kg_paths_test_date.parquet` | 同上，但只用日期過濾，給敏感度分析 | 同上 | `kg04`（日期過濾） |

### `data/processed/`（方法可以讀，不在 git 裡）
| 檔案 | 用途 | 由誰產生 |
|---|---|---|
| `kg_match_<split>.parquet` | KG match 對每題 100 位候選的名次、分數和估計機率，以及前 40 名的文字證據 | `kg_match` |
| `kg_match_taste_<split>.parquet` | 每題一段口味摘要，`match` 的 prompt 用它 | `kg_match` |
| `wiki_<tag>.jsonl` | B3 的歌手簡介 | `b3_build_wiki` |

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
| `diagnose_match_val.md` | 每個 validation 預測檔和 KG match 的比較：換人的代價、選中的倍數、合起來的進步 | `diagnose_match` |
| `b4_tuning_val.md` / `.json` | B4 每組設定在 validation 上的 HR@10、NDCG@10，和選出的設定 | `b4_tune_on_validation` |
| `cf_kg_hybrid_tuning_val.md` / `.json` | CF＋KG 混合每組設定的分數、選出的設定和邏輯迴歸權重、前 1,000 題上和 B4 的比較、依聽眾數切片、KG 能解釋多少 B4 的推薦 | `cf_kg_hybrid_tune` |
| `cf_kg_ltr_tuning_val.md` / `.json` | CF＋KG 排序模型：交叉驗證、前 1,000 題檢查、各組訊號的貢獻、最終模型的特徵重要度、固定的超參數 | `cf_kg_ltr_tune` |
| `cf_kg_ltr_<版本>_model.txt` | 最終模型（LightGBM 的文字格式），版本是 `clean_kg_match_no_undated`（12/09 起的報告主版本）、`clean_kg_match`、`clean`、`full`。test 用它。2,995 題訓練，748 題決定樹的數目 | `cf_kg_ltr_tune` |
| `kg_match_tuning_val.md` / `.json` | KG match：交叉驗證的成績、每一部分的貢獻、對照、樹的數目、估計機率準不準 | `kg_match_tune` |
| `kg_match_model_fold0.txt`–`fold4.txt`、`kg_match_model_final.txt` | KG match 的模型。validation 用 5 個 fold 模型，test 用 `final` | `kg_match_tune` |
| `kg07_edge_strength_val.json` | 每種路徑的強度 | `kg07_edge_strength` |
| `llm_run_<name>_<split>.json` | LLM 方法一次執行的 token 數、延遲、格式問題、設定 | `llm_rank` |
| `eval_subset_<name>_<split>[_vs_<other>].json` | 子集的 HR@10、NDCG@10，和另一個方法的 paired bootstrap 差距 | `eval_subset` |
| `paper/` | 報告用到的分析結果（切片、稽核、敏感度、test 之後的分析、計時） | `scripts/paper/` |
| `nested/` | 巢狀 5-fold 交叉驗證的結果（3.6 節）；`same_ranker_val` 是實驗 19；`nested/quick/` 是 `--quick` 的試跑，不能當結果用 | `scripts/nested/` |

### `outputs/predictions/`
| 檔案 | 內容 | 由誰產生 |
|---|---|---|
| `b5_mostpop_*.jsonl`、`random_*.jsonl` | 兩條基準線的預測，也可以當預測檔格式的範例 | `b5_mostpop_random.py` |
| `kg_only*.jsonl` | 只用路徑分數排序的基準線（`kg_only1000_val.jsonl` 是 val 前 1,000 題） | `kg_only_rank.py` |
| `b4*.jsonl` | B4 協同過濾的預測（`b4_1000_val.jsonl` 是 val 前 1,000 題） | `b4_cf_rank.py` |
| `cf_kg_fusion_*.jsonl` 等 | CF＋KG 公式混合的預測（`cf_kg_<method>_<split>.jsonl`） | `cf_kg_hybrid_rank.py` |
| `cf_kg_ltr_*.jsonl` | CF＋KG 排序模型的預測。`*_cv_val`：5-fold 交叉驗證，每題都由沒看過它答案的模型打分；`*_1000_val`：只用其餘 2,743 題訓練、評前 1,000 題；`*_test`：test（12/08） | `cf_kg_ltr_tune.py`、`cf_kg_ltr_rank.py` |
| `kg_match_*.jsonl` | KG match 的排名。`kg_match_val` 是 5-fold 交叉驗證，每題都由沒看過它答案的模型打分；`kg_match_test` 是 test（12/08） | `kg_match.py` |
| `b1_*.jsonl`、`b2_*.jsonl`、`b3_*.jsonl`、`attrs_*.jsonl`、`main_*.jsonl`、`match_*.jsonl` | LLM 方法的預測，附推薦理由。`match` 只有 Kaggle 上 FP16 的結果，名稱結尾是 `_Llama-3.1-8B-Instruct-fp16`（實驗 15） | `llm_rank.py` |
| `clean_kg_match_plus_*.jsonl`、`clean_kg_match_no_undated_plus_*.jsonl` | CF＋KG＋LLM（實驗 15）。`*_cv_val` 是 5-fold 交叉驗證，`*_test` 是 test（12/09） | `llm_stack.py` |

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
  - 共同掛名：ListenBrainz 上有人在 2023-02-16 到 2024-12-31 播放過兩人一起掛名的歌（已知問題 7）。
  - 廠牌：2025-07-01 以前在該廠牌發行過作品。
- **時間過濾**：主版本用**嚴格過濾**：日期要在截止日以前，而且這筆資料在 MusicBrainz 上最後一次修改也要在那之前。**每個 split 用自己開始的那天截止**：validation 2025-01-01、test 2025-07-01。12/04 以前 validation 也用 2025-07-01，等於讓 validation 的 KG 看得到答案期間補進去的關係，已修正（3.1 實驗 8）。只看日期的版本另外存成 `*_date`，給敏感度分析用。
- **排除**：Various Artists 這類特殊歌手、`[no label]` 這類特殊廠牌。中間節點不能是樞紐，也就是歌手鄰居超過 50 個、或廠牌旗下歌手超過 500 位的節點。這兩個門檻是在 validation 上調出來的。
- **validation 上的觀察**：答案有路徑的比例是錯誤選項的 2.2 倍（修正後 45.9% vs 20.9%；修正前 48.9% vs 21.6%）。依路徑種類看（修正後）：1 跳直連 9.8 倍、團員類 6.8 倍、共同掛名 3.5 倍、廠牌 1.8 倍。

**已知問題**

1. **廠牌路徑的雜訊（先擱置）**：廠牌路徑佔了全部路徑的七成，但有些廠牌是經銷商、重發版或電台錄音廠牌（例如 BBC Transcription Services），連起來的歌手風格未必相近。可能的改法：只算每張專輯「最早那次發行」的廠牌，並排除經銷、重發類型的廠牌，再用 validation 驗證有沒有變好。
2. **用歌手很多的使用者**：喜歡的歌手很多的人，大部分候選都找得到路徑（例如喜歡 573 位的人，100 位候選中 53 位有路徑），路徑的鑑別力會下降。分析時要依「喜歡的歌手數」切開來看。
3. **沒有日期的關係**：MusicBrainz 只有約 21% 的歌手關係有開始日期，其餘只能靠「最後修改時間」過濾，要寫進 limitations。
4. **validation 的 prompt 曾經印出 test 截止日的主要廠牌（12/05 已修正，B3 除外）**：`attrs` 和 `main` 原本在兩個 split 都讀 `top_labels`，也就是 2025-07-01 以前的主要廠牌。validation 上，兩個截止日的主要廠牌不一樣的，答案有 20.5%，錯誤選項 14.7%。現在 `rank_data.load_attrs` 依 split 選欄位，所以 `attrs` 和 `main` 系列的 validation 要重跑。test 的 prompt 沒變。B3 的簡介兩個 split 共用一份，材料裡的主要廠牌和相關歌手還是用 test 的截止日，要寫進 limitations。
5. **genres、類型、地區、年代沒有時間戳記**：它們來自 2026-11-28 的歌手 JSON dump，無法確認是不是 2025 年以後才補的。檢查過答案「有 genres」的比例只比錯誤選項高 1.06 倍，風險低，但要寫進 limitations。CF＋KG 排序模型的 `clean` 因此不用 genres 和地區。`clean_kg_match` 透過 KG match 的 10 個特徵用到它們。只不用候選自己的是 0.742；10 個都不用是 0.735，比 B4 多的 0.030 少了約 0.011（實驗 12）。這個版本叫 `clean_kg_match_no_undated`，test 是 0.681（`clean_kg_match` 0.695）。12/09 起它是報告的主版本，所以報告的主結果不靠這些屬性。KG match 本身（test 0.552）和它寫的證據文字還是用到它們。
6. **`artist_attributes.parquet` 的邊數和主要廠牌用 test 的截止日**：`n_artist_edges`、`n_label_edges`、`top_labels` 都是 2025-07-01 截止。validation 的方法直接用，會看到 2025 上半年補進去的邊：兩種截止日算出來的邊數不一樣的，答案有 26.1%、錯誤選項 20.7%。CF＋KG 排序模型的原型就這樣用過；改成依 split 從邊表重算後，交叉驗證的成績沒有變差（實驗 12），但規則上一定要用重算的。主要廠牌的部分見已知問題 4。
7. **KG 不是純 MusicBrainz**：共同掛名佔歌手關係的 48.5%。它來自 ListenBrainz **所有使用者**在 2023-02-16 到 2024-12-31 播放過的歌，不只我們抽的 5,000 人。所以報告不能寫「KG 方法不需要其他使用者的紀錄」。這種關係只有聽歌日期，沒有 MusicBrainz 的最後修改時間，兩個 split 都整批使用。拿掉它以後，KG match 的 HR@10 從 0.588 變成 0.559。KG match 另外用到每位歌手的聽眾數，那也來自其他使用者。不用聽眾數時是 0.548。
8. **嚴格過濾比較常刪到答案的資料**：MusicBrainz 上的一筆資料只要在截止日以後改過，整條關係就會被刪掉。validation 的候選裡，只看日期時有廠牌關係的，答案有 15.4% 全部失去，錯誤選項是 9.7%。所以用 KG 的方法可能被低估。會學習的模型也可能把「沒有資料」當成答案的線索，KG match 的單調限制擋不住這件事。沒有資料的特徵是 0，而 genres、地區、年代的每個特徵，在有資料的候選裡都有六成以上是負的。把廠牌關係拿掉重算，有廠牌的候選有 86% 分數變高，答案則是 43%。這件事對成績的影響很小：實驗 13 的對照保留候選的所有資料，只換成別人的聽歌紀錄，HR@10 是 0.116，亂猜是 0.103。
9. **「冷門」對 B4 來說不算冷**：每位候選 2024 年都有 3–22 位聽眾，B4 有共同收聽可以用。用 validation 模擬每位候選只剩 1 位聽眾，B4 的 HR@10 是 0.479（專案說明 7.4 節）。報告不要把 B4 的成績寫成冷啟動的成績。
10. **test 已經被切開看過一次**：實驗 9 把 KG-only 和 B4 的 test 成績依「答案有沒有路徑」分開看。報告要寫明，之後不能再根據 test 的切片決定任何設計。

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
| kg03 | `python scripts/kg03_build_edges.py work/mbparq work/mb/artists.parquet work/base.duckdb work/spark/agg .`；沒有 ListenBrainz 的檔案時用 `... work/mb/artists.parquet reuse - .` 沿用現有的共同掛名邊。重建前先複製一份 `data/inputs/kg`，重建後用 `python scripts/kg_verify_rebuild.py <舊的資料夾> data/inputs/kg` 確認原本的欄位沒變 | 約 30 秒–2 分鐘 |
| kg06 | `python scripts/kg06_tune_on_validation.py . strict` | 約 6–9 分鐘（只在改 KG 定義時需要） |
| kg04 | `python scripts/kg04_find_paths.py . strict 50 500` 和 `python scripts/kg04_find_paths.py . date 50 500 none _date`（第 5 個參數用 `none`，不要用 `""`，PowerShell 會把空字串丟掉） | 各約 30 秒–1 分鐘 |
| kg05 | `python scripts/kg05_check_kg.py .`（預設就是主版本和 `_date`） | 約 30 秒 |
| 05 | `python scripts/05_check_questions.py . data/interim/kg_degree.parquet` | 約 5 秒 |
| 06 | `python scripts/b5_mostpop_random.py . val`，再跑 `python scripts/06_evaluate.py . val outputs/predictions/b5_mostpop_val.jsonl b5_mostpop` | 幾秒 |
| KG match | `python scripts/kg_match_tune.py . --ablation`，再跑 `python scripts/kg_match.py --split val` | 約 8 分鐘和 2 分鐘。模型已經 commit，平常只要跑後面那一行 |
| fam01 | 先下載 `json-dumps/<日期>/area.tar.xz`（34 MB）解出 `mbdump/area`，再跑 `python scripts/fam01_build_probe_set.py . work/mbraw/mbdump work/mbparq work/mb_area/mbdump/area work/mb/artists.parquet` | 約 1 分鐘 |

安裝套件：`pip install -r requirements.txt`。所有隨機抽樣都用 md5 加固定種子，換電腦、換版本也會得到同樣的結果。

12/04 重建 KG 用的 dump：MusicBrainz fullexport `20261128-002205`（`mbdump.tar.bz2`，SHA256 `5451e4ca…`，和 manifest 一致）、歌手 JSON dump `json-dumps/20261128-001001/artist.tar.xz`。MusicBrainz 伺服器每個資料夾只留最新的兩份，舊的會被刪掉，要重建得趁還在的時候下載。

資料來源：[ListenBrainz](https://listenbrainz.org) 的聽歌紀錄 dump、[MusicBrainz](https://musicbrainz.org) 的資料庫與 JSON dump。

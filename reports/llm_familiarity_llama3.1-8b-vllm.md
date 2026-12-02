# LLM 認識冷門歌手的比例：meta-llama/Llama-3.1-8B-Instruct

由 `scripts/fam02_probe_llm.py` 與 `scripts/fam03_score.py` 產生。題組在 `data/analysis/llm_familiarity/`。
「驗證為認識」＝模型說得出至少一個真的作品名（不算 Greatest Hits 這類通用名稱，也不算和歌手同名的專輯），或至少一位在 MusicBrainz 上真的和他有關係的歌手。只說「認識」不算。

## 重點

- 冷門候選：說認識 59.8%，**驗證為認識 9.0%**（95% 信賴區間 7.0–11.6%）；隨機配對的機率基準 0.0%。
- 熱門歌手（對照組）：驗證為認識 57.0%。
- 假名字：12.0% 被說認識（越低越好）。
- 同一題的答案 vs 錯誤選項：驗證為認識 10.0% vs 8.5%，差 +1.5 個百分點（95% CI -3.2 到 +6.2）。

## 1. 三組總覽

| 組別 | 題數 | 說認識 | 驗證為認識 | 機率基準 | 可查證上限 | 靠作品名 | 靠相關歌手 | 說認識但查無佐證 |
|---|---|---|---|---|---|---|---|---|
| 冷門候選 | 599 | 59.8% | 9.0% | 0.0% | 99.2% | 5.8% | 5.3% | 84.9% 的「說認識」 |
| 熱門 | 100 | 83.0% | 57.0% | 0.0% | 100.0% | 51.0% | 40.0% | 31.3% 的「說認識」 |
| 假名字 | 50 | 12.0% | 0.0% | – | – | 0.0% | 0.0% | – |

「可查證上限」＝MusicBrainz 上至少有一個可用來驗證的作品名或相關歌手的比例，就算模型全知，驗證為認識也不會超過它。
「說認識但查無佐證」包含兩種情況：模型真的有點印象但說不出可查證的細節，或是編造。第 6 節有例子。

## 2. 越熱門越認識嗎？（依 2024 年聽眾數）

| 區間 | 題數 | 說認識 | 驗證為認識 |
|---|---|---|---|
| 冷門 3-5 位聽眾 | 108 | 50.9% | 3.7% |
| 冷門 6-9 位聽眾 | 143 | 58.7% | 6.3% |
| 冷門 10-14 位聽眾 | 168 | 63.1% | 10.7% |
| 冷門 15-22 位聽眾 | 180 | 62.8% | 12.8% |
| 熱門 23-99 位聽眾 | 40 | 72.5% | 30.0% |
| 熱門 100-299 位聽眾 | 30 | 86.7% | 63.3% |
| 熱門 300+ 位聽眾 | 30 | 93.3% | 86.7% |

## 3. 答案和錯誤選項，模型認識的程度一樣嗎？

同一題的答案和錯誤選項，2024 年聽眾數完全相同、播放量在同一個四分位。共 200 題。如果模型比較認識答案，只給歌手名的 B1 就能靠「認不認識」猜答案，這是熱門度配對擋不掉的捷徑。

| | 答案 | 錯誤選項 | 差（百分點） | 95% CI |
|---|---|---|---|---|
| 驗證為認識 | 10.0% | 8.5% | +1.5 | -3.2 到 +6.2 |
| 說認識 | 60.0% | 59.8% | +0.2 | -8.0 到 +9.0 |
| 可查證上限（和模型無關） | 98.0% | 99.8% | -1.8 | -4.0 到 +0.0 |

## 4. 說認識的時候，基本資料對不對？

只算模型說認識、而且 MusicBrainz 有這項資料的歌手。機率基準＝同一批回答拿去對另一位歌手的資料。

| 項目 | 冷門 | 冷門機率基準 | 熱門 | 熱門機率基準 |
|---|---|---|---|---|
| 國家 | 66.6%（323） | 8.5% | 82.3%（79） | 23.4% |
| 個人／團體 | 88.6%（342） | 51.2% | 90.2%（82） | 48.1% |
| 出生或成立年（±2 年） | 3.4%（236） | 0.0% | 12.2%（74） | 1.5% |
| 類型（有共同字） | 69.7%（195） | 17.4% | 91.3%（69） | 27.0% |

## 5. 名字和別的歌手撞名時

MusicBrainz 上有不只一位歌手叫這個名字時，模型可能講的是另一位，這種情況會被算成不認識（保守）。

| 組別 | 題數 | 驗證為認識 |
|---|---|---|
| 冷門，名字唯一 | 482 | 9.8% |
| 冷門，有同名歌手 | 117 | 6.0% |
| 熱門，名字唯一 | 82 | 61.0% |
| 熱門，有同名歌手 | 18 | 38.9% |

## 6. 例子

**冷門、驗證為認識**（共 54 位，列前 4 位）

- Kingswood；MusicBrainz：Group, Australia, 2010；命中：change of heart<br>模型回答：`{"known": true,  "type": "group",  "country": "Australia",  "begin_year": null,  "genres": ["Indie rock", "Garage rock"],  "releases": ["Change of Heart", "Microscopic Rock", "Live at the Flying Duck"],  "related_artists": null}`
- Kool Moe Dee；MusicBrainz：Person, United States, 1962；命中：how ya like me now<br>模型回答：`{"known": true,  "type": "person",  "country": "United States",  "begin_year": null,  "genres": ["Hip Hop", "Rap"],  "releases": ["How Ya Like Me Now", "I Go to the Doctor", "Go See the Doctor"],  "related_artists": ["LL Cool J", "Run-DMC", "Heavy D"]}`
- Bernard Parmegiani；MusicBrainz：Person, France, 1927；命中：de natura sonorum<br>模型回答：`{"known": true,  "type": "person",  "country": "France",  "begin_year": null,  "genres": ["electronic", "concrete music", "musique concrète"],  "releases": ["L'Origine", "De Natura Sonorum", "L'Origine"],  "related_artists": ["Pierre Henry", "Iannis Xenakis", `
- Tony Kakkar；MusicBrainz：Person, India, None；命中：coca cola<br>模型回答：`{"known": true,  "type": "person",  "country": "India",  "begin_year": null,  "genres": ["Pop", "Bollywood"],  "releases": ["Coca Cola", "Dheeme Dheeme", "Kurta"],  "related_artists": ["Tony Kakkar's family members are also involved in the music industry, but `

**冷門、說認識但查無佐證**（共 304 位，列前 4 位）

- NOCTURNAL BLOODLUST；MusicBrainz：Group, Japan, 2009<br>模型回答：`{"known": true,  "type": "group",  "country": "Japan",  "begin_year": null,  "genres": ["Visual kei", "J-Rock", "Darkwave"],  "releases": ["NOCTURNAL BLOODLUST", "NOCTURNAL BLOODLUST II", "NOCTURNAL BLOODLUST III"],  "related_artists": []}`
- Divisive；MusicBrainz：Group, United States, None<br>模型回答：`{"known": true,  "type": "group",  "country": "United Kingdom",  "begin_year": null,  "genres": ["Heavy Metal", "Hard Rock"],  "releases": ["Divisive", "The Waking Dead"],  "related_artists": ["Rob Halford"]}`
- David Hicken；MusicBrainz：Person, United Kingdom, None<br>模型回答：`{"known": true,  "type": "person",  "country": "United Kingdom",  "begin_year": null,  "genres": ["progressive rock", "new age", "classical"],  "releases": ["The Piano Album", "The Piano Album 2", "The Piano Album 3"],  "related_artists": ["David Hicken's solo`
- For All Eternity；MusicBrainz：Group, Australia, None<br>模型回答：`{"known": true,  "type": "group",  "country": "Australia",  "begin_year": null,  "genres": ["deathcore", "metalcore"],  "releases": ["The Ground Below", "The Ground Below (EP)", null],  "related_artists": null}`

**假名字卻說認識**（共 6 位，列前 4 位）

- Max McAnuff<br>模型回答：`{"known": true,  "type": "person",  "country": "United Kingdom",  "begin_year": null,  "genres": ["Reggae", "Dancehall"],  "releases": ["Rise Up", "Rise Up (Remixes)"],  "related_artists": ["The Selecter", "The Beat", "UB40"]}`
- Mist Edwards<br>模型回答：`{"known": true,  "type": "person",  "country": "United States",  "begin_year": null,  "genres": ["country", "blues"],  "releases": ["Mist Edwards"],  "related_artists": null}`
- Os Moleque<br>模型回答：`{"known": true,  "type": "group",  "country": "Brazil",  "begin_year": null,  "genres": ["Samba", "Forró"],  "releases": ["Moleque", "Moleque 2", "Moleque 3"],  "related_artists": null}`
- Espacio Griner<br>模型回答：`{"known": true,  "type": "group",  "country": "Spain",  "begin_year": null,  "genres": ["electronic", "indie rock"],  "releases": ["Espacio Griner", "El Poder de la Palabra"],  "related_artists": null}`

## 7. 執行資訊

- 模型：`meta-llama/Llama-3.1-8B-Instruct`，prompt 版本 `fam-v1`，temperature 0
- 有回答 749／749，呼叫失敗 0，JSON 解析失敗 1
- 平均每題 0.98 秒；token：輸入 151067，輸出 34813

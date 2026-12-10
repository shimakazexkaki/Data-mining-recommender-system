# Every method's full rank of the answer, and a case the time-valid CF+KG loses (test, E3)

Rank of the answer among the 100 candidates (bold = in the top ten). Every method's scores were recomputed for these questions with its frozen model.

Check: every method's rescored top ten equals its committed test file for all 91 questions scored here.

## The report's four cases and the picked loss case

| question | user's top artists (2024 plays) | answer (listeners; best path) | KG-only | KG match t.v. | KG match (16) | CF (B4) | CF+KG t.v. | CF+KG (49) |
|---|---|---|---|---|---|---|---|---|
| test-00801 | Caravan Palace 192, Swingrowers 59, 20syl 43 | Tape Arcade (3; 1-hop) | **1** | **1** | **1** | 22 | **1** | **1** |
| test-00492 | Arcade Fire 519, Linkin Park 440, Kerry King 403 | Riskee and The Ridicule (6; no path) | 84 | 55 | 13 | **2** | **8** | 11 |
| test-01511 | The Warning 160, Dream Theater 158, Pink Floyd 119 | Jack Lee (8; via artist) | **3** | **2** | **2** | 59 | 32 | 25 |
| test-00223 | Tinashe 7,037, Amaarae 589, Kehlani 478 | The Firm (4; via label) | **1** | 83 | 37 | 79 | 81 | 77 |
| test-00759 (picked) | Maclaine Diemer 89, Netsky 56, Michelle Birsky 56 | Fiva (15; no path) | 62 | **4** | 15 | **4** | 26 | 35 |

## The 87 answers CF has in its top ten and the time-valid CF+KG does not

| | no path | via label | via artist | 1-hop |
|---|---|---|---|---|
| answer's best path | 57 | 18 | 11 | 1 |

| CF's rank | 1-3 | 4-7 | 8-10 |
|---|---|---|---|
| answers | 4 | 27 | 56 |

| time-valid CF+KG's rank | 11-20 | 21-50 | 51-100 | median |
|---|---|---|---|---|
| answers | 76 | 11 | 0 | 13 |

## The picked case and the alternatives

Rule (fixed in the code): among the lost answers without a stored KG path, the one CF ranks best (ties: question id); then the next four, and the first lost answer with a path.

| question | user's top artists (2024 plays) | answer (listeners; best path) | KG-only | KG match t.v. | KG match (16) | CF (B4) | CF+KG t.v. | CF+KG (49) |
|---|---|---|---|---|---|---|---|---|
| test-00759 (picked) | Maclaine Diemer 89, Netsky 56, Michelle Birsky 56 | Fiva (15; no path) | 62 | **4** | 15 | **4** | 26 | 35 |
| test-01674 | Tame Impala 207, ((( O ))) 148, Tom Misch 138 | Loveless (19; no path) | 97 | 89 | 28 | **4** | 11 | **7** |
| test-01957 | Beth Gibbons 428, The Smile 308, Mitski 286 | Sharp Pins (12; no path) | 94 | 87 | 62 | **4** | 16 | 24 |
| test-01973 | Taylor Swift 1,366, Ed Sheeran 975, Kali Uchis 969 | Silent Partner (7; no path) | 90 | 76 | 97 | **4** | 12 | 27 |
| test-00679 | Chappell Roan 546, Sabrina Carpenter 277, Charli xcx 254 | Tessa Rose Jackson (12; no path) | 69 | 75 | 57 | **5** | 17 | 30 |
| test-03560 (with a path) | Childish Gambino 491, TV Girl 473, Cage the Elephant 353 | dada (17; via label) | 34 | 37 | **8** | **1** | 11 | **10** |

Candidates that took the answer's place: in the time-valid CF+KG's top ten but not in CF's (rank under CF+KG t.v. / CF; best stored path; links text when among KG match t.v.'s 40 best):

- test-00759 (Fiva): Noah Giesler (2 / 13; no path; -); Bullet Tooth (3 / 12; via artist; co-credited with Bklava (co-credited with MJ Cole [2])); Paula Dalla Corte (6 / 16; no path; co-credited with Samu Haber [1]); Nicole Millar (7 / 28; via label; co-credited with Jauz [2]; co-credited with MUKI (co-credited with Yvng Jalapeño [1]); on label "Bite This!" (18 artists) with Jauz [2], DNMO [1])
- test-01674 (Loveless): Cleopold (3 / 18; 1-hop; co-credited with Frameworks [1]; co-credited with Miami Horror [6]; co-credited with Cassian (co-credited with Hayden James [26])); Kaz James (4 / 22; 1-hop; co-credited with What So Not [2]; co-credited with David Guetta [12]; co-credited with Winona Oak (co-credited with ELIO [18])); Kalan.FrFr (5 / 15; 1-hop; co-credited with Ty Dolla $ign [2]; co-credited with Steve Aoki [5]; co-credited with Destiny Rogers (co-credited with Lost Kings [12])); Ro James (6 / 20; via artist; co-credited with Jimi Tents (co-credited with Kill Paris [2]); on label "ByStorm Entertainment" (14 artists) with Lil Yachty [6], J. Cole [3] and 2 more); Inayah (7 / 11; no path; -); Danko (9 / 14; via artist; co-credited with Dastic [2]; co-credited with Marnik (co-credited with R3HAB [9]); on label "Dharma" (71 artists) with AHEE [1], Arman Cekin [2] and 5 more)
- test-01957 (Sharp Pins): Paulo Ricardo (3 / 23; 1-hop; co-credited with Caetano Veloso [38]; co-credited with Renato Russo (co-credited with Leila Pinheiro [1]); on label "Universal Music Ltda." (419 artists) with Leila Pinheiro [1], Hyldon [1] and 29 more); Free Energy (7 / 15; via label; on label "White Iris" (15 artists) with Big Search [2], Danz CM [4] and 1 more; on label "XL Recordings" (219 artists) with Toy Selectah [1], Blue Roses [1] and 56 more); Antonio Forcione (10 / 19; via label; co-credited with Sabina (co-credited with La Yegros [2]); on label "Jazzpoint" (16 artists) with Louis Armstrong & His All-Stars [16]; on label "Naim Records" (13 artists) with Sons of Kemet [9])
- test-01973 (Silent Partner): Allison Moorer (2 / 19; via artist; co-credited with Hayes Carll (co-credited with Brandy Clark [103]); on label "Thirty Tigers" (181 artists) with Cimafunk [35], Greensky Bluegrass [17] and 12 more; on label "Proper Records" (211 artists) with Spike Jones and His City Slickers [2], Ravi Shankar [1] and 11 more); Chloe Tang (4 / 11; no path; -); Through the Roots (6 / 14; via artist; co-credited with Walshy Fire (co-credited with LUDMILLA [129]); on label "Ineffable Records" (66 artists) with Brother Ali [1]); New York Jazz Trio (8 / 13; no path; -); John Lucas (9 / 12; no path; -)
- test-00679 (Tessa Rose Jackson): 우진 (3 / 16; 1-hop; member of Stray Kids [41]); Magroove (7 / 20; no path; co-credited with Melanie Faye (co-credited with Still Woozy [2])); detahjae (9 / 18; no path; -); MADAX (10 / 13; no path; -)
- test-03560 (dada): Christie Front Drive (6 / 11; via label; on label "Dark Operative" (8 artists) with The All‐American Rejects [7]); bugcried (7 / 13; no path; -); Johanna Warren (10 / 15; 1-hop; supporting vocalist for Iron & Wine [11]; on label "Team Love" (43 artists) with Bright Eyes [5]; on label "Carpark Records" (66 artists) with Beach House [98])

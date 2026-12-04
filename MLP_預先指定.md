# MLP nested CV 預先指定（2026-12-04，跑之前寫定）

## 目的
把本 repo 早期的 MLP 實驗（`deepLearning.py`，結果不可報告）改寫成可寫進論文的版本：
評估流程與主研究 `CardiacPatientData_LSTM` 的 RF / LR 基準（`baselines_nested_v2.py`）**完全對齊**，
讓 MLP 的 OOF 預測可以和 RF / LR 逐病人配對比較。

本文件在看到任何 MLP 真實結果前 commit。結果出來後若想改任何設定，必須另開版本、另寫預先指定文件。

## 舊版問題與對應修正
| 舊版問題 | 本版做法 |
|---|---|
| 以「列」切分，同一病人同時在訓練與測試集 | 以**病人**為單位：每位病人一筆樣本，外層切分在病人層級 |
| 缺失標記 `*_is_missing` + 全資料填補 → 模型看出「有沒有抽血」（捷徑） | 讀**原始** CSV，不用 Cleaned CSV，不建缺失標記；檢驗值以病人內 LOCF（只用過去）補齊，視窗內不會再有「抽血與否」的訊號 |
| 填補值、StandardScaler 用全資料 fit | 中位數填補與標準化包在每一折內，只用該折訓練病人 fit（內層每一折也各自 fit） |
| 預測 `Outcome`（1 = 未發生 IHCA），recall 對錯的類別 | `IHCA = 1 - Outcome`，所有指標對 IHCA 計算 |
| 固定 80/20 一次切分、沒有調參流程、門檻 0.5 | nested CV：外層 5 折評估、內層 3 折選參數、epoch 數與門檻 |
| 準確率為主要指標（類別不平衡下沒有意義） | 主要指標 AUC；另報 Youden 門檻下的 recall / precision |
| 沒有固定 seed | 所有 seed 固定，可完整重現 |

## 資料與特徵（與主研究 `baselines_nested_v2.py` 相同，delta=False）
- 資料：`Data/CardiacPatientData.csv`，依 `ID` 穩定排序（病人內保留原列順序 = 時間順序）。
- 標籤：`IHCA = 1 - Outcome`（病人層級，每位病人固定）。
- 生理不合理值設為缺失（範圍與主研究 `PLAUSIBLE` 相同，BT 為 °F）：
  SBP 40–300、DBP 20–200、HR 20–250、RR 4–60、SpO2 50–100、BT 86–113、GCS 3–15。
- 病人內 LOCF（向前延續），取每位病人最後 10 筆紀錄。
- 特徵（每位病人一列）：
  - 生命徵象 SBP、DBP、HR、RR、BT、SpO2、GCS：最後值、平均、最小、最大、標準差、斜率（6 × 7 = 42）
  - 靜態 Age、Gender：最後值（2）
  - 檢驗值 Na、K、Cl、Urea、Ceratinine：最後值（5；`no_labs` 不用）
- **不使用** Smoke、Alcoholic、FHCD、TriageScore：主研究未使用，且缺失率 27–32%、缺失與結果相關，易成捷徑。
- **不使用**任何缺失標記、紀錄筆數。

## 預先指定的分析（三個都跑、全部報告）
- `primary`：全部 112 人，含檢驗值
- `no_labs`：不用檢驗值
- `min10`：只用紀錄 ≥ 10 筆的病人

## 評估流程
- 外層：`StratifiedKFold(5, shuffle=True, random_state=42 + r)`，r = 0, 1, 2（repeat 1–3），與主研究相同的折。
- 內層：`StratifiedKFold(3, shuffle=True, random_state=(42 + r) * 10 + f)`，f 為外層折編號 1–5。
- 每一折（含內層）的前處理：`SimpleImputer(median)` → `StandardScaler`，只用該折訓練病人 fit。
- 類別權重：`balanced`（依該折訓練病人計算）。

## 模型
- 架構：Input → Dense(h, ReLU, L2=λ) → Dropout(d) → Dense(h, ReLU, L2=λ) → Dropout(d) → Dense(1, sigmoid)
  （保留舊版兩層隱藏層的設計，加上正則化以因應小樣本）
- Adam，learning rate 1e-3，binary cross-entropy，batch size 16。
- 內層搜尋網格（8 組，依此順序；平手取先出現者）：h ∈ {16, 64} × d ∈ {0.2, 0.5} × λ ∈ {1e-4, 1e-2}。
- 內層每組參數：3 個內層折各訓練一次，早停監看內層驗證折的 loss（patience 20、最多 300 epoch、還原最佳權重）。
- 選參數：內層 3 折 AUC 平均最高者。
- epoch 數：選定參數在 3 個內層折的最佳 epoch 中位數。
- 門檻：選定參數的內層 OOF 預測（3 折合併）的 Youden 指數。
- 外層最終模型：用選定參數與 epoch 數，在全部外層訓練病人上訓練（無驗證集、無早停），
  **5 個 seed 的預測平均**（降低小樣本下初始化造成的變異）。

## 報告指標
- 每折 AUC 的平均與標準差（15 折）。
- Repeat 1 的 pooled OOF AUC 與 bootstrap 95% CI（2000 次，seed 0）—— 與主研究的 `pooled_auc_r1` 對應。
- Youden 門檻下的 recall、precision（每折平均）。
- 輸出：`results/mlp_<analysis>_folds.csv`、`_oof.csv`、`_summary.csv`。

## 捷徑檢查（參照用）
在相同外層折上，以單一變數的 logistic regression 評估：
- 「紀錄筆數」單獨的 AUC
- 「視窗內實際有抽血的列比例」（LOCF 前）單獨的 AUC

模型本身看不到這兩個變數；列出來是讓讀者知道「只靠捷徑」能到多少。

## 與主研究 RF / LR 的比較（次要）
- 讀 `../CardiacPatientData_LSTM/results_baselines_v2_<analysis>_oof.csv`（唯讀，不複製）。
- 先確認病人 ID、標籤、repeat 1 的折分配與本程式完全相同；不同則不比較並報錯。
- Repeat 1 的 OOF 預測，MLP vs RF、MLP vs LR 配對 DeLong 檢定，3 個分析共 6 個檢定，Holm 校正。
- 預期：小樣本（19 位 IHCA）下 MLP 不太可能顯著優於 RF / LR；無論結果如何都照實報告。

## 舊程式的處置
`deepLearning.py`、`Preprocessing/Clean_and_Feature_missing_values.py`、`Data/CardiacPatientData_Cleaned.csv`
保留作為歷史紀錄（4/9 會議用），結果不可報告；論文方法以本文件與 `MLP_nested_cv.py` 為準。

## 結果（2026-12-04 跑完，設定未做任何更動）

執行：`MLP_nested_cv.py` commit 60b732d；三個分析同時執行，各約 2.3 小時。原始輸出在 `results/`。

### MLP 表現
| 分析 | 病人 / IHCA | 每折 AUC 平均 ± SD（15 折） | Repeat 1 pooled AUC（95% CI） | Recall | Precision |
|---|---|---|---|---|---|
| primary | 112 / 19 | 0.889 ± 0.103 | 0.856（0.723–0.963） | 0.706 | 0.813 |
| no_labs | 112 / 19 | 0.861 ± 0.104 | 0.809（0.660–0.930） | 0.628 | 0.827 |
| min10 | 103 / 13 | 0.905 ± 0.133 | 0.896（0.730–1.000） | 0.756 | 0.723 |

Recall / precision 為 Youden 門檻（內層決定）下的每折平均。

### 與主研究 RF / LR 的配對 DeLong（repeat 1，6 個檢定 Holm 校正）
| 分析 | 比較 | AUC（MLP vs 對手） | 差（95% CI） | p | Holm p |
|---|---|---|---|---|---|
| primary | MLP vs RF | 0.856 vs 0.889 | −0.033（−0.099, 0.033） | 0.329 | 1.0 |
| primary | MLP vs LR | 0.856 vs 0.865 | −0.009（−0.051, 0.033） | 0.673 | 1.0 |
| no_labs | MLP vs RF | 0.809 vs 0.865 | −0.057（−0.174, 0.061） | 0.344 | 1.0 |
| no_labs | MLP vs LR | 0.809 vs 0.808 | +0.001（−0.113, 0.114） | 0.992 | 1.0 |
| min10 | MLP vs RF | 0.896 vs 0.912 | −0.016（−0.082, 0.050） | 0.630 | 1.0 |
| min10 | MLP vs LR | 0.896 vs 0.898 | −0.003（−0.106, 0.101） | 0.961 | 1.0 |

兩邊病人、標籤、repeat 1 折分配已由程式核對完全一致。

### 捷徑檢查（單一變數 LR，每折 AUC 平均）
| 分析 | 只用紀錄筆數 | 只用抽血列比例 |
|---|---|---|
| primary / no_labs | 0.696 | 0.595 |
| min10 | 0.396 | 0.673 |

MLP 看不到這兩個變數。紀錄筆數在 primary 有一定預測力，但在 min10（紀錄筆數捷徑幾乎消失）MLP 仍有 0.896，表示表現不是靠序列長度。

### 解讀
- MLP 的辨識力與 RF / LR 相當，三個分析中都沒有顯著差異；點估計略低於 RF。
- 與舊版（AUC 0.9976）相比明顯下降，差距來自修正以列切分與缺失捷徑，不是模型變差。
- 每折 AUC 變異大（0.63–1.00）：每個測試折只有 2–4 位 IHCA，單折 AUC 不穩定，報告以 pooled AUC 與 CI 為主。

### 限制（不改設定，僅記錄）
- 最多 300 epoch：45 折中有 8 折選到的 epoch ≥ 280，上限可能略有限制；若要放寬須另開版本。
- 內層只用單一 seed 選參數，外層才用 5 seed 平均。
- 樣本小（19 位 IHCA；min10 只有 13 位），CI 寬，不足以偵測模型間的小差異。

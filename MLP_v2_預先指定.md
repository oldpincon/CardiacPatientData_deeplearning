# MLP v2 預先指定（2026-12-23，跑之前寫定）

## 目的
MLP v1（`MLP_預先指定.md`）的三個分析 AUC 0.84–0.89（repeat 1–3 pooled AUC 平均），沒有超過主研究的 RF。
主研究在同樣的摘要特徵上發現：視窗從最後 10 筆加長到 50 筆，RF 的 AUC 明顯上升（primary 0.881 → 0.935，
repeat 4–6 確認 0.898 → 0.919）。v2 檢查 MLP 是否也能從較長的視窗與變化量特徵得到同樣的進步。

本文件在看到任何 v2 真實結果前 commit。結果出來後若想改任何設定，必須另開版本、另寫預先指定文件。

## 與 v1 的差別（只有這兩項，其餘全部相同）
| 項目 | v1 | v2 |
|---|---|---|
| 視窗 | 每位病人最後 10 筆 | 每位病人最後 **50** 筆（紀錄不足 50 筆就用全部） |
| 生命徵象特徵 | 最後值、平均、最小、最大、標準差、斜率（6 個） | 上述 6 個 + **變化量 4 個**：`delta_last`、`delta_min`、`delta_max`、`delta_absmean` |
| 特徵數 | primary / min10 49、no_labs 44 | primary / min10 77、no_labs 72 |

- 變化量定義與主研究 `baselines_nested_v2.summarize(delta=True)` 相同：視窗內（LOCF 後）非缺失值的相鄰差 `np.diff`，
  取最後一個、最小、最大、絕對值平均；非缺失值少於 2 個時四個都為 0。
- v2 的特徵在執行前以程式核對（2026-12-23）：三個分析的病人、標籤、欄名與 LOCF 後序列都與主研究
  `load_patients` + `summarize(delta=True)`（`MAX_LEN=50`）相同；特徵值最大相對差 1.8 × 10⁻⁷，
  只來自主研究序列存成 float32、本程式用 float64 的數值精度。v1 特徵與修改前的程式逐值完全相同。
- `min10` 的定義不變（紀錄 ≥ 10 筆），不隨視窗長度改變。
- 不變的部分：資料與不合理值處理、病人內 LOCF、不用缺失標記與紀錄筆數、外層與內層切分、每折內中位數填補與標準化、
  `balanced` 類別權重、模型架構、8 組網格、早停與 300 epoch 上限、epoch 數與 Youden 門檻的決定方式、外層 5 個 seed 平均。
- 同時改兩項是刻意的：目標是 MLP 能達到的最好表現，不是拆解哪一項造成進步。結果無法歸因於單一項目，報告時會寫明。

## 預先指定的分析（三個都跑、全部報告）
`primary`、`no_labs`、`min10`，repeat 1–3（外層 `random_state = 42 + r`，與 v1 及主研究相同的折）。

## 主要比較：v2 vs v1
- 每個分析、每個 repeat 的 OOF 預測做配對 DeLong（v2 vs v1），每個分析 3 個檢定，分析內 Holm 校正。
- 報告各 repeat 的 pooled AUC 與 3 個 repeat 平均。

## 次要比較：v2 vs 基準（主研究結果，唯讀）
- v2 vs RF、v2 vs RF_len50（`results_baselines_v2_<analysis>_oof.csv`、`results_baselines_v2_len50_<analysis>_oof.csv`），
  每個 repeat 配對 DeLong，每個分析 6 個檢定，分析內 Holm 校正。
- 先核對病人、標籤、折分配完全相同，不同就報錯。

## 長度捷徑檢查（只描述，不檢定）
視窗變長後，模型可能部分靠紀錄長度判斷。照主研究 `length_check_v5.py`：
- 同長度組內 AUC：紀錄筆數分成 < 20、20–49、≥ 50 筆三組，只比較同組內的 IHCA × 非 IHCA 配對。
- 對象：MLP v1、MLP v2、RF、RF_len50，以及「只用紀錄筆數」參考線；repeat 1–3 平均。

## 判定與確認
- **v2 視為進步**：3 個分析中至少 2 個，v2 的 repeat 1–3 平均 pooled AUC 高於 v1，**且**同長度組內 AUC 也高於 v1。
- 若判定進步：在新的外層切分 repeat 4–6 上重跑 v1 與 v2（`--first-repeat 4`），以同樣的比較方式確認，結果附在本文末。
- 若未判定進步：不跑確認，MLP 論文版本維持 v1，v2 結果照實報告。
- 不論結果如何，都不再依 v2 結果調整設定後重跑。

## 輸出
- `MLP_nested_cv.py --version v2 --analysis <analysis>`：`results/mlp_v2_<analysis>_folds.csv`、`_oof.csv`、`_summary.csv`。
  v1 的輸出檔名與行為不變。
- `compare_mlp_v2.py`：`results/delong_mlp_v2.csv`、`results/length_matched_mlp_v2.csv`。

---

## 結果（2026-12-23，repeat 1–3）

`run_mlp.ps1 -Version v2 -Analysis <analysis>`（每折一個程序，設定與上方相同），比較用 `compare_mlp_v2.py`。
輸出：`results/mlp_v2_<analysis>_*.csv`、`results/delong_mlp_v2.csv`、`results/length_matched_mlp_v2.csv`。

### repeat 1–3 平均
| 分析 | 模型 | pooled AUC | 同長度組內 AUC |
|---|---|---|---|
| primary | MLP v2 | 0.766 | 0.783 |
| | MLP v1 | 0.871 | 0.849 |
| | RF | 0.881 | 0.864 |
| | RF_len50 | 0.935 | 0.920 |
| | 只用紀錄筆數 | 0.702 | 0.486 |
| no_labs | MLP v2 | 0.785 | 0.817 |
| | MLP v1 | 0.842 | 0.829 |
| | RF | 0.866 | 0.850 |
| | RF_len50 | 0.933 | 0.917 |
| | 只用紀錄筆數 | 0.702 | 0.486 |
| min10 | MLP v2 | 0.879 | 0.866 |
| | MLP v1 | 0.885 | 0.859 |
| | RF | 0.875 | 0.858 |
| | RF_len50 | 0.881 | 0.866 |
| | 只用紀錄筆數 | 0.597 | 0.456 |

### 主要比較：v2 vs v1（每個 repeat 配對 DeLong，分析內 Holm）
| 分析 | r1 差異（p_holm） | r2 | r3 |
|---|---|---|---|
| primary | −0.052（0.312） | −0.161（**0.041**） | −0.101（0.189） |
| no_labs | +0.022（0.595） | −0.088（0.218） | −0.105（0.390） |
| min10 | +0.005（1.000） | +0.007（1.000） | −0.031（0.285） |

### 次要比較：v2 vs RF / RF_len50
- 唯一 Holm 後顯著：primary repeat 2，v2 < RF_len50（−0.211，p_holm 0.039）。其餘皆不顯著。

### 判定
- 3 個分析中有 **0 個**同時滿足「pooled AUC 高於 v1」與「同長度組內 AUC 高於 v1」（min10 的同長度組內 AUC 略高，0.866 vs 0.859，但 pooled AUC 較低）。
- **未判定進步**：依預先指定不跑 repeat 4–6 確認，MLP 論文版本維持 v1；v2 照實報告為負面結果。
- primary 中 v2 顯著差於 v1（repeat 2）。可能原因（事後推測，未檢定）：77 個特徵對 112 位病人的 MLP 太多，較長視窗的摘要稀釋了最後幾筆的訊號；RF 在同樣的 50 筆視窗下反而進步，可能 MLP 對特徵數較敏感；但 RF_len50 也可能部分受紀錄長度影響，兩者不能直接歸因。
- 依預先指定，不再依 v2 結果調整設定後重跑。

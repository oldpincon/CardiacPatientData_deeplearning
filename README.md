# CardiacPatientData_deeplearning

以 MLP 預測心臟科病人的院內心跳停止（IHCA）。

- **論文用方法**：`MLP_nested_cv.py`（設定在跑之前寫定於 `MLP_預先指定.md`）。病人層級 nested CV，
  前處理與外層折與主研究 `CardiacPatientData_LSTM` 的 RF / LR 基準相同，可逐病人配對比較。
- **歷史紀錄**：`deepLearning.py` 與 `Preprocessing/Clean_and_Feature_missing_values.py` 是 2026-04 的早期探索。
  以列切分、缺失標記形成捷徑、填補值以全資料計算，2026.04.09 會議報告的 AUC 0.9976 是高估，**不可報告**。

## 檔案

| 路徑 | 說明 |
|---|---|
| `MLP_預先指定.md` | MLP 版本的預先指定（資料、特徵、流程、指標、比較方式），結果附在文末 |
| `MLP_nested_cv.py` | 論文用 MLP：病人層級 nested CV（外層 5 折 × 3 次重複、內層 3 折選參數） |
| `compare_with_baselines.py` | MLP 與主研究 RF / LR 的配對 DeLong 檢定（Holm 校正） |
| `results/` | `mlp_<analysis>_{folds,oof,summary}.csv`、`delong_mlp_vs_baselines.csv`、執行紀錄 |
| `Data/CardiacPatientData.csv` | 原始資料：112 位病人、5906 筆紀錄。`Outcome == 0` 代表 IHCA |
| `Data/CardiacPatientData_Cleaned.csv` | 舊版前處理輸出（有缺失捷徑，新分析不用） |
| `Preprocessing/Missing_Counts.py`、`Outcome_Counts.py` | 缺失率與 Outcome 分佈統計 |
| `Preprocessing/Clean_and_Feature_missing_values.py` | 舊版：產生 Cleaned CSV |
| `deepLearning.py` | 舊版 MLP（歷史紀錄） |
| `2026.04.09_meeting.md` | 4/9 會議報告內容（保留原文） |
| `git/` | git 操作說明 |

## 執行

```bat
set PYTHONUTF8=1
python MLP_nested_cv.py --analysis primary --quick   :: 只測試能不能跑
python MLP_nested_cv.py --analysis primary
python MLP_nested_cv.py --analysis no_labs
python MLP_nested_cv.py --analysis min10
python compare_with_baselines.py                     :: 需要主研究 repo 在 ..\CardiacPatientData_LSTM
```

資料路徑以程式檔位置為準，從任何目錄執行都可以。需要 pandas、numpy、scipy、scikit-learn、tensorflow。
三個分析同時執行時，每個約需 2.3 小時（16 核 CPU 實測）。

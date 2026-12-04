# CardiacPatientData_deeplearning

院內心跳停止（IHCA）預測的早期探索（2026-04）：對缺失值建立缺失標記並填補，再用 MLP 做二分類。
正式研究在 `CardiacPatientData_LSTM` repo。

> ⚠️ **本 repo 的結果不可報告。** 以列切分（同一病人同時出現在訓練與測試集）、缺失標記形成捷徑、
> 填補值以全資料計算，2026.04.09 會議報告的 AUC 0.9976 是高估，與主研究（病人層級 nested CV）不可比較。
> 詳見 `CLAUDE.md` 的「已知問題」。

## 檔案

| 路徑 | 說明 |
|---|---|
| `Data/CardiacPatientData.csv` | 原始資料：112 位病人、5906 筆紀錄。`Outcome == 0` 代表 IHCA |
| `Data/CardiacPatientData_Cleaned.csv` | 前處理輸出：9 個欄位加上 `*_is_missing` 標記，並填補缺失值 |
| `Preprocessing/Clean_and_Feature_missing_values.py` | 產生 Cleaned CSV |
| `Preprocessing/Missing_Counts.py` | 各欄位缺失率；Urea 缺失與否的 Outcome 比較 |
| `Preprocessing/Outcome_Counts.py` | Outcome 分佈 |
| `deepLearning.py` | 兩層 Dense(64) MLP，80/20 切分，訓練 10 epoch |
| `2026.04.09_meeting.md` | 4/9 會議報告內容（保留原文） |
| `git/` | git 操作說明 |

## 執行

```bat
set PYTHONUTF8=1
python Preprocessing\Clean_and_Feature_missing_values.py
python deepLearning.py
```

資料路徑以程式檔位置為準，從任何目錄執行都可以。需要 pandas、numpy、scikit-learn、tensorflow。

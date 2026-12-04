# CLAUDE.md

本檔提供 Claude Code 在此 repo 工作時的背景資訊（`main` 分支）。三個 repo 的關係見上層 `../CLAUDE.md`。

## 專案目的
IHCA 預測的早期探索（2026-04）：對缺失值建立缺失標記並填補，再用 MLP 做二分類。後續的正式研究在 `CardiacPatientData_LSTM`。

## 檔案
- `Data/CardiacPatientData.csv`：原始資料，與另外兩個 repo 的同名檔相同。
- `Data/CardiacPatientData_Cleaned.csv`：`Preprocessing/Clean_and_Feature_missing_values.py` 的輸出。9 個欄位（Urea、Ceratinine、Cl、Na、K、TriageScore、Smoke、Alcoholic、FHCD）各加一個 `*_is_missing` 標記，數值補全資料中位數、類別補眾數。
- `Preprocessing/Missing_Counts.py`、`Outcome_Counts.py`：缺失率與結果分佈統計。
- `deepLearning.py`：讀 Cleaned CSV，`train_test_split(test_size=0.2, stratify=y)` 後只用訓練集 fit `StandardScaler`，兩層 Dense(64) MLP，訓練 10 epoch，seed 固定為 42。
- `2026.04.09_meeting.md`：4/9 會議報告內容（保留原文；文中「死亡率」實為 IHCA 比例）。
- `git/`：git 操作說明（`git_manual.png`、`README.md`）。

## 已知問題（2026.04.09 報告的結果不可報告）
- **以列為單位切分**：同一病人的紀錄會同時出現在訓練集和測試集，等於洩漏。
- **缺失捷徑**：缺失標記與全資料填補讓模型看出「有沒有抽血」，`CardiacPatientData_LSTM` 已確認這是捷徑。
- 填補用的中位數 / 眾數是在全資料上算的，不是只用訓練資料。
- 2026-12-04 前的 `deepLearning.py` 在切分前就用全資料 fit `StandardScaler`（也是洩漏）；現已改為先切分、只用訓練集 fit。
- 因以上原因，AUC 0.9976、準確率 97.97% 是高估；與主研究（病人層級 nested CV，AUC 約 0.81–0.90）不可比較。
- 標籤：`Outcome == 0` 代表 IHCA，本 repo 直接預測 `Outcome`，所以 recall 是對「存活」類別算的，不是對 IHCA。
- 2026-12-04 前的 `deepLearning.py` 把「辨識力」印成 `accuracy`；現已改為 `auc`。

## 分支
- `main`：本檔描述的版本。
- `origin/experiment`（遠端，刻意不動）：已先切分再標準化、加入 `class_weight = {0: 5.9, 1: 1.0}`、輸出 `auc`，另有 `note` 筆記與根目錄 `git_manual.png`；但資料路徑寫死成別台電腦的絕對路徑，直接執行會找不到檔案。

## 執行
所有程式的資料路徑都以程式檔本身的位置為準，從任何目錄執行都可以。中文輸出需要 `set PYTHONUTF8=1`。

## 慣例
- 欄位 `Ceratinine` 是原始 CSV 的拼字，不要改。
- 程式註解與輸出使用繁體中文。
- 根目錄 `.gitignore` 刻意**不**忽略 `*.csv`：`Data/` 下的 CSV 保留在 git 中。

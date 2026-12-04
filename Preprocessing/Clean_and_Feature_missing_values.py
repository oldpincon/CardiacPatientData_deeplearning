# ⚠️ 歷史紀錄：本程式的缺失標記與全資料填補會造成「有沒有抽血」捷徑，只供舊版 deepLearning.py 使用。
#    論文用的 MLP_nested_cv.py 讀原始 CSV，不使用本程式的輸出。
from pathlib import Path

import pandas as pd

# 資料路徑以本檔位置為準，從任何目錄執行都找得到
DATA_DIR = Path(__file__).resolve().parent.parent / 'Data'

# 1. 讀取數據
train_df = pd.read_csv(DATA_DIR / 'CardiacPatientData.csv')

# 2. 定義需要處理的缺失欄位 (按缺失比例排序)
# 這些欄位缺失的紀錄 IHCA 比例明顯較高（注意：這正是後來確認的缺失捷徑）
cols_to_process = [
    'Urea', 'Ceratinine', 'Cl', 'Na', 'K',
    'TriageScore', 'Smoke', 'Alcoholic', 'FHCD'
]

print(f"開始處理 {len(cols_to_process)} 個缺失欄位...")

# 3. 執行「標記 + 補值」組合拳
for col in cols_to_process:
    # A. 建立缺失標記欄位 (這是為了保留「沒抽血/沒紀錄」這個危險訊號)
    # 1 代表缺失，0 代表有值
    train_df[f'{col}_is_missing'] = train_df[col].isnull().astype(int)

    # B. 根據欄位類型進行補值
    if col in ['Smoke', 'Alcoholic', 'FHCD']:
        # 類別型：補眾數 (Mode)
        mode_value = train_df[col].mode()[0]
        train_df[col] = train_df[col].fillna(mode_value)
    else:
        # 數值型：補中位數 (Median)
        median_value = train_df[col].median()
        train_df[col] = train_df[col].fillna(median_value)

# 4. 驗證處理結果
remaining_nulls = train_df.isnull().sum().sum()
print(f"✅ 處理完成！")
print(f"目前剩餘缺失值總數: {remaining_nulls}")
print(f"新增特徵數量: {len(cols_to_process)} (例如: Urea_is_missing)")

# 5. 查看前幾筆資料確認成果
print("\n--- 處理後的數據預覽 (部分欄位) ---")
display_cols = ['Urea', 'Urea_is_missing', 'Outcome']
print(train_df[display_cols].head())


# 將處理好且乾淨的資料存成新檔案

# 直接指定存檔到 Data 資料夾
output_path = DATA_DIR / 'CardiacPatientData_Cleaned.csv'
train_df.to_csv(output_path, index=False)

print(f"✅ 處理好的檔案已存入：{output_path}")

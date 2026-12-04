from pathlib import Path

import pandas as pd

# 資料路徑以本檔位置為準，從任何目錄執行都找得到
DATA_DIR = Path(__file__).resolve().parent.parent / 'Data'

train_df = pd.read_csv(DATA_DIR / 'CardiacPatientData.csv')

# 查看存活與死亡的具體個數
print("--- 數量統計 ---")
print(train_df['Outcome'].value_counts())

# 查看比例 (百分比)
print("\n--- 比例統計 ---")
print(train_df['Outcome'].value_counts(normalize=True).map('{:.2%}'.format))

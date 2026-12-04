from pathlib import Path

import pandas as pd
import numpy as np

# 資料路徑以本檔位置為準，從任何目錄執行都找得到
DATA_DIR = Path(__file__).resolve().parent.parent / 'Data'

train_df = pd.read_csv(DATA_DIR / 'CardiacPatientData.csv')

train_df.isnull().sum()


def Missing_Counts(Data, NoMissing=True):
    missing = Data.isnull().sum()

    if NoMissing == False:
        missing = missing[missing > 0]

    missing.sort_values(ascending=False, inplace=True)
    Missing_Count = pd.DataFrame(
        {'Column Name': missing.index, 'Missing Count': missing.values})
    Missing_Count['Percentage(%)'] = Missing_Count['Missing Count'].apply(
        lambda x: '{:.2%}'.format(x/Data.shape[0]))
    return Missing_Count


report = Missing_Counts(train_df)

print(report)

# 看看沒做 Urea 檢查的人 (Missing) 跟有做檢查的人 (Not Missing) 的存活率差異
print("--- 缺失 vs. 有值 的存活率 (Outcome 平均值) ---")
result = train_df.groupby(train_df['Urea'].isnull())['Outcome'].mean()
print(result)

from pathlib import Path

import pandas as pd

# 資料路徑以本檔位置為準，從任何目錄執行都找得到
DATA_DIR = Path(__file__).resolve().parent.parent / 'Data'

train_df = pd.read_csv(DATA_DIR / 'CardiacPatientData.csv')


def Missing_Counts(Data, include_complete=True):
    """統計各欄位缺失數與比例；include_complete=False 時只列出有缺失的欄位。"""
    missing = Data.isnull().sum()

    if not include_complete:
        missing = missing[missing > 0]

    missing.sort_values(ascending=False, inplace=True)
    Missing_Count = pd.DataFrame(
        {'Column Name': missing.index, 'Missing Count': missing.values})
    Missing_Count['Percentage(%)'] = Missing_Count['Missing Count'].apply(
        lambda x: '{:.2%}'.format(x/Data.shape[0]))
    return Missing_Count


report = Missing_Counts(train_df)

print(report)

# 比較 Urea 缺失 (True) 與有值 (False) 的紀錄，未發生 IHCA 的比例差異
# 註：Outcome == 1 代表未發生 IHCA，Outcome == 0 代表 IHCA；這不是存活率
print("--- 缺失 vs. 有值 的未發生 IHCA 比例 (Outcome 平均值) ---")
result = train_df.groupby(train_df['Urea'].isnull())['Outcome'].mean()
print(result)

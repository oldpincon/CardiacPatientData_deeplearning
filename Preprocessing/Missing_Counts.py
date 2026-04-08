import pandas as pd
import numpy as np

train_df = pd.read_csv(
    r'C:\Users\User\OneDrive\桌面\實驗室\論文\Data\CardiacPatientData.csv')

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

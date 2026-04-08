import pandas as pd

train_df = pd.read_csv(
    r'C:\Users\User\OneDrive\桌面\實驗室\論文\Data\CardiacPatientData.csv')

# 查看存活與死亡的具體個數
print("--- 數量統計 ---")
print(train_df['Outcome'].value_counts())

# 查看比例 (百分比)
print("\n--- 比例統計 ---")
print(train_df['Outcome'].value_counts(normalize=True).map('{:.2%}'.format))

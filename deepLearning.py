# version:main
# ⚠️ 歷史紀錄（2026.04.09 會議用），結果不可報告：以列切分、缺失捷徑、預測的是 Outcome 而非 IHCA。
# 論文用的方法是 MLP_nested_cv.py（設定見 MLP_預先指定.md）。
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import tensorflow as tf

# 固定亂數種子（Python、NumPy、TensorFlow），讓結果可重現
SEED = 42
tf.keras.utils.set_random_seed(SEED)

# 資料路徑以本檔位置為準，從任何目錄執行都找得到
df = pd.read_csv(Path(__file__).resolve().parent / 'Data' / 'CardiacPatientData_Cleaned.csv')


x = df.drop(['Outcome', 'ID'], axis=1).values
y = df['Outcome'].values

# 先切分再標準化：scaler 只能用訓練集 fit，避免測試集資訊洩漏
# 注意：這裡仍是以「列」切分，同一病人可能同時出現在訓練與測試集（見 CLAUDE.md 已知問題）
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=SEED, stratify=y)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

model = Sequential([
    Dense(64, activation='relu', input_shape=(x_train.shape[1],)),
    Dense(64, activation='relu'),
    Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Recall(name='recall'),     # 抓漏率 (認得)
        tf.keras.metrics.Precision(name='precision'),  # 精準度 (認得)
        tf.keras.metrics.AUC(name='auc')            # 分辨力 (認得)
    ]
)

model.fit(x_train, y_train, epochs=10, batch_size=32, verbose=1)

loss, accuracy, recall, precision, auc = model.evaluate(
    x_test, y_test, verbose=0)

print("測試集上的損失:", loss)
print("測試集上的準確率:", accuracy)
print("測試集上的抓漏率:", recall)
print("測試集上的精準度:", precision)
print("測試集上的辨識力:", auc)

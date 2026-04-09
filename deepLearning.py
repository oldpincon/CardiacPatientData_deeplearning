# version:experiment
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import tensorflow as tf

df = pd.read_csv(
    r'C:\Users\User\OneDrive\桌面\實驗室\論文\Data\CardiacPatientData_Cleaned.csv')


x = df.drop(['Outcome', 'ID'], axis=1).values
y = df['Outcome'].values

scaler = StandardScaler()
x = scaler.fit_transform(x)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)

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

class_weights = {0: 5.9, 1: 1.0}

model.fit(x_train, y_train, epochs=10, batch_size=32,
          verbose=1, class_weight=class_weights)

loss, accuracy, recall, precision, auc = model.evaluate(
    x_test, y_test, verbose=0)

print("測試集上的損失:", loss)
print("測試集上的準確率:", accuracy)
print("測試集上的抓漏率:", recall)
print("測試集上的精準度:", precision)
print("測試集上的辨識力:", auc)

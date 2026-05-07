# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout, Bidirectional
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# ==============================
# 2. LOAD DATA
# ==============================
df = pd.read_csv("GOOGL.csv")

# IMPORTANT: Sort by date
df = df.sort_values('Date')

print(df)

# Keep required columns
df = df[['Open', 'High', 'Low', 'Close', 'Volume']]

# ==============================
# 3. TRAIN-TEST SPLIT
# ==============================
train_size = int(len(df) * 0.8)
train_data = df[:train_size]
test_data = df[train_size:]

# ==============================
# 4. SCALING
# ==============================
scaler = MinMaxScaler()

train_scaled = scaler.fit_transform(train_data)
test_scaled = scaler.transform(test_data)

# ==============================
# 5. CREATE SEQUENCES
# ==============================
def create_dataset(data, time_step=100):
    X, y = [], []
    for i in range(time_step, len(data)):
        X.append(data[i-time_step:i])
        y.append(data[i, 3])  # Predict "Close"
    return np.array(X), np.array(y)

time_step = 100

X_train, y_train = create_dataset(train_scaled, time_step)
X_test, y_test = create_dataset(test_scaled, time_step)

# ==============================
# 6. BUILD MODEL (IMPROVED)
# ==============================
model = Sequential()

model.add(Bidirectional(LSTM(100, return_sequences=True),
                        input_shape=(X_train.shape[1], X_train.shape[2])))
model.add(Dropout(0.2))

model.add(Bidirectional(LSTM(100)))
model.add(Dropout(0.2))

# NEW Dense layer for better learning
model.add(Dense(25, activation='relu'))
model.add(Dense(1))

model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')

# ==============================
# 7. EARLY STOPPING
# ==============================
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=7,
    restore_best_weights=True
)

# ==============================
# 8. TRAIN MODEL
# ==============================
history = model.fit(
    X_train, y_train,
    epochs=18,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[early_stop],
    shuffle=False,   # IMPORTANT for time series
    verbose=1
)

# ==============================
# 9. PREDICTIONS
# ==============================
train_pred = model.predict(X_train)
test_pred = model.predict(X_test)

# ==============================
# 10. INVERSE SCALING
# ==============================
def inverse_transform(pred, data):
    temp = np.zeros((len(pred), data.shape[1]))
    temp[:, 3] = pred[:, 0]  # Close column
    return scaler.inverse_transform(temp)[:, 3]

train_pred_actual = inverse_transform(train_pred, train_scaled)
y_train_actual = inverse_transform(y_train.reshape(-1, 1), train_scaled)

test_pred_actual = inverse_transform(test_pred, test_scaled)
y_test_actual = inverse_transform(y_test.reshape(-1, 1), test_scaled)

# ==============================
# 11. RMSE
# ==============================
train_rmse = np.sqrt(mean_squared_error(y_train_actual, train_pred_actual))
test_rmse = np.sqrt(mean_squared_error(y_test_actual, test_pred_actual))

print("Train RMSE:", train_rmse)
print("Test RMSE:", test_rmse)

# ==============================
# 12. PLOT
# ==============================
plt.figure(figsize=(14,6))

plt.plot(y_test_actual, label="Actual Price")
plt.plot(test_pred_actual, label="Predicted Price")

plt.title("Stock Price Prediction (Improved LSTM)")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.show()
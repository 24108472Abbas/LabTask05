import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tensorflow import keras
from tensorflow.keras import layers

df = pd.read_csv("penguins.csv")
df = df.dropna(subset=["body_mass_g"])

for col in ["bill_length_mm", "bill_depth_mm", "flipper_length_mm"]:
    df[col] = df[col].fillna(df[col].median())

df["sex"] = df["sex"].fillna(df["sex"].mode()[0])

df = pd.get_dummies(df, columns=["species", "island", "sex"], dtype=int)

X = df.drop("body_mass_g", axis=1)
y = df["body_mass_g"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler_x = StandardScaler()
X_train_scaled = scaler_x.fit_transform(X_train)
X_test_scaled = scaler_x.transform(X_test)

scaler_y = StandardScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1))

keras.utils.set_random_seed(42)

model = keras.Sequential([
    layers.Input(shape=(X_train_scaled.shape[1],)),
    layers.Dense(16, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(1)
])

model.compile(optimizer="adam", loss="mse", metrics=["mae"])
model.fit(X_train_scaled, y_train_scaled, epochs=100, batch_size=16, validation_split=0.2, verbose=0)

y_pred = scaler_y.inverse_transform(model.predict(X_test_scaled)).flatten()

print("Test MAE :", round(mean_absolute_error(y_test, y_pred), 2), "grams")
print("Test RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2), "grams")
print("Test R2  :", round(r2_score(y_test, y_pred), 4))

model.save("model/ann_model.keras")
joblib.dump(scaler_x, "model/scaler_x.pkl")
joblib.dump(scaler_y, "model/scaler_y.pkl")
joblib.dump(list(X.columns), "model/feature_columns.pkl")

print("Model and preprocessing files saved in the model folder")
print("Feature order:", list(X.columns))

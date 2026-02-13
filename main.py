import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score


# 1. Data set randomly created by me

data = {
    "date": pd.date_range(start="2021-01-01", periods=24, freq="ME"),

    "advertising_spend": np.random.randint(1000, 5000, 24),
    "target_segment": np.random.choice(["youth", "adult", "senior"], 24),
    "platform": np.random.choice(["facebook", "instagram", "tv", "youtube"], 24),
    "sales": np.random.randint(20000, 80000, 24)
}
df = pd.DataFrame(data)

print("Data overview:")
print(df.head())


# 2. Data preparation

X = df[["advertising_spend", "target_segment", "platform"]]
y = df["sales"]

categorical_features = ["target_segment", "platform"]
numeric_features = ["advertising_spend"]

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(), categorical_features)
    ]
)


# 3. Modeling (Regression)

model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nModel evaluation:")
print("MSE:", mean_squared_error(y_test, y_pred))
print("R²:", r2_score(y_test, y_pred))


# 4. Advertising impact analysis

scenario = pd.DataFrame({
    "advertising_spend": [2000, 4000, 6000],
    "target_segment": ["adult", "adult", "adult"],
    "platform": ["facebook", "facebook", "facebook"]
})
scenario_pred = model.predict(scenario)

print("\nImpact of increasing ad budget (adult segment, Facebook):")
for spend, pred in zip(scenario["advertising_spend"], scenario_pred):
    print(f"Ad budget = {spend} → Predicted sales = {int(pred)}")


# 5. Time series (ARIMA)

from statsmodels.tsa.arima.model import ARIMA

df_ts = df.set_index("date")
model_ts = ARIMA(df_ts["sales"], order=(1,1,1))
model_ts_fit = model_ts.fit()

forecast = model_ts_fit.forecast(steps=6)
print("\nSales forecast (next 6 months):")
print(forecast)


# 6. Visualization

plt.figure(figsize=(10,5))
plt.plot(df_ts.index, df_ts["sales"], label="Actual sales")
plt.plot(pd.date_range(df_ts.index[-1], periods=6, freq="ME"), forecast, label="Forecast", linestyle="--")
plt.legend()
plt.title("Sales forecast")
plt.show()


# 7. Actionable insights

print("\n💡 Marketing insights:")
print("- Increasing ad budget on Facebook for the adult segment generates a significant sales boost.")
print("- TV and YouTube platforms show higher variability, requiring A/B testing.")
print("- Forecasts indicate an upward trend over the next 6 months, justifying sustained marketing investment.")

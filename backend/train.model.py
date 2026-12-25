import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
import joblib
from pathlib import Path

# Load AQI dataset
base_dir = Path(__file__).resolve().parent.parent
data = pd.read_csv(base_dir / "data" / "aqi_data.csv")

# Sort data city-wise and date-wise
data["date"] = pd.to_datetime(data["date"])
data = data.sort_values(["city", "date"])

# Use previous day's AQI to predict next day's AQI
data["previous_aqi"] = data.groupby("city")["aqi"].shift(1)

data = data.dropna(subset=["previous_aqi", "aqi"])

# Create features
X = data[["previous_aqi"]]
y = data["aqi"]

# Split into training and testing data by date
dates = sorted(data["date"].unique())
split_date = dates[int(len(dates) * 0.8)]

train = data["date"] < split_date
test = data["date"] >= split_date

X_train = X[train]
X_test = X[test]
y_train = y[train]
y_test = y[test]

# Train Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)
error = mean_absolute_error(y_test, predictions)

print("Model training completed!")
print("Mean Absolute Error:", round(error, 2))

# Save trained model
model_dir = base_dir / "models"
model_dir.mkdir(exist_ok=True)

joblib.dump(model, model_dir / "aqi_model.pkl")

print("Model saved successfully!")
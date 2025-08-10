# Import necessary libraries
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# Step 1: Create synthetic energy dataset
start_time = datetime(2007, 1, 1, 0, 0)
timestamps = [start_time + timedelta(minutes=i) for i in range(1500)]
dates = [dt.strftime('%d-%m-%y') for dt in timestamps]
times = [dt.strftime('%I:%M:%S %p') for dt in timestamps]

np.random.seed(42)
global_active_power = np.random.normal(loc=2.5, scale=0.1, size=1500).round(3)
global_reactive_power = np.random.normal(loc=0.1, scale=0.02, size=1500).round(3)
voltage = np.random.normal(loc=241.5, scale=0.5, size=1500).round(2)
global_intensity = (global_active_power * 1000 / voltage).round(1)
sub_metering_1 = np.random.randint(0, 2, size=1500)
sub_metering_2 = np.random.randint(0, 2, size=1500)
sub_metering_3 = np.random.randint(0, 2, size=1500)

# Step 2: Create DataFrame
data = {
    "Date": dates,
    "Time": times,
    "Global_active_power": global_active_power,
    "Global_reactive_power": global_reactive_power,
    "Voltage": voltage,
    "Global_intensity": global_intensity,
    "Sub_metering_1": sub_metering_1,
    "Sub_metering_2": sub_metering_2,
    "Sub_metering_3": sub_metering_3,
}
df = pd.DataFrame(data)

# Optional: Save to CSV
df.to_csv("energy_data.csv", index=False)
print("Dataset saved as energy_data.csv")

# Step 3: Feature Selection & Target Definition
features = df[[
    "Global_reactive_power",
    "Voltage",
    "Global_intensity",
    "Sub_metering_1",
    "Sub_metering_2",
    "Sub_metering_3"
]]
target = df["Global_active_power"]

# Step 4: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

# Step 5: Model Training using Random Forest
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 6: Model Prediction
y_pred = model.predict(X_test)

# Step 7: Evaluation Metrics
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"R² Score: {r2:.4f}")

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 5))
plt.plot(y_test.values[:100], label='Actual', marker='o')
plt.plot(y_pred[:100], label='Predicted', marker='x')
plt.title("Actual vs Predicted Global Active Power")
plt.xlabel("Sample Index")
plt.ylabel("Power (kilowatts)")
plt.legend()
plt.grid(True)
plt.show()

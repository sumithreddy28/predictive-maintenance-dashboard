import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import joblib
import os

# Load your data (example with train_FD004.txt)
# Adjust path to your actual file
df = pd.read_csv("train_FD004.txt", sep="\s+", header=None, 
                 names=['id', 'cycle', 'setting1', 'setting2', 'setting3'] + [f's{i}' for i in range(1,22)])

# Simple RUL calculation (cycle to failure)
df['rul'] = df.groupby('id')['cycle'].transform(lambda x: x.max() - x)

# Features (same as our backend expects)
features = ['setting1', 'setting2', 'setting3'] + [f's{i}' for i in range(1,22)]
X = df[features].bfill()
y = df['rul']

# Train simple model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Save model
os.makedirs('models', exist_ok=True)
joblib.dump(model, 'models/rul_model.pkl')
print("Model saved to models/rul_model.pkl")
print(f"Test RMSE: {np.sqrt(((model.predict(X_test) - y_test)**2).mean())}")

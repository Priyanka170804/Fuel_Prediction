# train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor
from lightgbm import LGBMRegressor
import joblib # Library to save the model

print("🚀 Starting model training...")

# --- IMPORTANT ---
# Make sure you have a 'train.csv' file in the same directory as this script.
try:
    train_df = pd.read_csv('train.csv')
except FileNotFoundError:
    print("❌ Error: 'train.csv' not found. Please place your training data in the same folder.")
    exit()

print(f"📄 Loaded 'train.csv' with shape: {train_df.shape}")

# 1. Prepare Data
target_cols = [c for c in train_df.columns if c.startswith("BlendProperty")]
feature_cols = [c for c in train_df.columns if c not in target_cols and c.lower() != 'id']

X = train_df[feature_cols]
y = train_df[target_cols]

# 2. Define and Train Model
# We train on the FULL dataset now, no train/test split needed here.
lgbm = LGBMRegressor(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=-1,
    random_state=42,
    n_jobs=-1
)
model = MultiOutputRegressor(lgbm)
model.fit(X, y)

print("✅ Model training complete.")

# 3. Save the trained model and the feature columns to a file
model_payload = {
    'model': model,
    'feature_columns': feature_cols,
    'target_columns': target_cols
}
joblib.dump(model_payload, 'trained_blend_model.joblib')

print("💾 Model and column names saved to 'trained_blend_model.joblib'.")
print("You can now run the main application with 'python app.py'.")


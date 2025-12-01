import argparse
import pandas as pd
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
import os
import joblib

# ===== Argument Parser =====
parser = argparse.ArgumentParser(description="Preprocess creditcard dataset")
parser.add_argument("--input", required=True, help="Path to input raw dataset")
parser.add_argument("--output-dir", required=True, help="Output directory for processed data")
args = parser.parse_args()

INPUT_PATH = args.input
OUTPUT_DIR = args.output_dir

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs("models", exist_ok=True)

# ===== Load Dataset =====
df = pd.read_csv(INPUT_PATH)

# ===== Train-test split =====
X = df.drop(columns=["Class"])
y = df["Class"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ===== Scaling =====
scaler_standard = StandardScaler()
scaler_robust = RobustScaler()

X_train_std = scaler_standard.fit_transform(X_train)
X_test_std = scaler_standard.transform(X_test)

X_train_rob = scaler_robust.fit_transform(X_train)
X_test_rob = scaler_robust.transform(X_test)

# ===== Save processed datasets =====
pd.DataFrame(X_train_std).to_csv(f"{OUTPUT_DIR}/creditcard_train_processed.csv", index=False)
pd.DataFrame(X_test_std).to_csv(f"{OUTPUT_DIR}/creditcard_test_processed.csv", index=False)

# ===== Save scalers =====
joblib.dump(scaler_standard, "models/scaler_standard.pkl")
joblib.dump(scaler_robust, "models/scaler_robust.pkl")

print("Preprocessing selesai.")

import os
import json
import shutil
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report)
from sklearn.inspection import permutation_importance

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_SRC = r"C:\Users\aksha\.gemini\antigravity\brain\8b9dd102-350d-4534-b9c5-2126784e613b\.user_uploaded\media_1795438467316_4d61117c.csv"
DATA_DEST_DIR = os.path.join(BASE_DIR, "data")
os.makedirs(DATA_DEST_DIR, exist_ok=True)
DATA_PATH = os.path.join(DATA_DEST_DIR, "timing_dataset.csv")

if not os.path.exists(DATA_PATH):
    shutil.copyfile(DATA_SRC, DATA_PATH)
    print(f"Copied dataset to {DATA_PATH}")

data = pd.read_csv(DATA_PATH)
TARGET = "timing_violation"
X = data.drop(columns=[TARGET])
y = data[TARGET]

numeric_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(exclude=np.number).columns.tolist()

print(f"Total samples: {len(data)}")
print(f"Numeric features ({len(numeric_features)}): {numeric_features}")
print(f"Categorical features ({len(categorical_features)}): {categorical_features}")
print(f"Target distribution:\n{y.value_counts(normalize=True)}")

preprocessor = ColumnTransformer([
    ("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),
    ("categorical", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ]), categorical_features)
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

models = {
    "Random Forest": Pipeline([
        ("prep", preprocessor),
        ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                         class_weight="balanced", random_state=42, n_jobs=-1))
    ]),
    "Extra Trees": Pipeline([
        ("prep", preprocessor),
        ("model", ExtraTreesClassifier(n_estimators=300, min_samples_leaf=2,
                                       class_weight="balanced", random_state=42, n_jobs=-1))
    ]),
    "Logistic Regression": Pipeline([
        ("prep", preprocessor),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42))
    ])
}

results = {}
best_model = None
best_name = None
best_f1 = -1.0

for name, pipe in models.items():
    print(f"Training {name}...")
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_prob)
    cm = confusion_matrix(y_test, y_pred).tolist()
    
    results[name] = {
        "accuracy": round(float(acc), 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(auc), 4),
        "confusion_matrix": cm
    }
    print(f"-> {name}: Accuracy={acc:.4f}, F1={f1:.4f}, ROC-AUC={auc:.4f}")
    
    if f1 > best_f1:
        best_f1 = f1
        best_name = name
        best_model = pipe

print(f"\nSelected Best Model: {best_name} with F1 = {best_f1:.4f}")

# Compute Permutation Feature Importance on test set
print("Computing feature importance...")
perm = permutation_importance(best_model, X_test, y_test, n_repeats=5, random_state=42, scoring="f1", n_jobs=-1)
importance_dict = {
    col: round(float(val), 5) 
    for col, val in zip(X.columns, perm.importances_mean)
}
sorted_importance = dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True))

# Extract feature metadata (min, max, mean, categories) for validation and presets
feature_ranges = {}
for col in numeric_features:
    feature_ranges[col] = {
        "min": float(data[col].min()),
        "max": float(data[col].max()),
        "mean": round(float(data[col].mean()), 4),
        "median": round(float(data[col].median()), 4),
        "std": round(float(data[col].std()), 4)
    }

categories = {
    col: sorted(data[col].unique().tolist())
    for col in categorical_features
}

# Generate 5 curated test presets (Safe paths, near-critical paths, severe violations)
# Let's find sample rows from data
sample_violations = data[data[TARGET] == 1].head(3)
sample_safe = data[data[TARGET] == 0].head(3)

presets = [
    {
        "name": "Standard Safe ALU Path",
        "description": "Short logic depth ALU register-to-register path with high slack.",
        "data": {
            "design_type": "ALU", "path_type": "reg_to_reg", "logic_depth": 12,
            "cell_count": 28, "fanout": 2, "cell_delay_ns": 0.85,
            "net_delay_ns": 0.15, "clock_period_ns": 3.2,
            "input_slew_ns": 0.12, "output_load_pf": 0.25, "setup_time_ns": 0.15
        }
    },
    {
        "name": "Critical Multiplier Path (Violation)",
        "description": "Deep logic multiplier with heavy capacitive load and high cell delay.",
        "data": {
            "design_type": "Multiplier", "path_type": "reg_to_reg", "logic_depth": 44,
            "cell_count": 95, "fanout": 5, "cell_delay_ns": 3.10,
            "net_delay_ns": 0.58, "clock_period_ns": 2.8,
            "input_slew_ns": 0.35, "output_load_pf": 0.75, "setup_time_ns": 0.31
        }
    },
    {
        "name": "High Fanout UART Input Path",
        "description": "Input-to-register path with high pin fanout and tight clock constraint.",
        "data": {
            "design_type": "UART", "path_type": "in_to_reg", "logic_depth": 32,
            "cell_count": 68, "fanout": 6, "cell_delay_ns": 2.25,
            "net_delay_ns": 0.42, "clock_period_ns": 2.5,
            "input_slew_ns": 0.28, "output_load_pf": 0.52, "setup_time_ns": 0.24
        }
    },
    {
        "name": "Fast FIFO Out Path (Safe)",
        "description": "Output path with low slew and modest cell count meeting timing.",
        "data": {
            "design_type": "FIFO", "path_type": "reg_to_out", "logic_depth": 16,
            "cell_count": 34, "fanout": 3, "cell_delay_ns": 1.15,
            "net_delay_ns": 0.22, "clock_period_ns": 3.0,
            "input_slew_ns": 0.15, "output_load_pf": 0.30, "setup_time_ns": 0.18
        }
    },
    {
        "name": "Overloaded FSM State Path (Violation)",
        "description": "State transition logic with excessive fanout and wire delay.",
        "data": {
            "design_type": "FSM", "path_type": "reg_to_reg", "logic_depth": 38,
            "cell_count": 82, "fanout": 7, "cell_delay_ns": 2.75,
            "net_delay_ns": 0.65, "clock_period_ns": 2.4,
            "input_slew_ns": 0.40, "output_load_pf": 0.85, "setup_time_ns": 0.29
        }
    }
]

# Create a sample batch CSV for users to download and test with
sample_batch_df = data.drop(columns=[TARGET]).sample(n=25, random_state=42)
sample_batch_path = os.path.join(DATA_DEST_DIR, "sample_batch_timing_report.csv")
sample_batch_df.to_csv(sample_batch_path, index=False)
print(f"Saved sample batch CSV to {sample_batch_path}")

# Metadata
metadata = {
    "best_model_name": best_name,
    "all_models_metrics": results,
    "feature_importance": sorted_importance,
    "feature_ranges": feature_ranges,
    "categories": categories,
    "presets": presets,
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
    "dataset_stats": {
        "total_rows": len(data),
        "features_count": len(X.columns),
        "violation_rate": round(float(y.mean()), 4),
        "clean_rate": round(float(1 - y.mean()), 4)
    }
}

# Save trained model and metadata
model_file = os.path.join(BASE_DIR, "timing_violation_model.joblib")
meta_file = os.path.join(BASE_DIR, "model_metadata.json")

joblib.dump(best_model, model_file)
with open(meta_file, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2)

print(f"\nSaved model: {model_file}")
print(f"Saved metadata: {meta_file}")
print("Training completed successfully!")

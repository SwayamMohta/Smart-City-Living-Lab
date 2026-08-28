"""
Model Training and Calibration Script
Trains Random Forest classifiers with probability calibration for Quality Label and Issue Detection.
"""

import os
import sys
import json
import csv
import joblib
import numpy as np
import cv2
from pathlib import Path
from typing import Dict, Any, List

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, f1_score, roc_auc_score, confusion_matrix

# Add backend directory to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.append(str(BASE_DIR))

from backend.app.cv.feature_extractor import FeatureExtractor

DATA_DIR = BASE_DIR / "data"
CSV_PATH = DATA_DIR / "dataset.csv"
MODEL_DIR = BASE_DIR / "backend" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "quality_model.joblib"
EVAL_PATH = MODEL_DIR / "evaluation_results.json"


def load_dataset_and_extract_features():
    """Load image paths from dataset.csv and extract feature vectors."""
    if not CSV_PATH.exists():
        print("Dataset CSV not found. Running generate_dataset script first...")
        from scripts.generate_dataset import generate_dataset
        generate_dataset()

    X = []
    y_quality = []
    y_issues = []
    file_info = []

    with open(CSV_PATH, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    print(f"Extracting CV features for {len(rows)} images...")
    for idx, row in enumerate(rows):
        img_path = row["filepath"]
        img = cv2.imread(img_path)
        if img is None:
            continue

        try:
            feats = FeatureExtractor.extract_features(img)
            feature_vector = list(feats.values())
            feature_keys = list(feats.keys())

            X.append(feature_vector)
            y_quality.append(row["quality_label"])
            y_issues.append(row["issue_type"])
            file_info.append(row)
        except Exception as e:
            print(f"Error processing {img_path}: {e}")

        if (idx + 1) % 200 == 0:
            print(f"Processed {idx + 1}/{len(rows)} images...")

    return np.array(X), np.array(y_quality), np.array(y_issues), feature_keys, file_info


def train_and_evaluate():
    X, y_quality, y_issues, feature_names, file_info = load_dataset_and_extract_features()
    print(f"Extracted feature matrix shape: {X.shape}")

    # Train / Test split (80% train, 20% test)
    X_train, X_test, y_q_train, y_q_test, y_i_train, y_i_test = train_test_split(
        X, y_quality, y_issues, test_size=0.20, random_state=42, stratify=y_quality
    )

    print("\n--- Training Calibrated Random Forest Quality Classifier ---")
    base_rf = RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42)
    quality_model = CalibratedClassifierCV(estimator=base_rf, method="sigmoid", cv=5)
    quality_model.fit(X_train, y_q_train)

    # Predictions
    y_q_pred = quality_model.predict(X_test)
    y_q_proba = quality_model.predict_proba(X_test)

    acc = accuracy_score(y_q_test, y_q_pred)
    f1_macro = f1_score(y_q_test, y_q_pred, average="macro")
    cm = confusion_matrix(y_q_test, y_q_pred, labels=quality_model.classes_).tolist()
    cls_report = classification_report(y_q_test, y_q_pred, output_dict=True)

    print(f"Overall Quality Accuracy: {acc * 100:.2f}%")
    print(f"Overall Quality F1-Score: {f1_macro:.4f}")

    # Feature importances from fitted base estimator
    fit_rf = RandomForestClassifier(n_estimators=120, max_depth=12, random_state=42)
    fit_rf.fit(X_train, y_q_train)
    importances = fit_rf.feature_importances_.tolist()
    feature_importance_dict = dict(zip(feature_names, importances))

    print("\nTop Feature Importances:")
    for feat, imp in sorted(feature_importance_dict.items(), key=lambda x: x[1], reverse=True)[:6]:
        print(f"  - {feat}: {imp:.4f}")

    # Train Issue-Specific Classifiers
    print("\n--- Training Issue-Specific Detector Heads ---")
    issue_models = {}
    unique_issues = [i for i in np.unique(y_issues) if i != "clean"]

    for issue in unique_issues:
        y_binary_train = (y_i_train == issue).astype(int)
        y_binary_test = (y_i_test == issue).astype(int)

        rf_issue = RandomForestClassifier(n_estimators=60, max_depth=8, random_state=42)
        calibrated_issue = CalibratedClassifierCV(estimator=rf_issue, method="sigmoid", cv=3)
        calibrated_issue.fit(X_train, y_binary_train)

        pred_binary = calibrated_issue.predict(X_test)
        issue_acc = accuracy_score(y_binary_test, pred_binary)
        issue_f1 = f1_score(y_binary_test, pred_binary, zero_division=0)
        
        issue_models[issue] = calibrated_issue
        print(f"  - Issue '{issue}' Detector | Acc: {issue_acc*100:.1f}%, F1: {issue_f1:.4f}")

    # Save Bundle Artifact
    model_bundle = {
        "quality_model": quality_model,
        "issue_models": issue_models,
        "feature_names": feature_names,
        "classes": quality_model.classes_.tolist(),
        "feature_importances": feature_importance_dict
    }

    joblib.dump(model_bundle, MODEL_PATH)
    print(f"\nTrained model bundle successfully saved to {MODEL_PATH}")

    # Save Evaluation Metadata
    eval_results = {
        "accuracy": round(float(acc), 4),
        "f1_macro": round(float(f1_macro), 4),
        "classes": quality_model.classes_.tolist(),
        "confusion_matrix": cm,
        "classification_report": cls_report,
        "feature_importances": feature_importance_dict
    }

    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2)

    print(f"Evaluation metrics saved to {EVAL_PATH}")


if __name__ == "__main__":
    train_and_evaluate()

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import xml.etree.ElementTree as ET
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import joblib
    _USE_JOBLIB = True
except ImportError:
    import pickle
    _USE_JOBLIB = False
    print("WARNING: joblib not found — falling back to pickle. Run: pip install joblib")

from backend.config import DATASET_XML_PATH, EVALUATION_PATH, MODEL_PATH, SCALER_PATH
from backend.features import FEATURE_ORDER


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def parse_xml_to_df(xml_path: str) -> pd.DataFrame:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    records = []
    for rec in root.findall("record"):
        row = {child.tag: (child.text if child.text is not None else "") for child in rec}
        records.append(row)
    return pd.DataFrame(records)


def prepare_features(df: pd.DataFrame):
    """
    Select and coerce FEATURE_ORDER columns.
    Missing columns are filled with 0 (with a clear warning).
    Returns (X, df_full).
    """
    missing_cols = [col for col in FEATURE_ORDER if col not in df.columns]
    if missing_cols:
        print(f"\n  WARNING: {len(missing_cols)} feature(s) not found in dataset — filling with 0:")
        for col in missing_cols:
            print(f"    - {col}")
            df[col] = 0
    else:
        print(f"  All {len(FEATURE_ORDER)} features found in dataset. ✓")

    X = df[FEATURE_ORDER].apply(pd.to_numeric, errors="coerce").fillna(0)
    return X, df


# ---------------------------------------------------------------------------
# Saving helpers
# ---------------------------------------------------------------------------
def _save(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if _USE_JOBLIB:
        joblib.dump(obj, path)
    else:
        with open(path, "wb") as f:
            import pickle
            pickle.dump(obj, f)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Train a phishing URL classifier from an XML dataset."
    )
    parser.add_argument(
        "--input", "-i",
        default=str(DATASET_XML_PATH),
        help="Path to XML dataset (default: config.DATASET_XML_PATH)",
    )
    parser.add_argument(
        "--outdir", "-o",
        default=str(PROJECT_ROOT / "backend"),
        help="Output directory for model artifacts (default: <project_root>/backend/)",
    )
    parser.add_argument(
        "--evaluation-out",
        default=str(EVALUATION_PATH),
        help="Path for evaluation JSON output (default: config.EVALUATION_PATH)",
    )
    parser.add_argument("--test-size",      type=float, default=0.2)
    parser.add_argument("--random-state",   type=int,   default=42)
    parser.add_argument("--n-estimators",   type=int,   default=200)
    parser.add_argument(
        "--max-depth",
        type=int,
        default=20,
        help="Max tree depth (default: 20)",
    )
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    print(f"Parsing XML dataset: {args.input}")
    df = parse_xml_to_df(args.input)
    print(f"  Loaded {len(df):,} records, {len(df.columns)} columns.")

    if "label" not in df.columns:
        raise RuntimeError("No 'label' field found in dataset.")

    # ------------------------------------------------------------------
    # 2. Prepare features & labels
    # ------------------------------------------------------------------
    print(f"\nTraining on {len(FEATURE_ORDER)} features:")
    for i, f in enumerate(FEATURE_ORDER, 1):
        print(f"  {i:2}. {f}")
    print()

    X, df_full = prepare_features(df)

    # Labels: 0 = legitimate, 1 = phishing (as stored in phishing_dataset_v2.xml)
    y = pd.to_numeric(df_full["label"], errors="coerce").fillna(0).astype(int)

    label_counts = y.value_counts().to_dict()
    print(f"  Label distribution — 0 (legitimate): {label_counts.get(0, 0):,} | "
          f"1 (phishing): {label_counts.get(1, 0):,}")

    # ------------------------------------------------------------------
    # 3. Train / test split
    # ------------------------------------------------------------------
    stratify = y if len(y.unique()) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=stratify,
    )
    print(f"  Train: {len(X_train):,} samples | Test: {len(X_test):,} samples")

    # ------------------------------------------------------------------
    # 4. Scale
    # ------------------------------------------------------------------
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    # ------------------------------------------------------------------
    # 5. Train
    # ------------------------------------------------------------------
    print(f"\nTraining RandomForestClassifier "
          f"(n_estimators={args.n_estimators}, max_depth={args.max_depth})...")
    clf = RandomForestClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        random_state=args.random_state,
        n_jobs=-1,
        class_weight="balanced",
    )
    clf.fit(X_train_s, y_train)

    # ------------------------------------------------------------------
    # 6. Evaluate
    # ------------------------------------------------------------------
    preds      = clf.predict(X_test_s)
    preds_prob = clf.predict_proba(X_test_s)[:, 1]

    acc     = accuracy_score(y_test, preds)
    roc_auc = roc_auc_score(y_test, preds_prob)
    report  = classification_report(y_test, preds, output_dict=True, zero_division=0)
    cm      = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()

    print(f"\nAccuracy : {acc:.4f}")
    print(f"ROC-AUC  : {roc_auc:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, preds, zero_division=0))

    # ------------------------------------------------------------------
    # 7. Feature importances
    # ------------------------------------------------------------------
    importances = clf.feature_importances_
    feature_importance_list = sorted(
        [{"feature": name, "importance": round(float(imp), 6)}
         for name, imp in zip(FEATURE_ORDER, importances)],
        key=lambda x: x["importance"],
        reverse=True,
    )

    print("Top 10 features by importance:")
    for item in feature_importance_list[:10]:
        bar = "█" * int(item["importance"] * 100)
        print(f"  {item['feature']:<35} {item['importance']:.4f}  {bar}")

    # ------------------------------------------------------------------
    # 8. Save artifacts
    # ------------------------------------------------------------------
    model_path  = str(PROJECT_ROOT / "backend" / "model.pkl")
    scaler_path = str(PROJECT_ROOT / "backend" / "scaler.pkl")
    _save(clf,    model_path)
    _save(scaler, scaler_path)

    # Evaluation JSON
    evaluation = {
        "accuracy":    round(float(acc), 6),
        "roc_auc":     round(float(roc_auc), 6),
        "precision":   round(float(report.get("1", {}).get("precision",  0.0)), 6),
        "recall":      round(float(report.get("1", {}).get("recall",     0.0)), 6),
        "f1_score":    round(float(report.get("1", {}).get("f1-score",   0.0)), 6),
        "f1_weighted": round(float(f1_score(y_test, preds, average="weighted")), 6),
        "support_phishing":    int(report.get("1", {}).get("support", 0)),
        "support_legitimate":  int(report.get("0", {}).get("support", 0)),
        "confusion_matrix":    cm,
        "classification_report": report,
        "feature_importances": feature_importance_list,
        "label_distribution":  {str(k): int(v) for k, v in label_counts.items()},
        "dataset": {
            "path":          str(args.input),
            "total_records": len(df),
            "test_size":     args.test_size,
        },
        "model": {
            "type":          "RandomForestClassifier",
            "n_estimators":  args.n_estimators,
            "max_depth":     args.max_depth,
            "random_state":  args.random_state,
            "class_weight":  "balanced",
            "feature_count": len(FEATURE_ORDER),
        },
    }

    evaluation_path = Path(args.evaluation_out)
    evaluation_path.parent.mkdir(parents=True, exist_ok=True)
    with evaluation_path.open("w", encoding="utf-8") as f:
        json.dump(evaluation, f, indent=2)

    print(f"\nModel saved   → {model_path}")
    print(f"Scaler saved  → {scaler_path}")
    print(f"Evaluation    → {evaluation_path}")
    print("\nDone. ✓  You must retrain before the new features take effect.")


if __name__ == "__main__":
    main()
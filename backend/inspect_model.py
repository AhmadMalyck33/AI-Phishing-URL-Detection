import csv
import os
import pickle
from collections import Counter
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.features import FEATURE_ORDER, build_model_vector, extract_features


def main():
    model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
    scaler_path = os.path.join(os.path.dirname(__file__), 'scaler.pkl')
    csv_path = os.path.join(os.path.dirname(__file__), '..', 'dataset', 'converted_phishing.csv')

    if not os.path.exists(model_path):
        print('No model.pkl found at', model_path)
        return
    if not os.path.exists(scaler_path):
        print('No scaler.pkl found at', scaler_path)
        return

    with open(model_path, 'rb') as f:
        clf = pickle.load(f)
    with open(scaler_path, 'rb') as f:
        scaler = pickle.load(f)

    print('Model class labels (clf.classes_):', getattr(clf, 'classes_', None))
    print('Model n_features_in_:', getattr(clf, 'n_features_in_', None))
    print('Top 10 feature importances:')
    fi = getattr(clf, 'feature_importances_', None)
    if fi is not None:
        ranked = sorted(zip(FEATURE_ORDER, fi), key=lambda x: x[1], reverse=True)
        for name, value in ranked[:10]:
            print(f'  {name}: {value:.4f}')

    if os.path.exists(csv_path):
        with open(csv_path, newline='', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            labels = [row.get('label', '') for row in reader]
        print('Dataset label counts:', Counter(labels))
    else:
        print('Converted CSV not found at', csv_path)

    sample = 'https://google.com'
    feats = extract_features(sample)
    x = build_model_vector(feats)
    x_s = scaler.transform(x)
    pred = clf.predict(x_s)[0]
    proba = clf.predict_proba(x_s).max() if hasattr(clf, 'predict_proba') else None
    print('\nSample URL:', sample)
    print('Prediction (raw):', pred)
    print('Confidence (max class prob):', proba)


if __name__ == '__main__':
    main()
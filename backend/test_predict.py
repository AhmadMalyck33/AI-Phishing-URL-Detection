"""
test_predict.py — manual smoke-test for feature extraction and heuristic prediction.

Run from the project root:
    python backend/test_predict.py

This is NOT a pytest file — it's a quick interactive sanity-check script.
For automated tests see tests/test_features.py and tests/test_api.py.
"""

import csv
import os
import sys
from collections import Counter
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.features import extract_features, normalize_url_input

# ---------------------------------------------------------------------------
# Heuristic — must stay in sync with api.py
# 1 = phishing, 0 = legitimate
# ---------------------------------------------------------------------------
def heuristic_predict(feats: dict) -> tuple:
    score = 0.0
    score += min(feats.get("URLLength", 0) / 200.0, 1.0) * 0.30
    score += min(feats.get("NoOfSubDomain", 0) / 3.0, 1.0) * 0.20
    score += min(feats.get("NoOfOtherSpecialCharsInURL", 0) / 10.0, 1.0) * 0.20
    score += min(feats.get("SpacialCharRatioInURL", 0.0) / 0.2, 1.0) * 0.15
    score += 0.0 if feats.get("IsHTTPS", 0) == 1 else 0.15
    score = max(0.0, min(score, 1.0))
    # 1 = phishing, 0 = legitimate  (matches api.py)
    pred = 1 if score >= 0.45 else 0
    confidence = round(score, 3)
    return int(pred), float(confidence)


# ---------------------------------------------------------------------------
# CSV sampling
# ---------------------------------------------------------------------------
def sample_dataset(csv_path: str, n: int = 5) -> list:
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader):
            if i >= n:
                break
            rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Pretty printer
# ---------------------------------------------------------------------------
def _label(pred: int) -> str:
    return "PHISHING   ⚠" if pred == 1 else "legitimate ✓"


def _print_result(url: str, pred: int, conf: float, actual_label: str = ""):
    tag = f"  [actual={actual_label}]" if actual_label else ""
    print(f"  {'PHISHING   ⚠' if pred == 1 else 'legitimate ✓'}  conf={conf:.3f}{tag}  {url}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    # -----------------------------------------------------------------------
    # 1. Sample rows from converted CSV (if it exists)
    # -----------------------------------------------------------------------
    csv_path = os.path.join(
        os.path.dirname(__file__), "..", "dataset", "converted_phishing.csv"
    )
    print("=" * 65)
    print("SECTION 1 — Dataset sample (converted_phishing.csv)")
    print("=" * 65)
    try:
        rows = sample_dataset(csv_path, n=10)
        print(f"Sampled {len(rows)} rows from {csv_path}\n")

        labels = [r.get("label", "") for r in rows]
        print("Label distribution in sample:", dict(Counter(labels)), "\n")

        correct = 0
        for r in rows:
            url = r.get("URL", "")
            actual = r.get("label", "?")
            if not url:
                continue
            try:
                normalized, _, _ = normalize_url_input(url)
                feats = extract_features(normalized, scrape=False)
            except Exception as exc:
                print(f"  [SKIP] {url} — {exc}")
                continue
            pred, conf = heuristic_predict(feats)
            _print_result(url, pred, conf, actual_label=actual)
            # actual label: 1=phishing, 0=legitimate
            if str(pred) == str(actual):
                correct += 1

        if rows:
            print(f"\nHeuristic accuracy on sample: {correct}/{len(rows)} "
                  f"({100*correct/len(rows):.0f}%)")

    except FileNotFoundError:
        print(f"Converted CSV not found at {csv_path}")
        print("Run: python backend/convert_xml.py  (or train.py) to generate it.")

    # -----------------------------------------------------------------------
    # 2. Fixed interactive samples — known expected outcomes
    # -----------------------------------------------------------------------
    print()
    print("=" * 65)
    print("SECTION 2 — Fixed interactive samples")
    print("=" * 65)
    print("(expected outcome shown for manual verification)\n")

    samples = [
        # (url,                                                    expected)
        ("https://www.google.com",                                "legitimate"),
        ("https://www.github.com",                                "legitimate"),
        ("http://192.168.0.1/login",                              "phishing"),
        ("http://very-long-subdomain.example.evil.co.uk"
         "/this/is/a/long/path?x=1&y=2",                         "phishing"),
        ("https://secure-bank.example-login.com",                 "phishing"),
        ("http://paypal-update-account.tk/verify?user=123",       "phishing"),
        ("https://amazon.com/deals/today",                        "legitimate"),
        ("http://xn--pple-43d.com/login",                         "phishing"),   # IDN homograph
    ]

    mismatches = 0
    for url, expected in samples:
        try:
            normalized, _, _ = normalize_url_input(url)
            feats = extract_features(normalized, scrape=False)
        except Exception as exc:
            print(f"  [ERROR] {url} — {exc}")
            continue

        pred, conf = heuristic_predict(feats)
        label = "phishing" if pred == 1 else "legitimate"
        match = "✓" if label == expected else "✗ MISMATCH"
        print(f"  {match}  {label:<12} conf={conf:.3f}  (expected: {expected})")
        print(f"         {url}")
        if label != expected:
            mismatches += 1

    print(f"\n{len(samples) - mismatches}/{len(samples)} matched expected outcomes.")
    if mismatches:
        print("Note: heuristic mismatches are expected — it uses URL signals only.")
        print("The trained model will perform better on these cases.")

    # -----------------------------------------------------------------------
    # 3. Feature extraction spot-check
    # -----------------------------------------------------------------------
    print()
    print("=" * 65)
    print("SECTION 3 — Feature extraction spot-check")
    print("=" * 65)
    spot_url = "https://secure-login.paypal.com.phishing-site.tk/verify"
    try:
        normalized, _, hostname = normalize_url_input(spot_url)
        feats = extract_features(normalized, scrape=False)
        print(f"URL      : {spot_url}")
        print(f"Hostname : {hostname}")
        print("Features :")
        for k, v in feats.items():
            print(f"  {k:<35} = {v}")
    except Exception as exc:
        print(f"Error during feature extraction: {exc}")
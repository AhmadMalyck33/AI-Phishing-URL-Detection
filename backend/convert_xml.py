"""
convert_xml.py — converts the phishing XML dataset to CSV format.

Usage:
    python backend/convert_xml.py

Output: dataset/converted_phishing.csv
"""

import csv
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.config import DATASET_CSV_PATH, DATASET_XML_PATH

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def convert(xml_path: Path, out_csv: Path):
    print(f"Parsing XML: {xml_path}")

    if not xml_path.exists():
        print(f"ERROR: XML file not found at {xml_path}")
        # FIX 4: Updated filename in error message to match new dataset
        print("Make sure phishing_dataset_v2.xml is inside dataset/")
        raise SystemExit(1)

    root = ET.parse(xml_path).getroot()
    records = []
    for rec in root.findall("record"):
        row = {child.tag: (child.text if child.text is not None else "") for child in rec}
        records.append(row)

    if not records:
        print("ERROR: No records found in XML.")
        raise SystemExit(1)

    # Use a fixed, ordered fieldnames list so the CSV column order is
    # always consistent — not random like set() gives.
    keys = list(records[0].keys())

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for r in records:
            writer.writerow(r)

    print(f"Wrote   : {out_csv}")
    print(f"Records : {len(records):,}")

    # Quick label distribution check
    from collections import Counter
    labels = Counter(r.get("label", "") for r in records)
    print(f"Labels  : {dict(labels)}  (1=phishing, 0=legitimate)")


if __name__ == "__main__":
    convert(DATASET_XML_PATH, DATASET_CSV_PATH)
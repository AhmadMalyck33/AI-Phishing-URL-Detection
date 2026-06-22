import os
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault('MODEL_PATH', str(PROJECT_ROOT / 'backend' / 'missing-model.pkl'))
os.environ.setdefault('SCALER_PATH', str(PROJECT_ROOT / 'backend' / 'missing-scaler.pkl'))
os.environ.setdefault('API_PORT', '5000')
os.environ.setdefault('FLASK_DEBUG', 'false')

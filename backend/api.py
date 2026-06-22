import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request, send_from_directory

# ---------------------------------------------------------------------------
# Path bootstrap
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    from flask_cors import CORS
    _cors_available = True
except ImportError:
    CORS = None
    _cors_available = False

try:
    import joblib
    _joblib_available = True
except ImportError:
    import pickle
    _joblib_available = False

from backend.config import (
    API_PORT,
    APP_VERSION,
    FLASK_DEBUG,
    FRONTEND_INDEX_PATH,
    MODEL_PATH,
    SCALER_PATH,
)
from backend.features import (
    FEATURE_ORDER,
    build_model_vector,
    extract_features,
    normalize_url_input,
)
from backend.typosquat import check_typosquatting
from backend.explainer import build_explanation

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.DEBUG if FLASK_DEBUG else logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
app = Flask(__name__)
if _cors_available:
    CORS(app)
else:
    logger.warning("flask-cors not installed — CORS headers will not be set.")


def _error(message: str, code: int = 400, **extra):
    body = {"error": message, "status": code}
    body.update(extra)
    return jsonify(body), code


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------
def _load_artifacts():
    if not MODEL_PATH.exists():
        logger.warning("model.pkl not found at %s", MODEL_PATH)
        return None, None
    if not SCALER_PATH.exists():
        logger.warning("scaler.pkl not found at %s", SCALER_PATH)
        return None, None
    try:
        if _joblib_available:
            m = joblib.load(MODEL_PATH)
            s = joblib.load(SCALER_PATH)
            logger.info("Model and scaler loaded via joblib.")
        else:
            import pickle
            with open(MODEL_PATH, "rb") as f:
                m = pickle.load(f)
            with open(SCALER_PATH, "rb") as f:
                s = pickle.load(f)
            logger.info("Model and scaler loaded via pickle.")
        return m, s
    except Exception as exc:
        logger.exception("Failed to load model artifacts: %s", exc)
        return None, None


def _load_evaluation() -> dict:
    eval_path = MODEL_PATH.parent / "evaluation.json"
    if eval_path.exists():
        try:
            with open(eval_path) as f:
                return json.load(f)
        except Exception:
            pass
    return {}


model, scaler = _load_artifacts()
_evaluation = _load_evaluation()


# ---------------------------------------------------------------------------
# Heuristic fallback (when model is unavailable)
# ---------------------------------------------------------------------------
def _heuristic_predict(feats: dict) -> tuple[int, float]:
    score = 0.0
    score += min(feats.get("URLLength", 0) / 200, 1) * 0.25
    score += min(feats.get("NoOfSubDomain", 0) / 3, 1) * 0.15
    score += min(feats.get("NoOfOtherSpecialCharsInURL", 0) / 10, 1) * 0.20
    score += min(feats.get("SpecialCharRatioInURL", 0) / 0.2, 1) * 0.15
    score += 0.0 if feats.get("IsHTTPS", 1) == 1 else 0.15
    score += min(feats.get("HyphenCount", 0) / 3, 1) * 0.10
    score = max(0.0, min(score, 1.0))
    pred = 1 if score >= 0.45 else 0
    return pred, round(score, 3)


# ---------------------------------------------------------------------------
# Core prediction + explanation logic
# ---------------------------------------------------------------------------
def _run_prediction(url: str, scrape: bool = True) -> tuple[dict, int]:
    # 1. Validate & normalise
    try:
        normalized_url, _parsed, hostname = normalize_url_input(url)
    except ValueError as exc:
        return {"error": "invalid url", "message": str(exc), "status": 400}, 400

    # 2. Feature extraction
    try:
        feats = extract_features(normalized_url, scrape=scrape)
    except Exception as exc:
        logger.warning("Feature extraction failed for %s: %s", url, exc)
        return {"error": "feature extraction failed", "message": str(exc), "status": 500}, 500

    # 3. Typosquatting detection (runs independently of model)
    typo_result = check_typosquatting(hostname)
    if typo_result['is_typosquat']:
        logger.info("Typosquat detected for %s: %s", hostname, typo_result)

    # 4. ML model prediction
    model_available = model is not None and scaler is not None
    model_error = None
    used = "model"

    if model_available:
        try:
            x = build_model_vector(feats)
            x_scaled = scaler.transform(x)
            raw_pred = int(model.predict(x_scaled)[0])
            confidence = 0.5
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(x_scaled)[0]
                confidence = round(float(proba.max()), 4)
        except Exception as exc:
            logger.exception("Model prediction error: %s", exc)
            model_error = str(exc)
            raw_pred, confidence = _heuristic_predict(feats)
            model_available = False
            used = "heuristic_fallback"
    else:
        raw_pred, confidence = _heuristic_predict(feats)
        used = "heuristic"

    # 5. Build explanation (typosquat can override model prediction)
    explanation = build_explanation(
        prediction=raw_pred,
        confidence=confidence,
        features=feats,
        typosquat_result=typo_result,
    )

    # 6. Assemble final response
    result = {
        "url":              normalized_url,
        "prediction":       explanation["final_prediction"],
        "prediction_label": explanation["verdict"].lower(),
        "confidence":       explanation["final_confidence"],
        "confidence_percent": explanation["confidence_percent"],
        "confidence_label": explanation["confidence_label"],
        "threat_level":     explanation["threat_level"],
        # Explanation block (like Image 2 in your screenshot)
        "explanation": {
            "verdict":      explanation["verdict"],
            "threat_level": explanation["threat_level"],
            "layer":        explanation["layer"],
            "summary":      explanation["summary"],
            "reasons":      explanation["reasons"],
            "risk_signals": explanation["risk_signals"],
        },
        # Typosquatting details
        "typosquat": {
            "detected":      typo_result["is_typosquat"],
            "threat_type":   typo_result["threat_type"],
            "spoofed_brand": typo_result["spoofed_brand"],
            "details":       typo_result["details"],
        },
        "features":       feats,
        "model_available": model_available,
        "used":           used,
    }

    if model_error:
        result["model_error"] = model_error

    return result, 200


# ---------------------------------------------------------------------------
# Middleware
# ---------------------------------------------------------------------------
@app.before_request
def _log_request():
    request._start_time = time.monotonic()


@app.after_request
def _log_response(response):
    duration_ms = round((time.monotonic() - request._start_time) * 1000, 1)
    logger.info("%s %s → %s  (%.1f ms)",
                request.method, request.path, response.status_code, duration_ms)
    return response


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/features", methods=["GET"])
def features():
    url = request.args.get("url", "").strip()
    if not url:
        return _error("missing 'url' query parameter")
    scrape = request.args.get("scrape", "true").lower() != "false"
    result, status = _run_prediction(url, scrape=scrape)
    return jsonify(result), status


@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Body: { "url": "https://example.com", "scrape": false }
    """
    body = request.get_json(silent=True) or {}
    url = (body.get("url") or "").strip()
    if not url:
        return _error("request body must include a non-empty 'url' field")
    scrape = bool(body.get("scrape", True))
    result, status = _run_prediction(url, scrape=scrape)
    return jsonify(result), status


@app.route("/health")
def health():
    resp = {
        "status":        "ok" if (model is not None and scaler is not None) else "degraded",
        "version":        APP_VERSION,
        "model_loaded":   model is not None,
        "scaler_loaded":  scaler is not None,
        "feature_count":  len(FEATURE_ORDER),
    }
    if _evaluation:
        resp["accuracy"]    = _evaluation.get("accuracy")
        resp["f1_weighted"] = _evaluation.get("f1_weighted")
    return jsonify(resp)


@app.route("/reload", methods=["POST"])
def reload_model():
    global model, scaler, _evaluation
    model, scaler = _load_artifacts()
    _evaluation   = _load_evaluation()
    return jsonify({
        "model_loaded":  model is not None,
        "scaler_loaded": scaler is not None,
        "evaluation":    _evaluation,
    })


@app.route("/")
def serve_frontend():
    if FRONTEND_INDEX_PATH.exists():
        return send_from_directory(str(FRONTEND_INDEX_PATH.parent), FRONTEND_INDEX_PATH.name)
    return _error("frontend not found", 404)


@app.errorhandler(404)
def not_found(e):
    return _error(f"endpoint not found: {request.path}", 404)


@app.errorhandler(405)
def method_not_allowed(e):
    return _error(f"{request.method} not allowed on {request.path}", 405)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=API_PORT, debug=FLASK_DEBUG)
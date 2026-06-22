"""
explainer.py — Human-readable reason generation for predictions.

Combines:
  - ML model features (which ones triggered the prediction)
  - Typosquatting detection results
  - Rule-based signal analysis

Produces a structured explanation like:
  {
    "verdict":      "PHISHING",
    "threat_level": "Critical",
    "layer":        "Brand Spoofing Safeguard",
    "summary":      "Brand Typosquatting / Impersonation Attack Detected.",
    "reasons":      ["Domain is 1 edit away from GOOGLE", "Suspicious TLD .coom"],
    "risk_signals": ["IsHTTPS: No", "HyphenCount: 3", ...],
  }
"""

from __future__ import annotations
from typing import Any


# ---------------------------------------------------------------------------
# Risk signal thresholds (tuned to dataset statistics)
# ---------------------------------------------------------------------------
_SIGNAL_RULES: list[tuple[str, Any, str]] = [
    # (feature_name, threshold_or_value, human description)
    ('IsHTTPS',                    0,    'No HTTPS — unencrypted connection'),
    ('HyphenCount',                2,    'Multiple hyphens in domain (common in phishing)'),
    ('SuspiciousKeywordCount',     1,    'Suspicious keywords in URL (login/verify/secure/account…)'),
    ('NoOfOtherSpecialCharsInURL', 5,    'Unusual special characters in URL'),
    ('URLLength',                 75,    'Unusually long URL'),
    ('NoOfDigitsInURL',            8,    'High digit count in URL'),
    ('NoOfSubDomain',              3,    'Excessive subdomains'),
    ('URLEntropy',               4.3,    'High URL entropy (random-looking string)'),
    ('IsDomainIP',                 1,    'Domain is a raw IP address'),
    ('SpecialCharRatioInURL',    0.15,   'High ratio of special characters'),
]


def _collect_risk_signals(features: dict) -> list[str]:
    """Return a list of human-readable risk signals from feature values."""
    signals = []
    for feat, threshold, description in _SIGNAL_RULES:
        val = features.get(feat)
        if val is None:
            continue
        if isinstance(threshold, int) or isinstance(threshold, float):
            if val >= threshold:
                signals.append(f'{description} ({feat}={val})')
        elif val == threshold:
            signals.append(f'{description} ({feat}={val})')
    return signals


def build_explanation(
    prediction: int,
    confidence: float,
    features: dict,
    typosquat_result: dict,
) -> dict:
    """
    Build a full explanation dict for a prediction.

    Parameters
    ----------
    prediction      : 0 = legitimate, 1 = phishing
    confidence      : model confidence (0–1)
    features        : extracted feature dict
    typosquat_result: output of typosquat.check_typosquatting()

    Returns
    -------
    dict with keys: verdict, threat_level, layer, summary, reasons, risk_signals,
                    final_prediction, final_confidence
    """
    is_typosquat   = typosquat_result.get('is_typosquat', False)
    threat_type    = typosquat_result.get('threat_type')
    spoofed_brand  = typosquat_result.get('spoofed_brand')
    typo_details   = typosquat_result.get('details', [])
    typo_conf      = typosquat_result.get('confidence', 0.0)

    risk_signals   = _collect_risk_signals(features)

    # ------------------------------------------------------------------
    # Typosquatting OVERRIDES the model — model cannot see this
    # ------------------------------------------------------------------
    if is_typosquat:
        final_prediction = 1           # Force phishing
        final_confidence = max(confidence, typo_conf)

        if threat_type == 'Homoglyph Attack':
            layer   = 'Homoglyph Attack Safeguard'
            summary = f'Homoglyph / Character Substitution Attack Detected.'
        elif threat_type == 'Character Repetition':
            layer   = 'Typosquatting Safeguard'
            summary = f'Domain Character Repetition Attack Detected.'
        elif threat_type == 'Brand Embedding':
            layer   = 'Brand Embedding Safeguard'
            summary = f'Suspicious Brand Embedding in Domain Detected.'
        else:
            layer   = 'Brand Spoofing Safeguard'
            summary = f'Brand Typosquatting / Impersonation Attack Detected.'

        reasons = list(typo_details)
        if spoofed_brand:
            reasons.insert(0, f'Target Spoofed: {spoofed_brand}')

        threat_level = 'Critical'

    # ------------------------------------------------------------------
    # Model says phishing
    # ------------------------------------------------------------------
    elif prediction == 1:
        final_prediction = 1
        final_confidence = confidence
        layer   = 'ML Model'
        summary = 'Phishing URL Detected by AI Model.'

        reasons = []
        if not features.get('IsHTTPS', 1):
            reasons.append('Site uses HTTP (not HTTPS) — data is unencrypted')
        if features.get('HyphenCount', 0) >= 2:
            reasons.append(f'Domain contains {features["HyphenCount"]} hyphens — classic phishing pattern')
        if features.get('SuspiciousKeywordCount', 0) >= 1:
            reasons.append('URL contains suspicious keywords (e.g. login, verify, secure, account)')
        if features.get('URLLength', 0) >= 75:
            reasons.append(f'URL is unusually long ({features["URLLength"]} characters)')
        if features.get('IsDomainIP', 0) == 1:
            reasons.append('Domain is a raw IP address — legitimate sites use domain names')
        if not reasons:
            reasons.append('Multiple URL structure signals indicate phishing')

        if confidence >= 0.90:
            threat_level = 'High'
        else:
            threat_level = 'Medium'

    # ------------------------------------------------------------------
    # Model says legitimate
    # ------------------------------------------------------------------
    else:
        final_prediction = 0
        final_confidence = confidence
        layer   = 'ML Model'
        summary = 'URL appears legitimate.'

        reasons = ['No phishing indicators detected in URL structure']
        if features.get('IsHTTPS', 0) == 1:
            reasons.append('Site uses HTTPS encryption')
        if features.get('HyphenCount', 0) == 0:
            reasons.append('No hyphens in domain — clean structure')
        if features.get('SuspiciousKeywordCount', 0) == 0:
            reasons.append('No suspicious keywords found in URL')

        threat_level = 'Low'

    # ------------------------------------------------------------------
    # Assemble confidence label
    # ------------------------------------------------------------------
    pct = round(final_confidence * 100, 1)
    if final_prediction == 1:
        verdict = 'PHISHING'
        confidence_label = (
            'Very High' if pct >= 95 else
            'High'      if pct >= 80 else
            'Medium'    if pct >= 60 else
            'Low'
        )
    else:
        verdict = 'LEGITIMATE'
        confidence_label = (
            'Very High' if pct >= 90 else
            'High'      if pct >= 75 else
            'Medium'    if pct >= 60 else
            'Low'
        )

    return {
        'final_prediction':   final_prediction,
        'final_confidence':   round(final_confidence, 4),
        'confidence_percent': pct,
        'confidence_label':   confidence_label,
        'verdict':            verdict,
        'threat_level':       threat_level,
        'layer':              layer,
        'summary':            summary,
        'reasons':            reasons,
        'risk_signals':       risk_signals,
    }
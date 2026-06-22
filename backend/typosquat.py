"""
typosquat.py — Brand typosquatting & homoglyph detection layer.

This runs as a POST-PROCESSING step after the ML model prediction.
It catches attacks the model cannot detect (e.g. googlee.coom, paypa1.com)
because those URLs look structurally identical to legitimate ones.

Detection techniques:
  1. Levenshtein distance  — googlee → google (dist=1)
  2. Homoglyph substitution — paypa1 → paypal (1→l)
  3. Suspicious / fake TLD  — .coom, .gooogle, .paypa1
  4. Repeated characters    — gooogle, faceboook
"""

import re

# ---------------------------------------------------------------------------
# Brand list — expand freely
# ---------------------------------------------------------------------------
KNOWN_BRANDS = [
    'google', 'facebook', 'amazon', 'apple', 'microsoft', 'paypal',
    'netflix', 'instagram', 'twitter', 'linkedin', 'youtube', 'yahoo',
    'ebay', 'bankofamerica', 'chase', 'wellsfargo', 'citibank',
    'dropbox', 'github', 'stackoverflow', 'reddit', 'twitch',
    'spotify', 'steam', 'discord', 'whatsapp', 'telegram', 'snapchat',
    'adobe', 'salesforce', 'dropbox', 'zoom', 'slack', 'atlassian',
    'cloudflare', 'godaddy', 'wordpress', 'shopify', 'stripe',
    'coinbase', 'binance', 'blockchain', 'metamask',
]

# ---------------------------------------------------------------------------
# Valid TLDs — any TLD not in this set is suspicious
# ---------------------------------------------------------------------------
VALID_TLDS = {
    'com', 'net', 'org', 'edu', 'gov', 'io', 'co', 'uk', 'us', 'ca',
    'au', 'de', 'fr', 'jp', 'cn', 'in', 'br', 'mx', 'ru', 'it', 'es',
    'nl', 'se', 'no', 'fi', 'dk', 'pl', 'cz', 'ch', 'at', 'be', 'sg',
    'hk', 'nz', 'za', 'app', 'dev', 'info', 'biz', 'me', 'tv', 'ai',
    'tech', 'online', 'site', 'xyz', 'club', 'shop', 'store', 'cloud',
}

# ---------------------------------------------------------------------------
# Homoglyph map — visual lookalike character substitutions
# ---------------------------------------------------------------------------
HOMOGLYPHS = {
    '0': 'o',
    '1': 'l',
    '3': 'e',
    '4': 'a',
    '5': 's',
    '6': 'g',
    '7': 't',
    '8': 'b',
    '@': 'a',
    'vv': 'w',
    'rn': 'm',
    'cl': 'd',
    'nn': 'm',
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _levenshtein(s1: str, s2: str) -> int:
    """Compute edit distance between two strings."""
    if len(s1) < len(s2):
        return _levenshtein(s2, s1)
    if not s2:
        return len(s1)
    prev = range(len(s2) + 1)
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(prev[j + 1] + 1, curr[j] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


def _normalize_homoglyphs(text: str) -> str:
    """Replace lookalike characters with their real equivalents."""
    result = text.lower()
    for fake, real in HOMOGLYPHS.items():
        result = result.replace(fake, real)
    return result


# ---------------------------------------------------------------------------
# Main detection function
# ---------------------------------------------------------------------------
def check_typosquatting(hostname: str) -> dict:
    """
    Analyse a hostname for typosquatting indicators.

    Returns a dict:
    {
        "is_typosquat": bool,
        "threat_type":  str | None,
        "spoofed_brand": str | None,
        "details":      list[str],
        "confidence":   float,   # 0.0 – 1.0
    }
    """
    # Strip www. prefix
    domain = re.sub(r'^www\.', '', hostname.lower().strip())
    parts = domain.split('.')
    domain_name = parts[0] if parts else domain
    tld = parts[-1] if len(parts) >= 2 else ''

    findings = []
    spoofed_brand = None
    threat_type = None
    confidence = 0.0

    # ------------------------------------------------------------------
    # 1. Suspicious / non-existent TLD
    # ------------------------------------------------------------------
    if tld and tld not in VALID_TLDS:
        findings.append(f'Suspicious TLD ".{tld}" (not a recognised TLD)')
        confidence = max(confidence, 0.70)

    # ------------------------------------------------------------------
    # 2. Homoglyph substitution (e.g. paypa1 → paypal)
    # ------------------------------------------------------------------
    normalized = _normalize_homoglyphs(domain_name)
    for brand in KNOWN_BRANDS:
        if normalized == brand and domain_name != brand:
            spoofed_brand = brand.upper()
            threat_type = 'Homoglyph Attack'
            # Identify which chars were swapped
            swapped = []
            for orig, norm_char in HOMOGLYPHS.items():
                if orig in domain_name and norm_char in brand:
                    swapped.append(f'"{orig}" → "{norm_char}"')
            detail = f'Character substitution detected: {", ".join(swapped)}' if swapped else 'Lookalike characters used'
            findings.append(detail)
            confidence = max(confidence, 0.99)
            break

    # ------------------------------------------------------------------
    # 3. Levenshtein distance (e.g. googlee → google, dist=1)
    # ------------------------------------------------------------------
    if not spoofed_brand:
        for brand in KNOWN_BRANDS:
            dist = _levenshtein(domain_name, brand)
            # Allow up to 2 edits for longer brand names, 1 for short ones
            max_dist = 2 if len(brand) >= 7 else 1
            if 0 < dist <= max_dist and len(domain_name) >= 4:
                spoofed_brand = brand.upper()
                threat_type = 'Typosquatting'
                findings.append(
                    f'Domain "{domain_name}" is {dist} edit(s) away from "{brand}"'
                )
                confidence = max(confidence, 0.95 if dist == 1 else 0.80)
                break

    # ------------------------------------------------------------------
    # 4. Repeated characters (gooogle, faceboook)
    # ------------------------------------------------------------------
    match = re.search(r'(.)\1{2,}', domain_name)
    if match:
        char = match.group(1)
        findings.append(f'Repeated character "{char}" — likely impersonation')
        confidence = max(confidence, 0.85)
        if not threat_type:
            threat_type = 'Character Repetition'

    # ------------------------------------------------------------------
    # 5. Brand name embedded in long domain (amazon-secure-login.com)
    # ------------------------------------------------------------------
    if not spoofed_brand:
        for brand in KNOWN_BRANDS:
            if brand in domain_name and domain_name != brand:
                findings.append(f'Brand name "{brand}" embedded in domain')
                spoofed_brand = brand.upper()
                threat_type = 'Brand Embedding'
                confidence = max(confidence, 0.75)
                break

    return {
        'is_typosquat': len(findings) > 0,
        'threat_type':   threat_type,
        'spoofed_brand': spoofed_brand,
        'details':       findings,
        'confidence':    round(confidence, 4),
    }
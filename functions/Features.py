FEATURE_MAP = {
    "sensitive":            "I have sensitive skin",
    "wrinkles":             "My skin is wrinkling or sagging.",
    "rare_break":           "I rarely breakout or have skin reactions.",
    "spots":                "I frequently get sun spots, dark spots, or scarring.",
    "pores":                "Without makeup I can easily see my pores.",
    "oily_wake":            "When I wake up my skin feels oily.",
    "dull":                 "My skin often looks dull or lacks glow.",
    "dark_circles":         "I frequently have dark under-eye circles.",
    "unexplained_breakout": "I have unexplained breakouts or redness.",
    "even_tone":            "My skin tone is even and consistent.",
    "radiant":              "My skin typically looks radiant and healthy.",
    "hydrated_wake":        "When I wake up my skin feels hydrated and supple.",
    "rarely_shiny":         "My skin rarely looks shiny.",
    "smooth":               "My skin feels smooth to the touch.",
    "tight_dry_wake":       "When I wake up my skin feels tight, irritated or dry.",
    "firm":                 "My skin feels firm, dense.",
}

BINARY_KEYS = {"sensitive"}   # 0 or 1, not scaled
LIKERT_MAX = 5                # frontend asks 1..5

def scale_likert(x: int, hi: int = LIKERT_MAX) -> int:
    """1..hi -> -2..2"""
    return round(-2 + 4 * (x - 1) / (hi - 1))

def answers_to_profile(answers: dict) -> dict:
    """answers: {key: int} from the frontend. Returns the model's feature dict."""
    unknown = set(answers) - set(FEATURE_MAP)
    missing = set(FEATURE_MAP) - set(answers)
    if unknown or missing:
        raise ValueError(f"Unknown: {unknown or '-'}, missing: {missing or '-'}")

    profile = {}
    for key, feature in FEATURE_MAP.items():
        v = int(answers[key])
        if key in BINARY_KEYS:
            if v not in (0, 1):
                raise ValueError(f"{key} must be 0 or 1")
            profile[feature] = v
        else:
            if not 1 <= v <= LIKERT_MAX:
                raise ValueError(f"{key} must be between 1 and {LIKERT_MAX}")
            profile[feature] = scale_likert(v)
    return profile
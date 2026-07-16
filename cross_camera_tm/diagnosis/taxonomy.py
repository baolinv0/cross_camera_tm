FAILURE_TAXONOMY = (
    "global_underexposure", "global_overexposure", "face_underexposure",
    "highlight_clipping", "hard_highlight_rolloff", "shadow_crushing",
    "shadow_grayness", "local_contrast_weak", "local_contrast_excessive",
    "chroma_drift", "halo", "banding", "semantic_region_inconsistency",
)

_ALIASES = {
    "dark": "global_underexposure", "underexposed": "global_underexposure",
    "face_dark": "face_underexposure", "skin_dark": "face_underexposure",
    "overexposed": "global_overexposure", "clipped": "highlight_clipping",
}


def normalize_issue(value: str) -> str:
    key = value.strip().lower().replace(" ", "_").replace("-", "_")
    key = _ALIASES.get(key, key)
    if key not in FAILURE_TAXONOMY:
        raise ValueError(f"unknown TM failure issue: {value}")
    return key


def is_phase1_eligible(issue: str, highlight_safe: bool, hard_defects: list[str]) -> bool:
    return issue in {"global_underexposure", "face_underexposure"} and highlight_safe and not hard_defects

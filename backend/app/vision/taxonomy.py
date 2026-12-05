"""Visual problem definition and taxonomy mapping.

Clearly separates:
1. Benchmark visual classes supported by road-damage object detection datasets.
2. SafeRoute application hazard categories used for pedestrian routing and civic reporting.
"""
from __future__ import annotations

from typing import Dict, List, Optional

RESEARCH_PROBLEM = (
    "Automated Detection and Evaluation of Road-Surface Hazards "
    "for Pedestrian Infrastructure Assessment."
)

# Canonical benchmark classes supported by road-damage datasets (e.g., RDD2022 and
# pothole/crack benchmarks). Application categories such as open_drain, streetlight_issue,
# and obstruction are NOT assumed unless an imported dataset's annotations establish them.
BENCHMARK_CLASSES: List[str] = [
    "pothole",
    "road_crack",
    "longitudinal_crack",
    "transverse_crack",
    "alligator_crack",
]

# Default SafeRoute application categories (preserved for map, reports, routing).
APPLICATION_HAZARD_TYPES: List[str] = [
    "pothole",
    "broken_footpath",
    "open_drain",
    "streetlight_issue",
    "obstruction",
]

# Known public dataset label aliases -> canonical benchmark visual classes.
# Includes RDD2022 class codes (D00, D10, D20, D40) and common Roboflow/YOLO names.
BENCHMARK_ALIASES: Dict[str, str] = {
    "pothole": "pothole",
    "potholes": "pothole",
    "d40": "pothole",
    "crack": "road_crack",
    "cracks": "road_crack",
    "road_crack": "road_crack",
    "surface_crack": "road_crack",
    "broken_footpath": "road_crack",
    "d00": "longitudinal_crack",
    "longitudinal_crack": "longitudinal_crack",
    "linear_crack": "longitudinal_crack",
    "d10": "transverse_crack",
    "transverse_crack": "transverse_crack",
    "d20": "alligator_crack",
    "alligator_crack": "alligator_crack",
    "fatigue_crack": "alligator_crack",
}

# Explicit mapping from fine-grained crack categories to coarse `road_crack`.
COARSE_CRACK_COLLAPSE: Dict[str, str] = {
    "pothole": "pothole",
    "road_crack": "road_crack",
    "longitudinal_crack": "road_crack",
    "transverse_crack": "road_crack",
    "alligator_crack": "road_crack",
}

# Mapping from visual benchmark classes to SafeRoute application hazard types.
# Only road-surface damage classes map automatically; other application categories
# (open_drain, streetlight_issue, obstruction) require dedicated annotated datasets
# or human reporting.
BENCHMARK_TO_APP_HAZARD: Dict[str, str] = {
    "pothole": "pothole",
    "road_crack": "broken_footpath",
    "longitudinal_crack": "broken_footpath",
    "transverse_crack": "broken_footpath",
    "alligator_crack": "broken_footpath",
}

APPLICATION_ONLY_CLASSES: List[str] = [
    "open_drain",
    "streetlight_issue",
    "obstruction",
]


def normalize_benchmark_class(
    raw_name: str,
    custom_map: Optional[Dict[str, str]] = None,
    collapse_cracks: bool = False,
) -> Optional[str]:
    """Normalize a raw dataset or model label to a canonical benchmark class."""
    if not raw_name:
        return None
    key = raw_name.strip().lower().replace(" ", "_").replace("-", "_")
    if custom_map:
        for k, v in custom_map.items():
            if k.strip().lower().replace(" ", "_").replace("-", "_") == key:
                mapped = v
                return COARSE_CRACK_COLLAPSE.get(mapped, mapped) if collapse_cracks else mapped
    mapped = BENCHMARK_ALIASES.get(key)
    if mapped is None:
        return None
    if collapse_cracks:
        return COARSE_CRACK_COLLAPSE.get(mapped, mapped)
    return mapped


def benchmark_to_application_hazard(benchmark_class: str) -> Optional[str]:
    """Map a benchmark visual class to a SafeRoute application hazard type, if defined."""
    return BENCHMARK_TO_APP_HAZARD.get(benchmark_class)


def taxonomy_summary() -> dict:
    """Return structured documentation of benchmark vs. application classes."""
    return {
        "research_problem": RESEARCH_PROBLEM,
        "benchmark_classes": BENCHMARK_CLASSES,
        "application_hazard_types": APPLICATION_HAZARD_TYPES,
        "benchmark_to_application_mapping": BENCHMARK_TO_APP_HAZARD,
        "application_only_without_default_benchmark_support": APPLICATION_ONLY_CLASSES,
        "notes": (
            "Benchmark evaluation only scores visual classes verified in the selected "
            "dataset's annotations (such as pothole and supported crack categories). "
            "Application categories like open_drain, streetlight_issue, and obstruction "
            "are preserved for community reporting and pedestrian routing unless a dataset "
            "explicitly provides ground-truth bounding boxes for them."
        ),
    }

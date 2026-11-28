"""Nutrient-channel masks for the two-channel adaptation model.

The primary definition is the expert-revised dual-channel split. It keeps the
model inside nutrient profiling: a universal nutrient baseline is retained and
microbiome information is restricted to interpretable deviations in two named
channels, microbiota-accessible carbohydrate (MAC) and lipid.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


EXPERT_REVISED_MAC = frozenset(
    {
        "Fiber, total dietary (g)",
        "Carotene, alpha (mcg)",
        "Carotene, beta (mcg)",
        "Cryptoxanthin, beta (mcg)",
        "Lycopene (mcg)",
        "Lutein + zeaxanthin (mcg)",
        "Vitamin C (mg)",
        "Folate, food (mcg)",
        "Magnesium (mg)",
        "Potassium (mg)",
        "Vitamin K (phylloquinone) (mcg)",
        "Vitamin E (alpha-tocopherol) (mg)",
    }
)


EXPERT_REVISED_LIPID = frozenset(
    {
        "Total Fat (g)",
        "Fatty acids, total saturated (g)",
        "Cholesterol (mg)",
        "Retinol (mcg)",
        "4:0 (g)",
        "6:0 (g)",
        "8:0 (g)",
        "10:0 (g)",
        "12:0 (g)",
        "14:0 (g)",
        "16:0 (g)",
        "18:0 (g)",
        "Choline, total (mg)",
        "Vitamin B-12 (mcg)",
    }
)


PRIMARY_EXCLUDED_FROM_CHANNELS = frozenset(
    {
        "Carbohydrate (g)",
        "Copper (mg)",
        "Zinc (mg)",
        "Vitamin A, RAE (mcg_RAE)",
    }
)


def build_channel_vectors(
    nutrient_columns: Iterable[str],
    mac: frozenset[str] = EXPERT_REVISED_MAC,
    lipid: frozenset[str] = EXPERT_REVISED_LIPID,
) -> dict[str, np.ndarray | list[str]]:
    """Create boolean MAC, lipid and OTHER masks aligned to nutrient columns."""

    columns = list(nutrient_columns)
    mac_mask = np.array([c in mac for c in columns], dtype=bool)
    lipid_mask = np.array([c in lipid for c in columns], dtype=bool)
    if np.any(mac_mask & lipid_mask):
        overlap = [c for c, m, l in zip(columns, mac_mask, lipid_mask) if m and l]
        raise ValueError(f"MAC/LIPID masks overlap: {overlap}")
    other = ~(mac_mask | lipid_mask)
    return {
        "columns": columns,
        "mac": mac_mask,
        "lipid": lipid_mask,
        "other": other,
        "mac_nutrients": [c for c, m in zip(columns, mac_mask) if m],
        "lipid_nutrients": [c for c, l in zip(columns, lipid_mask) if l],
        "other_nutrients": [c for c, o in zip(columns, other) if o],
    }


def audit_primary_mask(nutrient_columns: Iterable[str]) -> dict[str, list[str]]:
    """Audit the channel boundaries against available nutrient columns."""

    columns = set(nutrient_columns)
    return {
        "missing_mac": sorted(EXPERT_REVISED_MAC - columns),
        "missing_lipid": sorted(EXPERT_REVISED_LIPID - columns),
        "excluded_present_as_columns": sorted(PRIMARY_EXCLUDED_FROM_CHANNELS & columns),
        "excluded_in_mac": sorted(EXPERT_REVISED_MAC & PRIMARY_EXCLUDED_FROM_CHANNELS),
        "excluded_in_lipid": sorted(EXPERT_REVISED_LIPID & PRIMARY_EXCLUDED_FROM_CHANNELS),
        "retinol_present": ["Retinol (mcg)"] if "Retinol (mcg)" in columns else [],
    }

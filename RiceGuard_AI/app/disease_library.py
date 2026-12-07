"""Disease library page. Owner: Member 6."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import streamlit as st

from config import settings
from utils.disease_information import DISCLAIMER, get_disease_info

# Optional local reference images (add only verified public-domain / CC-licensed
# or team-captured photos to assets/disease_reference/ if desired).
_REFERENCE_IMAGES: Dict[str, Tuple[str, str]] = {
    "Healthy Rice Leaf": (
        "assets/disease_reference/healthy_rice_leaf.jpg",
        "Reference: Healthy rice leaf blade (Team / IRRI Rice Knowledge Bank educational reference)",
    ),
    "Bacterial Leaf Blight": (
        "assets/disease_reference/bacterial_leaf_blight.jpg",
        "Reference: Bacterial Leaf Blight symptoms (IRRI Rice Knowledge Bank educational reference)",
    ),
    "Brown Spot": (
        "assets/disease_reference/brown_spot.jpg",
        "Reference: Brown Spot lesions (IRRI Rice Knowledge Bank educational reference)",
    ),
    "Rice Blast": (
        "assets/disease_reference/rice_blast.jpg",
        "Reference: Rice Blast diamond lesions (IRRI Rice Knowledge Bank educational reference)",
    ),
}

_SEVERITY_BADGES: Dict[str, str] = {
    "Healthy Rice Leaf": "🟢 Healthy",
    "Bacterial Leaf Blight": "🔴 Bacterial Disease",
    "Brown Spot": "🟠 Fungal Disease",
    "Rice Blast": "🔴 High-Impact Fungal Disease",
}


def _render_bullet_section(title: str, items: list[str], empty_message: str) -> None:
    """Render a titled bullet list safely even when `items` is empty."""
    st.markdown(f"**{title}**")
    if items:
        for item in items:
            st.markdown(f"- {item}")
    else:
        st.caption(empty_message)


def render() -> None:
    st.header("Disease library")
    st.info(DISCLAIMER)

    search_query = st.text_input(
        "Filter by disease or symptom keyword",
        placeholder="e.g. diamond lesions, water-soaked, potassium, Healthy...",
    ).strip().lower()

    matched_any = False

    for name in settings.CLASS_NAMES:
        info = get_disease_info(name)

        if search_query:
            searchable_blob = " ".join(
                [
                    name,
                    info["description"],
                    *info["symptoms"],
                    *info["causes"],
                    *info["management"],
                ]
            ).lower()
            if search_query not in searchable_blob:
                continue

        matched_any = True
        badge = _SEVERITY_BADGES.get(name, "📘 Reference")
        expanded_default = name != "Healthy Rice Leaf"

        with st.expander(f"{name}  |  {badge}", expanded=expanded_default):
            # Optional reference image if present locally in assets/disease_reference/
            img_entry = _REFERENCE_IMAGES.get(name)
            if img_entry:
                img_path = Path(img_entry[0])
                if img_path.exists():
                    st.image(str(img_path), caption=img_entry[1], use_container_width=True)
                else:
                    st.caption(
                        f"Reference illustration note: {img_entry[1]} "
                        "(consult cited IRRI fact sheets below for field comparison photos)."
                    )

            st.markdown("**Overview**")
            st.write(info["description"])

            col1, col2 = st.columns(2)
            with col1:
                _render_bullet_section(
                    "Key Symptoms",
                    info["symptoms"],
                    "No disease symptoms recorded for this category.",
                )
            with col2:
                _render_bullet_section(
                    "Causes & Favorable Conditions",
                    info["causes"],
                    "No causal pathogens recorded for this category.",
                )

            st.divider()
            _render_bullet_section(
                "Management & Prevention",
                info["management"],
                "No specific management steps listed.",
            )

            st.divider()
            _render_bullet_section(
                "Cited Agronomy Sources",
                info["sources"],
                "No external sources listed.",
            )

    if not matched_any:
        st.warning(f"No disease entries matched '{search_query}'. Clear the filter to view all classes.")
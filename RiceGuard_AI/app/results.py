
"""Result card. Owner: Member 5."""

from typing import Dict

import pandas as pd
import streamlit as st

from config import settings
from utils.disease_information import get_disease_info


def render_result(result: Dict) -> None:
    """Display prediction results and disease information."""

    predicted_class = result["predicted_class"]
    confidence = float(result["confidence"])
    probabilities = result["probabilities"]
    is_mock = result["is_mock"]
    is_low_confidence = result["is_low_confidence"]

    # --------------------------------------------------
    # Mock mode warning
    # --------------------------------------------------
    if is_mock:
        st.warning(
            "DEMO RESULT (mock model) - not a real diagnosis. "
            "Predictions are for UI testing only."
        )

    # --------------------------------------------------
    # Prediction summary
    # --------------------------------------------------
    st.markdown("### Prediction Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Predicted Disease",
            value=predicted_class,
        )

    with col2:
        st.metric(
            label="Confidence",
            value=f"{confidence:.1%}",
        )

    # --------------------------------------------------
    # Low confidence warning
    # --------------------------------------------------
    if is_low_confidence:
        st.warning(
            f"Low confidence (< {settings.CONFIDENCE_THRESHOLD:.0%}). "
            "Try a clearer, well-lit, close-up photo."
        )

    # --------------------------------------------------
    # Prepare probability data
    # --------------------------------------------------
    sorted_probabilities = sorted(
        probabilities.items(),
        key=lambda item: item[1],
        reverse=True,
    )

    probability_df = pd.DataFrame(
        sorted_probabilities,
        columns=["Disease", "Probability"],
    )

    # Convert probability values into percentages.
    probability_df["Probability (%)"] = (
        probability_df["Probability"].astype(float) * 100
    )

    # --------------------------------------------------
    # Disease information
    # --------------------------------------------------
    info = get_disease_info(predicted_class)

    # --------------------------------------------------
    # Result tabs
    # --------------------------------------------------
    tab1, tab2, tab3 = st.tabs(
        [
            "Overview",
            "Probability Chart",
            "Disease Information",
        ]
    )

    # Overview tab
    with tab1:

        st.markdown("#### Prediction Overview")

        st.write(
            f"The model identified the uploaded image as "
            f"**{predicted_class}** with a confidence of "
            f"**{confidence:.1%}**."
        )

        st.markdown("#### Probability Distribution")

        for name, probability in sorted_probabilities:

            st.progress(
                float(probability),
                text=f"{name}: {float(probability):.1%}",
            )

    # Probability chart tab
    with tab2:

        st.markdown("#### Disease Probability Comparison")

        chart_data = probability_df.set_index("Disease")[
            ["Probability (%)"]
        ]

        st.bar_chart(
            chart_data,
            x_label="Disease",
            y_label="Probability (%)",
        )

        st.caption(
            "The chart shows the predicted probability "
            "for each disease class."
        )

        st.dataframe(
            probability_df[
                ["Disease", "Probability (%)"]
            ].style.format(
                {"Probability (%)": "{:.1f}%"}
            ),
            use_container_width=True,
            hide_index=True,
        )

    # Disease information tab
    with tab3:

        st.markdown("#### Disease Information")

        st.write(info["description"])

        sections = [
            ("Symptoms", "symptoms"),
            ("Causes", "causes"),
            ("Management", "management"),
        ]

        for title, key in sections:

            if info.get(key):

                st.markdown(f"**{title}**")

                for item in info[key]:
                    st.markdown(f"- {item}")

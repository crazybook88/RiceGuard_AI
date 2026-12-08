
"""Home page. Owner: Member 5 (UI)."""

import streamlit as st

from config import settings


def render() -> None:
    """Display the RiceGuard AI homepage."""

    # --------------------------------------------------
    # Nature Inspired styling
    # --------------------------------------------------
    st.markdown(
        """
        <style>
        /* Homepage content styling */
        .stApp {
            background-color: #F7F6EF;
        }

        h1, h2, h3 {
            color: #405641;
        }

        .home-subtitle {
            color: #74816F;
            font-size: 15px;
            line-height: 1.7;
        }

        .home-label {
            color: #879B78;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 1.5px;
            text-transform: uppercase;
        }

        .home-divider {
            border: none;
            border-top: 1px solid #DDE4D5;
            margin: 25px 0;
        }

        .home-footer {
            color: #899485;
            font-size: 12px;
            text-align: center;
            padding: 20px 0;
        }

        div[data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #FFFFFF;
            border-color: #E3E9DE;
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    # --------------------------------------------------
    # Welcome section
    # --------------------------------------------------
    st.markdown(
        '<p class="home-label">RICEGUARD AI · PLANT HEALTH</p>',
        unsafe_allow_html=True,
    )

    st.title("Welcome to RiceGuard AI 🌿")

    st.markdown(
        """
        <p class="home-subtitle">
            A simple image classification tool designed to help users
            identify possible rice leaf diseases and learn more about
            rice plant health.
        </p>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    # --------------------------------------------------
    # Supported categories
    # --------------------------------------------------
    st.subheader("🌱 Supported Categories")

    st.caption(
        "Explore the rice leaf categories currently supported by our system."
    )

    class_names = settings.CLASS_NAMES

    if class_names:
        columns = st.columns(3)

        for index, name in enumerate(class_names):
            with columns[index % 3]:
                with st.container(border=True):
                    st.caption(f"CATEGORY {index + 1:02d}")
                    st.markdown(f"**{name}**")
    else:
        st.info("No supported categories are currently configured.")

    st.divider()

    # --------------------------------------------------
    # How to use
    # --------------------------------------------------
    st.subheader("📋 How to Use RiceGuard AI")

    st.caption("Follow these four simple steps to get started.")

    steps = [
        (
            "01",
            "Upload an Image",
            "Go to the Detection page and upload a rice leaf photo "
            "in JPG, JPEG or PNG format.",
        ),
        (
            "02",
            "Start Detection",
            "Click the detection button to let the system analyse "
            "the uploaded image.",
        ),
        (
            "03",
            "View Prediction",
            "Check the predicted disease category and confidence score.",
        ),
        (
            "04",
            "Read Recommendations",
            "Review the educational information related to "
            "the predicted category.",
        ),
    ]

    columns = st.columns(2)

    for index, (number, title, description) in enumerate(steps):
        with columns[index % 2]:
            with st.container(border=True):
                st.caption(f"STEP {number}")
                st.markdown(f"**{title}**")
                st.write(description)

    st.divider()

    # --------------------------------------------------
    # Photo tips
    # --------------------------------------------------
    st.subheader("📸 Tips for Better Photos")

    st.caption(
        "A clear image helps the system analyse visible leaf features."
    )

    photo_tips = [
        "Take photos in good lighting so leaf details are visible.",
        "Keep the camera focused and avoid blurry images.",
        "Place the leaf against a simple background if possible.",
        "Capture the affected area clearly when symptoms are visible.",
        "Avoid covering the leaf with your fingers or other objects.",
    ]

    with st.container(border=True):
        for tip in photo_tips:
            st.markdown(f"- {tip}")

    st.info(
        "Photo tip: Try to capture the entire rice leaf clearly, "
        "with enough lighting and minimal background distractions."
    )

    st.divider()

    # --------------------------------------------------
    # Educational disclaimer
    # --------------------------------------------------
    st.subheader("⚠️ Important Information")

    st.warning(
        """
        **Educational Use Only**

        RiceGuard AI is developed for educational and informational
        purposes only. Its predictions are AI-generated estimates
        and may not always be accurate. The results should not be
        treated as a professional diagnosis or a replacement for
        advice from a qualified agronomist or agricultural expert.

        Please seek professional advice before making important
        crop management decisions.
        """
    )

    # --------------------------------------------------
    # Footer
    # --------------------------------------------------
    st.markdown(
        """
        <div class="home-footer">
            RiceGuard AI · Supporting Better Understanding of Rice Plant Health
        </div>
        """,
        unsafe_allow_html=True,
    )

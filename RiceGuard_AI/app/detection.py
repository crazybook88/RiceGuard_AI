
"""Upload -> validate -> preview -> predict.
Owner: Member 5 (UI) + Member 4 (logic).
"""

from datetime import datetime
import hashlib

import streamlit as st

from app import results
from model.predict import predict_image
from utils import history_manager
from utils.validators import validate_uploaded_file


def render() -> None:
    """Render the image detection page."""

    st.header("Detect Disease")

    # --------------------------------------------------
    # Mock mode
    # --------------------------------------------------
    use_mock = st.session_state.get("use_mock", True)

    if use_mock:
        st.info(
            "Mock mode is ON: predictions are FAKE "
            "and for UI testing only."
        )

    # --------------------------------------------------
    # Migrate old session state
    # --------------------------------------------------
    # Preserve the existing single analysis when this
    # updated version is first loaded.
    if "latest_analysis" not in st.session_state:

        old_result = st.session_state.get("detection_result")

        if old_result is not None:
            st.session_state["latest_analysis"] = {
                "image": st.session_state.get("detection_image"),
                "image_bytes": st.session_state.get(
                    "detection_image_bytes"
                ),
                "filename": st.session_state.get(
                    "detection_filename"
                ),
                "image_hash": st.session_state.get(
                    "detection_image_hash"
                ),
                "result": old_result,
                "time": st.session_state.get("detection_time"),
            }
        else:
            st.session_state["latest_analysis"] = None

    state_defaults = {
        "previous_analysis": None,
        "detection_pending_image": None,
        "detection_pending_bytes": None,
        "detection_pending_filename": None,
        "detection_pending_hash": None,
    }

    for key, default_value in state_defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value

    # --------------------------------------------------
    # Upload image
    # --------------------------------------------------
    uploaded = st.file_uploader(
        "Upload a rice leaf image",
        type=["jpg", "jpeg", "png"],
        key="detection_uploader",
    )

    upload_error = False

    # --------------------------------------------------
    # Validate newly uploaded image
    # --------------------------------------------------
    if uploaded is not None:

        image_bytes = uploaded.getvalue()
        image_hash = hashlib.sha256(image_bytes).hexdigest()

        latest = st.session_state["latest_analysis"]

        latest_hash = (
            latest["image_hash"]
            if latest is not None
            else None
        )

        pending_hash = st.session_state[
            "detection_pending_hash"
        ]

        # If the selected image is already the latest
        # analysed image, there is no need to analyse it again.
        if image_hash == latest_hash:

            st.session_state["detection_pending_image"] = None
            st.session_state["detection_pending_bytes"] = None
            st.session_state["detection_pending_filename"] = None
            st.session_state["detection_pending_hash"] = None

        # Process only a new or different pending image.
        elif image_hash != pending_hash:

            check = validate_uploaded_file(uploaded)

            if not check.ok:

                st.error(check.message)
                upload_error = True

                # Do not accidentally analyse an older
                # pending image after an invalid upload.
                st.session_state["detection_pending_image"] = None
                st.session_state["detection_pending_bytes"] = None
                st.session_state["detection_pending_filename"] = None
                st.session_state["detection_pending_hash"] = None

            else:

                st.session_state["detection_pending_image"] = (
                    check.image.copy()
                )

                st.session_state["detection_pending_bytes"] = (
                    image_bytes
                )

                st.session_state["detection_pending_filename"] = (
                    uploaded.name
                )

                st.session_state["detection_pending_hash"] = (
                    image_hash
                )

    # --------------------------------------------------
    # Get current pending image
    # --------------------------------------------------
    pending_image = st.session_state["detection_pending_image"]

    analysis_completed = False

    # --------------------------------------------------
    # Show image preview
    # --------------------------------------------------
    if pending_image is not None:

        st.subheader("Image Preview")

        st.image(
            pending_image,
            caption=st.session_state["detection_pending_filename"],
            use_container_width=True,
        )

        st.info(
            "New image uploaded. Click Analyse Image "
            "to generate a new prediction."
        )

    elif st.session_state["latest_analysis"] is None:

        st.info("Please upload a rice leaf image to get started.")

    # --------------------------------------------------
    # Analyse image
    # --------------------------------------------------
    if pending_image is not None and not upload_error:

        if st.button("Analyse Image", type="primary"):

            try:
                with st.spinner("Analysing image..."):

                    result = predict_image(
                        pending_image,
                        use_mock=use_mock,
                    )

                # Create a record for the new successful analysis.
                new_analysis = {
                    "image": pending_image.copy(),
                    "image_bytes": st.session_state[
                        "detection_pending_bytes"
                    ],
                    "filename": st.session_state[
                        "detection_pending_filename"
                    ],
                    "image_hash": st.session_state[
                        "detection_pending_hash"
                    ],
                    "result": result,
                    "time": (
                        datetime.now()
                        .astimezone()
                        .strftime("%d %b %Y, %I:%M %p %Z")
                    ),
                }

                # Move the current latest analysis to previous.
                # The older previous analysis will be replaced.
                st.session_state["previous_analysis"] = (
                    st.session_state["latest_analysis"]
                )

                # Save the new analysis as latest.
                st.session_state["latest_analysis"] = new_analysis

                # Clear pending image after successful prediction.
                st.session_state["detection_pending_image"] = None
                st.session_state["detection_pending_bytes"] = None
                st.session_state["detection_pending_filename"] = None
                st.session_state["detection_pending_hash"] = None

                analysis_completed = True

                # Save the result to full prediction history.
                try:
                    history_manager.append_record(
                        new_analysis["filename"],
                        result,
                    )
                except Exception as history_error:
                    st.warning(
                        "The prediction was completed, but it "
                        "could not be added to the history file: "
                        f"{history_error}"
                    )

                st.success("Image analysis completed!")

            except (NotImplementedError, FileNotFoundError) as exc:

                st.error(
                    f"Real model is not ready yet ({exc!r}). "
                    "Turn on mock mode in the sidebar."
                )

            except Exception as exc:

                st.error(
                    f"An error occurred during image analysis: {exc}"
                )

    # --------------------------------------------------
    # Display latest analysis
    # --------------------------------------------------
    latest = st.session_state["latest_analysis"]

    if latest is not None:

        st.divider()

        st.subheader("Latest Analysis")

        if analysis_completed:
            st.success("Your new image analysis is completed.")
        else:
            st.caption(
                "This is your most recently completed image analysis."
            )

        st.caption(
            f"File: {latest['filename']} | "
            f"Analysed: {latest['time']}"
        )

        if latest["image"] is not None:
            st.image(
                latest["image"],
                caption="Latest analysed image",
                use_container_width=True,
            )

        results.render_result(latest["result"])

    # --------------------------------------------------
    # Display previous analysis
    # --------------------------------------------------
    previous = st.session_state["previous_analysis"]

    if previous is not None:

        st.divider()

        st.subheader("Previous Analysis")

        st.info(
            "This is your previous completed analysis, "
            "kept for reference."
        )

        st.caption(
            f"File: {previous['filename']} | "
            f"Analysed: {previous['time']}"
        )

        if previous["image"] is not None:
            st.image(
                previous["image"],
                caption="Previous analysed image",
                use_container_width=True,
            )

        results.render_result(previous["result"])


"""Upload -> validate -> preview -> predict.
Owner: Member 5 (UI) + Member 4 (logic).
"""

from datetime import datetime
import hashlib
from pathlib import Path

import streamlit as st

from config import settings
from app import results
from model.predict import predict_image
from utils import history_manager
from utils.validators import validate_uploaded_file


def _save_detection_image(
    image_bytes: bytes,
    filename: str,
    image_hash: str,
) -> str:
    """
    Permanently save an analysed rice leaf image.

    Images are stored in data/detection_images/.
    The image hash is used as the filename to avoid
    saving duplicate copies of the same image.
    """

    history_path = Path(settings.HISTORY_CSV)

    image_dir = history_path.parent / "detection_images"
    image_dir.mkdir(parents=True, exist_ok=True)

    extension = Path(filename).suffix.lower()

    if extension not in [".jpg", ".jpeg", ".png"]:
        extension = ".jpg"

    image_file = image_dir / f"{image_hash}{extension}"

    # Save only if this image has not already been saved.
    if not image_file.exists():
        image_file.write_bytes(image_bytes)

    return str(image_file)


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

        if image_hash == latest_hash:

            st.session_state["detection_pending_image"] = None
            st.session_state["detection_pending_bytes"] = None
            st.session_state["detection_pending_filename"] = None
            st.session_state["detection_pending_hash"] = None

        elif image_hash != pending_hash:

            check = validate_uploaded_file(uploaded)

            if not check.ok:

                st.error(check.message)
                upload_error = True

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

        # Attention warning
        st.markdown(
            """
<div style="background-color:#FDECEC; border-left:5px solid #D93025; border-radius:8px; padding:14px 18px; margin:10px 0 18px 0; color:#A61B1B; font-size:14px; line-height:1.5;">
<strong style="font-size:16px;">Attention</strong><br>
You have to upload real rice leaf photo to ensure the accuracy of detection.
</div>
            """,
            unsafe_allow_html=True,
        )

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

                # --------------------------------------------------
                # Save image permanently
                # --------------------------------------------------
                saved_image_path = None

                try:
                    saved_image_path = _save_detection_image(
                        image_bytes=st.session_state[
                            "detection_pending_bytes"
                        ],
                        filename=st.session_state[
                            "detection_pending_filename"
                        ],
                        image_hash=st.session_state[
                            "detection_pending_hash"
                        ],
                    )

                except OSError as image_error:
                    st.warning(
                        "Prediction completed, but the image "
                        "could not be saved permanently: "
                        f"{image_error}"
                    )

                # --------------------------------------------------
                # Create new analysis record
                # --------------------------------------------------
                new_analysis = {
                    "image": pending_image.copy(),
                    "image_bytes": st.session_state[
                        "detection_pending_bytes"
                    ],
                    "image_path": saved_image_path,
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

                # Move current latest analysis to previous.
                st.session_state["previous_analysis"] = (
                    st.session_state["latest_analysis"]
                )

                # Save new analysis as latest.
                st.session_state["latest_analysis"] = new_analysis

                # Clear pending image after successful prediction.
                st.session_state["detection_pending_image"] = None
                st.session_state["detection_pending_bytes"] = None
                st.session_state["detection_pending_filename"] = None
                st.session_state["detection_pending_hash"] = None

                analysis_completed = True

                # --------------------------------------------------
                # Save prediction and image path to CSV
                # --------------------------------------------------
                try:
                    history_manager.append_record(
                        new_analysis["filename"],
                        result,
                        image_path=saved_image_path,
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

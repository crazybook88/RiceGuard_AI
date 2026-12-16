
"""History page. Owner: Member 5.

Instagram-style monthly calendar for rice leaf detection history.
"""

import base64
import calendar
from datetime import date
from pathlib import Path

import pandas as pd
import streamlit as st

from config import settings
from utils import history_manager


# ---------------------------------------------------------
# Helper functions
# ---------------------------------------------------------

def _parse_date(value):
    """Convert a timestamp into its original local calendar date."""

    try:
        if pd.isna(value):
            return None

        return pd.Timestamp(value).date()

    except (ValueError, TypeError, OverflowError):
        return None


def _format_time(value):
    """Format the analysis time for display."""

    try:
        timestamp = pd.Timestamp(value)
        return timestamp.strftime("%I:%M:%S %p")

    except (ValueError, TypeError, OverflowError):
        return "Unknown time"


def _get_image_html(image_path, day):
    """Create a circular image thumbnail with the date displayed."""

    try:
        image_file = Path(str(image_path))

        if not image_file.is_file():
            raise FileNotFoundError

        image_bytes = image_file.read_bytes()
        encoded_image = base64.b64encode(image_bytes).decode("utf-8")

        extension = image_file.suffix.lower()

        if extension == ".png":
            mime_type = "image/png"
        elif extension == ".jpg" or extension == ".jpeg":
            mime_type = "image/jpeg"
        else:
            raise ValueError("Unsupported image format")

        return f"""
        <div style="
            width: 76px;
            height: 76px;
            margin: 4px auto 8px auto;
            position: relative;
        ">
            <img
                src="data:{mime_type};base64,{encoded_image}"
                style="
                    width: 76px;
                    height: 76px;
                    object-fit: cover;
                    border-radius: 50%;
                    border: 2px solid #8BAA76;
                "
            />
            <div style="
                position: absolute;
                bottom: 3px;
                right: 3px;
                background: rgba(30, 55, 30, 0.85);
                color: white;
                border-radius: 50%;
                width: 25px;
                height: 25px;
                display: flex;
                align-items: center;
                justify-content: center;
                font-size: 12px;
                font-weight: bold;
            ">
                {day}
            </div>
        </div>
        """

    except (FileNotFoundError, OSError, ValueError):
        return f"""
        <div style="
            width: 76px;
            height: 76px;
            margin: 4px auto 8px auto;
            border-radius: 50%;
            background: #EDF2E8;
            border: 2px solid #8BAA76;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 28px;
        ">
            🌾
        </div>
        """


def _clear_saved_images(df):
    """Remove saved detection images belonging to the history folder."""

    image_dir = (
        Path(settings.HISTORY_CSV).parent / "detection_images"
    ).resolve()

    if "image_path" not in df.columns:
        return

    for image_path in df["image_path"].dropna().unique():

        if not str(image_path).strip():
            continue

        try:
            image_file = Path(str(image_path)).resolve()

            # Only delete images inside RiceGuard's detection_images folder.
            if image_file.parent == image_dir and image_file.is_file():
                image_file.unlink()

        except (OSError, ValueError):
            continue


# ---------------------------------------------------------
# Main History Page
# ---------------------------------------------------------

def render() -> None:

    st.header("Detection History")

    st.write(
        "Explore your previous rice leaf analyses through "
        "a monthly visual archive."
    )

    # -----------------------------------------------------
    # Load history
    # -----------------------------------------------------

    df = history_manager.read_history()

    if df.empty:
        st.info("No detections recorded yet.")
        return

    if "timestamp" not in df.columns:
        st.error("The history file does not contain a timestamp column.")
        return

    # Prepare date information.
    df = df.copy()

    df["_analysis_date"] = df["timestamp"].apply(_parse_date)

    df = df.dropna(subset=["_analysis_date"])

    if df.empty:
        st.info("No valid detection dates are available.")
        return

    # Sort records by timestamp.
    df["_sort_timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    df = df.sort_values(
        "_sort_timestamp",
        ascending=False
    )

    # -----------------------------------------------------
    # Overview
    # -----------------------------------------------------

    st.subheader("History Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Analyses",
            len(df)
        )

    with col2:
        st.metric(
            "Days with Analyses",
            df["_analysis_date"].nunique()
        )

    st.divider()

    # -----------------------------------------------------
    # Session state
    # -----------------------------------------------------

    if "history_calendar_year" not in st.session_state:
        today = date.today()

        st.session_state.history_calendar_year = today.year
        st.session_state.history_calendar_month = today.month

    if "history_selected_date" not in st.session_state:
        st.session_state.history_selected_date = None

    # -----------------------------------------------------
    # Daily detail view
    # -----------------------------------------------------

    selected_date = st.session_state.history_selected_date

    if selected_date:

        selected_date = date.fromisoformat(selected_date)

        if st.button("← Back to Calendar", key="history_back"):

            st.session_state.history_selected_date = None
            st.rerun()

        st.divider()

        st.subheader(
            selected_date.strftime("%A, %d %B %Y")
        )

        daily_records = df[
            df["_analysis_date"] == selected_date
        ]

        st.caption(
            f"{len(daily_records)} analysis record(s) on this day."
        )

        if daily_records.empty:
            st.info("No analysis records found for this date.")

        else:

            for index, (_, record) in enumerate(
                daily_records.iterrows()
            ):

                st.divider()

                image_col, result_col = st.columns(
                    [1, 2]
                )

                # Image
                with image_col:

                    image_path = record.get("image_path", "")

                    if (
                        pd.notna(image_path)
                        and str(image_path).strip()
                        and Path(str(image_path)).is_file()
                    ):
                        st.image(
                            str(image_path),
                            caption=str(record.get("filename", "Rice leaf image")),
                            width=240
                        )

                    else:
                        st.info("Image file is unavailable.")

                # Prediction details
                with result_col:

                    st.markdown(
                        f"**Analysis {index + 1}**"
                    )

                    st.markdown(
                        f"**Prediction:** "
                        f"{record.get('predicted_class', 'Unknown')}"
                    )

                    confidence = record.get("confidence")

                    try:
                        confidence_value = float(confidence)

                        st.metric(
                            "Confidence",
                            f"{confidence_value * 100:.2f}%"
                        )

                    except (ValueError, TypeError):
                        st.write("Confidence: N/A")

                    st.write(
                        f"**Analysis Time:** "
                        f"{_format_time(record['timestamp'])}"
                    )

                    st.write(
                        f"**Filename:** "
                        f"{record.get('filename', 'Unknown')}"
                    )

                    if bool(record.get("is_low_confidence", False)):
                        st.warning(
                            "This prediction has low confidence."
                        )

                    if bool(record.get("is_mock", False)):
                        st.info(
                            "This result was generated using Mock Model."
                        )

        st.divider()

    # -----------------------------------------------------
    # Monthly calendar
    # -----------------------------------------------------

    else:

        st.subheader("Monthly Archive")

        year = st.session_state.history_calendar_year
        month = st.session_state.history_calendar_month

        # Month navigation
        nav_left, nav_middle, nav_right = st.columns(
            [1, 5, 1]
        )

        with nav_left:

            if st.button("❮", key="history_previous_month"):

                if month == 1:
                    month = 12
                    year -= 1
                else:
                    month -= 1

                st.session_state.history_calendar_year = year
                st.session_state.history_calendar_month = month

                st.rerun()

        with nav_middle:

            st.markdown(
                f"<h3 style='text-align:center; margin-top:5px;'>"
                f"{calendar.month_name[month]} {year}"
                f"</h3>",
                unsafe_allow_html=True
            )

        with nav_right:

            if st.button("❯", key="history_next_month"):

                if month == 12:
                    month = 1
                    year += 1
                else:
                    month += 1

                st.session_state.history_calendar_year = year
                st.session_state.history_calendar_month = month

                st.rerun()

        st.caption(
            "Select a date to view all rice leaf analyses recorded on that day."
        )

        # Get records for each date.
        daily_groups = {
            analysis_date: group
            for analysis_date, group in df.groupby("_analysis_date")
        }

        # Weekday headings.
        weekday_columns = st.columns(7)

        weekdays = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

        for column, weekday in zip(weekday_columns, weekdays):

            with column:
                st.markdown(
                    f"<div style='text-align:center; "
                    f"font-weight:600; color:#6B8061;'>"
                    f"{weekday}</div>",
                    unsafe_allow_html=True
                )

        # Calendar layout.
        month_calendar = calendar.monthcalendar(
            year,
            month
        )

        for week_number, week in enumerate(month_calendar):

            day_columns = st.columns(7)

            for column, day in zip(day_columns, week):

                with column:

                    if day == 0:
                        st.write("")
                        continue

                    current_date = date(
                        year,
                        month,
                        day
                    )

                    records = daily_groups.get(
                        current_date,
                        pd.DataFrame()
                    )

                    has_records = not records.empty

                    # Display thumbnail for dates with analyses.
                    if has_records:

                        thumbnail_record = records.iloc[0]

                        st.markdown(
                            _get_image_html(
                                thumbnail_record.get("image_path", ""),
                                day
                            ),
                            unsafe_allow_html=True
                        )

                        if len(records) > 1:
                            st.caption(
                                f"📷 {len(records)} analyses"
                            )

                    else:

                        st.markdown(
                            f"""
                            <div style="
                                width: 76px;
                                height: 76px;
                                margin: 4px auto 8px auto;
                                display: flex;
                                align-items: center;
                                justify-content: center;
                                color: #66715F;
                                font-size: 23px;
                            ">
                                {day}
                            </div>
                            """,
                            unsafe_allow_html=True
                        )

                    # Clickable date button.
                    if st.button(
                        str(day),
                        key=f"history_day_{year}_{month}_{day}",
                        use_container_width=True
                    ):

                        st.session_state.history_selected_date = (
                            current_date.isoformat()
                        )

                        st.rerun()

        st.divider()

        st.caption(
            "🌾 Dates with saved images show circular rice leaf thumbnails. "
            "Select any date to open its analysis details."
        )

    # -----------------------------------------------------
    # Export history
    # -----------------------------------------------------

    with st.expander("Download History"):

        export_df = df.drop(
            columns=["_analysis_date", "_sort_timestamp"],
            errors="ignore"
        )

        csv_data = export_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Detection History (CSV)",
            data=csv_data,
            file_name="detection_history.csv",
            mime="text/csv"
        )

    # -----------------------------------------------------
    # Clear history
    # -----------------------------------------------------

    with st.expander("Manage History"):

        st.warning(
            "Clearing history will permanently remove all detection "
            "records and their saved images."
        )

        confirm_clear = st.checkbox(
            "I understand and want to clear all detection history.",
            key="confirm_clear_history"
        )

        if st.button(
            "Clear All History",
            type="primary",
            disabled=not confirm_clear
        ):

            _clear_saved_images(df)
            history_manager.clear_history()

            st.session_state.history_selected_date = None

            st.success(
                "Detection history and saved images have been cleared."
            )

            st.rerun()


"""History page. Owner: Member 5."""

import streamlit as st
import pandas as pd

from utils import history_manager


def _find_column(df: pd.DataFrame, candidates: list[str]):
    """Find a column using possible column names."""
    lookup = {str(col).lower(): col for col in df.columns}

    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]

    return None


def render() -> None:
    st.header("Detection History")
    st.write("View, filter and export your previous rice leaf analyses.")

    df = history_manager.read_history()

    if df.empty:
        st.info("No detections recorded yet.")
        return

    # -------------------------------------------------
    # Identify relevant columns
    # -------------------------------------------------
    class_col = _find_column(
        df,
        ["predicted_class", "disease", "class", "predicted_disease"]
    )

    date_col = _find_column(
        df,
        ["timestamp", "date", "detection_time", "created_at", "datetime"]
    )

    # -------------------------------------------------
    # Summary
    # -------------------------------------------------
    st.subheader("History Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Records", len(df))

    with col2:
        st.metric("Available Disease Classes", 
                  df[class_col].nunique() if class_col else "N/A")

    st.divider()

    # -------------------------------------------------
    # Filters
    # -------------------------------------------------
    st.subheader("Filter Records")

    filtered_df = df.copy()

    filter_col1, filter_col2 = st.columns(2)

    # Disease filter
    with filter_col1:
        if class_col:
            disease_options = sorted(
                filtered_df[class_col].dropna().astype(str).unique().tolist()
            )

            selected_disease = st.selectbox(
                "Disease Class",
                ["All Diseases"] + disease_options
            )

            if selected_disease != "All Diseases":
                filtered_df = filtered_df[
                    filtered_df[class_col].astype(str) == selected_disease
                ]
        else:
            st.info("Disease filter is unavailable because no class column was found.")

    # Date filter
    with filter_col2:
        if date_col:
            parsed_dates = pd.to_datetime(
                filtered_df[date_col],
                errors="coerce"
            )

            valid_dates = parsed_dates.dropna()

            if not valid_dates.empty:
                min_date = valid_dates.min().date()
                max_date = valid_dates.max().date()

                date_range = st.date_input(
                    "Date Range",
                    value=(min_date, max_date),
                    min_value=min_date,
                    max_value=max_date
                )

                if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
                    start_date, end_date = date_range

                    filtered_dates = pd.to_datetime(
                        filtered_df[date_col],
                        errors="coerce"
                    ).dt.date

                    filtered_df = filtered_df[
                        (filtered_dates >= start_date)
                        & (filtered_dates <= end_date)
                    ]
            else:
                st.info("No valid dates are available for filtering.")
        else:
            st.info("Date filter is unavailable because no date column was found.")

    st.divider()

    # -------------------------------------------------
    # Display filtered records
    # -------------------------------------------------
    st.subheader("Analysis Records")

    st.caption(
        f"Showing {len(filtered_df)} of {len(df)} records."
    )

    if filtered_df.empty:
        st.warning("No records match your selected filters.")
    else:
        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        # Export filtered records
        csv_data = filtered_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="Download Filtered History (CSV)",
            data=csv_data,
            file_name="detection_history.csv",
            mime="text/csv"
        )

    # -------------------------------------------------
    # Clear history with confirmation
    # -------------------------------------------------
    st.divider()
    st.subheader("Manage History")

    st.warning(
        "Clearing history will permanently remove all saved detection records."
    )

    confirm_clear = st.checkbox(
        "I understand and want to clear all detection history."
    )

    if st.button(
        "Clear All History",
        type="primary",
        disabled=not confirm_clear
    ):
        history_manager.clear_history()

        st.success("Detection history has been cleared.")
        st.rerun()


"""CSV detection history. Owner: Member 5.

All functions take an optional path so tests can use a temporary file.
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from config import settings


# Original columns used by older history records and tests.
LEGACY_HISTORY_COLUMNS = [
    "timestamp",
    "filename",
    "predicted_class",
    "confidence",
    "is_low_confidence",
    "is_mock",
]

# New column supports the Instagram-style image calendar.
HISTORY_COLUMNS = [
    "timestamp",
    "filename",
    "image_path",
    "predicted_class",
    "confidence",
    "is_low_confidence",
    "is_mock",
]

_lock = threading.Lock()


def read_history(path: Path = settings.HISTORY_CSV) -> pd.DataFrame:
    """
    Read detection history from a CSV file.

    Returns an empty DataFrame if the file does not exist,
    is empty, corrupted, or cannot be read.

    Older CSV files are supported.
    """

    path = Path(path)

    with _lock:

        if not path.exists():
            return pd.DataFrame(columns=HISTORY_COLUMNS)

        try:
            df = pd.read_csv(path)

        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            UnicodeDecodeError,
            OSError,
        ):
            return pd.DataFrame(columns=HISTORY_COLUMNS)

        # If the CSV contains none of the original history
        # columns, treat it as an unrelated schema.
        recognized_columns = set(LEGACY_HISTORY_COLUMNS).intersection(
            df.columns
        )

        if not recognized_columns:
            return pd.DataFrame(columns=LEGACY_HISTORY_COLUMNS)

        # Add image_path for older valid history files.
        # Existing records will have an empty image_path.
        df = df.reindex(columns=HISTORY_COLUMNS)

        return df


def append_record(
    filename: str,
    result: Dict,
    path: Path = settings.HISTORY_CSV,
    *,
    image_path: Optional[str] = None,
) -> None:
    """
    Append one prediction result to the CSV history.

    Args:
        filename: Uploaded image filename.
        result: Dictionary returned by predict_image().
        path: Optional CSV path for testing.
        image_path: Optional location of the permanently saved image.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "filename": filename,
        "image_path": image_path or "",
        "predicted_class": result["predicted_class"],
        "confidence": round(result["confidence"], 4),
        "is_low_confidence": result["is_low_confidence"],
        "is_mock": result["is_mock"],
    }

    with _lock:

        # If an older CSV exists, upgrade its columns before appending.
        if path.exists() and path.stat().st_size > 0:

            try:
                existing_df = pd.read_csv(path)

                existing_df = existing_df.reindex(
                    columns=HISTORY_COLUMNS
                )

                existing_df.to_csv(
                    path,
                    index=False,
                )

            except (
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                UnicodeDecodeError,
                OSError,
            ):
                # Replace an unreadable CSV with a fresh history file.
                path.unlink(missing_ok=True)

        write_header = (
            not path.exists() or path.stat().st_size == 0
        )

        pd.DataFrame(
            [row],
            columns=HISTORY_COLUMNS,
        ).to_csv(
            path,
            mode="a",
            header=write_header,
            index=False,
        )


def clear_history(path: Path = settings.HISTORY_CSV) -> None:
    """
    Delete all detection history records.
    """

    with _lock:
        Path(path).unlink(missing_ok=True)

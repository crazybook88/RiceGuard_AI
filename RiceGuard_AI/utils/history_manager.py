
"""CSV detection history. Owner: Member 5.

All functions take an optional path so tests can use a temporary file.
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path
from typing import Dict

import pandas as pd

from config import settings


HISTORY_COLUMNS = [
    "timestamp",
    "filename",
    "predicted_class",
    "confidence",
    "is_low_confidence",
    "is_mock",
]

_lock = threading.Lock()


def read_history(path: Path = settings.HISTORY_CSV) -> pd.DataFrame:
    """
    Read detection history from a CSV file.

    Returns an empty DataFrame with the correct columns if:
    - The file does not exist.
    - The file is empty.
    - The CSV is corrupted or cannot be read.

    Missing or extra columns are normalized to HISTORY_COLUMNS.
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

        # Normalize missing or extra columns.
        df = df.reindex(columns=HISTORY_COLUMNS)

        return df


def append_record(
    filename: str,
    result: Dict,
    path: Path = settings.HISTORY_CSV,
) -> None:
    """
    Append one prediction result to the CSV history.

    Args:
        filename: Uploaded image filename.
        result: Dictionary returned by predict_image().
        path: Optional CSV path for testing.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "filename": filename,
        "predicted_class": result["predicted_class"],
        "confidence": round(result["confidence"], 4),
        "is_low_confidence": result["is_low_confidence"],
        "is_mock": result["is_mock"],
    }

    with _lock:
        # Write header if the file does not exist or is empty.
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

"""Location of SRToolkit's data folder, shared by the data cache and the bundle store."""

import os
from pathlib import Path

from platformdirs import user_data_dir


def data_dir() -> Path:
    """Return the folder ``SRTOOLKIT_DATA_DIR`` names, or the per-user data folder if it is unset or empty."""
    override = os.environ.get("SRTOOLKIT_DATA_DIR")
    if not override:
        return Path(user_data_dir("SRToolkit"))
    folder = Path(override).expanduser()
    if not folder.is_absolute():  # it would name another folder in every working directory
        raise ValueError(
            f"[SRToolkit] The environment variable SRTOOLKIT_DATA_DIR must be an absolute path, got {override!r}."
        )
    return folder

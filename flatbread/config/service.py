"""Layered configuration loader with defaults, user, project and runtime layers."""

from typing import Any
from pathlib import Path
import json


class ConfigService:
    """
    Configuration merged from four layers, later layers overriding earlier ones:

    1. package defaults (``defaults_path``)
    2. user config (``~/<filename>``)
    3. project config (nearest ``<filename>`` in or above the working directory)
    4. runtime updates (``update_runtime``)

    The files are read on first access. The runtime layer is kept apart and
    merged on every read, so ``reload`` rereads the files without losing it.
    With ``read_files`` False, layers 2 and 3 are skipped.

    Parameters
    ----------
    filename : str
        Name of the user and project config files, e.g. ``.flatbread.json``.
    defaults_path : Path
        Path to the package defaults file.
    max_levels : int, default 5
        Maximum number of parent directories searched for the project config.
    read_files : bool, default True
        Read the user and project config files.
    """

    def __init__(
        self,
        filename: str,
        defaults_path: Path,
        max_levels: int = 5,
        read_files: bool = True,
    ):
        self._filename = filename
        self._defaults_path = Path(defaults_path)
        self._max_levels = max_levels
        self._read_files = read_files
        self._loaded: dict[str, Any] | None = None
        self._runtime: dict[str, Any] = {}
        self._sources: list[str] = []

    def __repr__(self) -> str:
        return f"ConfigService(filename={self._filename!r}, loaded={self._loaded is not None})"

    def __str__(self) -> str:
        sources = self.sources  # forces loading for inspection
        sources_info = [f"  {i}. {Path(source).name}" for i, source in enumerate(sources, 1)]
        sources_str = "\n".join(sources_info) if sources_info else "  (none)"
        return f"ConfigService loaded from {len(sources)} sources:\n{sources_str}\n\nFinal config: {self.config}"

    def __getitem__(self, key):
        return self.config[key]

    def get(self, key, default=None):
        return self.config.get(key, default)

    @property
    def config(self) -> dict[str, Any]:
        self._ensure_loaded()
        return deep_merge(self._loaded, self._runtime)  # type: ignore

    @property
    def sources(self) -> list[str]:
        """Files that were loaded, in merge order, followed by "runtime" when it holds updates."""
        self._ensure_loaded()
        return self._sources + (["runtime"] if self._runtime else [])

    @property
    def read_files(self) -> bool:
        """Whether the user and project config files are read."""
        return self._read_files

    @read_files.setter
    def read_files(self, value: bool) -> None:
        # the files take effect on the next access, as with reload
        self._read_files = value
        self.reload()

    def reload(self) -> None:
        """Reread the files on next access. Runtime updates are kept."""
        self._loaded = None
        self._sources = []

    def update_runtime(self, updates: dict[str, Any]) -> None:
        """Deep merge ``updates`` into the runtime layer."""
        self._runtime = deep_merge(self._runtime, updates)

    def clear_runtime(self) -> None:
        """Discard all runtime updates."""
        self._runtime = {}

    def _load_config(self) -> None:
        self._sources = []

        config = json.loads(self._defaults_path.read_text())
        self._sources.append(str(self._defaults_path))
        if not self._read_files:
            self._loaded = config
            return

        user_path = Path.home() / self._filename
        if user_path.is_file():
            config = deep_merge(config, json.loads(user_path.read_text()))
            self._sources.append(str(user_path))

        # in the home directory the project lookup finds the user config again
        project_path = find_project_config(self._filename, self._max_levels)
        if project_path and not (user_path.is_file() and project_path.samefile(user_path)):
            config = deep_merge(config, json.loads(project_path.read_text()))
            self._sources.append(str(project_path))

        self._loaded = config

    def _ensure_loaded(self) -> None:
        if self._loaded is None:
            self._load_config()


def deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict:
    """
    Deep merge two dictionaries, preserving structure from both.

    - When both dicts have a dict at the same key, merge recursively
    - When update has keys not in base, add them
    - When types mismatch (e.g., dict in one, value in other), prefer update

    Parameters
    ----------
    base : dict
        Base dictionary to merge into
    update : dict
        Dictionary with values to update base with

    Returns
    -------
    dict
        Merged dictionary
    """
    merged = base.copy()
    for key, update_val in update.items():
        if key not in merged:
            # Add keys from update that don't exist in base
            merged[key] = update_val
        elif isinstance(update_val, dict) and isinstance(merged[key], dict):
            # Recursively merge nested dictionaries
            merged[key] = deep_merge(merged[key], update_val)
        else:
            # Override base value with update value
            merged[key] = update_val
    return merged


def find_project_config(filename: str, max_levels: int = 5) -> Path|None:
    """
    Find the project-level config file, traversing up from the current directory.

    Parameters
    ----------
    filename : str
        Name of the config file, e.g. ``.flatbread.json``.
    max_levels : int, default 5
        Maximum number of directory levels to traverse upward

    Returns
    -------
    Path or None
        Path to the config file if found, None otherwise
    """
    current_dir = Path.cwd()
    home_dir = Path.home()

    # Check current directory and up to max_levels parent directories
    for _ in range(max_levels + 1):
        config_path = current_dir / filename
        if config_path.is_file():
            return config_path

        # Stop if we've reached the filesystem root or home directory
        if current_dir == current_dir.parent or current_dir == home_dir:
            break

        # Move up one directory
        current_dir = current_dir.parent

    return None

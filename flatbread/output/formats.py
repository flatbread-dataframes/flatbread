from typing import Any, Callable

import pandas as pd
from flatbread import DEFAULTS


ColumnFormat = str | dict[str, Any]
ColumnFormats = dict[Any, ColumnFormat] | list[ColumnFormat]
FormatSpec = ColumnFormat | ColumnFormats | Callable[[pd.DataFrame], ColumnFormats]

PANEL_FORMAT_MAP = {
    'percentages':  'percentage',
    'differences':  'signed_integer',
    'pct_change':   'signed_percentage',
}

class FormatResolver:
    """Central format resolution for all output types"""

    def __init__(self, data: pd.DataFrame, smart_labels: bool = True):
        self.data = data
        self.smart_labels = smart_labels
        self.output_formats: dict = DEFAULTS.get('output_formats', {}) # type: ignore
        self.format_presets: dict = DEFAULTS.get('format_presets', {}) # type: ignore
        self.dtype_mappings: dict = DEFAULTS.get('dtype_mappings', {}) # type: ignore

    def resolve_formats(self) -> dict[Any, str]:
        """Resolve format types for all columns"""
        formats = {}

        for col in self.data.columns:
            format_type = self._resolve_format_type(col)
            if format_type:
                formats[col] = format_type

        return formats

    def get_html_format(self, column) -> dict[str, Any] | None:
        """Get HTML-specific format options for a column"""
        format_type = self._resolve_format_type(column)
        if not format_type:
            return None

        # Check output_formats first
        if format_type in self.output_formats:
            return self.output_formats[format_type].get('html_options')

        # Check format_presets
        if format_type in self.format_presets:
            return self.format_presets[format_type].get('html_options')

        return None

    def get_excel_format(self, column) -> str | None:
        """Get Excel-specific format string for a column"""
        format_type = self._resolve_format_type(column)
        if not format_type:
            return None

        # Check output_formats first
        if format_type in self.output_formats:
            return self.output_formats[format_type].get('excel_format')

        # Check format_presets
        if format_type in self.format_presets:
            return self.format_presets[format_type].get('excel_format')

        return None

    def _resolve_format_type(self, column) -> str | None:
        # 1. Explicit format metadata (highest priority)
        explicit_format = (
            self.data.attrs
            .get('flatbread', {})
            .get('formats', {})
            .get(column)
        )
        if explicit_format:
            return explicit_format

        # 2. Panel metadata
        panel_format = self._detect_panel_format(column)
        if panel_format:
            return panel_format

        # 3. Smart format detection (fallback)
        if self.smart_labels:
            return self._detect_smart_format_type(column)
        return None

    def _detect_smart_format_type(self, column) -> str | None:
        """Detect format type based on column name patterns"""
        column_text = self._get_column_text(column)
        best_match = None
        best_length = 0
        for format_type, format_config in self.output_formats.items():
            smart_labels = format_config.get('smart_labels', [])
            for label in smart_labels:
                if label in column_text and len(label) > best_length:
                    best_match = format_type
                    best_length = len(label)
        return best_match

    def _detect_panel_format(self, column) -> str | None:
        """Detect format type from panel metadata."""
        panels = self.data.attrs.get('flatbread', {}).get('panels', {})
        if not panels:
            return None
        column_parts = set(column) if isinstance(column, tuple) else {column}
        for label, meta in panels.items():
            if label in column_parts:
                return PANEL_FORMAT_MAP.get(meta['type'])
        return None

    def _get_column_text(self, column) -> str:
        """Extract searchable text from column (handle tuples)"""
        if isinstance(column, tuple):
            return ' '.join(str(part).lower() for part in column)
        else:
            return str(column).lower()

    def set_output_format(self, column, format_type: str) -> None:
        """Set explicit output format metadata for a column (utility method)"""
        if not hasattr(self.data, 'attrs'):
            self.data.attrs = {}

        (
            self.data.attrs
            .setdefault('flatbread', {})
            .setdefault('formats', {})[column]
         ) = format_type


# region public api
def resolve_html_formats(
    data: pd.DataFrame | pd.Series,
    explicit: dict[Any, dict[str, Any] | None] | None = None,
    smart_labels: bool = True,
) -> tuple[list[dict[str, Any] | None], list[dict[str, Any] | None]]:
    """
    Resolve the HTML format options of every column and index level.

    For each column label and index level name, the first match wins:

    1. ``explicit``: options per key, as returned by ``expand_format``
       and ``expand_formats``; None or empty options are skipped
    2. explicit format metadata in ``attrs["flatbread"]["formats"]``
    3. panel metadata in ``attrs["flatbread"]["panels"]``
    4. smart labels: the column name matched against ``smart_labels`` in
       ``output_formats`` (skipped when ``smart_labels`` is False)

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data to resolve formats for.
    explicit : dict, optional
        Format options per column label or index level name.
    smart_labels : bool, default True
        Detect formats from column names.

    Returns
    -------
    tuple[list, list]
        Format options (or None) per column, in column order, and per
        index level, in level order.
    """
    data = _as_frame(data)
    explicit = explicit or {}
    resolver = FormatResolver(data, smart_labels=smart_labels)

    def options_for(key):
        if key is None:
            return None
        # None or {} (e.g. a None in a list for format_columns) leaves the key to the steps below
        return explicit.get(key) or resolver.get_html_format(key)

    return (
        [options_for(column) for column in data.columns],
        [options_for(name) for name in data.index.names],
    )


def expand_format(
    data: pd.DataFrame | pd.Series,
    key: Any,
    format_spec: ColumnFormat | None,
) -> dict[str, Any] | None:
    """
    Resolve a format spec for one column label or index level name.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data the key belongs to.
    key : Any
        Column label or index level name.
    format_spec : str | dict | None
        A preset or output format name, or an options dict (returned as is).

    Returns
    -------
    dict | None
        The ``html_options`` of the named format, or ``format_spec`` itself.

    Raises
    ------
    KeyError
        If ``format_spec`` is a name and key matches neither a column nor
        an index level name.
    ValueError
        If the name is unknown, or the preset is not compatible with the
        dtype of key.
    """
    if not isinstance(format_spec, str):
        return format_spec

    data = _as_frame(data)
    resolver = FormatResolver(data)
    # also checks that key exists, for presets and output formats alike
    dtype = _simple_dtype(data, key, resolver.dtype_mappings)

    if format_spec in resolver.format_presets:
        preset = resolver.format_presets[format_spec]
        allowed_dtypes = preset.get("dtypes", ["float", "int"])
        if dtype in allowed_dtypes:
            return preset.get("html_options", {})
        raise ValueError(
            f"Preset '{format_spec}' is not compatible with '{key}' "
            f"of dtype '{dtype}'. "
            f"This preset supports: {', '.join(allowed_dtypes)}"
        )

    if format_spec in resolver.output_formats:
        return resolver.output_formats[format_spec].get("html_options", {})

    available = [*resolver.format_presets, *resolver.output_formats]
    raise ValueError(
        f"Unknown format '{format_spec}'. "
        f"Available options: {', '.join(available)}"
    )


def expand_formats(
    data: pd.DataFrame | pd.Series,
    formats: FormatSpec,
) -> dict[Any, dict[str, Any] | None]:
    """
    Expand a format spec for several columns into options per key.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data to match the patterns against.
    formats : str, dict, list or callable
        - If string: apply the same format to all columns
        - If dict: mapping of names/patterns to format specs,
          matched against both column names and index level names
          (see ``is_pattern_match``)
        - If list: format specs in same order as columns
        - If callable: function that takes the DataFrame and returns a dict

    Returns
    -------
    dict
        Format options per matched column label or index level name. When
        several patterns match a key, the last one wins.

    Raises
    ------
    ValueError
        If a list does not have one spec per column, or a spec is invalid
        (see ``expand_format``).
    """
    data = _as_frame(data)

    if isinstance(formats, str):
        formats = {column: formats for column in data.columns}

    if callable(formats):
        formats = formats(data)

    if isinstance(formats, list):
        if len(formats) != len(data.columns):
            raise ValueError(
                f"Expected {len(data.columns)} formats, got {len(formats)}"
            )
        formats = dict(zip(data.columns, formats))

    matches = {}
    for pattern, format_spec in formats.items():
        for column in data.columns:
            if is_pattern_match(column, pattern):
                matches[column] = format_spec
        for name in data.index.names:
            if name and is_pattern_match(name, pattern):
                matches[name] = format_spec

    return {key: expand_format(data, key, spec) for key, spec in matches.items()}


def is_pattern_match(key: Any, pattern: Any) -> bool:
    """
    Check if a column label or index level name matches a pattern.

    - equal to the pattern
    - a tuple key: the pattern is a tuple prefix, or a scalar equal to any level
    - a string key: the pattern is a substring

    Parameters
    ----------
    key : Any
        The key to check (a tuple for MultiIndex columns)
    pattern : Any
        The pattern to match against

    Returns
    -------
    bool
        True if the key matches the pattern
    """
    if key == pattern:
        return True

    if isinstance(key, tuple):
        if isinstance(pattern, tuple) and len(pattern) <= len(key):
            return key[: len(pattern)] == pattern
        return any(part == pattern for part in key)

    if isinstance(key, str) and isinstance(pattern, str):
        return pattern in key

    return False


def _as_frame(data: pd.DataFrame | pd.Series) -> pd.DataFrame:
    return data.to_frame() if isinstance(data, pd.Series) else data


def _simple_dtype(data: pd.DataFrame, key: Any, dtype_mappings: dict) -> str:
    """Simplified dtype of a column or index level, e.g. "int" or "float"."""
    if key in data.columns:
        return dtype_mappings.get(str(data[key].dtype), "str")
    if key in (data.index.names or []):
        level = data.index.names.index(key)
        dtype = data.index.get_level_values(level).dtype
        return dtype_mappings.get(str(dtype), "str")
    raise KeyError(f"'{key}' not found in columns or index level names.")

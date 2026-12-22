from collections.abc import Hashable
from typing import Any, Callable

import pandas as pd
from flatbread import DEFAULTS
from flatbread.levels import level_values, map_levels, resolve_level


ColumnFormat = str | dict[str, Any]
ColumnFormats = dict[Any, ColumnFormat] | list[ColumnFormat]
FormatSpec = ColumnFormat | ColumnFormats | Callable[[pd.DataFrame], ColumnFormats]
IndexFormats = (
    list[ColumnFormat | None]
    | dict[int | Hashable, ColumnFormat | None]
)
# a dict maps levels to specs, so only a format name applies to all levels
IndexFormatSpec = str | IndexFormats | Callable[[pd.DataFrame], IndexFormats]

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
        self.formats: dict = DEFAULTS.get('formats', {}) # type: ignore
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
        return self.formats.get(format_type, {}).get('html_options')

    def get_excel_format(self, column) -> str | None:
        """Get Excel-specific format string for a column"""
        format_type = self._resolve_format_type(column)
        return self.formats.get(format_type, {}).get('excel_format')

    def _resolve_format_type(self, column) -> str | None:
        # 1. Panel metadata
        panel_format = self._detect_panel_format(column)
        if panel_format:
            return panel_format

        # 2. Smart format detection (fallback)
        if self.smart_labels:
            return self._detect_smart_format_type(column)
        return None

    def _detect_smart_format_type(self, column) -> str | None:
        """Detect format type based on column name patterns"""
        column_text = self._get_column_text(column)
        best_match = None
        best_length = 0
        for format_type, format_config in self.formats.items():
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


# region public api
def resolve_html_formats(
    data: pd.DataFrame | pd.Series,
    explicit: dict[Any, dict[str, Any] | None] | None = None,
    smart_labels: bool = True,
    explicit_index: dict[int, dict[str, Any] | None] | None = None,
) -> tuple[list[dict[str, Any] | None], list[dict[str, Any] | None]]:
    """
    Resolve the HTML format options of every column and index level.

    For each column and index level, the first match wins:

    1. explicit options: ``explicit`` per column label, as returned by
       ``expand_format`` and ``expand_formats``, and ``explicit_index``
       per index level position, as returned by ``expand_index_format``
       and ``expand_index_formats``; None or empty options are skipped
    2. panel metadata in ``attrs["flatbread"]["panels"]``
    3. smart labels: the column label or level name matched against
       ``smart_labels`` in ``formats`` (skipped when ``smart_labels`` is
       False)

    Steps 2 and 3 skip index levels without a name.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data to resolve formats for.
    explicit : dict, optional
        Format options per exact column label.
    smart_labels : bool, default True
        Detect formats from column labels and level names.
    explicit_index : dict, optional
        Format options per index level position.

    Returns
    -------
    tuple[list, list]
        Format options (or None) per column, in column order, and per
        index level, in level order.
    """
    data = _as_frame(data)
    explicit = explicit or {}
    explicit_index = explicit_index or {}
    resolver = FormatResolver(data, smart_labels=smart_labels)

    def detected(key):
        return None if key is None else resolver.get_html_format(key)

    # None or {} (e.g. a None in a list for format_columns) leaves the key to the steps below
    return (
        [explicit.get(column) or detected(column) for column in data.columns],
        [
            explicit_index.get(position) or detected(name)
            for position, name in enumerate(data.index.names)
        ],
    )


def expand_format(
    data: pd.DataFrame | pd.Series,
    key: Any,
    format_spec: ColumnFormat | None,
) -> dict[str, Any] | None:
    """
    Resolve a format spec for one column.

    Index levels are formatted with ``expand_index_format``.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data the column belongs to.
    key : Any
        Exact column label: for MultiIndex columns, a full tuple.
    format_spec : str | dict | None
        A format name from the config, or an options dict (returned as is).

    Returns
    -------
    dict | None
        The ``html_options`` of the named format, or ``format_spec`` itself.

    Raises
    ------
    KeyError
        If key is not a column label.
    ValueError
        If the name is unknown, or the format is not compatible with the
        dtype of the column.
    """
    data = _as_frame(data)
    resolver = FormatResolver(data)
    # also checks that key exists, for an options dict or None too
    dtype = _column_dtype(data, key, resolver.dtype_mappings)
    if not isinstance(format_spec, str):
        return format_spec
    return _expand_named(resolver, format_spec, key, dtype)


def expand_index_format(
    data: pd.DataFrame | pd.Series,
    level: int | Hashable,
    format_spec: ColumnFormat | None,
) -> tuple[int, dict[str, Any] | None]:
    """
    Resolve a format spec for one index level, by position or name.

    Unlike ``expand_format``, this also reaches levels without a name
    (None), and tells apart levels that share a name.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data the index belongs to.
    level : int | Hashable
        Level name or position (see ``flatbread.levels.resolve_level``).
    format_spec : str | dict | None
        A format name from the config, or an options dict (returned as is).

    Returns
    -------
    tuple[int, dict | None]
        The level position, and the ``html_options`` of the named format
        or ``format_spec`` itself.

    Raises
    ------
    KeyError, IndexError, ValueError
        See ``flatbread.levels.resolve_level`` and ``expand_format``.
    """
    data = _as_frame(data)
    position = resolve_level(data.index, level)
    return position, _expand_level(data, position, format_spec)


def expand_index_formats(
    data: pd.DataFrame | pd.Series,
    formats: IndexFormatSpec,
) -> dict[int, dict[str, Any] | None]:
    """
    Expand a format spec for several index levels into options per position.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data the index belongs to.
    formats : str, list, dict or callable
        See ``match_index_formats``.

    Returns
    -------
    dict[int, dict | None]
        Format options per level position.

    Raises
    ------
    KeyError, IndexError, ValueError
        See ``match_index_formats`` and ``expand_index_format``.
    """
    data = _as_frame(data)
    return {
        position: _expand_level(data, position, spec)
        for position, spec in match_index_formats(data, formats).items()
    }


def match_index_formats(
    data: pd.DataFrame | pd.Series,
    formats: IndexFormatSpec,
) -> dict[int, ColumnFormat | None]:
    """
    Match a format spec for several index levels to level positions.

    The same as ``expand_index_formats``, but returns the specs
    themselves (format names or options dicts) instead of their options,
    and does not check them.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data the index belongs to.
    formats : str, list, dict or callable
        - If string: apply the same format to all levels
        - If list: format specs in level order
        - If dict: mapping of level names or positions to format specs
          (see ``flatbread.levels.resolve_level``); no pattern matching
        - If callable: function that takes the DataFrame and returns a
          list or dict

    Returns
    -------
    dict[int, str | dict | None]
        Format spec per level position. When several keys refer to the
        same level, the last one wins.

    Raises
    ------
    ValueError, IndexError, KeyError
        See ``flatbread.levels.map_levels``.
    """
    data = _as_frame(data)

    if callable(formats):
        formats = formats(data)

    if isinstance(formats, str):
        return {position: formats for position in range(data.index.nlevels)}
    return map_levels(data.index, formats)


def _expand_level(
    data: pd.DataFrame | pd.Series,
    position: int,
    format_spec: ColumnFormat | None,
) -> dict[str, Any] | None:
    """Options of a format spec for the level at a position (see ``expand_index_format``)."""
    if not isinstance(format_spec, str):
        return format_spec
    data = _as_frame(data)
    resolver = FormatResolver(data)
    dtype = simple_dtype(
        level_values(data.index, position).dtype, resolver.dtype_mappings
    ) or "str"
    name = data.index.names[position]
    label = f"index level {position}" if name is None else f"index level {name!r}"
    return _expand_named(resolver, format_spec, label, dtype)


def _expand_named(
    resolver: FormatResolver,
    format_spec: str,
    key: Any,
    dtype: str,
) -> dict[str, Any]:
    """html_options of a named format, checking its dtypes if it lists any."""
    if format_spec not in resolver.formats:
        raise ValueError(
            f"Unknown format '{format_spec}'. "
            f"Available options: {', '.join(resolver.formats)}"
        )
    config = resolver.formats[format_spec]
    allowed_dtypes = config.get("dtypes")
    if allowed_dtypes is not None and dtype not in allowed_dtypes:
        raise ValueError(
            f"Format '{format_spec}' is not compatible with '{key}' "
            f"of dtype '{dtype}'. "
            f"This format supports: {', '.join(allowed_dtypes)}"
        )
    return config.get("html_options", {})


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
        See ``match_formats``.

    Returns
    -------
    dict
        Format options per matched column label. When several patterns
        match a column, the last one wins.

    Raises
    ------
    ValueError
        If a list does not have one spec per column, a pattern matches
        only index level names, or a spec is invalid (see
        ``expand_format``).
    """
    return {
        key: expand_format(data, key, spec)
        for key, spec in match_formats(data, formats).items()
    }


def match_formats(
    data: pd.DataFrame | pd.Series,
    formats: FormatSpec,
) -> dict[Any, ColumnFormat | None]:
    """
    Match a format spec for several columns to the keys it applies to.

    The same as ``expand_formats``, but returns the specs themselves
    (format names or options dicts) instead of their options, and does
    not check them.

    Only columns are matched: index levels are formatted with
    ``match_index_formats``.

    Parameters
    ----------
    data : pd.DataFrame | pd.Series
        Data to match the patterns against.
    formats : str, dict, list or callable
        - If string: apply the same format to all columns
        - If dict: mapping of labels/patterns to format specs, matched
          against the column labels (see ``is_pattern_match``)
        - If list: format specs in same order as columns
        - If callable: function that takes the DataFrame and returns a
          dict or list

    Returns
    -------
    dict
        Format spec per matched column label. When several patterns
        match a column, the last one wins.

    Raises
    ------
    ValueError
        If a list does not have one spec per column, or a pattern matches
        no column but does match an index level name.
    """
    data = _as_frame(data)

    if callable(formats):
        formats = formats(data)

    # a string or list names every column exactly: no pattern matching
    if isinstance(formats, str):
        return {column: formats for column in data.columns}

    if isinstance(formats, list):
        if len(formats) != len(data.columns):
            raise ValueError(
                f"Expected {len(data.columns)} formats, got {len(formats)}"
            )
        return dict(zip(data.columns, formats))

    matches = {}
    for pattern, format_spec in formats.items():
        columns = [column for column in data.columns if is_pattern_match(column, pattern)]
        if not columns:
            _check_not_an_index_level(data.index, pattern)
        for column in columns:
            matches[column] = format_spec

    return matches


def _check_not_an_index_level(index: pd.Index, pattern: Any) -> None:
    """Raise if a pattern that matched no column matches an index level name."""
    levels = [
        name for name in index.names
        if name is not None and is_pattern_match(name, pattern)
    ]
    if levels:
        raise ValueError(
            f"{pattern!r} matches no column, but matches index level "
            f"{', '.join(repr(name) for name in levels)}: format index "
            "levels with format_index or format_index_levels"
        )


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


def simple_dtype(dtype: Any, dtype_mappings: dict[str, str]) -> str | None:
    """
    Simplified name of a dtype, e.g. "int", "float" or "datetime".

    Looked up in ``dtype_mappings`` by the dtype's string. Datetimes
    of any resolution or time zone (``datetime64[us]``,
    ``datetime64[ns, UTC]``) fall back to "datetime", since their
    strings cannot all be listed.

    Parameters
    ----------
    dtype : Any
        A numpy or pandas dtype.
    dtype_mappings : dict[str, str]
        dtype strings to simplified names, from the config.

    Returns
    -------
    str | None
        The simplified name, or None for an unmapped dtype.
    """
    if (name := dtype_mappings.get(str(dtype))) is not None:
        return name
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "datetime"
    return None


def _column_dtype(data: pd.DataFrame, key: Any, dtype_mappings: dict) -> str:
    """Simplified dtype of a column, e.g. "int" or "float"."""
    # exact labels only: `in` on MultiIndex columns also accepts a level-0
    # label, and `data[key]` returns a frame for that and for duplicate labels
    dtypes = {
        simple_dtype(dtype, dtype_mappings) or "str"
        for column, dtype in zip(data.columns, data.dtypes)
        if column == key
    }
    if not dtypes:
        hint = ""
        if key is not None and key in data.index.names:
            hint = ": it is an index level, format it with format_index"
        raise KeyError(f"{key!r} is not a column label{hint}")
    # duplicate labels with different dtypes: only formats without dtypes fit
    return dtypes.pop() if len(dtypes) == 1 else "mixed"

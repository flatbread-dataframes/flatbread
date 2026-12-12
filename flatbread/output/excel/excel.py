from collections.abc import Hashable
from functools import singledispatch
from pathlib import Path
from typing import Any

import pandas as pd

import flatbread.transforms.chaining as chaining
from flatbread import DEFAULTS
from flatbread.output.formats import FormatResolver, index_level_position

IndexNumberFormats = list[str | None] | dict[int | Hashable, str | None]
NumberFormatPairs = dict[Any, str | None] | list[tuple[Any, str | None]]


def _get_auto_number_formats(df: pd.DataFrame) -> dict[str, str]:
    """Extract number formats from flatbread configuration.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to extract formats for.

    Returns
    -------
    dict[str, str]
        Mapping of column names to Excel number format strings.
    """
    resolver = FormatResolver(df)
    return {
        col: fmt
        for col in df.columns
        if (fmt := resolver.get_excel_format(col))
    }


def _excel_format(resolver: FormatResolver, number_format: str | None) -> str | None:
    """The ``excel_format`` of a format name, or the Excel format string itself."""
    if isinstance(number_format, str) and number_format in resolver.formats:
        return resolver.formats[number_format].get("excel_format")
    return number_format


def _number_format_pairs(
    resolver: FormatResolver,
    spec: NumberFormatPairs | None,
) -> list[tuple[Any, str | None]]:
    """(pattern, Excel format) pairs from a dict or a list of pairs."""
    if spec is None:
        return []
    items = spec.items() if isinstance(spec, dict) else spec
    return [(pattern, _excel_format(resolver, fmt)) for pattern, fmt in items]


def _get_number_formats(
    df: pd.DataFrame,
    number_formats: dict | None = None,
    explicit: dict[Any, str] | None = None,
) -> dict[str, list[tuple[Any, str | None]]]:
    """Excel number formats for rows and columns, in flatbread-xl's form.

    Per column, the first that is set: ``number_formats``, ``explicit``,
    then the formats detected from the metadata and smart labels.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to extract formats for.
    number_formats : dict, optional
        Patterns to formats, applied to rows and columns; or a dict with
        "rows" and/or "columns", each a dict of patterns to formats or a
        list of (pattern, format) pairs. A format is a format name from
        the config or an Excel number format string.
    explicit : dict, optional
        Excel number format per exact column label.

    Returns
    -------
    dict
        "rows" and "columns", each a list of (pattern, Excel format)
        pairs; flatbread-xl uses the first pair that matches.

    Raises
    ------
    TypeError
        If ``number_formats`` is not a dict.
    """
    resolver = FormatResolver(df)
    number_formats = number_formats or {}
    if not isinstance(number_formats, dict):
        raise TypeError(
            f"number_formats must be a dict, got {type(number_formats).__name__}"
        )
    if "rows" in number_formats or "columns" in number_formats:
        rows = number_formats.get("rows")
        columns = number_formats.get("columns")
    else:
        rows = columns = number_formats

    detected = _get_auto_number_formats(df) | (explicit or {})
    return {
        "rows": _number_format_pairs(resolver, rows),
        "columns": _number_format_pairs(resolver, columns) + list(detected.items()),
    }


def _get_index_number_formats(
    df: pd.DataFrame,
    index_number_formats: IndexNumberFormats | None = None,
    explicit: dict[int, str] | None = None,
) -> list[str | None]:
    """Excel number format per index level.

    Per level, the first that is set: ``index_number_formats``,
    ``explicit``, then for named levels the formats detected from the
    metadata and smart labels, as for columns.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to extract formats for.
    explicit : dict, optional
        Excel number format per level position.
    index_number_formats : list or dict, optional
        A list with one entry per level, or a dict of level names or
        positions (see ``index_level_position``) to formats. A format is
        a format name from the config or an Excel number format string;
        None keeps the detected format.

    Returns
    -------
    list[str | None]
        Excel number format (or None) per index level, in level order.

    Raises
    ------
    ValueError
        If a list does not have one entry per level.
    """
    resolver = FormatResolver(df)
    formats = [
        None if name is None else resolver.get_excel_format(name)
        for name in df.index.names
    ]
    for position, number_format in (explicit or {}).items():
        formats[position] = number_format
    if index_number_formats is None:
        return formats

    if isinstance(index_number_formats, list):
        if len(index_number_formats) != df.index.nlevels:
            raise ValueError(
                f"Expected {df.index.nlevels} index number formats, "
                f"got {len(index_number_formats)}"
            )
        items = enumerate(index_number_formats)
    else:
        items = (
            (index_level_position(df.index, level), number_format)
            for level, number_format in index_number_formats.items()
        )

    for position, number_format in items:
        if number_format is not None:
            formats[position] = _excel_format(resolver, number_format)
    return formats


def _get_auto_border_specs(df: pd.DataFrame) -> dict[str, list[str]]:
    """Extract border specifications from flatbread margin labels."""
    border_specs = {'rows': [], 'columns': []}
    margin_labels = chaining.resolve_margin_labels(df.attrs)

    for label in margin_labels:
        for idx in df.index:
            if _matches_label(idx, label):
                border_specs['rows'].append(label)
                break

        for col in df.columns:
            if _matches_label(col, label):
                border_specs['columns'].append(label)
                break

    return border_specs


def _matches_label(target: Any, label: str) -> bool:
    """Check if a target (index/column) matches a label pattern."""
    if isinstance(target, tuple):
        # For MultiIndex, check if label appears in any level
        return any(str(level) == label for level in target)
    else:
        # Direct string comparison
        return str(target) == label


@singledispatch
def export_excel(
    data,
    filepath: str | Path,
    title: str | None = None,
    number_formats: dict | None = None,
    border_specs: dict | None = None,
    index_number_formats: IndexNumberFormats | None = None,
    explicit_number_formats: dict[Any, str] | None = None,
    explicit_index_formats: dict[int, str] | None = None,
    **kwargs
) -> None:
    raise NotImplementedError('No implementation for this type')


@export_excel.register
def _(
    data: pd.DataFrame,
    filepath: str | Path,
    title: str | None = None,
    number_formats: dict | None = None,
    border_specs: dict | None = None,
    index_number_formats: IndexNumberFormats | None = None,
    explicit_number_formats: dict[Any, str] | None = None,
    explicit_index_formats: dict[int, str] | None = None,
    **kwargs
) -> None:
    """
    Export DataFrame to Excel with automatic formatting based on flatbread configuration.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to export
    filepath : str | Path
        Path to save the Excel file
    title : str, optional
        Title for the worksheet
    number_formats : dict, optional
        Custom number formats per row/column pattern: format names from the
        config or Excel number format strings (overrides auto-detected
        ones); either applied to rows and columns, or split into "rows"
        and "columns"
    border_specs : dict, optional
        Custom border specifications (merged with margin borders)
    index_number_formats : list or dict, optional
        Number formats per index level, by level name or position: format
        names from the config or Excel number format strings (overrides
        auto-detected ones)
    explicit_number_formats : dict, optional
        Excel number formats per exact column label, as set with
        ``.format`` and ``.format_columns`` on the accessor; overridden by
        ``number_formats``
    explicit_index_formats : dict, optional
        Excel number formats per index level position, as set with
        ``.format`` and ``.format_index`` on the accessor; overridden by
        ``index_number_formats``
    **kwargs
        Additional arguments passed to pandasxl WorksheetManager
    """
    try:
        from flatbreadxl.worksheet import WorksheetManager
    except ImportError:
        raise ImportError(
            "flatbreadxl is required for Excel export. "
            "Install it with: pip install flatbreadxl"
        )

    # Strip timezone info (Excel does not support timezones)
    tz_cols = data.select_dtypes(include=["datetimetz"]).columns
    if len(tz_cols) > 0:
        data = data.copy()
        for col in tz_cols:
            data[col] = data[col].dt.tz_localize(None)

    # Extract flatbread settings and translate to pandasxl format
    auto_border_specs = _get_auto_border_specs(data)

    # Merge user overrides
    final_number_formats = _get_number_formats(
        data, number_formats, explicit_number_formats
    )
    final_index_formats = _get_index_number_formats(
        data, index_number_formats, explicit_index_formats
    )
    if any(final_index_formats):
        # only when set: flatbread-xl before 0.2.0 does not take it
        kwargs['index_number_formats'] = final_index_formats
    final_border_specs = {**auto_border_specs, **(border_specs or {})}

    # Set NA representation from flatbread defaults
    na_rep = DEFAULTS.get('na_rep', '-')

    # Create worksheet and export
    manager = WorksheetManager.from_filepath(filepath)
    manager.add_table(
        data,
        title=title,
        number_formats=final_number_formats,
        border_specs=final_border_specs,
        **kwargs
    )

    # Set NA representation on the worksheet if supported
    if hasattr(manager.worksheet, 'NA_REPRESENTATION'):
        manager.worksheet.NA_REPRESENTATION = na_rep

    manager.save()


@export_excel.register
def _(
    data: pd.Series,
    filepath: str | Path,
    title: str | None = None,
    number_formats: dict | None = None,
    border_specs: dict | None = None,
    index_number_formats: IndexNumberFormats | None = None,
    explicit_number_formats: dict[Any, str] | None = None,
    explicit_index_formats: dict[int, str] | None = None,
    **kwargs
) -> None:
    """
    Export Series to Excel with flatbread formatting.

    Parameters
    ----------
    s : pd.Series
        Series to export
    filepath : str | Path
        Path to save the Excel file
    title : str, optional
        Title for the worksheet
    number_formats : dict, optional
        Custom number formats per row/column pattern: format names from the
        config or Excel number format strings (overrides auto-detected
        ones); either applied to rows and columns, or split into "rows"
        and "columns"
    border_specs : dict, optional
        Custom border specifications (merged with margin borders)
    index_number_formats : list or dict, optional
        Number formats per index level, by level name or position: format
        names from the config or Excel number format strings (overrides
        auto-detected ones)
    explicit_number_formats : dict, optional
        Excel number formats per exact column label, as set with
        ``.format`` and ``.format_columns`` on the accessor; overridden by
        ``number_formats``
    explicit_index_formats : dict, optional
        Excel number formats per index level position, as set with
        ``.format`` and ``.format_index`` on the accessor; overridden by
        ``index_number_formats``
    **kwargs
        Additional arguments passed to pandasxl WorksheetManager
    """
    return export_excel(
        data.to_frame(),
        filepath,
        title = title,
        number_formats = number_formats,
        border_specs = border_specs,
        index_number_formats = index_number_formats,
        explicit_number_formats = explicit_number_formats,
        explicit_index_formats = explicit_index_formats,
        **kwargs
    )

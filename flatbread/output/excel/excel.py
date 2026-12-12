from collections.abc import Hashable
from functools import singledispatch
from pathlib import Path
from typing import Any

import pandas as pd

import flatbread.transforms.chaining as chaining
from flatbread import DEFAULTS
from flatbread.output.formats import FormatResolver, index_level_position

IndexNumberFormats = list[str | None] | dict[int | Hashable, str | None]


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


def _get_index_number_formats(
    df: pd.DataFrame,
    index_number_formats: IndexNumberFormats | None = None,
) -> list[str | None]:
    """Excel number format per index level.

    Named levels get their format from the metadata and smart labels,
    as columns do. ``index_number_formats`` overrides these per level.

    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to extract formats for.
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
        if number_format is None:
            continue
        if number_format in resolver.formats:
            number_format = resolver.formats[number_format].get("excel_format")
        formats[position] = number_format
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
        Custom number formats (overrides auto-detected ones)
    border_specs : dict, optional
        Custom border specifications (merged with margin borders)
    index_number_formats : list or dict, optional
        Number formats per index level, by level name or position: format
        names from the config or Excel number format strings (overrides
        auto-detected ones)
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
    auto_number_formats = _get_auto_number_formats(data)
    auto_border_specs = _get_auto_border_specs(data)

    # Merge user overrides
    final_number_formats = {**auto_number_formats, **(number_formats or {})}
    final_index_formats = _get_index_number_formats(data, index_number_formats)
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
        Custom number formats (overrides auto-detected ones)
    border_specs : dict, optional
        Custom border specifications (merged with margin borders)
    index_number_formats : list or dict, optional
        Number formats per index level, by level name or position: format
        names from the config or Excel number format strings (overrides
        auto-detected ones)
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
        **kwargs
    )

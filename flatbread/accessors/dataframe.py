"""DataFrame accessor providing flatbread tabulation methods via ``df.pita``."""

from typing import Any, Callable
from pathlib import Path

import pandas as pd

import flatbread.transforms.panels.percentages as pct
import flatbread.transforms.aggregation.aggregation as agg
import flatbread.transforms.aggregation.totals as totals
import flatbread.transforms.panels.differences as diffs
import flatbread.axes as axes
from flatbread.types import Axis, Level
from flatbread.output.html import PitaDisplayMixin
from flatbread.transforms.panels.interleave import interleave


@pd.api.extensions.register_dataframe_accessor("pita")
class PitaFrame(PitaDisplayMixin):
    """Tabulation methods for DataFrames, registered as ``df.pita``.

    All methods return a new DataFrame, leaving the original
    unmodified. Methods can be chained.
    """

    def __init__(self, pandas_obj):
        self._obj = pandas_obj

    #region aggregation
    def add_agg(
        self,
        aggfunc: str|Callable,
        *,
        axis: Axis = 0,
        label: str|None = None,
        ignore_keys: str|list[str]|None = None,
        _fill: str = '',
    ) -> pd.DataFrame:
        """
        Add aggregation to df.

        Parameters
        ----------
        aggfunc (str|Callable):
            Function to use for aggregating the data.
        axis (int | Literal["index", "columns", "both"]):
            Axis to aggregate. Default 0.
        label (str|None):
            Label for the aggregation row/column. Default None.
        ignore_keys (str|list[str]|None):
            Keys of rows to ignore when aggregating.

        Returns
        -------
        pd.DataFrame:
            Table with aggregated rows/columns added.

        Examples
        --------
        >>> df.pita.add_agg('mean')
        >>> df.pita.add_agg('median', axis=1, label='Median')
        >>> df.pita.add_agg(lambda x: x.max() - x.min(), label='range')
        """
        return agg.add_agg(
            self._obj,
            aggfunc,
            axis = axis,
            label = label,
            ignore_keys = ignore_keys,
            _fill = _fill,
        )

    def add_subagg(
        self,
        aggfunc: str|Callable,
        *,
        axis: Axis = 0,
        level: int|str|list[int|str] = 0,
        label: str|None = None,
        include_level_name: bool = False,
        ignore_keys: str|list[str]|None = None,
        skip_single_rows: bool = True,
        _fill: str = '',
    ) -> pd.DataFrame:
        """
        Add aggregation to specified levels of the df.

        Parameters
        ----------
        aggfunc (str|Callable):
            Function to use for aggregating the data.
        axis (int | Literal["index", "columns", "both"]):
            Axis to aggregate. Default 0.
        level (int|str|list[int|str]):
            Levels to aggregate. Default 0.
        label (str|None):
            Label for the aggregation row/column. Default None.
        include_level_name (bool):
            Whether to add level name to subtotal label.
        ignore_keys (str|list[str]|None):
            Keys of rows to ignore when aggregating. Default 'Totals'
        skip_single_rows (bool):
            Whether to skip single rows when aggregating. Default True.

        Returns
        -------
        pd.DataFrame:
            Table with aggregated rows/columns added.

        Examples
        --------
        >>> df.pita.add_subagg('mean', level=0)
        >>> df.pita.add_subagg('mean', level=0, include_level_name=True)
        """
        return agg.add_subagg(
            self._obj,
            aggfunc,
            axis = axis,
            level = level,
            label = label,
            include_level_name = include_level_name,
            ignore_keys = ignore_keys,
            skip_single_rows = skip_single_rows,
            _fill = _fill,
        )

    #region totals
    def add_totals(
        self,
        axis: Axis = 2,
        label: str|None = None,
        ignore_keys: str|list[str]|None = None,
        _fill: str = '',
    ) -> pd.DataFrame:
        """
        Add totals to df.

        Parameters
        ----------
        axis (int | Literal["index", "columns", "both"]):
            Axis to sum. If axis == 2 then add totals to both rows and columns. Default 2.
        label (str|None):
            Label for the totals row/column. Default 'Totals'.
        ignore_keys (str|list[str]|None):
            Keys of rows to ignore when aggregating. Default 'Subtotals'

        Returns
        -------
        pd.DataFrame:
            Table with total rows/columns added.

        Examples
        --------
        >>> df.pita.add_totals()  # adds to both rows and columns
        >>> df.pita.add_totals(axis=0)  # row totals only
        >>> df.pita.add_totals(axis=1, label='Sum')  # column totals with custom label
        """
        return totals.add_totals( # type: ignore
            self._obj,
            axis = axis,
            label = label,
            ignore_keys = ignore_keys,
            _fill = _fill,
        )

    def add_subtotals(
        self,
        axis: Axis = 2,
        level: int|str|list[int|str] = 0,
        label: str|None = None,
        include_level_name: bool = False,
        ignore_keys: str|list[str]|None = None,
        skip_single_rows: bool = True,
        _fill: str = '',
    ) -> pd.DataFrame:
        """
        Add subtotals to df.

        Parameters
        ----------
        axis (int | Literal["index", "columns", "both"]):
            Axis to sum. If axis == 2 then add totals to both rows and columns. Default 2.
        levels (int|str|list[int|str]):
            Levels to sum with func. Default 0.
        label (str|None):
            Label for the subtotals row/column. Default 'Subtotals'.
        include_level_name (bool):
            Whether to add level name to subtotal label.
        ignore_keys (str|list[str]|None):
            Keys of rows to ignore when aggregating. Default 'Totals'
        skip_single_rows (bool):
            Whether to skip single rows when aggregating. Default True.

        Returns
        -------
        pd.DataFrame:
            Table with total rows/columns added.

        Examples
        --------
        >>> df.pita.add_subtotals(level=0)  # subtotals by outermost index level
        >>> df.pita.add_subtotals(level=[0, 1])  # subtotals at multiple levels
        >>> df.pita.add_subtotals(level=0, include_level_name=True)
        """
        return totals.add_subtotals( # type: ignore
            self._obj,
            axis = axis,
            level = level,
            label = label,
            include_level_name = include_level_name,
            ignore_keys = ignore_keys,
            skip_single_rows = skip_single_rows,
            _fill = _fill,
        )

    def sort_totals(
        self,
        axis: Axis = 0,
        level: Level|list[Level]|None = None,
        labels: list[str]|None = None,
        totals_last: bool = True,
        sort_remaining: bool = True,
    ) -> pd.DataFrame:
        """
        Sort index/columns to position totals and subtotals at start or end within groups.

        Convenience function that sorts common aggregate labels (totals, subtotals) to
        their appropriate positions, while leaving other items in their existing order.
        Uses default labels from flatbread configuration unless custom labels are provided.

        Parameters
        ----------
        axis : Axis, default 0
            Axis to sort along:
            - 0 or 'index': sort the index (rows)
            - 1 or 'columns': sort the columns
        level : Level | list[Level] | None, default None
            Index level(s) to sort. Can be level number(s), level name(s), or None for all levels.
        labels : list[str] | None, default None
            Custom labels to treat as totals/subtotals. If None, uses default labels from
            flatbread configuration ('Totals', 'Subtotals').
        totals_last : bool, default True
            Whether to place totals/subtotals at the end (True) or beginning (False) of each group.
        sort_remaining : bool, default True
            Whether to sort non-target levels alphabetically.

        Returns
        -------
        pd.DataFrame
            DataFrame with totals/subtotals repositioned according to the specified parameters.
        """
        return axes.sort_totals( # type: ignore
            self._obj,
            axis = axis,
            level = level,
            labels = labels,
            totals_last = totals_last,
            sort_remaining = sort_remaining,
        )

    def drop_totals(
        self
    ):
        return totals.drop_totals(self._obj)

    #region percentages
    def as_percentages(
        self,
        axis: Axis = 2,
        label_totals: str | None = None,
        ignore_keys: str | list[str] | None = None,
        ndigits: int | None = None,
        base: int = 1,
        apportioned_rounding: bool | None = None,
    ) -> pd.DataFrame:
        """
        Transform data to percentages based on specified axis.

        Parameters
        ----------
        axis (int | Literal["index", "columns", "both"]):
            The axis along which percentages are calculated. Percentages are based on:
            - when axis is 2 then grand total
            - when axis is 1 then column totals
            - when axis is 0 then row totals
            Default is 2.
        label_totals (str|None):
            Label of the totals column/row. If no label is supplied then totals will be assumed to be either the last row, last column or last row/column field. Default is None.
        ignore_keys (str|list[str]|None):
            Keys of rows/columns to ignore when calculating percentages.
        ndigits (int):
            Number of decimal places to round the percentages. Default is -1 (no rounding).
        base (int):
            The whole quantity against which to calculate the fraction.

        Returns
        -------
        pd.DataFrame:
            DataFrame with data transformed to percentages.
        """
        return pct.as_percentages(
            self._obj,
            axis = axis,
            label_totals = label_totals,
            ignore_keys = ignore_keys,
            ndigits = ndigits,
            base = base,
            apportioned_rounding = apportioned_rounding,
        )

    def as_pct(self, *args, **kwargs) -> pd.DataFrame:
        """Alias for :meth:`as_percentages`."""
        return self.as_percentages(*args, **kwargs)

    def add_percentages(
        self,
        axis: Axis = 2,
        label_n: str | None = None,
        label_pct: str | None = None,
        label_totals: str | None = None,
        ignore_keys: str | list[str] | None = None,
        ndigits: int | None = None,
        base: int = 1,
        apportioned_rounding: bool | None = None,
        interleaf: bool = False,
    ) -> pd.DataFrame:
        """
        Add percentage columns to a DataFrame based on specified axis.

        Parameters
        ----------
        axis (int | Literal["index", "columns", "both"]):
            The axis along which percentages are calculated. Percentages are based on:
            - when axis is 2 then grand total
            - when axis is 1 then row totals
            - when axis is 0 then column totals
            Default is 2.
        label_n (str):
            Label for the original count columns. Default is 'n'.
        label_pct (str):
            Label for the percentage columns. Default is 'pct'.
        label_totals (str|None):
            Label of the totals column/row. If no label is supplied then totals will be assumed to be either the last row, last column or last row/column field. Default is None.
        ignore_keys (str|list[str]|None):
            Keys of rows/columns to ignore when calculating percentages.
        ndigits (int):
            Number of decimal places to round the percentages. Default is -1 (no rounding).
        base (int):
            The whole quantity against which to calculate the fraction.
        interleaf (bool):
            If `interleaf` is True then percentages columns will be placed next to count columns. If set to False the percentages columns will have their own separate block in the table. Default is False.

        Returns
        -------
        pd.DataFrame:
            DataFrame with additional columns for percentages.

        Examples
        --------
        >>> df.pita.add_totals().pita.add_percentages()  # percentages of grand total
        >>> df.pita.add_totals().pita.add_percentages(axis=0)  # column percentages
        >>> df.pita.add_totals().pita.add_percentages(ndigits=1, base=100)
        >>> df.pita.add_totals().pita.add_percentages(interleaf=True)
        """
        return pct.add_percentages(
            self._obj,
            axis = axis,
            label_n = label_n,
            label_pct = label_pct,
            label_totals = label_totals,
            ignore_keys = ignore_keys,
            ndigits = ndigits,
            base = base,
            apportioned_rounding = apportioned_rounding,
            interleaf = interleaf,
        )

    def add_pct(self, *args, **kwargs) -> pd.DataFrame:
        """Alias for :meth:`add_percentages`."""
        return self.add_percentages(*args, **kwargs)

    # region diffs
    def as_differences(
        self,
        axis: Axis = 0,
        periods: int = 1,
        method: diffs.DiffMethods = 'diff',
    ) -> pd.DataFrame:
        """
        Transform data to differences based on specified axis.

        Parameters
        ----------
        periods : int
            Number of periods to shift.
        method : {'diff', 'pct_change'}
            Differencing method to apply.
        axis : {0, 1, 'index', 'columns'}
            Axis along which to compute diffs. 0 for rows, 1 for columns.
        label_diff : str
            Label for the difference data.

        Returns
        -------
        pd.DataFrame
            Differenced data with consumed periods removed. Fewer rows
            (axis=0) or columns (axis=1) than the input.
        """
        return diffs.as_differences(
            self._obj,
            axis = axis,
            periods = periods,
            method = method,
        )

    def as_diffs(self,  *args, **kwargs) -> pd.DataFrame:
        """Alias for :meth:`as_differences`."""
        return self.as_differences(*args, **kwargs)

    def add_differences(
        self,
        axis: Axis = 0,
        periods: int = 1,
        label_n: str = 'n',
        label_diff: str = 'diff',
        ignore_keys: str | list[str] | None = None,
        interleaf: bool = False,
    ) -> pd.DataFrame:
        """
        Add differences alongside original DataFrame data.

        Parameters
        ----------
        axis : {0, 1, 'index', 'columns'}
            Axis along which to compute diffs.
        periods : int
            Number of periods to shift.
        label_n : str
            Label for the original data panel.
        label_diff : str
            Label for the difference panel.
        interleaf : bool
            If True, interleave diff columns with their corresponding data
            columns instead of appending as a separate panel.
        ignore_keys : str or list[str] or None
            Additional keys to exclude from diff computation. Keys from
            prior flatbread operations are excluded automatically.

        Returns
        -------
        pd.DataFrame
            Combined data with differences added. Adds one level to the
            column index to distinguish data from diffs.

        Examples
        --------
        >>> df.pita.add_differences()
        >>> df.pita.add_differences(axis=1, periods=2)
        >>> df.pita.add_differences(interleaf=True)
        """
        return diffs.add_differences(
            self._obj,
            axis = axis,
            periods = periods,
            label_n = label_n,
            label_diff = label_diff,
            ignore_keys = ignore_keys,
            interleaf = interleaf,
        )

    def add_diffs(self, *args, **kwargs):
        """Alias for :meth:`add_differences`."""
        return self.add_differences(*args, **kwargs)

    # region pct_change
    def add_pct_change(
        self,
        axis: Axis = 0,
        *,
        label_n: str | None = None,
        label_pct_change: str | None = None,
        ignore_keys: str | list[str] | None = None,
        periods: int = 1,
        interleaf: bool = False,
    ) -> pd.DataFrame:
        """
        Add percentage change panel alongside original data.

        Parameters
        ----------
        axis : Axis
            Axis along which to compute pct_change. Default 0.
        label_n : str or None
            Label for the original data panel.
        label_pct_change : str or None
            Label for the pct_change panel.
        ignore_keys : str or list[str] or None
            Keys to exclude from computation.
        periods : int
            Number of periods to shift.
        interleaf : bool
            If True, interleave pct_change columns with data columns.

        Returns
        -------
        pd.DataFrame
            DataFrame with pct_change panel appended.

        Examples
        --------
        >>> df.pita.add_pct_change()
        >>> df.pita.add_pct_change(axis=1, periods=2)
        """
        return diffs.add_pct_change(
            self._obj,
            axis = axis,
            label_n = label_n,
            label_pct_change = label_pct_change,
            ignore_keys = ignore_keys,
            periods = periods,
            interleaf = interleaf,
        )

    # region io
    def export_excel(
        self,
        filepath: str | Path,
        title: str | None = None,
        number_formats: dict | None = None,
        border_specs: dict | None = None,
        index_number_formats: list | dict | None = None,
        **kwargs
    ) -> None:
        """
        Export DataFrame to Excel with automatic formatting based on flatbread configuration.

        Parameters
        ----------
        filepath : str | Path
            Path to save the Excel file
        title : str, optional
            Title for the worksheet
        number_formats : dict, optional
            Custom number formats per row/column pattern: format names from
            the config or Excel number format strings (overrides
            auto-detected ones)
        border_specs : dict, optional
            Custom border specifications, added to the margin borders
        index_number_formats : list or dict, optional
            Number formats per index level, by level name or position:
            format names from the config or Excel number format strings
            (overrides auto-detected ones)
        **kwargs
            Additional arguments passed to flatbreadxl's
            ``WorksheetManager.add_table``, such as ``group_levels``, or
            ``na_rep`` (the value written for missing values; defaults to
            ``na_rep`` in the config, or an empty cell)

        Notes
        -----
        Named formats set earlier in the same chain with ``.format``,
        ``.format_columns``, ``.format_index`` and ``.format_index_levels``
        are exported too, below
        ``number_formats`` and ``index_number_formats``. Formats set as an
        options dict apply to the HTML display only.
        """
        from flatbread.output.excel import export_excel
        explicit_columns, explicit_index = self._table_spec_builder.get_excel_formats()
        return export_excel(
            self._obj,
            filepath,
            title=title,
            number_formats=number_formats,
            border_specs=border_specs,
            index_number_formats=index_number_formats,
            explicit_number_formats=explicit_columns,
            explicit_index_formats=explicit_index,
            **kwargs
        )

    # region tooling
    def add_level(
        self,
        value: Any,
        level: int = 0,
        level_name: Any = None,
        axis: int = 0,
    ):
        """
        Add a level containing the specified value to a DataFrame axis.

        Parameters
        ----------
        value (Any):
            Value to fill the new level with.
        level (int, optional):
            Position to insert the new level. Defaults to 0 (start).
        level_name (Any, optional):
            Name for the new level. Defaults to None.
        axis (Axis):
            Axis to modify (0 for index, 1 for columns). Defaults to 0.

        Returns
        -------
        pd.DataFrame:
            DataFrame with the new level added to the specified axis.
        """
        return axes.add_level(
            self._obj,
            value = value,
            level = level,
            level_name = level_name,
            axis = axis,
        )

    def merge_levels(
        self,
        level_a: Level,
        level_b: Level,
        axis: Axis = 0,
    ) -> pd.DataFrame:
        """
        Merge two levels of a MultiIndex into one.

        For each position, if one level's value is duplicated while the other's
        is unique, the unique value is kept. If both are unique (conflict),
        the value from ``level_a`` takes priority.

        Parameters
        ----------
        level_a : Level
            First level (priority on conflict).
        level_b : Level
            Second level.
        axis : Axis, default 0
            Axis to modify (0 for index, 1 for columns).

        Returns
        -------
        pd.DataFrame
            DataFrame with the two levels merged into one.
        """
        return axes.merge_levels(self._obj, level_a, level_b, axis=axis)

    # region interleave
    def interleave(self) -> pd.DataFrame:
        """
        Interleave panel columns with data columns.

        Returns
        -------
        pd.DataFrame
            DataFrame with interleaved columns.

        Raises
        ------
        ValueError
            If no panels exist, symmetric and asymmetric panels are
            mixed, or DataFrame is already interleaved.
        """
        return interleave(self._obj)
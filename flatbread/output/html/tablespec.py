import decimal
import json
from typing import Any

import pandas as pd

import flatbread.output.formats as formats
from flatbread.levels import level_values
from flatbread.output.formats import ColumnFormat, FormatResolver, FormatSpec, IndexFormatSpec


class TableSpecBuilder:
    """Converts pandas objects to data-viewer specifications"""

    def __init__(self, data: pd.DataFrame | pd.Series):
        self._data = data.to_frame() if isinstance(data, pd.Series) else data
        self._format_options: dict[Any, dict[str, Any] | None] = {}
        # per index level position, set through set_index_format
        self._index_format_options: dict[int, dict[str, Any] | None] = {}
        # the specs behind the options, for the Excel formats of named formats
        self._format_specs: dict[Any, ColumnFormat | None] = {}
        self._index_format_specs: dict[int, ColumnFormat | None] = {}
        self._format_resolver = FormatResolver(self._data)

    def build_spec(self) -> dict:
        column_formats, index_formats = formats.resolve_html_formats(
            self._data,
            self._format_options,
            explicit_index=self._index_format_options,
        )
        return {
            "values": self._prepare_values(),
            "columns": {
                "values": self._prepare_columns(),
                "names": list(self._data.columns.names),
                "dtypes": self._prepare_column_dtypes(),
                "formatOptions": column_formats,
            },
            "index": {
                "values": self._prepare_index(),
                "names": list(self._data.index.names),
                "dtypes": self._prepare_index_dtypes(),
                "formatOptions": index_formats,
            },
        }

    def get_spec_as_json(self) -> str:
        spec = self.build_spec()
        as_json = self._serialize_to_json(spec)
        return as_json

    def _prepare_values(self) -> list[list]:
        """Convert DataFrame values to nested list format"""
        values = [
            [None if pd.isna(i) else i for i in row]
            for row in self._data.astype(object).values.tolist()
        ]
        return values

    def _prepare_columns(self) -> list:
        """Prepare column labels"""
        return list(self._data.columns)

    def _prepare_index(self) -> list:
        """Prepare index labels"""
        return list(self._data.index)

    def _prepare_column_dtypes(self) -> list[str]:
        mappings = self._format_resolver.dtype_mappings
        return [
            formats.simple_dtype(dtype, mappings) or "str"
            for dtype in self._data.dtypes
        ]

    def _prepare_index_dtypes(self) -> list[str | None]:
        """Convert index level dtypes to simplified type names."""
        index = self._data.index
        mappings = self._format_resolver.dtype_mappings
        return [
            formats.simple_dtype(level_values(index, position).dtype, mappings)
            for position in range(index.nlevels)
        ]

    def set_format(self, key: Any, format_spec: ColumnFormat) -> None:
        """Set format options for a column.

        Parameters
        ----------
        key : Any
            Exact column label: for MultiIndex columns, a full tuple.
        format_spec : str | dict
            Either a format name (e.g. 'currency_eur') or format options dict.

        Raises
        ------
        KeyError
            If key is not a column label.
        ValueError
            If a named format is not compatible with the column's dtype.
        """
        self._format_options[key] = formats.expand_format(self._data, key, format_spec)
        self._format_specs[key] = format_spec

    def set_index_format(self, level: Any, format_spec: ColumnFormat | None) -> None:
        """Set format options for an index level, by position or name.

        Parameters
        ----------
        level : Any
            Level name or position; reaches levels without a name.
        format_spec : str | dict | None
            Either a format name (e.g. 'currency_eur') or format options dict.

        Raises
        ------
        KeyError, IndexError, ValueError
            See ``flatbread.output.formats.expand_index_format``.
        """
        position, options = formats.expand_index_format(self._data, level, format_spec)
        self._index_format_options[position] = options
        self._index_format_specs[position] = format_spec

    def set_index_formats(self, formats_spec: IndexFormatSpec) -> None:
        """Set formats for several index levels, by position or name.

        Parameters
        ----------
        formats_spec : str, list, dict or callable
            See ``flatbread.output.formats.match_index_formats``.

        Raises
        ------
        KeyError, IndexError, ValueError
            See ``flatbread.output.formats.expand_index_formats``.
        """
        # call a callable once, so the specs and options come from the same result
        if callable(formats_spec):
            formats_spec = formats_spec(self._data)
        # expand all before storing any: an invalid spec leaves nothing set
        options = formats.expand_index_formats(self._data, formats_spec)
        specs = formats.match_index_formats(self._data, formats_spec)
        self._index_format_options.update(options)
        self._index_format_specs.update(specs)

    def set_formats(self, formats_spec: FormatSpec) -> None:
        """Set formats for several columns.

        Parameters
        ----------
        formats_spec : str, dict, list or callable
            See ``flatbread.output.formats.match_formats``.
        """
        specs = formats.match_formats(self._data, formats_spec)
        # expand all before storing any: an invalid spec leaves nothing set
        options = {key: formats.expand_format(self._data, key, spec) for key, spec in specs.items()}
        self._format_options.update(options)
        self._format_specs.update(specs)

    def get_excel_formats(self) -> tuple[dict[Any, str], dict[int, str]]:
        """Excel number formats of the named formats set on this builder.

        Formats set as an options dict have no Excel equivalent and are
        left out, as are named formats without an ``excel_format``.

        Returns
        -------
        tuple[dict, dict]
            Excel number format per column label, and per index level
            position.
        """
        def excel_format(spec):
            if not isinstance(spec, str):
                return None
            return self._format_resolver.formats.get(spec, {}).get("excel_format")

        columns: dict[Any, str] = {}
        index: dict[int, str] = {}
        for key, spec in self._format_specs.items():
            if (number_format := excel_format(spec)) is not None:
                columns[key] = number_format
        for position, spec in self._index_format_specs.items():
            if (number_format := excel_format(spec)) is not None:
                index[position] = number_format
        return columns, index

    def _serialize_to_json(self, data: dict) -> str:
        """Safely serialize data to JSON for JS consumption"""
        return json.dumps(data, separators=(",", ":"), default=self._json_serialize)

    @staticmethod
    def _json_serialize(obj):
        """Handle special types for JSON serialization"""
        if isinstance(obj, pd.Timestamp):
            timestamp = obj.isoformat()
            if timestamp.endswith("T00:00:00"):
                return timestamp[:-9]
            return timestamp
        if isinstance(obj, decimal.Decimal):
            return float(obj)
        if isinstance(obj, (pd.Index, pd.arrays.IntervalArray)):
            return list(obj)
        if pd.isna(obj):
            return None
        if isinstance(obj, pd._libs.interval.Interval):
            return str(obj)
        if hasattr(obj, "dtype"):
            return obj.item()
        return str(obj)

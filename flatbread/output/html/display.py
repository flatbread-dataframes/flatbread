"""Display mixin and configuration for rendering pandas objects via the flatbread-table web component."""

import uuid
from dataclasses import MISSING, dataclass, field, fields
from typing import Any, Self

from jinja2 import Environment, PackageLoader

import flatbread.transforms.chaining as chaining
from flatbread import DEFAULTS
from flatbread.output.html.constants import FLATBREAD_TABLE_REPO, FLATBREAD_TABLE_VERSION
from flatbread.output.html.tablespec import FormatSpec, IndexFormatSpec, TableSpecBuilder


# region config
@dataclass
class DisplayConfig:
    # Data handling
    locale: str | None = None
    na_rep: str = "-"
    margin_labels: set[str] = field(default_factory=set)

    # Layout control
    collapse_columns: bool | None = None
    max_rows: int = 30
    max_columns: int = 30
    trim_size: int = 5
    separator: str = "..."
    no_wrap: bool = False
    column_border_levels: int | None = None
    section_levels: int | None = None

    # Border controls
    hide_group_borders: bool = False
    hide_row_borders: bool = False
    hide_thead_border: bool = False
    hide_index_border: bool = False

    # Visual effects
    show_hover: bool = False

    @classmethod
    def from_defaults(
        cls,
        defaults: dict[str, Any],
        data_attrs: dict | None = None,
    ) -> "DisplayConfig":
        """Create config instance from defaults dict"""
        if not defaults:
            return cls()

        # Extract standard config fields from defaults
        standard_fields = {
            field.name: defaults.get(field.name, field.default)
            for field in fields(cls)
            if field.name != "margin_labels"
        }

        # Handle computed fields with custom logic
        computed_fields = {
            "margin_labels": cls._extract_margin_labels(defaults, data_attrs)
        }

        return cls(**(standard_fields | computed_fields))

    @classmethod
    def _extract_margin_labels(
        cls, defaults: dict[str, Any], data_attrs: dict | None
    ) -> set[str]:
        transforms = defaults.get('transforms', {})
        config_labels = set()
        for key in ('totals', 'subtotals'):
            label = transforms.get(key, {}).get('label')
            if label:
                config_labels.add(label)
        tracked_labels = chaining.resolve_margin_labels(data_attrs)
        return config_labels | tracked_labels

    def update(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise AttributeError(f"DisplayConfig has no field '{key}'")


# region manager
class TemplateManager:
    """Manages rendering templates"""

    def __init__(self):
        self._env = Environment(loader=PackageLoader("flatbread", "output/html"))

    def render(self, spec: str, config: DisplayConfig) -> str:
        template = self._env.get_template("templates/template.jinja.html")
        html = template.render(
            data = spec,
            config = config,
            id = f"id-{uuid.uuid4()}",
            table_repo = FLATBREAD_TABLE_REPO,
            table_version = FLATBREAD_TABLE_VERSION,
        )
        return html


# region display
class PitaDisplayMixin:
    """Mixin for displaying pandas objects using data-viewer"""

    @property
    def _config(self) -> DisplayConfig:
        if not hasattr(self, "_display_config"):
            self._display_config = DisplayConfig.from_defaults(
                DEFAULTS, self._obj.attrs if hasattr(self._obj, "attrs") else None
            )
        return self._display_config

    @property
    def _table_spec_builder(self) -> TableSpecBuilder:
        """Lazy initialization of spec builder"""
        if not hasattr(self, "_spec_builder"):
            self._spec_builder = TableSpecBuilder(self._obj)
        return self._spec_builder

    @property
    def _template_manager(self) -> TemplateManager:
        """Lazy initialization of template manager"""
        if not hasattr(self, "_template_mgr"):
            self._template_mgr = TemplateManager()
        return self._template_mgr

    def configure_display(self, **kwargs) -> Self:
        """Configure display options for the flatbread-table web component.

        Parameters
        ----------
        locale : str | None
            Locale string for number and date formatting (e.g. 'en-US', 'nl-NL').
        na_rep : str
            String to display for null values. Default '-'.
        margin_labels : set[str]
            Labels to style as margin rows/columns.
        collapse_columns : bool | None
            Collapse column headers into the index header row.
        max_rows : int
            Maximum rows before truncating. Default 30.
        max_columns : int
            Maximum columns before truncating. Default 30.
        trim_size : int
            Number of head/tail rows to show when truncated. Default 5.
        separator : str
            String shown in separator cells. Default '...'.
        no_wrap : bool
            Prevent text wrapping in cells.
        column_border_levels : int | None
            Number of column group levels that get borders.
        section_levels : int | None
            Number of index levels to convert into section headers.
        hide_group_borders : bool
            Hide vertical borders between column groups.
        hide_row_borders : bool
            Hide horizontal borders between rows.
        hide_thead_border : bool
            Hide border below the header.
        hide_index_border : bool
            Hide border between index and data columns.
        show_hover : bool
            Enable row hover highlighting.

        Returns
        -------
        Self
            Returns self for method chaining.

        Examples
        --------
        >>> df.pita.configure_display(locale='en-US', show_hover=True)
        >>> df.pita.configure_display(section_levels=1, hide_row_borders=True)
        """
        self._config.update(**kwargs)
        return self

    def set_locale(self, locale: str) -> "PitaDisplayMixin":
        """Set the locale for number/date formatting"""
        self._config.locale = locale
        return self

    def set_na_rep(self, na_rep: str) -> "PitaDisplayMixin":
        """Set null value representation"""
        self._config.na_rep = na_rep
        return self

    def set_max_rows(self, max_rows: int) -> "PitaDisplayMixin":
        """Set maximum rows before truncating"""
        self._config.max_rows = max_rows
        return self

    def set_max_columns(self, max_columns: int) -> "PitaDisplayMixin":
        """Set maximum columns before truncating"""
        self._config.max_columns = max_columns
        return self

    def set_trim_size(self, n: int) -> "PitaDisplayMixin":
        """Set number of items to show when truncated"""
        self._config.trim_size = n
        return self

    def set_separator(self, sep: str) -> "PitaDisplayMixin":
        """Set truncation indicator"""
        self._config.separator = sep
        return self

    def hide_borders(self, hide: bool = True) -> "PitaDisplayMixin":
        """Hide all borders"""
        self._config.hide_group_borders = hide
        self._config.hide_row_borders = hide
        self._config.hide_thead_border = hide
        self._config.hide_index_border = hide
        return self

    def show_group_borders(self, show: bool = True) -> "PitaDisplayMixin":
        """Show/hide vertical column borders"""
        self._config.hide_group_borders = not show
        return self

    def show_row_borders(self, show: bool = True) -> "PitaDisplayMixin":
        """Show/hide horizontal row borders"""
        self._config.hide_row_borders = not show
        return self

    def show_header_border(self, show: bool = True) -> "PitaDisplayMixin":
        """Show/hide header bottom border"""
        self._config.hide_thead_border = not show
        return self

    def show_index_border(self, show: bool = True) -> "PitaDisplayMixin":
        """Show/hide index right border"""
        self._config.hide_index_border = not show
        return self

    def show_hover(self, show: bool = True) -> "PitaDisplayMixin":
        """Enable row hover effect"""
        self._config.show_hover = show
        return self

    def collapse_columns(self, collapse: bool = True) -> "PitaDisplayMixin":
        """Collapse column headers"""
        self._config.collapse_columns = collapse
        return self

    def set_section_levels(self, levels: int) -> "PitaDisplayMixin":
        """Set index levels to show as sections"""
        self._config.section_levels = levels
        return self

    def set_margin_labels(self, *labels: str) -> "PitaDisplayMixin":
        """
        Replace all margin labels.

        Discards auto-detected labels from config and flatbread
        operations. To add labels without discarding, use
        ``add_margin_labels``.

        Parameters
        ----------
        *labels : str
            Labels to use as the complete set of margin labels.

        Returns
        -------
        Self
            Returns self for method chaining.
        """
        self._config.margin_labels = set(labels)
        return self

    def add_margin_labels(self, *labels: str) -> "PitaDisplayMixin":
        """
        Add labels to be treated as margins.

        Adds to the existing set of margin labels (auto-detected from
        config and flatbread operations). To replace all margin labels,
        use ``set_margin_labels`` or pass ``margin_labels`` to
        ``configure_display``.

        Parameters
        ----------
        *labels : str
            One or more labels to add.

        Returns
        -------
        Self
            Returns self for method chaining.
        """
        self._config.margin_labels.update(labels)
        return self

    def set_no_wrap(self, no_wrap: bool = True) -> "PitaDisplayMixin":
        """Enable/disable text wrapping in cells"""
        self._config.no_wrap = no_wrap
        return self

    def set_column_border_levels(self, levels: int) -> "PitaDisplayMixin":
        """Set number of column group levels that get borders"""
        self._config.column_border_levels = levels
        return self

    def format(
        self,
        key: str,
        format_spec: str | dict[str, Any],
    ) -> "PitaDisplayMixin":
        """Set format options for a column.

        Index levels are formatted with ``format_index`` and
        ``format_index_levels``.

        Parameters
        ----------
        key : str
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
        self._table_spec_builder.set_format(key, format_spec)
        return self

    def format_index(
        self,
        format_spec: str | dict[str, Any] | None,
        level: Any = 0,
    ) -> "PitaDisplayMixin":
        """Set format options for an index level, by position or name.

        Reaches levels without a name, and levels that share a name (by
        position).

        Parameters
        ----------
        format_spec : str | dict | None
            Either a format name (e.g. 'plain_int') or format options dict.
            None falls back to the panel metadata and smart labels.
        level : Any, default 0
            Level name or position. A name is looked up first, as in pandas.

        Examples
        --------
        >>> df.pita.format_index("plain_int")
        >>> df.pita.format_index({"style": "percent"}, level=1)
        """
        self._table_spec_builder.set_index_format(level, format_spec)
        return self

    def format_index_levels(self, formats: IndexFormatSpec) -> "PitaDisplayMixin":
        """Set format options for several index levels at once.

        Parameters
        ----------
        formats : str, list, dict or callable
            - str: a format name for all levels
            - list: a format spec per level, in level order
            - dict: level names or positions to format specs; a name is
              looked up first, as in pandas. No pattern matching.
            - callable: takes the DataFrame, returns a list or dict

            A format spec is a format name, an options dict, or None (falls
            back to the panel metadata and smart labels).

        Raises
        ------
        KeyError, IndexError, ValueError
            On an unknown level, a list of the wrong length, or a format
            that does not fit the level's dtype.

        Examples
        --------
        >>> df.pita.format_index_levels({"year": "plain_int", 1: "percentage"})
        >>> df.pita.format_index_levels(["plain_int", None])
        """
        self._table_spec_builder.set_index_formats(formats)
        return self

    def format_columns(self, formats: FormatSpec) -> "PitaDisplayMixin":
        """Set format options for several columns at once.

        Parameters
        ----------
        formats : str, dict, list or callable
            - str: a format name for all columns
            - dict: column labels or patterns to format specs (see
              ``flatbread.output.formats.is_pattern_match``)
            - list: a format spec per column, in column order
            - callable: takes the DataFrame, returns a dict or list

        Raises
        ------
        ValueError
            On a list of the wrong length, a pattern that matches no column
            but does match an index level name, or a format that does not
            fit a column's dtype.

        Examples
        --------
        >>> df.pita.format_columns({"budget": "currency_eur", "pct": "percentage"})
        """
        self._table_spec_builder.set_formats(formats)
        return self

    def get_formats(self, dtype: str | None = None) -> dict[str, dict]:
        """
        Get the named formats from the config, and their HTML options.

        Parameters
        ----------
        dtype : str, optional
            Simplified dtype, e.g. "int", "float" or "datetime". Only
            formats that list it in their ``dtypes``, or list no dtypes,
            are returned.

        Returns
        -------
        dict[str, dict]
            ``html_options`` per format name.
        """
        resolver = self._table_spec_builder._format_resolver
        return {
            name: config.get("html_options", {})
            for name, config in resolver.formats.items()
            if dtype is None or dtype in config.get("dtypes", [dtype])
        }

    def _repr_html_(self) -> str:
        """Generate HTML representation for Jupyter display"""
        spec = self._table_spec_builder.get_spec_as_json()
        return self._template_manager.render(spec, self._config)

    def data_spec(self) -> dict:
        """Get the raw table specification as a dictionary.

        Returns
        -------
        dict
            Dictionary containing:
            - values: 2D array of cell values
            - columns: dict with values, names, dtypes, formatOptions
            - index: dict with values, names, dtypes, formatOptions
        """
        return self._table_spec_builder.build_spec()

    def get_json(self) -> str:
        """
        Get the table specification as a JSON string.

        Returns
        -------
        str
            JSON string containing the complete table specification.
            The JSON is serialized using the same custom serialization logic
            used for display, handling pandas-specific types like Timestamps
            and Intervals.
        """
        return self._table_spec_builder.get_spec_as_json()

    get_table_spec_json = get_json
    get_table_spec = data_spec

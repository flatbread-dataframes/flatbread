# Formatting

Flatbread automatically formats values for display and export based on
the type of data in each column. Percentage columns get percentage
formatting, difference columns show a sign — this works out of the box
when you use flatbread's transforms. You can also define your own
formats and apply formats manually.

## How format resolution works

When rendering a table (HTML or Excel), flatbread resolves the format
for each column through three steps, stopping at the first match:

1. **Explicit format** — set manually via `.format()` and
   `.format_columns()` for columns, or `.format_index()` and
   `.format_index_levels()` for index levels (highest priority)
2. **Panel metadata** — if the column belongs to a panel created by
   `add_percentages`, `add_differences`, or `add_pct_change`,
   flatbread maps the panel type to a format automatically
3. **Smart label detection** — column names are checked against the
   `smart_labels` patterns of the formats in the `formats` section

In practice, step 2 handles most cases. If you use `add_percentages`,
the resulting percentage columns are formatted as percentages without
any manual intervention. Step 3 catches columns that happen to contain
keywords like `pct` or `diff` in their name even without panel metadata.

## Named formats

The `formats` section in the [configuration](configuration.md) defines
named formats. Each entry has an `html_options` dict (passed to
`Intl.NumberFormat` in the browser) and an `excel_format` string, and
optionally:

- `dtypes`: the column types the format can be applied to by name. If
  you apply `currency_eur` to a string column, flatbread raises a
  `ValueError`. Without `dtypes`, a format applies to any column.
- `smart_labels`: patterns for automatic detection (step 3 above).

```json
{
    "formats": {
        "percentage": {
            "dtypes": ["float", "int"],
            "smart_labels": ["pct", "%"],
            "html_options": {
                "style": "percent",
                "minimumFractionDigits": 0,
                "maximumFractionDigits": 1
            },
            "excel_format": "0.0%"
        },
        "currency_eur": {
            "dtypes": ["float", "int"],
            "html_options": {
                "style": "currency",
                "currency": "EUR"
            },
            "excel_format": "#,##0.00 €"
        }
    }
}
```

Flatbread ships with these formats:

| name | for |
|---|---|
| `percentage` | percentages; also used for `add_percentages` panels |
| `signed_integer` | differences; also used for `add_differences` panels |
| `signed_percentage` | relative changes; also used for `add_pct_change` panels |
| `currency_eur`, `currency_usd` | amounts in euros or dollars |
| `plain_int` | years, IDs and codes: no thousands separator, no decimals |
| `decimal_1`, `decimal_2` | a fixed number of decimals |
| `scientific` | scientific notation |
| `compact` | 1.2K, 3.4M; in Excel positives only, with K and M suffixes |

`percentage`, `signed_integer` and `signed_percentage` match
flatbread's own panel labels. You can override any format, or add your
own, in `~/.flatbread.json` or a project-level `.flatbread.json`:

```json
{
    "formats": {
        "currency_gbp": {
            "dtypes": ["float", "int"],
            "html_options": {
                "style": "currency",
                "currency": "GBP"
            },
            "excel_format": "£#,##0.00"
        }
    }
}
```

## Applying formats

Formats are set on the accessor, so they apply to the rest of the chain
they are set in: chain `.format()` with what renders or exports the
table. Since pandas 3, every `df.pita` creates a new accessor, so a
format set in a statement of its own is lost:

```python
# formatted
df.pita.format("budget", "currency_eur").export_excel("budget.xlsx")

# not formatted: the second df.pita does not know the first
df.pita.format("budget", "currency_eur")
df.pita.export_excel("budget.xlsx")
```

In a notebook, a chain that ends in `.format()` is the cell's output
and renders with its formats.

### Single column

Use `.format()` with a format name to format a single column. Here
we format a conservation funding table:

```python
--8<-- "examples/formatting/01_format_single.py"
```

<flatbread-table src="/assets/examples/formatting/01_format_single.json" hide-settings-menu></flatbread-table>

### Multiple columns

`.format_columns()` applies formats to several columns at once. Pass
a dict mapping column names (or patterns) to format specs — these can
be format names or raw `Intl.NumberFormat` options dicts:

```python
--8<-- "examples/formatting/02_format_columns.py"
```

<flatbread-table src="/assets/examples/formatting/02_format_columns.json" margin-labels="Totals" hide-settings-menu></flatbread-table>

The other input shapes for `format_columns`:

```python
# A single format applied to all columns
df.pita.format_columns("currency_eur")

# A list in column order
df.pita.format_columns(["currency_eur", "currency_eur", None])

# A callable that receives the DataFrame and returns a dict
df.pita.format_columns(lambda df: {
    col: "currency_eur" for col in df.columns if "budget" in str(col)
})
```

### Pattern matching

When passing a dict to `.format_columns()`, keys are matched against
column names using pattern matching. For string columns, a pattern
matches on equality or substring containment. For MultiIndex columns
(tuples), a pattern matches if it equals any level of the tuple or is
a tuple prefix:

```python
# Matches all columns with "budget" in any level
df.pita.format_columns({"budget": "currency_eur"})

# Matches a specific MultiIndex column
df.pita.format_columns({("Q1", "budget"): "currency_eur"})
```

Patterns only match columns. A pattern that matches no column but
does match an index level name raises a `ValueError`: format index
levels with the methods below. A string or a list in
`.format_columns()` names every column exactly, without pattern
matching.

### Index levels

`.format()` and `.format_columns()` only format columns. Index levels
are formatted by level position or name (a name is looked up first, as
in pandas), which also reaches levels without a name.
`.format_index()` formats one level:

```python
# the only level, or the first one
df.pita.format_index("plain_int")

# the second level of a MultiIndex
df.pita.format_index({"style": "percent"}, level=1)
```

`.format_index_levels()` formats several levels at once. It takes a
format name for all levels, a list with one spec per level, a dict of
level names or positions to specs, or a callable that returns a list or
dict. Dict keys are not patterns:

```python
df.pita.format_index_levels({"year": "plain_int", 1: "percentage"})
df.pita.format_index_levels(["plain_int", None])
```

## Discovering available formats

Call `get_formats()` to see all named formats and their HTML options,
optionally only those for one dtype:

```python
df.pita.get_formats()
# {
#     'percentage': {'style': 'percent', ...},
#     'signed_integer': {'signDisplay': 'always'},
#     ...
# }
df.pita.get_formats("int")
```

## Using the format resolution elsewhere

The resolution above is also available as functions in
`flatbread.output.formats`, for packages that render pandas objects
themselves (such as `flatbread-dataviewer`):

```python
from flatbread.output.formats import (
    expand_format, expand_formats, expand_index_formats, resolve_html_formats,
)

explicit = expand_formats(df, {"budget": "currency_eur"})
explicit["share"] = expand_format(df, "share", "percentage")
explicit_index = expand_index_formats(df, {"year": "plain_int"})

columns, index = resolve_html_formats(
    df, explicit, smart_labels=False, explicit_index=explicit_index
)
```

- `expand_format(data, key, spec)` turns a format name or options dict
  into options for one column, given its exact label, and raises on an
  unknown name, an unknown column or an incompatible dtype.
- `expand_formats(data, formats)` does the same for the shapes that
  `format_columns` accepts, with pattern matching, and returns options
  per matched column label.
- `expand_index_format(data, level, spec)` does the same for an index
  level by position or name, and returns the level position with the
  options.
- `expand_index_formats(data, formats)` does the same for the shapes
  that `format_index_levels` accepts, and returns options per level
  position.
- `resolve_html_formats(data, explicit, smart_labels=True, explicit_index=None)`
  returns the
  options for every column and every index level, in order, going
  through the steps in [How format resolution works](#how-format-resolution-works).
  With `smart_labels=False` the column names are not checked against
  `smart_labels`: useful for arbitrary data, where a column named
  `diffuse` would otherwise get the `signed_integer` format.
  `explicit` holds options per exact column label, and
  `explicit_index` options per index level position, as
  `expand_index_formats` returns them.

## HTML and Excel

The same format definitions drive both outputs. The `html_options` dict
is passed to `Intl.NumberFormat` in the `flatbread-table` viewer for
browser rendering. The `excel_format` string is applied as the cell
number format when exporting via `export_excel`. This means a format
defined once in your config works consistently across both display
contexts.

Formats set by name with `.format()`, `.format_columns()`,
`.format_index()` and `.format_index_levels()` are also exported when `export_excel` is called in the
same chain. Formats set as an options dict have no Excel equivalent and
apply to the HTML display only; for those, pass an Excel format string
to `export_excel` (see [Excel export](display.md#excel-export)).
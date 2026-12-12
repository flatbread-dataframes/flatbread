import importlib.util
import sys
import types
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import flatbread
from flatbread import DEFAULTS
from unittest import mock

import flatbread.output.excel.excel as excel
from flatbread.output.excel.excel import (
    _get_border_specs,
    _get_index_number_formats,
    _get_number_formats,
    _strip_timezones,
)


HAS_FLATBREADXL = importlib.util.find_spec("flatbreadxl") is not None
PLAIN_INT = DEFAULTS["formats"]["plain_int"]["excel_format"]
PERCENTAGE = DEFAULTS["formats"]["percentage"]["excel_format"]
EUR = DEFAULTS["formats"]["currency_eur"]["excel_format"]


def make_df():
    index = pd.MultiIndex.from_tuples([("x", 2024), ("y", 2025)], names=["pct", None])
    return pd.DataFrame({"a": [1, 2]}, index=index)


class TestIndexNumberFormats(unittest.TestCase):
    def test_detected_for_named_levels(self):
        self.assertEqual(_get_index_number_formats(make_df()), [PERCENTAGE, None])

    def test_format_name_by_position(self):
        formats = _get_index_number_formats(make_df(), {1: "plain_int"})
        self.assertEqual(formats, [PERCENTAGE, PLAIN_INT])

    def test_excel_string_by_name(self):
        formats = _get_index_number_formats(make_df(), {"pct": "0"})
        self.assertEqual(formats, ["0", None])

    def test_list_with_none_keeps_detected(self):
        formats = _get_index_number_formats(make_df(), [None, "0"])
        self.assertEqual(formats, [PERCENTAGE, "0"])

    def test_list_wrong_length(self):
        with self.assertRaises(ValueError):
            _get_index_number_formats(make_df(), ["0"])

    def test_explicit_below_user(self):
        formats = _get_index_number_formats(make_df(), {1: "0"}, explicit={0: "0.0", 1: "0.00"})
        self.assertEqual(formats, ["0.0", "0"])


class TestNumberFormats(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"pct_share": [0.1], "budget": [1.0]}, index=["Totals"])

    def test_detected_only_for_columns(self):
        self.assertEqual(
            _get_number_formats(self.df),
            {"rows": [], "columns": [("pct_share", PERCENTAGE)]},
        )

    def test_names_and_strings(self):
        formats = _get_number_formats(self.df, {"budget": "currency_eur", "Totals": "0"})
        self.assertEqual(formats["rows"], [("budget", EUR), ("Totals", "0")])
        self.assertEqual(formats["columns"][:2], [("budget", EUR), ("Totals", "0")])

    def test_rows_and_columns(self):
        formats = _get_number_formats(self.df, {"rows": {"Totals": "plain_int"}})
        self.assertEqual(formats["rows"], [("Totals", PLAIN_INT)])
        # detected column formats are kept when only rows are given
        self.assertEqual(formats["columns"], [("pct_share", PERCENTAGE)])

    def test_order_user_explicit_detected(self):
        formats = _get_number_formats(
            self.df, {"pct": "0"}, explicit={"pct_share": "0.00", "budget": EUR}
        )
        # flatbread-xl takes the first match
        self.assertEqual(
            formats["columns"],
            [("pct", "0"), ("pct_share", "0.00"), ("budget", EUR)],
        )

    def test_not_a_dict(self):
        with self.assertRaises(TypeError):
            _get_number_formats(self.df, "0")


class TestBorderSpecs(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"a": [1]}).pita.add_totals(axis=2)

    def test_detected(self):
        self.assertEqual(_get_border_specs(self.df), {"rows": ["Totals"], "columns": ["Totals"]})

    def test_rows_added_columns_kept(self):
        specs = _get_border_specs(self.df, {"rows": ["x", "Totals"]})
        self.assertEqual(specs, {"rows": ["Totals", "x"], "columns": ["Totals"]})

    def test_single_pattern_for_both(self):
        specs = _get_border_specs(self.df, "x")
        self.assertEqual(specs, {"rows": ["Totals", "x"], "columns": ["Totals", "x"]})

    def test_flat_dict(self):
        specs = _get_border_specs(self.df, {"x": True})
        self.assertEqual(specs["rows"], ["Totals", "x"])


class TestStripTimezones(unittest.TestCase):
    def test_flat(self):
        index = pd.DatetimeIndex(["2024-01-01 10:00"], tz="Europe/Amsterdam")
        stripped = _strip_timezones(index)
        self.assertIsNone(stripped.tz)
        self.assertEqual(stripped[0], pd.Timestamp("2024-01-01 10:00"))

    def test_multiindex_level(self):
        dates = pd.DatetimeIndex(["2024-01-01"], tz="UTC")
        index = pd.MultiIndex.from_arrays([["x"], dates], names=["g", "d"])
        stripped = _strip_timezones(index)
        self.assertIsNone(stripped.get_level_values(1).tz)
        self.assertEqual(list(stripped.names), ["g", "d"])

    def test_unchanged_is_the_same_object(self):
        index = pd.Index(["a"])
        self.assertIs(_strip_timezones(index), index)


class TestFlatbreadxlVersion(unittest.TestCase):
    def setUp(self):
        # a stand-in for flatbreadxl, so this runs whether or not it is installed
        worksheet = types.ModuleType("flatbreadxl.worksheet")
        worksheet.WorksheetManager = object
        modules = {"flatbreadxl": types.ModuleType("flatbreadxl"), "flatbreadxl.worksheet": worksheet}
        patch = mock.patch.dict(sys.modules, modules)
        patch.start()
        self.addCleanup(patch.stop)

    def version(self, version):
        return mock.patch.object(excel.importlib.metadata, "version", return_value=version)

    def test_too_old(self):
        with self.version("0.1.0"):
            with self.assertRaisesRegex(ImportError, r"flatbread-xl>=0\.2\.0, found 0\.1\.0"):
                excel._import_worksheet_manager()

    def test_new_enough(self):
        with self.version("0.2.0"):
            self.assertIs(excel._import_worksheet_manager(), object)

    def test_missing(self):
        with mock.patch.dict(sys.modules, {"flatbreadxl.worksheet": None}):
            with self.assertRaisesRegex(ImportError, "flatbread-xl is required"):
                excel._import_worksheet_manager()


@unittest.skipUnless(HAS_FLATBREADXL, "flatbreadxl is not installed")
class TestExportIndexFormats(unittest.TestCase):
    def test_unnamed_index(self):
        from openpyxl import load_workbook

        df = pd.DataFrame({"a": [1.5]}, index=[2024])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.xlsx"
            df.pita.export_excel(path, index_number_formats={0: "plain_int"})
            worksheet = load_workbook(path).active
            cells = [cell for row in worksheet.iter_rows() for cell in row if cell.value == 2024]
        self.assertEqual([cell.number_format for cell in cells], [PLAIN_INT])

    def export(self, df, **kwargs):
        from openpyxl import load_workbook
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.xlsx"
            df.pita.export_excel(path, **kwargs)
            worksheet = load_workbook(path).active
            return [[cell.value for cell in row] for row in worksheet.iter_rows()]

    def test_na_rep_from_the_config(self):
        df = pd.DataFrame({"a": [1.0, None]})
        with mock.patch.dict(DEFAULTS._runtime, {"na_rep": "-"}):
            self.assertEqual(self.export(df)[2], [1, "-"])

    def test_na_rep_argument(self):
        df = pd.DataFrame({"a": [1.0, None]})
        self.assertEqual(self.export(df, na_rep="n/a")[2], [1, "n/a"])

    def test_timezone_aware_index(self):
        index = pd.DatetimeIndex(["2024-01-01 10:00"], tz="Europe/Amsterdam")
        rows = self.export(pd.DataFrame({"a": [1]}, index=index))
        self.assertEqual(rows[1][0].hour, 10)

    def test_formats_from_the_chain(self):
        from openpyxl import load_workbook

        df = pd.DataFrame({"price": [1.5], "share": [0.25]}, index=[2024])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "out.xlsx"
            (
                df.pita
                .format("price", "currency_eur")
                .format("share", {"style": "percent"})   # options dict: HTML only
                .format_index("plain_int")
                .export_excel(path)
            )
            worksheet = load_workbook(path).active
            formats = {cell.value: cell.number_format for row in worksheet.iter_rows() for cell in row}
        self.assertEqual(formats[1.5], EUR)
        self.assertEqual(formats[0.25], "General")
        self.assertEqual(formats[2024], PLAIN_INT)


if __name__ == "__main__":
    unittest.main()

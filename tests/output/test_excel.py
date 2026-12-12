import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import flatbread
from flatbread import DEFAULTS
from flatbread.output.excel.excel import _get_index_number_formats, _get_number_formats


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

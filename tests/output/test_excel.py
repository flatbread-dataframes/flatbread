import importlib.util
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import flatbread
from flatbread import DEFAULTS
from flatbread.output.excel.excel import _get_index_number_formats


HAS_FLATBREADXL = importlib.util.find_spec("flatbreadxl") is not None
PLAIN_INT = DEFAULTS["formats"]["plain_int"]["excel_format"]
PERCENTAGE = DEFAULTS["formats"]["percentage"]["excel_format"]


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


if __name__ == "__main__":
    unittest.main()

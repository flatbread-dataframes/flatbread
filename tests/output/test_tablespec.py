import unittest

import pandas as pd

import flatbread
from flatbread import DEFAULTS


PLAIN_INT = DEFAULTS["format_presets"]["plain_int"]["html_options"]


class TestFormatIndex(unittest.TestCase):
    def test_unnamed_index(self):
        df = pd.DataFrame({"a": [1]}, index=[2024])
        spec = df.pita.format_index("plain_int").data_spec()
        self.assertEqual(spec["index"]["formatOptions"], [PLAIN_INT])

    def test_level_of_a_multiindex(self):
        df = pd.DataFrame({"a": [1]}, index=pd.MultiIndex.from_tuples([("x", 2024)]))
        spec = df.pita.format_index("plain_int", level=1).data_spec()
        self.assertEqual(spec["index"]["formatOptions"], [None, PLAIN_INT])

    def test_column_with_the_same_name_is_left_alone(self):
        df = pd.DataFrame({"year": [2024]}, index=pd.Index([2023], name="year"))
        spec = df.pita.format_index("plain_int", level="year").data_spec()
        self.assertEqual(spec["columns"]["formatOptions"], [None])
        self.assertEqual(spec["index"]["formatOptions"], [PLAIN_INT])


class TestDtypes(unittest.TestCase):
    def test_datetime_index_and_column(self):
        dates = pd.to_datetime(["2024-01-01"])  # datetime64[us] on pandas 3
        df = pd.DataFrame({"d": dates}, index=dates)
        spec = df.pita.data_spec()
        self.assertEqual(spec["columns"]["dtypes"], ["datetime"])
        self.assertEqual(spec["index"]["dtypes"], ["datetime"])


if __name__ == "__main__":
    unittest.main()

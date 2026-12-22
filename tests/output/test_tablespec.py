import json
import unittest

import pandas as pd

import flatbread
from flatbread import DEFAULTS


PLAIN_INT = DEFAULTS["formats"]["plain_int"]["html_options"]


class TestFormatIndex(unittest.TestCase):
    def test_unnamed_index(self):
        df = pd.DataFrame({"a": [1]}, index=[2024])
        spec = df.pita.format_index("plain_int").data_spec()
        self.assertEqual(spec["index"]["formatOptions"], [PLAIN_INT])

    def test_level_of_a_multiindex(self):
        df = pd.DataFrame({"a": [1]}, index=pd.MultiIndex.from_tuples([("x", 2024)]))
        spec = df.pita.format_index("plain_int", level=1).data_spec()
        self.assertEqual(spec["index"]["formatOptions"], [None, PLAIN_INT])

    def test_format_index_levels(self):
        df = pd.DataFrame({"a": [1]}, index=pd.MultiIndex.from_tuples([("x", 2024)], names=["k", "year"]))
        spec = df.pita.format_index_levels({"year": "plain_int"}).data_spec()
        self.assertEqual(spec["index"]["formatOptions"], [None, PLAIN_INT])

    def test_format_columns_with_a_level_name_raises(self):
        df = pd.DataFrame({"a": [1]}, index=pd.Index([2024], name="year"))
        with self.assertRaisesRegex(ValueError, "format_index"):
            df.pita.format_columns({"year": "plain_int"})

    def test_column_with_the_same_name_is_left_alone(self):
        df = pd.DataFrame({"year": [2024]}, index=pd.Index([2023], name="year"))
        spec = df.pita.format_index("plain_int", level="year").data_spec()
        self.assertEqual(spec["columns"]["formatOptions"], [None])
        self.assertEqual(spec["index"]["formatOptions"], [PLAIN_INT])


class TestExcelFormats(unittest.TestCase):
    def setUp(self):
        index = pd.MultiIndex.from_tuples([(2024, 7)], names=["year", None])
        self.df = pd.DataFrame({"price": [1.5], "year": [2023]}, index=index)

    def builder(self):
        from flatbread.output.html.tablespec import TableSpecBuilder
        return TableSpecBuilder(self.df)

    def test_named_formats(self):
        builder = self.builder()
        builder.set_format("price", "currency_eur")
        builder.set_index_format(1, "plain_int")
        columns, index = builder.get_excel_formats()
        self.assertEqual(columns, {"price": DEFAULTS["formats"]["currency_eur"]["excel_format"]})
        self.assertEqual(index, {1: DEFAULTS["formats"]["plain_int"]["excel_format"]})

    def test_options_dicts_left_out(self):
        builder = self.builder()
        builder.set_format("price", "currency_eur")
        builder.set_format("price", {"style": "percent"})
        self.assertEqual(builder.get_excel_formats(), ({}, {}))

    def test_column_shares_a_name_with_a_level(self):
        builder = self.builder()
        builder.set_formats({"year": "plain_int"})
        columns, index = builder.get_excel_formats()
        self.assertEqual(set(columns), {"year"})
        self.assertEqual(index, {})

    def test_index_formats(self):
        builder = self.builder()
        builder.set_index_formats({"year": "plain_int", 1: "decimal_1"})
        _, index = builder.get_excel_formats()
        self.assertEqual(index, {
            0: DEFAULTS["formats"]["plain_int"]["excel_format"],
            1: DEFAULTS["formats"]["decimal_1"]["excel_format"],
        })

    def test_invalid_index_formats_set_nothing(self):
        builder = self.builder()
        with self.assertRaises(ValueError):
            builder.set_index_formats({"year": "plain_int", 1: "nope"})
        self.assertEqual(builder.get_excel_formats(), ({}, {}))


class TestDtypes(unittest.TestCase):
    def test_datetime_index_and_column(self):
        dates = pd.to_datetime(["2024-01-01"])  # datetime64[us] on pandas 3
        df = pd.DataFrame({"d": dates}, index=dates)
        spec = df.pita.data_spec()
        self.assertEqual(spec["columns"]["dtypes"], ["datetime"])
        self.assertEqual(spec["index"]["dtypes"], ["datetime"])


class TestValues(unittest.TestCase):
    def test_datetime_values_serialize_as_iso(self):
        # A frame of only datetime64 columns gives a datetime64 ndarray,
        # whose tolist() returns ints (ns) or datetime.datetime (us).
        for unit in ["s", "ms", "us", "ns"]:
            with self.subTest(unit=unit):
                df = pd.DataFrame(
                    {"a": pd.to_datetime(["2024-01-01", None])},
                ).astype(f"datetime64[{unit}]")
                spec = json.loads(df.pita.get_json())
                self.assertEqual(spec["values"], [["2024-01-01"], [None]])

    def test_mixed_dtypes(self):
        df = pd.DataFrame({
            "d": pd.to_datetime(["2024-01-01 12:30"]).astype("datetime64[ns]"),
            "n": [1],
        })
        spec = json.loads(df.pita.get_json())
        self.assertEqual(spec["values"], [["2024-01-01T12:30:00", 1]])


if __name__ == "__main__":
    unittest.main()

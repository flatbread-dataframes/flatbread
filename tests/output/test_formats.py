import unittest

import pandas as pd

import flatbread
from flatbread import DEFAULTS
from flatbread.output.formats import (
    expand_format,
    expand_formats,
    expand_index_format,
    expand_index_formats,
    is_pattern_match,
    resolve_html_formats,
    simple_dtype,
)


PERCENTAGE = DEFAULTS["formats"]["percentage"]["html_options"]
SIGNED = DEFAULTS["formats"]["signed_integer"]["html_options"]
EUR = DEFAULTS["formats"]["currency_eur"]["html_options"]
PLAIN_INT = DEFAULTS["formats"]["plain_int"]["html_options"]


def make_group_df():
    columns = pd.MultiIndex.from_tuples([("group", "n"), ("group", "m"), ("other", "n")])
    index = pd.MultiIndex.from_tuples([("a", 1)], names=["group", "year"])
    return pd.DataFrame([[1, 2, 3]], index=index, columns=columns)


def make_df():
    return pd.DataFrame(
        {"budget": [1.5, 2.0], "pct_share": [0.1, 0.2], "name": ["a", "b"]},
        index=pd.Index(["x", "y"], name="item"),
    )


# region resolve_html_formats
class TestResolveHtmlFormats(unittest.TestCase):
    def test_lists_in_column_and_level_order(self):
        columns, index = resolve_html_formats(make_df())
        self.assertEqual(columns, [None, PERCENTAGE, None])
        self.assertEqual(index, [None])

    def test_smart_labels_off(self):
        columns, _ = resolve_html_formats(make_df(), smart_labels=False)
        self.assertEqual(columns, [None, None, None])

    def test_explicit_wins(self):
        columns, _ = resolve_html_formats(make_df(), {"pct_share": {"a": 1}})
        self.assertEqual(columns, [None, {"a": 1}, None])

    def test_explicit_is_for_columns_only(self):
        _, index = resolve_html_formats(make_df(), {"item": {"b": 2}})
        self.assertEqual(index, [None])

    def test_smart_labels_for_a_level_name(self):
        _, index = resolve_html_formats(make_df().rename_axis("pct"))
        self.assertEqual(index, [PERCENTAGE])

    def test_explicit_none_falls_through(self):
        columns, _ = resolve_html_formats(make_df(), {"pct_share": None})
        self.assertEqual(columns[1], PERCENTAGE)

    def test_panel_formats_without_smart_labels(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3, 4]}).pita.add_percentages()
        columns, _ = resolve_html_formats(df, smart_labels=False)
        self.assertEqual(columns[2:], [PERCENTAGE, PERCENTAGE])

    def test_falsy_column_label(self):
        df = pd.DataFrame({0: [1.0], 1: [2.0]})
        columns, _ = resolve_html_formats(df, {0: {"c": 3}})
        self.assertEqual(columns, [{"c": 3}, None])

    def test_series(self):
        s = pd.Series([0.1], name="pct")
        columns, index = resolve_html_formats(s)
        self.assertEqual(columns, [PERCENTAGE])
        self.assertEqual(index, [None])

    def test_explicit_index_formats_an_unnamed_level(self):
        df = pd.DataFrame({"a": [1]})
        _, index = resolve_html_formats(df, explicit_index={0: {"a": 1}})
        self.assertEqual(index, [{"a": 1}])

    def test_explicit_index_wins_over_smart_labels(self):
        _, index = resolve_html_formats(
            make_df().rename_axis("pct"), explicit_index={0: {"a": 1}}
        )
        self.assertEqual(index, [{"a": 1}])

    def test_explicit_index_none_falls_through(self):
        _, index = resolve_html_formats(
            make_df().rename_axis("pct"), explicit_index={0: None}
        )
        self.assertEqual(index, [PERCENTAGE])


# region expand_format
class TestExpandFormat(unittest.TestCase):
    def test_preset(self):
        self.assertEqual(expand_format(make_df(), "budget", "currency_eur"), EUR)

    def test_output_format(self):
        self.assertEqual(expand_format(make_df(), "budget", "signed_integer"), SIGNED)

    def test_dict_returned_as_is(self):
        options = {"x": 1}
        self.assertIs(expand_format(make_df(), "name", options), options)

    def test_preset_wrong_dtype(self):
        with self.assertRaises(ValueError):
            expand_format(make_df(), "name", "currency_eur")

    def test_unknown_name(self):
        with self.assertRaises(ValueError):
            expand_format(make_df(), "budget", "nope")

    def test_unknown_key(self):
        with self.assertRaises(KeyError):
            expand_format(make_df(), "missing", "percentage")

    def test_index_level_raises(self):
        df = make_df().set_index("budget", append=True)
        with self.assertRaisesRegex(KeyError, "format_index"):
            expand_format(df, "budget", "currency_eur")

    def test_unknown_key_with_options_dict(self):
        with self.assertRaises(KeyError):
            expand_format(make_df(), "item", {"a": 1})

    def test_column_group_and_index_level_share_a_name(self):
        # `in` on MultiIndex columns accepts a level-0 label: it is not a column
        df = make_group_df()
        with self.assertRaisesRegex(KeyError, "format_index"):
            expand_format(df, "group", "plain_int")

    def test_column_group_raises(self):
        with self.assertRaisesRegex(KeyError, "not a column label"):
            expand_format(make_group_df().rename_axis(["x", "y"]), "group", "plain_int")

    def test_duplicate_labels(self):
        df = pd.DataFrame([[1, 2]], columns=["a", "a"])
        self.assertEqual(expand_format(df, "a", "plain_int"), PLAIN_INT)

    def test_duplicate_labels_mixed_dtypes(self):
        df = pd.DataFrame([[1, "x"]], columns=["a", "a"])
        with self.assertRaisesRegex(ValueError, "mixed"):
            expand_format(df, "a", "plain_int")


# region expand_index_format(s)
class TestExpandIndexFormats(unittest.TestCase):
    def setUp(self):
        index = pd.MultiIndex.from_tuples([("a", 2024, 1.5)], names=[None, "year", 0])
        self.df = pd.DataFrame({"v": [1]}, index=index)

    def test_string_applies_to_all_levels(self):
        df = pd.DataFrame({"v": [1]}, index=pd.MultiIndex.from_tuples([(1, 2)]))
        self.assertEqual(expand_index_formats(df, "plain_int"), {0: PLAIN_INT, 1: PLAIN_INT})

    def test_list(self):
        self.assertEqual(
            expand_index_formats(self.df, [None, "plain_int", {"a": 1}]),
            {0: None, 1: PLAIN_INT, 2: {"a": 1}},
        )

    def test_list_wrong_length(self):
        with self.assertRaises(ValueError):
            expand_index_formats(self.df, ["plain_int"])

    def test_dict_by_name_and_position(self):
        self.assertEqual(
            expand_index_formats(self.df, {"year": "plain_int", 2: {"a": 1}, -3: {"b": 2}}),
            {1: PLAIN_INT, 2: {"a": 1}, 0: {"b": 2}},
        )

    def test_ambiguous_level_raises(self):
        # 0 is the name of the third level and the position of the first
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            expand_index_formats(self.df, {0: "plain_int"})

    def test_callable(self):
        self.assertEqual(
            expand_index_formats(self.df, lambda df: {df.index.names[1]: "plain_int"}),
            {1: PLAIN_INT},
        )

    def test_unknown_level(self):
        with self.assertRaises(KeyError):
            expand_index_formats(self.df, {"nope": "plain_int"})

    def test_wrong_dtype(self):
        with self.assertRaisesRegex(ValueError, "index level 0"):
            expand_index_formats(self.df, {-3: "plain_int"})

    def test_list_checks_the_level_at_each_position(self):
        # the first level holds strings; the level named 0 holds floats
        with self.assertRaisesRegex(ValueError, "index level 0"):
            expand_index_formats(self.df, ["plain_int", None, None])

class TestExpandIndexFormat(unittest.TestCase):
    def test_unnamed_level(self):
        df = pd.DataFrame({"a": [1]}, index=[2024])
        self.assertEqual(expand_index_format(df, 0, "plain_int"), (0, PLAIN_INT))

    def test_none_refers_to_the_unnamed_level(self):
        df = make_df().set_index("budget", append=True).rename_axis([None, "budget"])
        self.assertEqual(expand_index_format(df, None, {"a": 1}), (0, {"a": 1}))

    def test_by_name(self):
        df = make_df().set_index("budget", append=True)
        self.assertEqual(expand_index_format(df, "budget", "currency_eur"), (1, EUR))

    def test_dict_returned_as_is(self):
        options = {"x": 1}
        self.assertIs(expand_index_format(make_df(), 0, options)[1], options)

    def test_preset_wrong_dtype(self):
        with self.assertRaises(ValueError):
            expand_index_format(make_df(), 0, "currency_eur")


# region simple_dtype
class TestSimpleDtype(unittest.TestCase):
    mappings = DEFAULTS["dtype_mappings"]

    def test_datetime_resolutions(self):
        for unit in ("s", "ms", "us", "ns"):
            dtype = pd.Series(pd.to_datetime(["2024-01-01"])).astype(f"datetime64[{unit}]").dtype
            self.assertEqual(simple_dtype(dtype, self.mappings), "datetime")

    def test_datetime_with_time_zone(self):
        dtype = pd.DatetimeIndex(["2024-01-01"], tz="Europe/Amsterdam").dtype
        self.assertEqual(simple_dtype(dtype, self.mappings), "datetime")

    def test_unmapped(self):
        self.assertIsNone(simple_dtype(pd.PeriodDtype("D"), self.mappings))


# region expand_formats
class TestExpandFormats(unittest.TestCase):
    def test_string_applies_to_all_columns(self):
        result = expand_formats(make_df()[["budget", "pct_share"]], "signed_integer")
        self.assertEqual(result, {"budget": SIGNED, "pct_share": SIGNED})

    def test_dict_patterns(self):
        result = expand_formats(make_df(), {"pct": {"a": 1}})
        self.assertEqual(result, {"pct_share": {"a": 1}})

    def test_pattern_matching_only_an_index_level_raises(self):
        with self.assertRaisesRegex(ValueError, "index level 'item'"):
            expand_formats(make_df(), {"pct": {"a": 1}, "ite": {"b": 2}})

    def test_pattern_matching_nothing_is_ignored(self):
        self.assertEqual(expand_formats(make_df(), {"nope": {"a": 1}}), {})

    def test_column_group_and_index_level_share_a_name(self):
        result = expand_formats(make_group_df(), {"group": "plain_int"})
        self.assertEqual(result, {("group", "n"): PLAIN_INT, ("group", "m"): PLAIN_INT})

    def test_string_does_not_format_index_levels(self):
        df = make_df()[["budget"]].rename_axis("budget_year")
        self.assertEqual(expand_formats(df, "currency_eur"), {"budget": EUR})

    def test_list_matches_labels_exactly(self):
        # as patterns, "a" would also match "ab", overwriting its spec
        df = pd.DataFrame({"ab": [1], "a": [2]})
        result = expand_formats(df, [{"x": 1}, {"y": 2}])
        self.assertEqual(result, {"ab": {"x": 1}, "a": {"y": 2}})

    def test_list(self):
        result = expand_formats(make_df(), ["currency_eur", None, None])
        self.assertEqual(result["budget"], EUR)

    def test_list_wrong_length(self):
        with self.assertRaises(ValueError):
            expand_formats(make_df(), ["currency_eur"])

    def test_callable(self):
        result = expand_formats(make_df(), lambda df: {df.columns[0]: {"a": 1}})
        self.assertEqual(result, {"budget": {"a": 1}})

    def test_last_pattern_wins(self):
        result = expand_formats(make_df(), {"budget": {"a": 1}, "bud": {"b": 2}})
        self.assertEqual(result, {"budget": {"b": 2}})


# region is_pattern_match
class TestIsPatternMatch(unittest.TestCase):
    def test_equal(self):
        self.assertTrue(is_pattern_match(0, 0))

    def test_substring(self):
        self.assertTrue(is_pattern_match("pct_share", "pct"))

    def test_tuple_prefix(self):
        self.assertTrue(is_pattern_match(("Q1", "budget"), ("Q1",)))
        self.assertFalse(is_pattern_match(("Q1", "budget"), ("Q2",)))

    def test_scalar_matches_any_level(self):
        self.assertTrue(is_pattern_match(("Q1", "budget"), "budget"))

    def test_no_substring_within_tuple_levels(self):
        self.assertFalse(is_pattern_match(("Q1", "budget"), "bud"))


if __name__ == "__main__":
    unittest.main()

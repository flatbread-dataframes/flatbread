import unittest

import pandas as pd

from flatbread import DEFAULTS
import flatbread.transforms.aggregation.totals as totals
import flatbread.tooling as tooling
import flatbread.axes as axes


# region runtime config
class TestInjectDefaultsRuntime(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

    def tearDown(self):
        DEFAULTS.clear_runtime()

    def test_runtime_label_reaches_add_totals(self):
        DEFAULTS.update_runtime({"transforms": {"totals": {"label": "Total"}}})
        result = self.df.pita.add_totals(axis=0)
        self.assertEqual(result.index[-1], "Total")

    def test_runtime_label_recognised_by_sort_totals(self):
        DEFAULTS.update_runtime({"transforms": {"totals": {"label": "Total"}}})
        result = self.df.pita.add_totals(axis=0)
        shuffled = result.iloc[[2, 0, 1]]
        self.assertEqual(axes.sort_totals(shuffled).index[-1], "Total")

    def test_cleared_runtime_restores_label(self):
        DEFAULTS.update_runtime({"transforms": {"totals": {"label": "Total"}}})
        DEFAULTS.clear_runtime()
        result = self.df.pita.add_totals(axis=0)
        self.assertEqual(result.index[-1], DEFAULTS["transforms"]["totals"]["label"])

    def test_explicit_label_wins(self):
        DEFAULTS.update_runtime({"transforms": {"totals": {"label": "Total"}}})
        result = self.df.pita.add_totals(axis=0, label="Sum")
        self.assertEqual(result.index[-1], "Sum")


# region positional arguments
class TestInjectDefaultsPositional(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})

    def test_positional_label(self):
        result = totals.add_totals(self.df, 0, "Sum")
        self.assertEqual(result.index[-1], "Sum")

    def test_positional_args_left_alone(self):
        @tooling.inject_defaults("transforms", "totals")
        def func(data, label=None, **kwargs):
            return label

        self.assertEqual(func(None, "Sum"), "Sum")
        self.assertEqual(func(None), DEFAULTS["transforms"]["totals"]["label"])

    def test_singledispatch_uses_implementation_signature(self):
        from functools import singledispatch

        @tooling.inject_defaults("transforms", "totals")
        @singledispatch
        def func(data, *args, **kwargs):
            raise NotImplementedError

        @func.register
        def _(data: int, label=None, **kwargs):
            return label

        self.assertEqual(func(1, "Sum"), "Sum")
        self.assertEqual(func(1), DEFAULTS["transforms"]["totals"]["label"])


if __name__ == "__main__":
    unittest.main()

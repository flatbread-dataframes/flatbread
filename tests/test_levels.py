import unittest

import numpy as np
import pandas as pd

from flatbread.levels import level_values, map_levels, resolve_level, resolve_levels


def make_index(names):
    return pd.MultiIndex.from_arrays([[i] for i in range(len(names))], names=names)


# region resolve_level
class TestResolveLevel(unittest.TestCase):
    def setUp(self):
        self.index = make_index(['L0', 'L1'])

    def test_position(self):
        self.assertEqual(resolve_level(self.index, 1), 1)

    def test_negative_position(self):
        self.assertEqual(resolve_level(self.index, -2), 0)

    def test_numpy_position(self):
        position = resolve_level(self.index, np.int64(-1))
        self.assertEqual(position, 1)
        self.assertIs(type(position), int)

    def test_name(self):
        self.assertEqual(resolve_level(self.index, 'L1'), 1)

    def test_flat_index(self):
        index = pd.Index([1], name='x')
        self.assertEqual(resolve_level(index, 'x'), 0)
        self.assertEqual(resolve_level(index, -1), 0)

    def test_none_is_the_unnamed_level(self):
        self.assertEqual(resolve_level(make_index(['a', None]), None), 1)

    def test_tuple_name(self):
        self.assertEqual(resolve_level(make_index(['a', ('b', 'c')]), ('b', 'c')), 1)

    def test_int_name_at_its_own_position(self):
        self.assertEqual(resolve_level(make_index(['a', 1]), 1), 1)

    def test_int_name_out_of_position_range(self):
        self.assertEqual(resolve_level(make_index([2024, 'a']), 2024), 0)

    def test_int_name_and_other_position_is_ambiguous(self):
        index = make_index([None, 'year', 0])
        with self.assertRaisesRegex(ValueError, "ambiguous.*named 0 as 2 or -1.*position 0 as -3"):
            resolve_level(index, 0)

    def test_ambiguous_suggests_only_unambiguous_references(self):
        # 0 and 1 are both names and positions: only the negative positions are left
        with self.assertRaisesRegex(ValueError, "named 1 as -2.*position 1 as -1"):
            resolve_level(make_index([1, 0]), 1)

    def test_shared_name(self):
        with self.assertRaisesRegex(ValueError, "by position"):
            resolve_level(make_index([None, None]), None)

    def test_out_of_range(self):
        for level in [2, -3]:
            with self.subTest(level=level):
                self.assertRaises(IndexError, resolve_level, self.index, level)

    def test_unknown_name(self):
        self.assertRaises(KeyError, resolve_level, self.index, 'squid')

    def test_bool_is_not_a_position(self):
        self.assertRaises(KeyError, resolve_level, self.index, True)


class TestResolveLevels(unittest.TestCase):
    def setUp(self):
        self.index = make_index(['a', 'b', 'c'])

    def test_single(self):
        self.assertEqual(resolve_levels(self.index, 'b'), [1])

    def test_list_in_given_order(self):
        self.assertEqual(resolve_levels(self.index, ['c', 0, -2]), [2, 0, 1])

    def test_tuple_is_a_name(self):
        index = make_index(['a', ('b', 'c')])
        self.assertEqual(resolve_levels(index, ('b', 'c')), [1])


# region level_values
class TestLevelValues(unittest.TestCase):
    def setUp(self):
        self.index = pd.MultiIndex.from_arrays(
            [['a', 'b'], [2024, 2025], [1.5, 2.5]], names=[None, 'year', 0]
        )

    def test_position_is_not_looked_up_as_name(self):
        # get_level_values(0) would return the level named 0
        self.assertTrue(level_values(self.index, 0).equals(pd.Index(['a', 'b'])))

    def test_keeps_the_level_name(self):
        self.assertEqual(level_values(self.index, 2).name, 0)
        self.assertIsNone(level_values(self.index, 0).name)

    def test_negative_position(self):
        self.assertTrue(level_values(self.index, -2).equals(pd.Index([2024, 2025])))

    def test_dtypes_match_get_level_values(self):
        index = pd.MultiIndex.from_arrays(
            [
                [1, np.nan],
                ['a', None],
                pd.Categorical(['x', 'y']),
                pd.to_datetime(['2024-01-01', None]).tz_localize('Europe/Amsterdam'),
            ],
            names=['int_nan', 'str', 'cat', 'tz'],
        )
        for position, name in enumerate(index.names):
            with self.subTest(level=name):
                expected = index.get_level_values(name)
                result = level_values(index, position)
                self.assertTrue(result.equals(expected))
                self.assertEqual(result.dtype, expected.dtype)

    def test_flat_index(self):
        index = pd.Index([1, 2], name='x')
        self.assertIs(level_values(index, 0), index)

    def test_out_of_range(self):
        self.assertRaises(IndexError, level_values, self.index, 3)

    def test_name_is_not_a_position(self):
        self.assertRaises(IndexError, level_values, self.index, 'year')


# region map_levels
class TestMapLevels(unittest.TestCase):
    def setUp(self):
        self.index = make_index(['a', 'b'])

    def test_list(self):
        self.assertEqual(map_levels(self.index, ['x', None]), {0: 'x', 1: None})

    def test_list_wrong_length(self):
        self.assertRaises(ValueError, map_levels, self.index, ['x'])

    def test_dict_by_name_and_position(self):
        self.assertEqual(map_levels(self.index, {'b': 'x', 0: 'y'}), {1: 'x', 0: 'y'})

    def test_dict_last_wins(self):
        self.assertEqual(map_levels(self.index, {'b': 'x', -1: 'y'}), {1: 'y'})

    def test_dict_unknown_level(self):
        self.assertRaises(KeyError, map_levels, self.index, {'nope': 'x'})


if __name__ == '__main__':
    unittest.main()

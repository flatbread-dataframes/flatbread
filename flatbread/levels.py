"""
Resolve index levels by name or position, and read levels by position.

Levels are resolved as in pandas: a name is looked up before a position.
Resolve a level once, where it comes in, and work with positions from
there on. Read the values of a level at a position with ``level_values``:
``Index.get_level_values`` looks a position up as a name first, so on an
index with a level named 0 it can return another level.

Positions passed on to a pandas ``level=`` argument are looked up as
names first by pandas too. Where a function hands a level to pandas, it
passes the level as the caller gave it, after resolving it to check it.
"""

from collections.abc import Hashable
from typing import TypeVar

import numpy as np
import pandas as pd


T = TypeVar("T")


def resolve_level(index: pd.Index, level: Hashable) -> int:
    """
    Position of a level, given its name or position.

    A name is looked up first, as in pandas. None refers to the unnamed
    level, if there is exactly one.

    Parameters
    ----------
    index : pd.Index
        The index to look in.
    level : Hashable
        Level name, or position (negative counts from the end).

    Returns
    -------
    int
        Position of the level, from 0.

    Raises
    ------
    ValueError
        If several levels have this name, or an int is the name of one
        level and the position of another.
    IndexError
        If an int position is out of range.
    KeyError
        If ``level`` is neither a name nor an int.

    Examples
    --------
    >>> index = pd.MultiIndex.from_tuples([("a", 2024)], names=["k", "year"])
    >>> resolve_level(index, "year"), resolve_level(index, -2)
    (1, 0)
    """
    match _lookup(index, level):
        case int() as position:
            return position
        case "shared":
            raise ValueError(
                f"Several levels are named {level!r}: refer to the level by position"
            )
        case "ambiguous":
            named = list(index.names).index(level)
            other = level % index.nlevels
            raise ValueError(
                f"Level {level!r} is ambiguous: it is the name of the level at "
                f"position {named}, and the position of another level. Refer to "
                f"the level named {level!r} as {_references(index, named)}, or to "
                f"the level at position {other} as {_references(index, other)}."
            )
        case "out_of_range":
            raise IndexError(
                f"Index has {index.nlevels} level(s), got position {level}"
            )
        case _:
            raise KeyError(f"{level!r} is not a level name")


def resolve_levels(
    index: pd.Index,
    levels: Hashable | list[Hashable],
) -> list[int]:
    """
    Positions of one or more levels, given their names or positions.

    Parameters
    ----------
    index : pd.Index
        The index to look in.
    levels : Hashable | list[Hashable]
        A level, or a list of levels (see ``resolve_level``). Only a list
        counts as several levels: a tuple is a level name.

    Returns
    -------
    list[int]
        Position of each level, in the order given.

    Raises
    ------
    ValueError, IndexError, KeyError
        See ``resolve_level``.
    """
    if isinstance(levels, list):
        return [resolve_level(index, level) for level in levels]
    return [resolve_level(index, levels)]


def level_values(index: pd.Index, position: int) -> pd.Index:
    """
    Values of the level at a position.

    Unlike ``Index.get_level_values``, ``position`` is never looked up
    as a level name.

    Parameters
    ----------
    index : pd.Index
        The index to read from.
    position : int
        Level position (negative counts from the end).

    Returns
    -------
    pd.Index
        The values of the level, with the level's name.

    Raises
    ------
    IndexError
        If ``position`` is out of range.
    """
    if not _is_position(position) or not -index.nlevels <= position < index.nlevels:
        raise IndexError(f"Index has {index.nlevels} level(s), got position {position!r}")
    if not isinstance(index, pd.MultiIndex):
        return index
    # with the positions as names, a position can only refer to itself
    values = index.set_names(range(index.nlevels)).get_level_values(position % index.nlevels)
    return values.rename(index.names[position])


def map_levels(
    index: pd.Index,
    values: list[T] | dict[Hashable, T],
) -> dict[int, T]:
    """
    Map values given per level to level positions.

    Parameters
    ----------
    index : pd.Index
        The index the levels belong to.
    values : list | dict
        A list with one value per level, in level order, or a dict of
        level names or positions (see ``resolve_level``) to values.

    Returns
    -------
    dict[int, T]
        Value per level position. When several dict keys refer to the
        same level, the last one wins.

    Raises
    ------
    ValueError
        If a list does not have one value per level.
    ValueError, IndexError, KeyError
        For a dict key, see ``resolve_level``.

    Examples
    --------
    >>> index = pd.MultiIndex.from_tuples([("a", 2024)], names=["k", "year"])
    >>> map_levels(index, {"year": "plain_int"})
    {1: 'plain_int'}
    """
    if isinstance(values, list):
        if len(values) != index.nlevels:
            raise ValueError(
                f"Expected a value for each of {index.nlevels} level(s), got {len(values)}"
            )
        return dict(enumerate(values))
    return {resolve_level(index, level): value for level, value in values.items()}


def _is_position(level: object) -> bool:
    return isinstance(level, int | np.integer) and not isinstance(level, bool)


def _lookup(index: pd.Index, level: Hashable) -> int | str:
    """Position of a level, or what is wrong: "shared", "ambiguous", "out_of_range" or "missing"."""
    matches = [position for position, name in enumerate(index.names) if name == level]
    if len(matches) > 1:
        return "shared"
    if not _is_position(level):
        return matches[0] if matches else "missing"
    in_range = -index.nlevels <= level < index.nlevels
    if matches and in_range and level % index.nlevels != matches[0]:
        return "ambiguous"
    if matches:
        return matches[0]
    return int(level % index.nlevels) if in_range else "out_of_range"


def _references(index: pd.Index, position: int) -> str:
    """Ways to refer to the level at a position that resolve to it unambiguously."""
    candidates = [position, position - index.nlevels]
    name = index.names[position]
    if name is not None and not _is_position(name):
        candidates.append(name)
    found = [repr(c) for c in candidates if _lookup(index, c) == position]
    return " or ".join(found) or "nothing: rename the levels"

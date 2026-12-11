"""Decorators for axis handling, series-to-dataframe conversion, and default injection."""

import inspect
from functools import cache, reduce, wraps
from operator import getitem
from typing import Any, Callable, TypeVar

import pandas as pd

from flatbread import axes
from flatbread.config import DEFAULTS
from flatbread.types import Axis, Level


T = TypeVar('T', pd.Series, pd.DataFrame)


def handle_series_as_dataframe(func: Callable[..., pd.DataFrame]) -> Callable[..., T]:
    """
    Decorator that converts Series to DataFrame, runs the function, then converts back.
    """
    @wraps(func)
    def wrapper(data: pd.DataFrame|pd.Series, *args: Any, **kwargs: Any) -> T:
        is_series = isinstance(data, pd.Series)
        if is_series:
            data = data.to_frame()

        result = func(data, *args, **kwargs)

        if is_series:
            result = result.iloc[:, 0]

        return result # type: ignore
    return wrapper


def handle_axis_rotation(
    func: Callable[..., pd.DataFrame]
) -> Callable[..., pd.DataFrame]:
    """Decorator that handles axis=1 by transposing before and after the operation."""

    @wraps(func)
    def wrapper(df: pd.DataFrame, *args, axis: Axis = 0, **kwargs) -> pd.DataFrame:
        resolved = axes.resolve_axis(axis)
        if resolved == 2:
            raise ValueError("axis='both' not supported for this operation")
        transpose = resolved == 1
        if transpose:
            df = df.T
        result = func(df, *args, axis=axis, **kwargs)
        return result.T if transpose else result

    return wrapper


def inject_defaults(*path: str) -> Callable:
    """
    Load defaults if keywords are None or undefined when calling a function.

    Arguments
    ---------
    *path (str):
        Keys of the defaults in the config, e.g. ``"transforms", "totals"``
        for ``DEFAULTS["transforms"]["totals"]``.

    Return
    ------
    func:
        Function that will load defaults.

    Notes
    -----
    This decorator will override any default values set in the function definition.
    The defaults are looked up on every call, so runtime updates and reloads of the
    config apply. Arguments passed positionally are left alone.
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            positional = _positional_names(_target(func, args), len(args))
            defaults = reduce(getitem, path, DEFAULTS)
            for key, val in defaults.items():
                if key not in positional and kwargs.get(key) is None:
                    kwargs[key] = val
            return func(*args, **kwargs)
        return wrapper
    return decorator


def _target(func: Callable, args: tuple) -> Callable:
    """The function that will run: for a singledispatch function the implementation for the first argument."""
    if args and hasattr(func, "dispatch"):
        return func.dispatch(type(args[0])) # type: ignore
    return func


@cache
def _positional_names(func: Callable, count: int) -> frozenset[str]:
    """Names of the parameters that the first ``count`` positional arguments bind to."""
    names = []
    for param in inspect.signature(func).parameters.values():
        if param.kind == param.VAR_POSITIONAL or len(names) == count:
            break
        if param.kind in (param.POSITIONAL_ONLY, param.POSITIONAL_OR_KEYWORD):
            names.append(param.name)
    return frozenset(names)


# region offset dates
def align_dates_by_year(
    df: pd.DataFrame,
    date_field: str,
    year_field: str,
) -> pd.DataFrame:
    offset_year = df[year_field].max()

    def shift_dates(group):
        offset = pd.DateOffset(years = offset_year - group.name)
        return group.shift(freq = offset)

    return (
        df
        .set_index(date_field, drop=False)
        .groupby(year_field, group_keys=False)
        .apply(shift_dates)
        .rename_axis(date_field + '_offs')
        .reset_index()
    )

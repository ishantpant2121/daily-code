"""Dependency-free time-series preparation and forecasting helpers."""
import math
from numbers import Real


def _finite_series(values):
    result=[]
    for value in values:
        if isinstance(value,bool) or not isinstance(value,Real):
            raise ValueError("series must contain finite real numbers")
        try:
            number=float(value)
        except OverflowError:
            raise ValueError("series must contain finite real numbers") from None
        if not math.isfinite(number):
            raise ValueError("series must contain finite real numbers")
        result.append(number)
    return result


def _positive_integer(value,name):
    if type(value) is not int or value<1:
        raise ValueError(f"{name} must be a positive integer")


def lagged_samples(values, *, lags, horizon=1):
    """Return (feature windows, targets) with no future values in each window.

    A horizon of one predicts the observation immediately after the input window.
    """
    _positive_integer(lags,"lags")
    _positive_integer(horizon,"horizon")
    data=_finite_series(values)
    features,targets=[],[]
    for end in range(lags,len(data)-horizon+1):
        features.append(data[end-lags:end])
        targets.append(data[end+horizon-1])
    return features,targets


def seasonal_naive_forecast(history, steps, *, period=1):
    """Repeat the final complete seasonal cycle for the requested future steps."""
    _positive_integer(period,"period")
    if type(steps) is not int or steps<0:
        raise ValueError("steps must be a nonnegative integer")
    values=_finite_series(history)
    if len(values)<period:
        raise ValueError("history must contain a complete seasonal cycle")
    cycle=values[-period:]
    return [cycle[i%period] for i in range(steps)]


def rolling_mean(values, width):
    """Compute means of complete windows with exact rational running totals."""
    from collections import deque
    from fractions import Fraction
    _positive_integer(width,"width")
    window=deque()
    total=Fraction(0)
    result=[]
    for value in values:
        number=Fraction(_finite_series([value])[0])
        window.append(number)
        total+=number
        if len(window)>width:
            total-=window.popleft()
        if len(window)==width:
            result.append(float(total/width))
    return result

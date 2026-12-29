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


def rolling_variance(values, width, *, sample=False):
    """Compute complete-window variance using exact finite-float intermediates."""
    from collections import deque
    from fractions import Fraction
    _positive_integer(width,"width")
    if type(sample) is not bool or (sample and width<2):
        raise ValueError("sample variance needs width >= 2")
    window=deque()
    total=squares=Fraction(0)
    result=[]
    for value in values:
        number=Fraction(_finite_series([value])[0])
        window.append(number)
        total+=number
        squares+=number*number
        if len(window)>width:
            old=window.popleft()
            total-=old
            squares-=old*old
        if len(window)==width:
            variance=(squares-total*total/width)/(width-int(sample))
            try:
                result.append(float(variance))
            except OverflowError:
                raise ValueError("variance exceeds finite float range") from None
    return result


def exponential_moving_average(values, alpha):
    """Initialize with the first observation, then apply causal EWMA smoothing."""
    if isinstance(alpha,bool) or not isinstance(alpha,Real) or not 0<alpha<=1:
        raise ValueError("alpha must be in (0,1]")
    alpha=float(alpha)
    if alpha==0:
        raise ValueError("alpha underflows to zero")
    result=[]
    for value in values:
        number=_finite_series([value])[0]
        if not result:
            result.append(number)
            continue
        previous=result[-1]
        scale=max(abs(previous),abs(number))
        weighted=0.0 if scale==0 else scale*((1-alpha)*(previous/scale)+alpha*(number/scale))
        if not math.isfinite(weighted):
            raise ValueError("smoothed value exceeds finite float range")
        result.append(weighted)
    return result


def autocorrelation(values, lag=1):
    """Biased sample autocorrelation using the full-series mean and variance."""
    if type(lag) is not int or lag<0:
        raise ValueError("lag must be a nonnegative integer")
    data=_finite_series(values)
    if len(data)<2 or lag>=len(data):
        raise ValueError("lag must be smaller than a series of at least two values")
    # Rational centering also preserves variance of large near-equal floats.
    from fractions import Fraction
    exact=[Fraction(x) for x in data]
    center=sum(exact)/len(exact)
    centered=[x-center for x in exact]
    denominator=sum(x*x for x in centered)
    if not denominator:
        raise ValueError("autocorrelation is undefined for a constant series")
    numerator=sum(centered[i]*centered[i-lag] for i in range(lag,len(data)))
    return float(numerator/denominator)


def mean_absolute_scaled_error(actual, predicted, history, *, period=1):
    """Scale mean forecast absolute error by in-sample seasonal-naive MAE."""
    from fractions import Fraction
    _positive_integer(period,"period")
    a,p,h=map(_finite_series,(actual,predicted,history))
    if not a or len(a)!=len(p) or len(h)<=period:
        raise ValueError("paired forecasts and sufficient history required")
    a,p,h=([Fraction(x) for x in data] for data in (a,p,h))
    numerator=sum(abs(x-y) for x,y in zip(a,p))/len(a)
    denominator=sum(abs(h[i]-h[i-period]) for i in range(period,len(h)))/(len(h)-period)
    if not denominator:
        raise ValueError("seasonal-naive error is zero")
    try:
        return float(numerator/denominator)
    except OverflowError:
        raise ValueError("scaled error exceeds finite float range") from None

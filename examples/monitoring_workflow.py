"""Compare per-sensor cohorts and build a seasonal forecast baseline."""
import json
import math
from numbers import Real
from distribution_drift import ks_distance, wasserstein_distance, missing_rate
from time_series import seasonal_naive_forecast,mean_absolute_scaled_error


def _valid(values):
    output=[]
    for value in values:
        if value is None or (isinstance(value,Real) and value!=value):
            continue
        if isinstance(value,bool) or not isinstance(value,Real):
            raise ValueError("sensor values must be numeric or missing")
        try:
            number=float(value)
        except OverflowError:
            raise ValueError("sensor values must be finite") from None
        if not math.isfinite(number):
            raise ValueError("sensor values must be finite")
        output.append(number)
    return output


def monitor_cohorts(reference,observed,*,period=1):
    """Compare matched groups given mappings of sensor names to chronological samples."""
    if type(period) is not int or period<1:
        raise ValueError("period must be positive")
    if reference.keys()!=observed.keys():
        raise ValueError("sensor groups must match")
    report={}
    for name,history in reference.items():
        a,b=list(history),list(observed[name])
        before,after=_valid(a),_valid(b)
        entry={"reference_missing":missing_rate(a),"observed_missing":missing_rate(b),
               "ks":None,"wasserstein":None,"mase":None}
        if before and after:
            entry["ks"]=ks_distance(before,after)
            entry["wasserstein"]=wasserstein_distance(before,after)
        # Dropping missing values can change seasonal alignment. Score only
        # complete sequences, with sufficient history and nonzero baseline error.
        if (len(before)==len(a) and len(after)==len(b) and len(before)>period
                and any(before[i]!=before[i-period] for i in range(period,len(before)))):
            forecast=seasonal_naive_forecast(before,len(after),period=period)
            entry["mase"]=mean_absolute_scaled_error(after,forecast,before,period=period)
        report[name]=entry
    return report


if __name__=="__main__":
    result=monitor_cohorts({"temperature":[10,12,14,16],"pressure":[1,None,1]},
                           {"temperature":[18,20],"pressure":[None,1,1]})
    print(json.dumps(result,indent=2,allow_nan=False))

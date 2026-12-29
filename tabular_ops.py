"""Small dependency-free tabular transformations for mapping records."""
from collections.abc import Mapping
from fractions import Fraction
from numbers import Real
import math


def _fields(fields):
    if isinstance(fields,str):
        fields=(fields,)
    else:
        fields=tuple(fields)
    if not fields or any(not isinstance(f,str) or not f for f in fields) or len(set(fields))!=len(fields):
        raise ValueError("key fields must be distinct nonempty strings")
    return fields


def _key(row, fields):
    if not isinstance(row,Mapping):
        raise ValueError("records must be mappings")
    try:
        result=tuple(row[field] for field in fields)
    except KeyError:
        raise ValueError("record missing key field") from None
    try:
        hash(result)
    except TypeError:
        raise ValueError("key values must be hashable") from None
    if any(value!=value for value in result):
        raise ValueError("key values must be reflexive")
    return result


def _number(row, field):
    try:
        value=row[field]
    except KeyError:
        raise ValueError("record missing numeric field") from None
    if isinstance(value,bool) or not isinstance(value,Real):
        raise ValueError("numeric field must be finite real")
    try:
        value=float(value)
    except OverflowError:
        raise ValueError("numeric field must be finite real") from None
    if not math.isfinite(value):
        raise ValueError("numeric field must be finite real")
    return value


def group_numeric_summary(records, *, by, value):
    """Return per-key count, sum, mean, minimum and maximum in encounter order."""
    fields=_fields(by)
    groups={}
    for row in records:
        key=_key(row,fields)
        number=_number(row,value)
        if key not in groups:
            groups[key]=[0,Fraction(0),number,number]
        group=groups[key]
        group[0]+=1
        group[1]+=Fraction(number)
        group[2]=min(group[2],number)
        group[3]=max(group[3],number)
    result={}
    for key,(count,total,low,high) in groups.items():
        try:
            result[key]={"count":count,"sum":float(total),"mean":float(total/count),"min":low,"max":high}
        except OverflowError:
            raise ValueError("group sum exceeds finite float range") from None
    return result


def join_rows(left, right, *, on, how="inner"):
    """Yield pairs of records for inner, left or full joins.

    Duplicate keys expand to all matches. None is a regular key value, not SQL NULL.
    Unmatched sides are represented by None; source mappings are not modified.
    """
    if how not in ("inner","left","full"):
        raise ValueError("unsupported join type")
    fields=_fields(on)
    index={}
    right_rows=list(right)
    for position,row in enumerate(right_rows):
        index.setdefault(_key(row,fields),[]).append(position)
    matched=set()
    for row in left:
        positions=index.get(_key(row,fields),())
        if positions:
            for position in positions:
                matched.add(position)
                yield row,right_rows[position]
        elif how in ("left","full"):
            yield row,None
    if how=="full":
        for position,row in enumerate(right_rows):
            if position not in matched:
                yield None,row


def contingency_counts(records, *, row_field, column_field):
    """Return row labels, column labels and a dense count matrix in encounter order."""
    row_fields=_fields(row_field)
    column_fields=_fields(column_field)
    rows,columns={},{}
    counts={}
    for record in records:
        r,c=_key(record,row_fields),_key(record,column_fields)
        rows.setdefault(r,len(rows))
        columns.setdefault(c,len(columns))
        counts[r,c]=counts.get((r,c),0)+1
    return list(rows),list(columns),[[counts.get((r,c),0) for c in columns] for r in rows]


def deduplicate_rows(records, *, by, keep="first"):
    """Return one record per key, preserving the order of retained occurrences."""
    if keep not in ("first","last"):
        raise ValueError("keep must be first or last")
    fields=_fields(by)
    retained={}
    for row in records:
        key=_key(row,fields)
        if key in retained:
            if keep=="first":
                continue
            del retained[key]
        retained[key]=row
    return list(retained.values())


def grouped_lag(records, *, by, value, lag=1, default=None):
    """Return each row's earlier group value; caller must supply chronological order."""
    from collections import deque
    if type(lag) is not int or lag<1:
        raise ValueError("lag must be a positive integer")
    fields=_fields(by)
    groups={}
    result=[]
    for row in records:
        key=_key(row,fields)
        if value not in row:
            raise ValueError("record missing value field")
        history=groups.setdefault(key,deque(maxlen=lag))
        result.append(history[0] if len(history)==lag else default)
        history.append(row[value])
    return result


def grouped_rolling_mean(records, *, by, value, width, min_periods=None):
    """Causal per-group rolling mean including the current row."""
    from collections import deque
    if type(width) is not int or width<1:
        raise ValueError("width must be a positive integer")
    minimum=width if min_periods is None else min_periods
    if type(minimum) is not int or not 1<=minimum<=width:
        raise ValueError("min_periods must be within the window")
    fields=_fields(by)
    groups={}
    result=[]
    for row in records:
        key=_key(row,fields)
        number=Fraction(_number(row,value))
        if key not in groups:
            groups[key]=[deque(),Fraction(0)]
        window,total=groups[key]
        window.append(number)
        total+=number
        if len(window)>width:
            total-=window.popleft()
        groups[key][1]=total
        result.append(float(total/len(window)) if len(window)>=minimum else None)
    return result


def grouped_top_k(records, *, by, score, k):
    """Return top k finite-score records per group; earlier rows win ties."""
    from heapq import heappush,heapreplace
    if type(k) is not int or k<1:
        raise ValueError("k must be a positive integer")
    fields=_fields(by)
    groups={}
    for i,row in enumerate(records):
        key=_key(row,fields)
        number=_number(row,score)
        heap=groups.setdefault(key,[])
        entry=(number,-i,row)
        if len(heap)<k:
            heappush(heap,entry)
        elif entry[:2]>heap[0][:2]:
            heapreplace(heap,entry)
    return {key:[entry[2] for entry in sorted(heap,key=lambda x:x[:2],reverse=True)]
            for key,heap in groups.items()}

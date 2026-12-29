"""Ranking evaluation for graded and binary relevance sequences."""
import math
from numbers import Real


def ndcg_at_k(relevances, k: int) -> float:
    """Compute normalized discounted cumulative gain with linear relevance gains.

    Supply relevances in predicted rank order. The ideal ordering is descending
    relevance. All-zero gains return zero. Cutoffs larger than the list truncate.
    """
    if type(k) is not int or k < 1:
        raise ValueError("k must be a positive integer")
    values = []
    for value in relevances:
        if isinstance(value,bool) or not isinstance(value,Real):
            raise ValueError("relevances must be finite nonnegative numbers")
        try:
            value = float(value)
        except (OverflowError,ValueError):
            raise ValueError("relevances must be finite nonnegative numbers") from None
        if not math.isfinite(value) or value < 0:
            raise ValueError("relevances must be finite nonnegative numbers")
        values.append(value)
    if not values:
        raise ValueError("relevances cannot be empty")
    scale = max(values)
    if scale == 0:
        return 0.0
    from heapq import nlargest
    gains = [value/scale for value in values]
    def dcg(ordered):
        return math.fsum(gain/math.log2(rank+1) for rank,gain in enumerate(ordered,1))
    score = dcg(gains[:k])/dcg(nlargest(k,gains))
    return min(1.0,max(0.0,score))


def mean_reciprocal_rank(queries) -> float:
    """Average reciprocal rank of the first relevant result for each query.

    Each query is an iterable of boolean or 0/1 relevance labels in rank order.
    Queries with no relevant result, including empty queries, contribute zero.
    """
    scores = []
    for query in queries:
        first = 0
        for rank,label in enumerate(query,1):
            if type(label) not in (int,bool) or label not in (0,1):
                raise ValueError("relevance labels must be binary")
            if label and first == 0:
                first = rank
        scores.append(1/first if first else 0.0)
    if not scores:
        raise ValueError("at least one query is required")
    return math.fsum(scores)/len(scores)


def _binary_ranking(labels):
    values=list(labels)
    if any(type(x) not in (int,bool) or x not in (0,1) for x in values):
        raise ValueError("relevance labels must be binary")
    return values


def precision_recall_at_k(labels,k,*,total_relevant=None):
    """Return precision and recall at k; missing retrieved positions are truncated.

    If total_relevant is omitted, the supplied complete ranking defines recall's
    denominator. Zero retrieved/relevant items give zero for their metric.
    """
    if type(k) is not int or k<1:
        raise ValueError("k must be a positive integer")
    values=_binary_ranking(labels)
    available=sum(values)
    total=available if total_relevant is None else total_relevant
    if type(total) is not int or total<available:
        raise ValueError("total_relevant cannot be less than observed relevance")
    top=values[:k]
    hits=sum(top)
    return (hits/len(top) if top else 0.0,hits/total if total else 0.0)


def average_precision_at_k(labels,k,*,total_relevant=None):
    """Sum precisions at relevant ranks, normalized by min(k,total relevant)."""
    if type(k) is not int or k<1:
        raise ValueError("k must be a positive integer")
    values=_binary_ranking(labels)
    available=sum(values)
    total=available if total_relevant is None else total_relevant
    if type(total) is not int or total<available:
        raise ValueError("total_relevant cannot be less than observed relevance")
    hits=0
    precisions=[]
    for rank,label in enumerate(values[:k],1):
        if label:
            hits+=1
            precisions.append(hits/rank)
    denominator=min(k,total)
    return math.fsum(precisions)/denominator if denominator else 0.0


def mean_average_precision_at_k(queries,k):
    """Unweighted mean AP across complete ranked query labels."""
    if type(k) is not int or k<1:
        raise ValueError("k must be a positive integer")
    scores=[average_precision_at_k(query,k) for query in queries]
    if not scores:
        raise ValueError("at least one query is required")
    return math.fsum(scores)/len(scores)

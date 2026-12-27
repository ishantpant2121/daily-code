"""Combine scheduling and range queries to summarize proposed workloads."""
import json
from dynamic_programming import weighted_interval_schedule
from greedy import minimum_meeting_rooms
from range_queries.segment_tree import RangeAddSumTree


def summarize_workload(jobs, horizon):
    """Return single-worker reward and aggregate demand over integer slots."""
    if type(horizon) is not int or horizon < 0:
        raise ValueError("horizon must be a nonnegative integer")
    items = [tuple(job) for job in jobs]
    for start, end, reward in items:
        if (type(start) is not int or type(end) is not int
                or type(reward) is not int or not 0 <= start < end <= horizon):
            raise ValueError("jobs must have integer slots inside the horizon")
    reward, selected = weighted_interval_schedule(items)
    tree = RangeAddSumTree([0] * horizon)
    for start, end, _ in items:
        tree.add(start,end,1)
    return {
        "reward": reward,
        "selected": selected,
        "peak_rooms": minimum_meeting_rooms((start,end) for start,end,_ in items),
        "slot_load": [tree.query(slot,slot+1) for slot in range(horizon)],
        "total_busy_slots": tree.query(0,horizon),
    }


if __name__ == "__main__":
    print(json.dumps(summarize_workload([(0,3,6),(1,4,9),(3,5,7),(5,6,4)],6), indent=2))

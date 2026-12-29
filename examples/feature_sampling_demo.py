"""Demonstrate training-only feature transforms with a held-out sample."""
from feature_engineering import FrequencyEncoder, QuantileClipper, cyclic_encode
from sampling import stratified_sample_indices


def prepare_demo():
    rows = [("web", 2, 12), ("store", 8, 9), ("web", 9, 13),
            ("store", 24, 15), ("web", 6, 20), ("mobile", 12, 22)]
    labels = [0, 0, 0, 1, 1, 1]
    test = sorted(stratified_sample_indices(labels, 2, random_state=5))
    train = [i for i in range(len(rows)) if i not in set(test)]
    frequency = FrequencyEncoder().fit(rows[i][0] for i in train)
    clipper = QuantileClipper(0, 1).fit(rows[i][2] for i in train)

    def transform(indices):
        selected = [rows[i] for i in indices]
        counts = frequency.transform(row[0] for row in selected)
        cycles = cyclic_encode((row[1] for row in selected), 24)
        amounts = clipper.transform(row[2] for row in selected)
        return [[count, *cycle, amount] for count, cycle, amount in zip(counts, cycles, amounts)]

    return {"train_indices": train, "test_indices": test,
            "train_features": transform(train), "test_features": transform(test),
            "clip_bounds": clipper.bounds_}


if __name__ == "__main__":
    import json
    print(json.dumps(prepare_demo(), indent=2))

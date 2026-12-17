"""Shared task-profile helpers for tabular training."""

from __future__ import annotations

from datetime import datetime
import random


def split_three_way_indices(
    rows: list[dict[str, object]],
    profile: dict[str, object],
) -> tuple[list[int], list[int], list[int]]:
    """Split a tabular sample set by asset, chronology or IID strategy."""
    split = profile["split"]
    seed = int(split["seed"])
    train_fraction = float(split["train_fraction"])
    validation_fraction = float(split["validation_fraction"])
    strategy = split["strategy"]
    count = len(rows)
    if count < 3:
        raise ValueError("tabular training requires at least 3 data rows")

    if strategy == "chronological":
        time_column = profile["time_column"]
        if time_column is None:
            raise ValueError("chronological split requires time_column")
        try:
            indexed = sorted(
                range(count),
                key=lambda index: datetime.fromisoformat(
                    str(rows[index][time_column]).replace("Z", "+00:00")
                ),
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "chronological split values must be valid ISO 8601 timestamps"
            ) from error
        train_end = max(1, int(count * train_fraction))
        validation_end = max(
            train_end + 1,
            int(count * (train_fraction + validation_fraction)),
        )
        validation_end = min(validation_end, count - 1)
        return (
            indexed[:train_end],
            indexed[train_end:validation_end],
            indexed[validation_end:],
        )

    if strategy == "grouped_by_asset":
        group_column = profile["group_column"]
        if group_column is None:
            raise ValueError("grouped_by_asset split requires group_column")
        groups = sorted({str(row[group_column]) for row in rows})
        if len(groups) < 3:
            raise ValueError(
                "grouped_by_asset split requires at least 3 distinct groups"
            )
        random.Random(seed).shuffle(groups)
        train_end = max(1, int(len(groups) * train_fraction))
        validation_end = max(
            train_end + 1,
            int(len(groups) * (train_fraction + validation_fraction)),
        )
        validation_end = min(validation_end, len(groups) - 1)
        train_groups = set(groups[:train_end])
        validation_groups = set(groups[train_end:validation_end])
        test_groups = set(groups[validation_end:])
        train = [
            index
            for index, row in enumerate(rows)
            if str(row[group_column]) in train_groups
        ]
        validation = [
            index
            for index, row in enumerate(rows)
            if str(row[group_column]) in validation_groups
        ]
        test = [
            index
            for index, row in enumerate(rows)
            if str(row[group_column]) in test_groups
        ]
        if not train or not validation or not test:
            raise ValueError("grouped_by_asset split produced an empty partition")
        return train, validation, test

    if strategy not in {"stratified_random", "random_iid"}:
        raise ValueError(f"unsupported tabular split strategy: {strategy}")

    target_column = profile["target_column"]
    classes = sorted({float(row[target_column]) for row in rows})
    if len(classes) != 2:
        raise ValueError("binary classification requires exactly two target classes")

    train: list[int] = []
    validation: list[int] = []
    test: list[int] = []
    rng = random.Random(seed)
    for class_value in classes:
        indices = [
            index
            for index, row in enumerate(rows)
            if float(row[target_column]) == class_value
        ]
        rng.shuffle(indices)
        train_end = max(1, int(len(indices) * train_fraction))
        validation_end = max(
            train_end + 1,
            int(len(indices) * (train_fraction + validation_fraction)),
        )
        validation_end = min(validation_end, len(indices) - 1)
        train.extend(indices[:train_end])
        validation.extend(indices[train_end:validation_end])
        test.extend(indices[validation_end:])
    rng.shuffle(train)
    rng.shuffle(validation)
    rng.shuffle(test)
    if not train or not validation or not test:
        raise ValueError("stratified_random split produced an empty partition")
    return train, validation, test

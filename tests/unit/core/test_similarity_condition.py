"""Regression tests for non-scalar similarity conditions."""

import numpy as np
import pytest

from modularml import FeatureSet, SimilarityCondition
from modularml.samplers.paired_sampler import PairedSampler


@pytest.mark.unit
def test_exact_string_and_vector_scores():
    condition = SimilarityCondition()

    assert condition.score("red", "red") == 1
    assert condition.score("red", "RED") == 0
    assert condition.score([1, 2], np.array([1, 2])) == 1
    assert condition.score([1, 2], np.array([1, 3])) == 0
    assert condition.score([1, 2], np.array([[1, 2]])) == 0
    assert SimilarityCondition(mode="dissimilar").score([1, 2], [1, 3]) == 1


@pytest.mark.unit
def test_unbounded_tolerance_still_requires_comparable_values():
    condition = SimilarityCondition(tolerance=float("inf"))

    assert condition.score([1, 2], [5, 6]) == 1
    assert condition.score([1, 2], [1, 2, 3]) == 0
    assert condition.score("red", "blue") == 0


@pytest.mark.unit
@pytest.mark.parametrize("n_workers", [1, 2])
def test_sampler_combines_vector_distance_and_exact_strings(n_workers):
    source = FeatureSet.from_dict(
        label="SimilaritySamples",
        data={
            "vector": np.array([[0, 0], [3, 4], [0, 0], [5, 5]]),
            "group": np.array(["red", "red", "blue", "red"]),
        },
        feature_keys=["vector"],
        target_keys=[],
        tag_keys=["group"],
    )
    sampler = PairedSampler(
        {
            "features.vector.raw": SimilarityCondition(tolerance=5),
            "tags.group.raw": SimilarityCondition(),
        },
        source=source,
        max_pairs_per_anchor=None,
        n_workers=n_workers,
        show_progress=False,
    )

    samples = next(iter(sampler.build_samples().values()))
    pairs = set(
        zip(samples.role_indices["anchor"], samples.role_indices["pair"], strict=True),
    )
    assert pairs == {(0, 1), (1, 0), (1, 3), (3, 1)}

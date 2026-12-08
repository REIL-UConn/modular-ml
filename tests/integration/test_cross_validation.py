"""Integration tests for cross-validation with experiment phases."""

import numpy as np
import pytest

from modularml import CrossValidation, CVBinding
from modularml.core.data.featureset import FeatureSet
from modularml.core.experiment.experiment import Experiment
from modularml.core.experiment.phases.eval_phase import EvalPhase
from modularml.core.experiment.phases.fit_phase import FitPhase
from modularml.core.models.scikit_wrapper import ScikitModelWrapper
from modularml.core.topology.model_graph import ModelGraph
from modularml.core.topology.model_node import ModelNode

sklearn_linear = pytest.importorskip("sklearn.linear_model")


@pytest.mark.integration
def test_grouped_cross_validation_with_fit_phase_and_no_optimizer():
    """Restore a built graph after each fold and return all validation results."""
    exp = Experiment(label="grouped_fit_cv", registration_policy="overwrite")
    x = np.arange(24, dtype=float)
    fs = FeatureSet.from_dict(
        label="cells",
        data={"x": x, "y": 2 * x + 1, "cell_id": np.repeat(np.arange(6), 4)},
        feature_keys=["x"],
        target_keys=["y"],
        tag_keys=["cell_id"],
    )
    fs.split_random(ratios={"train": 0.5, "val": 0.5}, group_by="cell_id")
    node = ModelNode(
        label="regressor",
        upstream_ref=fs.reference(features="x", targets="y"),
        model=ScikitModelWrapper(
            sklearn_linear.LinearRegression(),
            training_mode="batch_fit",
        ),
    )
    graph = ModelGraph(label="graph", nodes=[node])
    graph.build()
    exp.execution_plan.add_phase(
        FitPhase.from_split(label="fit", split="train", active_nodes=[node]),
    )
    exp.execution_plan.add_phase(EvalPhase.from_split(label="eval", split="val"))

    cv = CrossValidation(
        bindings=CVBinding(fs, ["train", "val"], group_by="cell_id"),
        n_folds=3,
        experiment=exp,
    )
    results = cv.run(show_fold_progress=False)

    assert graph.is_built
    assert results.n_folds == 3
    for fold in range(results.n_folds):
        evaluation = results.get_fold(fold).get_phase_result("eval")
        predictions = evaluation.stacked_tensors(node, domain="outputs")
        targets = evaluation.stacked_tensors(node, domain="targets")
        assert len(predictions) == 8
        np.testing.assert_allclose(predictions.flatten(), targets.flatten(), rtol=1e-6)

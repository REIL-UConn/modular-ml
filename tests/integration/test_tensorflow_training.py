"""Integration tests for TensorFlow training through a ModelGraph."""

from unittest.mock import patch

import numpy as np
import pytest

from modularml import (
    AppliedLoss,
    EvalPhase,
    Experiment,
    FeatureSet,
    Loss,
    ModelGraph,
    ModelNode,
    Optimizer,
    TrainPhase,
)
from modularml.core.models.tensorflow_wrapper import TensorflowModelWrapper
from modularml.samplers import SimpleSampler
from modularml.utils.nn.backend import Backend

tf = pytest.importorskip("tensorflow")


@pytest.mark.integration
@pytest.mark.parametrize("global_optimizer", [True, False], ids=["graph", "node"])
def test_tensorflow_optimizer_updates_model_weights(global_optimizer):
    """Train a wrapped Keras model with Adam at either optimizer scope."""
    exp = Experiment(label="tensorflow_train", registration_policy="overwrite")
    fs = FeatureSet.from_dict(
        label="regression",
        data={"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]},
        feature_keys=["x"],
        target_keys=["y"],
    )
    fs.split_random(ratios={"train": 0.5, "val": 0.5})
    layer = tf.keras.layers.Dense(1, kernel_initializer="zeros")
    model = tf.keras.Sequential([layer])
    optimizer = Optimizer("adam", backend=Backend.TENSORFLOW)
    node = ModelNode(
        label="regressor",
        model=TensorflowModelWrapper(model=model, model_kwargs={}),
        upstream_ref=fs.reference(features="x", targets="y"),
        optimizer=None if global_optimizer else optimizer,
    )
    graph = ModelGraph([node], optimizer=optimizer if global_optimizer else None)
    graph.build()
    kernel_before = layer.kernel.numpy()

    phase = TrainPhase.from_split(
        label="train",
        split="train",
        sampler=SimpleSampler(batch_size=1),
        losses=[
            AppliedLoss(
                Loss("MeanSquaredError", backend=Backend.TENSORFLOW),
                on=node,
                inputs=["targets", "outputs"],
            ),
        ],
        n_epochs=1,
    )
    with patch.object(model, "call", wraps=model.call) as call:
        exp.run_phase(phase)

    training_modes = [entry.kwargs.get("training") for entry in call.call_args_list]
    assert training_modes == [True, True]

    assert np.all(layer.kernel.numpy() > kernel_before)
    assert int(optimizer.instance.iterations.numpy()) == 2

    evaluation = EvalPhase.from_split(
        label="eval",
        split="val",
        batch_size=1,
    )
    with patch.object(model, "call", wraps=model.call) as call:
        exp.run_phase(evaluation)

    evaluation_modes = [entry.kwargs.get("training") for entry in call.call_args_list]
    assert evaluation_modes == [False, False]

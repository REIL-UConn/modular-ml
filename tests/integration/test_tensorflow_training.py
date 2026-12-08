"""Integration tests for TensorFlow training through a ModelGraph."""

import numpy as np
import pytest

from modularml import (
    AppliedLoss,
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
def test_tensorflow_global_optimizer_updates_model_weights():
    """Train a wrapped Keras model with graph-level Adam."""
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
    node = ModelNode(
        label="regressor",
        model=TensorflowModelWrapper(model=model, model_kwargs={}),
        upstream_ref=fs.reference(features="x", targets="y"),
    )
    optimizer = Optimizer("adam", backend=Backend.TENSORFLOW)
    graph = ModelGraph([node], optimizer=optimizer)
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
    exp.run_phase(phase)

    assert np.all(layer.kernel.numpy() > kernel_before)
    assert int(optimizer.instance.iterations.numpy()) == 2

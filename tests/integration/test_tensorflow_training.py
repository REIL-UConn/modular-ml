"""Integration tests for TensorFlow model training and state."""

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
def test_tensorflow_resumes_from_disk_checkpoint(global_optimizer, tmp_path):
    """Train and resume a wrapped Keras model with Adam at either optimizer scope."""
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

    exp.set_checkpoint_dir(tmp_path)
    checkpoint = exp.save_checkpoint("after_two_updates")
    continuation = TrainPhase.from_split(
        label="resume",
        split="train",
        sampler=SimpleSampler(batch_size=2),
        losses=phase.losses,
        n_epochs=1,
    )
    exp.run_phase(continuation)
    uninterrupted_weights = model.get_weights()
    assert int(optimizer.instance.iterations.numpy()) == 3

    exp.restore_checkpoint(checkpoint)
    exp.run_phase(continuation)

    assert int(optimizer.instance.iterations.numpy()) == 3
    for restored, expected in zip(
        model.get_weights(),
        uninterrupted_weights,
        strict=True,
    ):
        np.testing.assert_array_equal(restored, expected)


@pytest.mark.integration
def test_tensorflow_wrapper_restores_all_weights_in_equivalent_model():
    """Preserve weights when layers share variable names and model names differ."""
    source = TensorflowModelWrapper(
        model=tf.keras.Sequential([tf.keras.layers.Dense(4), tf.keras.layers.Dense(1)]),
        model_kwargs={},
    )
    restored = TensorflowModelWrapper(
        model=tf.keras.Sequential([tf.keras.layers.Dense(4), tf.keras.layers.Dense(1)]),
        model_kwargs={},
    )
    source.build(input_shape=(2,))
    restored.build(input_shape=(2,))
    for index, variable in enumerate(source.model.variables, start=1):
        variable.assign(tf.fill(variable.shape, tf.cast(index, variable.dtype)))

    state = source.get_state()

    assert len(state["weights"]) == len(source.model.variables) == 4
    restored.set_state(state)
    for original, copied in zip(
        source.model.variables,
        restored.model.variables,
        strict=True,
    ):
        np.testing.assert_array_equal(original.numpy(), copied.numpy())
    inputs = tf.constant([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_allclose(source(inputs).numpy(), restored(inputs).numpy())


@pytest.mark.integration
def test_tensorflow_wrapper_restores_legacy_named_weights():
    """Load an existing snapshot whose original variable names were unique."""
    model = tf.keras.Sequential([tf.keras.layers.Dense(1)])
    wrapper = TensorflowModelWrapper(model=model, model_kwargs={})
    wrapper.build(input_shape=(2,))
    weights = {var.name: np.ones(var.shape) for var in model.variables}

    wrapper.set_state({"weights": weights})

    np.testing.assert_allclose(wrapper(tf.constant([[1.0, 2.0]])).numpy(), [[4.0]])


@pytest.mark.integration
@pytest.mark.parametrize("parameters_at_build", [True, False], ids=["eager", "lazy"])
def test_tensorflow_adam_checkpoint_continues_identically(parameters_at_build):
    """Restore iteration and moments before the first resumed update."""
    variable = tf.Variable([1.0, -2.0])
    optimizer = Optimizer("adam", backend=Backend.TENSORFLOW)
    optimizer.build()
    optimizer.step(grads=[tf.constant([0.3, -0.2])], variables=[variable])
    optimizer.step(grads=[tf.constant([-0.1, 0.5])], variables=[variable])

    state = optimizer.get_state()
    assert state["internal"]["weights"] is not None
    restored_variable = tf.Variable(variable.numpy())
    restored = Optimizer.from_config(optimizer.get_config())
    restored.set_state(state)
    restored.build(parameters=[restored_variable] if parameters_at_build else None)
    if parameters_at_build:
        assert int(restored.instance.iterations.numpy()) == 2

    grads = [tf.constant([0.6, -0.4])]
    optimizer.step(grads=grads, variables=[variable])
    restored.step(grads=grads, variables=[restored_variable])

    assert int(restored.instance.iterations.numpy()) == 3
    np.testing.assert_array_equal(restored_variable.numpy(), variable.numpy())


@pytest.mark.integration
def test_tensorflow_adam_restores_state_from_before_first_step():
    """Discard slots from later steps when rolling back to a fresh optimizer."""
    variable = tf.Variable([1.0, -2.0])
    initial_value = variable.numpy()
    optimizer = Optimizer("adam", backend=Backend.TENSORFLOW)
    optimizer.build()
    state = optimizer.get_state()
    grads = [tf.constant([0.3, -0.2])]
    optimizer.step(grads=grads, variables=[variable])
    first_update = variable.numpy()
    optimizer.step(grads=grads, variables=[variable])

    variable.assign(initial_value)
    optimizer.set_state(state)
    optimizer.step(grads=grads, variables=[variable])

    assert int(optimizer.instance.iterations.numpy()) == 1
    np.testing.assert_array_equal(variable.numpy(), first_update)

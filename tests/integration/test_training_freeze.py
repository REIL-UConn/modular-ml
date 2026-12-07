"""Regression tests for freeze state across training and evaluation."""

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
from modularml.callbacks.evaluation import Evaluation
from modularml.core.models.torch_wrapper import TorchModelWrapper
from modularml.samplers import SimpleSampler
from modularml.utils.nn.backend import Backend

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("global_optimizer", [False, True])
@pytest.mark.parametrize("freeze_encoder", [False, True])
def test_training_with_loss_on_head_only(global_optimizer, freeze_encoder):
    exp = Experiment(label="freeze_exp", registration_policy="overwrite")
    fs = FeatureSet.from_dict(
        label="data",
        data={"x": [1.0, 2.0, 3.0, 4.0], "y": [2.0, 4.0, 6.0, 8.0]},
        feature_keys=["x"],
        target_keys=["y"],
    )
    fs.split_random(ratios={"train": 0.5, "test": 0.5}, seed=0)

    def optimizer():
        return Optimizer("sgd", backend=Backend.TORCH, opt_kwargs={"lr": 0.01})

    def model():
        return TorchModelWrapper(
            model_class=torch.nn.Linear,
            model_kwargs={"in_features": 1, "out_features": 1},
            inject_input_shape_as="in_features",
            inject_output_shape_as="out_features",
        )

    encoder = ModelNode(
        "encoder",
        model(),
        fs,
        optimizer=None if global_optimizer else optimizer(),
    )
    head = ModelNode(
        "head",
        model(),
        encoder,
        optimizer=None if global_optimizer else optimizer(),
    )
    graph = ModelGraph(
        [encoder, head],
        optimizer=optimizer() if global_optimizer else None,
    )
    graph.freeze([encoder, head])
    graph.build()
    graph.build(force=True)
    graph.unfreeze([head] if freeze_encoder else [encoder, head])
    loss = AppliedLoss(
        Loss("mse", backend=Backend.TORCH),
        on=head,
        inputs=["outputs", "targets"],
    )
    evaluation = EvalPhase.from_split(
        label="eval",
        split="test",
        losses=[loss],
    )
    encoder_params = tuple(encoder.model.parameters())
    head_params = tuple(head.model.parameters())
    encoder_before = [param.detach().clone() for param in encoder_params]
    head_before = [param.detach().clone() for param in head_params]

    def check_eval_mode(module, _inputs, output):
        assert not module.training
        assert not output.requires_grad

    with head.model.model.register_forward_hook(check_eval_mode):
        exp.run_phase(evaluation)
    assert encoder.is_frozen == freeze_encoder
    assert all(param.requires_grad != freeze_encoder for param in encoder_params)
    assert not head.is_frozen
    assert head.model.model.training

    phase = TrainPhase.from_split(
        label="train",
        split="train",
        sampler=SimpleSampler(batch_size=2),
        losses=[loss],
        n_epochs=2,
        callbacks=[Evaluation(eval_phase=evaluation, run_on_start=True)],
    )
    exp.run_phase(phase)

    assert encoder.is_frozen == freeze_encoder
    encoder_updated = any(
        not torch.equal(param, before)
        for param, before in zip(encoder_params, encoder_before, strict=True)
    )
    assert encoder_updated == (global_optimizer and not freeze_encoder)
    assert any(
        not torch.equal(param, before)
        for param, before in zip(head_params, head_before, strict=True)
    )

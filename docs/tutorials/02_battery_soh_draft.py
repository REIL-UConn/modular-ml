# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.8
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Estimate Battery State of Health from Voltage Traces
#
# Compare three PyTorch models that estimate state of health (SOH) from a pair of
# charge and discharge voltage traces. Score them against a training-mean baseline
# and cross-validate the model with the lowest validation error by physical cell.
#
# For TensorFlow / Keras, JAX, or scikit-learn, see the
# [MLP backend companion](02_battery_soh_backends.ipynb).
#
# [Explore the pulse data](#1-explore-the-pulse-data) | [Prepare the data](#2-prepare-the-data) | [Train the models](#3-train-the-models) | [Interpret the results](#4-interpret-the-results) | [Cross-validate](#5-cross-validate-by-cell) | [Use your own data](#6-use-your-own-data)
#
# ### Before you start
#
# Use Python 3.12 and install the tutorial dependencies from PyPI in the Python
# environment you will use to run the notebook or script.
#
# ```sh
# python -m pip install --upgrade "modularml[torch,examples]"
# ```
#
# In a hosted notebook, run the same install with `%pip install --upgrade` in a
# notebook cell. Restart the kernel after installing and select that environment
# if you are running locally. Use the ModularML release that accompanies this
# tutorial or a newer release.
#
# Each tutorial can run on its own. Keep both notebooks in the same folder to
# follow the links between them. On the first run, the data cell needs internet
# access and creates `battery_soh_data` under the current working directory.
# Set `data_dir` in that cell to use a different writable location or reuse an
# existing download.
# When running the Python script on a machine without a display, set
# `MPLBACKEND=Agg` in the environment before launching Python.

# %% [markdown]
# ## 1. Explore the pulse data
#
# The dataset comes from [*Fine-tuning for rapid capacity estimation of lithium-ion batteries*](https://doi.org/10.1016/j.ensm.2025.104425). The loader pairs charge and discharge pulses from the same cell, cycling group, reference performance test, and state-of-charge setting. Each model input is two traces of 101 voltage measurements each. The label, `soh`, is capacity-based SOH in percent. A label of 100% represents the cell's reference capacity, and 80% represents 0.8 times that capacity. The notebook uses the SOH labels supplied with the study.

# %%
import pickle
import warnings
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from IPython.display import display
from sklearn.preprocessing import MinMaxScaler

from modularml import (
    AppliedLoss,
    CVBinding,
    CrossValidation,
    EvalPhase,
    Experiment,
    FeatureSet,
    Loss,
    ModelGraph,
    ModelNode,
    Optimizer,
    TrainPhase,
)
from modularml.models.torch import SequentialMLP
from modularml.samplers import SimpleSampler

# %% [markdown]
# ### Load the battery pulse data
#
# Load the NMC dataset. The first run downloads the study file. Later runs reuse the verified file.
# Each example contains a charge trace, a discharge trace, and a measured SOH.

# %%
DATA_URL = (
    "https://raw.githubusercontent.com/REIL-UConn/"
    "fine-tuning-for-rapid-soh-estimation/main/"
    "processed_data/UConn-ILCC-NMC/data_slowpulse_1.pkl"
)
DATA_SHA256 = "e2ce7e3b80204f8277c8561b73662e7e65f2c4da0cb04a143567c0823b940e38"
data_dir = Path("battery_soh_data")


def load_pulse_pairs(cache_dir):
    """Download the study data and return aligned charge and discharge traces."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    raw_file = cache_dir / "data_slowpulse_1.pkl"
    if raw_file.exists():
        payload = raw_file.read_bytes()
    else:
        print(f"Downloading NMC pulse data to {raw_file.resolve()}...")
        try:
            with urlopen(DATA_URL, timeout=60) as response:
                payload = response.read()
        except OSError as exc:
            raise RuntimeError(
                f"Download failed. Download {DATA_URL} and save it to {raw_file.resolve()}."
            ) from exc

    # Verify the published data file before reading its pickle.
    if sha256(payload).hexdigest() != DATA_SHA256:
        raise ValueError(f"Dataset checksum mismatch. Remove {raw_file.resolve()} and retry.")
    if not raw_file.exists():
        with TemporaryDirectory(dir=cache_dir) as temp_dir:
            staging_file = Path(temp_dir) / raw_file.name
            staging_file.write_bytes(payload)
            staging_file.replace(raw_file)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"numpy\.core\.", category=DeprecationWarning)
        raw = pickle.loads(payload)

    valid = (
        (raw["soc - coulomb"] >= 0)
        & (raw["soc - coulomb"] <= 100)
        & (raw["soh"] >= 0)
        & (raw["soh"] <= 100)
    )
    keys = ["cell_id", "group_id", "rpt", "soc"]
    pulse_keys = pd.DataFrame({key: raw[key] for key in keys})
    charge = pulse_keys.loc[valid & (raw["pulse_type"] == "chg")].assign(
        charge_row=lambda rows: rows.index
    )
    discharge = pulse_keys.loc[valid & (raw["pulse_type"] == "dchg")].assign(
        discharge_row=lambda rows: rows.index
    )
    pairs = charge.merge(discharge, on=keys, how="left", validate="many_to_one")
    if pairs["discharge_row"].isna().any():
        raise ValueError("Some charge pulses have no matching discharge pulse.")

    charge_rows = pairs["charge_row"].to_numpy(dtype=int)
    discharge_rows = pairs["discharge_row"].to_numpy(dtype=int)
    return {
        "chg_voltage": raw["voltage"][charge_rows],
        "dchg_voltage": raw["voltage"][discharge_rows],
        "soh": raw["soh"][charge_rows],
        "cell_id": raw["cell_id"][charge_rows],
        "expected_soc": raw["soc"][charge_rows],
    }


dataset = load_pulse_pairs(data_dir)
feature_keys = ["chg_voltage", "dchg_voltage"] #Keys for the feature columns
target_key = "soh" #Key for the target column
group_key = "cell_id" #Key for the grouping column
split_seed = 13
model_seed = 42

# %% [markdown]
# ### Preview the dataset
#
# Each table row represents one aligned pulse pair. Check the cell ID, expected state of charge (SOC), and measured SOH. SOC describes how full the cell is during the test. SOH describes how much capacity it retains.
#
# The DataFrame contains scalar fields for inspection. The two voltage traces stay in the original arrays, which the next section passes to `FeatureSet.from_dict()`.

# %%
#Preview the pulse pairs and their measured SOH
pulse_preview = pd.DataFrame(
    {
        "Cell ID": dataset[group_key],
        "Expected SOC (%)": dataset["expected_soc"],
        "Measured SOH (%)": dataset[target_key],
    }
)

print(f"{len(pulse_preview):,} pulse pairs from {pulse_preview['Cell ID'].nunique()} cells")
for key in feature_keys:
    print(f"{key}: {dataset[key].shape[1]} voltage samples per trace")
display(pulse_preview.head().round(1))

# %% [markdown]
# ### Plot one pulse pair
#
# Plot both traces from the first table row. The horizontal axis shows the sample index within each trace. The title shows that row's measured SOH, which is the target the model learns to estimate.

# %%
#Plot one charge/discharge pair and its measured SOH
example_row = 0
example_soh = float(dataset[target_key][example_row])

fig, ax = plt.subplots(figsize=(7, 3))
for key, label in zip(feature_keys, ("Charge", "Discharge"), strict=True):
    trace = dataset[key][example_row]
    ax.plot(trace, label=label)
ax.set(
    xlabel="Sample index",
    ylabel="Voltage (V)",
    title=f"One charge/discharge pair (SOH {example_soh:.1f}%)",
)
ax.legend()
fig.tight_layout()
plt.show()


# %% [markdown]
# ## 2. Prepare the data
#
# A `FeatureSet` distinguishes model inputs, targets, and tags. Here the cell ID is a tag used to group samples during splitting. Reserve test cells first, then divide the development cells into training and validation sets. A random split of individual pulses could put measurements from the same cell on both sides and give an overly optimistic estimate of performance on new cells.
#
# Keep the split seed fixed when comparing models. The requested ratios are approximate because each cell's samples move together.
#
# See [creating a FeatureSet](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/01_create_featureset.ipynb#creating-a-featureset) and [splitting data](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/01_create_featureset.ipynb#splitting-data).

# %%
def make_feature_set(data): #Register pulse data and split rows by physical cell.
    #Define a FeatureSet with the pulse data, feature keys, target key, and group key
    features = FeatureSet.from_dict(
        label="battery_pulses",
        data=data,
        feature_keys=feature_keys,
        target_keys=target_key,
        tag_keys=[group_key],
    )
    #Split the rows into development and test splits, then split the development rows into training and validation splits
    features.split_random(
        {"development": 0.8, "test": 0.2}, group_by=group_key, seed=split_seed #80% development, 20% to test
    )
    #Split the development rows into training and validation splits, with 2/3 for training and 1/3 for validation
    features.get_split("development").split_random(
        {"train": 2 / 3, "val": 1 / 3}, group_by=group_key, seed=split_seed #2/3 training, 1/3 validation
    )
    return features


# %% [markdown]
# The feature scaler treats the `(samples, 2, 101)` input as 202 columns, one per trace and time step, then restores the original shape. The target scaler gives the model a scaled SOH value to learn. Both scalers use training data to set their ranges, and ModularML records the transforms so they can be reused during evaluation.
#
# See [transforms and scaling](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/01_create_featureset.ipynb#transforms-and-scaling).

# %%
#Fit voltage and SOH scalers on the training rows.
def scale_features(features):
    #Fit the feature scaler on the training rows, treating the 2D traces as 202 columns.
    features.fit_transform(
        scaler=MinMaxScaler(),
        domain="features",
        keys=feature_keys,
        fit_to_split="train",
        merged_axes=(1, 2),
    )
    #Fit the target scaler on the training rows.
    features.fit_transform(
        scaler=MinMaxScaler(),
        domain="targets",
        keys=target_key,
        fit_to_split="train",
    )

# %% [markdown]
# **Prepare a fresh FeatureSet.** The `prepare_features()` helper creates a new `FeatureSet` and fits the scalers on the training rows. Each model calls this function to ensure that the same split and scaling rules are applied.

# %%

#Create a fresh FeatureSet and record its training-only scalers.
def prepare_features(data):
    features = make_feature_set(data)
    scale_features(features)
    return features


# %% [markdown]
# **Check the splits.** Compare the number of pulse pairs and physical cells in each split. A split can contain many pulse pairs even when it contains only a few distinct cells.

# %%
preview_experiment = Experiment(label="battery_split_preview", registration_policy="overwrite")
features = prepare_features(dataset)

for split in ("train", "val", "test"):
    view = features.get_split(split)
    cell_ids = view.get_tags(fmt="numpy", tags=group_key)
    print(f"{split:>5}: {len(view):,} pulse pairs from {np.unique(cell_ids).size} cells")

# %% [markdown]
# ## 3. Train the models
#
# Train three PyTorch regressors for 25 epochs with shuffled batches of 32.
# Each predicts scaled SOH during training. Evaluation reports RMSE in SOH
# percentage points using the original target scale.

# %%
hidden_width = 8
batch_size = 32
n_epochs = 25
learning_rate = 1e-3


# %% [markdown]
# ### Shared graph and evaluation code
#
# A `ModelNode` connects a regressor to the transformed voltages and SOH target through a `FeatureSet` reference. The `ModelGraph` checks shapes when it builds. The shared node name, `soh_regressor`, lets the same evaluation code retrieve predictions from every model.
#
# See [FeatureSet references](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/01_create_featureset.ipynb#references-for-model-graph-wiring) and [building a ModelGraph](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/03_create_modelgraph.ipynb#building-the-graph).

# %%
#Build a ModelGraph with one node for the regressor and its optimizer.
def build_graph(features, model, optimizer):
    node = ModelNode(
        label="soh_regressor", #Graph node label
        model=model, #Model instance
        upstream_ref=features.reference(
            features=feature_keys, targets=target_key, rep="transformed" #Use the transformed features and targets
        ),
    )
    graph = ModelGraph(label="soh_graph", nodes=[node], optimizer=optimizer) #Graph label and optimizer for the node
    graph.build() #Check shapes and connect the node to the features and targets
    return node


# %% [markdown]
# **Training and evaluation phases.** Train with mean squared error on scaled SOH. Each evaluation phase records predictions and targets for a named split.
#
# See [defining phases](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/05_create_experiment.ipynb#defining-phases) and [the execution plan](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/05_create_experiment.ipynb#the-execution-plan).

# %%
#Train a differentiable regressor with backend-matched MSE.
def make_train_phase(node):
    #Define the loss function for training, using mean squared error (MSE) on the scaled SOH target.
    loss = AppliedLoss(
        loss=Loss("mse", backend=node.backend),
        on=node.label,
        inputs=["outputs", "targets"],
    )
    #Define the training phase with shuffled batches of 32 rows for 25 epochs.
    return TrainPhase.from_split(
        label="train",
        split="train",
        sampler=SimpleSampler(batch_size=batch_size, shuffle=True, seed=model_seed),
        losses=[loss],
        n_epochs=n_epochs,
    )

# %% [markdown]
# **Add evaluation phases.** Each requested split gets an `EvalPhase` that records predictions and targets for later analysis. The label includes the split name, e.g., `eval_val` or `eval_test`.
# %%
# Add an evaluation phase for each requested split.
def add_eval_phases(experiment, splits):
    for split in splits:
        phase = EvalPhase.from_split(label=f"eval_{split}", split=split)
        experiment.execution_plan.add_phase(phase)


# %% [markdown]
# **Original units.** `unscale=True` uses the recorded target scaler to return predictions and targets in percent SOH. RMSE is then expressed in percentage points. An estimate of 83% against a measured 80% is an error of 3 percentage points.
#
# See [accessing results](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/09_use_cross_validation.ipynb#accessing-results).

# %%
#Return measured and predicted SOH in percent, one value per row.
def prediction_arrays(result):
    #Return measured and predicted SOH in percent, one value per row.
    measured = result.stacked_tensors(
        node="soh_regressor", domain="targets", fmt="np", unscale=True
    ).reshape(-1)
    #Return measured and predicted SOH in percent, one value per row.
    predicted = result.stacked_tensors(
        node="soh_regressor", domain="outputs", fmt="np", unscale=True
    ).reshape(-1)
    return measured, predicted

#Compute RMSE in SOH percentage points
def rmse(measured, predicted):
    return float(np.sqrt(np.mean((predicted - measured) ** 2)))

# %% [markdown]
# ### Three ways to read the same traces
#
# - **MLP** flattens both traces and uses two eight-unit hidden layers. Each voltage
#   measurement can have its own weight based on its position in the pulse.
# - **1D CNN** learns local voltage patterns with convolutions over time. Pooling
#   into four regions keeps coarse position information for the final prediction.
# - **GRU** reads the charge and discharge voltages together at each time step.
#   Its final hidden state summarizes how the voltage traces evolved.
#
# Every model returns one SOH estimate per pulse pair. ModularML wraps the custom
# PyTorch modules and checks their input and output shapes when building the graph.

# %%
def make_mlp():
    return SequentialMLP(output_shape=(1, 1), n_layers=3, hidden_dim=hidden_width)


def make_cnn():
    return nn.Sequential(
        nn.Conv1d(in_channels=len(feature_keys), out_channels=8, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.Conv1d(in_channels=8, out_channels=8, kernel_size=5, padding=2),
        nn.ReLU(),
        nn.AdaptiveAvgPool1d(4),
        nn.Flatten(),
        nn.Linear(8 * 4, 1),
    )


class PulseGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=len(feature_keys), hidden_size=8, batch_first=True)
        self.output = nn.Linear(8, 1)

    def forward(self, traces):
        # GRU expects (batch, time, channels).
        _, hidden = self.gru(traces.transpose(1, 2))
        return self.output(hidden[-1])


model_factories = {
    "MLP": make_mlp,
    "1D CNN": make_cnn,
    "GRU": PulseGRU,
}


# %% [markdown]
# **Fit and evaluate.** Give each architecture a fresh experiment and optimizer.
# All runs use the same cell splits, training-only scalers, Adam learning rate,
# and training budget. The architectures can have different parameter counts.

# %%
#Train and evaluate one model for each architecture.
def build_training_run(label, make_model):
    experiment = Experiment(label=label, registration_policy="overwrite")
    run_features = prepare_features(dataset)
    torch.manual_seed(model_seed)
    model = make_model()
    optimizer = Optimizer("adam", backend="torch", opt_kwargs={"lr": learning_rate})
    node = build_graph(run_features, model, optimizer)
    experiment.execution_plan.add_phase(make_train_phase(node))
    return experiment, run_features

#Results dictionary keyed by model name, each containing measured and predicted SOH for validation and test splits.
results_by_model = {}
for model_name, make_model in model_factories.items():
    experiment, _ = build_training_run(f"battery_{model_name.replace(' ', '_').lower()}", make_model)
    add_eval_phases(experiment, ("val", "test"))
    _, validation_result, test_result = experiment.run()
    results_by_model[model_name] = {
        "val": prediction_arrays(validation_result),
        "test": prediction_arrays(test_result),
    }


# %% [markdown]
# ## 4. Interpret the results
#
# **Compare all completed runs.** The table uses one metric for every model.
# The constant baseline predicts the mean SOH from the training rows. All three
# runs use the same split, so the baseline is shared. Use validation scores to
# choose a model and reserve test scores for the final check.

# %%
#Compute the mean SOH from the training rows for the baseline.
train_mean = features.get_split("train").get_targets(
    fmt="numpy", targets=target_key, rep="raw"
).mean()

score_rows = [
    {
        "Model": model,
        "Validation RMSE (pp)": rmse(*splits["val"]),
        "Test RMSE (pp)": rmse(*splits["test"]),
    }
    for model, splits in results_by_model.items()
]

# The first completed run supplies the measured targets for the shared split.
shared_targets = next(iter(results_by_model.values()))
score_rows.append(
    {
        "Model": "Training-mean baseline",
        "Validation RMSE (pp)": rmse(shared_targets["val"][0], train_mean),
        "Test RMSE (pp)": rmse(shared_targets["test"][0], train_mean),
    }
)
scores = pd.DataFrame(score_rows).sort_values("Validation RMSE (pp)")
display(scores.round(2))
best_model = min(results_by_model, key=lambda name: rmse(*results_by_model[name]["val"]))
print(f"Lowest validation RMSE among the PyTorch models: {best_model}")

# %% [markdown]
# Set `plot_split` to "val" for validation or "test" for held-out cells.
# Every dot is one pulse pair. Points above the diagonal overestimate SOH.
# All panels use the same axis limits so you can compare their errors directly.

# %%
plot_split = "val"
result_arrays = [
    values for splits in results_by_model.values() for values in splits[plot_split]
]
limits = (
    min(values.min() for values in result_arrays),
    max(values.max() for values in result_arrays),
)

fig, axes = plt.subplots(
    1, len(results_by_model), figsize=(12, 4), sharex=True, sharey=True, squeeze=False
)
for ax, (model_name, splits) in zip(axes[0], results_by_model.items(), strict=True):
    measured, predicted = splits[plot_split]
    ax.scatter(measured, predicted, s=12, alpha=0.4)
    ax.plot(limits, limits, "k--", linewidth=1)
    ax.set(
        title=f"{model_name} | RMSE {rmse(measured, predicted):.2f} pp",
        xlim=limits,
        ylim=limits,
    )
    ax.set_aspect("equal", adjustable="box")
fig.supxlabel("Measured SOH (%)")
fig.supylabel("Predicted SOH (%)")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 5. Cross-validate by cell
#
# Cross-validate the architecture with the lowest fixed-split validation RMSE.
#
# Grouped cross-validation pools the development splits and rotates which cells are used for validation. ModularML replays the recorded scalers and refits them on each fold's training rows. Start with a fresh experiment and report validation RMSE across folds. Cross-validation scores only the development cells.
#
# A large spread in validation RMSE suggests that the choice of cells affects performance. Use the validation results when choosing a model for your own project, and reserve test evaluation for the final check.
#
# See [binding a FeatureSet](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/09_use_cross_validation.ipynb#cvbinding) and [working with cross-validation results](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/09_use_cross_validation.ipynb#accessing-results).

# %%
cv_experiment, cv_features = build_training_run("battery_cv", model_factories[best_model])
add_eval_phases(cv_experiment, ("val",))

cv = CrossValidation(
    bindings=CVBinding(fs=cv_features, source_splits=["train", "val"], group_by=group_key),
    n_folds=3,
    seed=split_seed,
    experiment=cv_experiment,
)
cv_results = cv.run()

# %% [markdown]
# **Read the fold scores.** Each fold has its own validation cells. The mean below gives each fold equal weight. Read it alongside the individual scores to see whether the result depends on which cells are held out.

# %%
fold_scores = []
for label in cv_results.fold_labels:
    validation = cv_results.get_fold(label).get_eval_result("eval_val")
    score = rmse(*prediction_arrays(validation))
    fold_scores.append(score)
    print(f"{label}: {score:.2f} pp")
print(f"{best_model} mean fold RMSE: {np.mean(fold_scores):.2f} pp")

# %% [markdown]
# ## 6. Use your own data
#
# 1. **Define a row.** For another battery dataset, build a dictionary with one row per aligned pulse pair, two numeric arrays of shape `(n_rows, n_timesteps)`, a one-dimensional SOH target, and one grouping ID per row. Keep the target and pulse pair aligned and document how reference capacity was measured.
# 2. **Choose the group you want to generalize to.** Use physical cell ID for unseen-cell performance. If your application needs to generalize to whole production lots, split by lot. Check that each development fold has enough distinct groups before increasing the fold count.
# 3. **Adapt features and preprocessing together.** Update `feature_keys`, `target_key`, and `group_key` before creating the FeatureSet. If measurements have different lengths, align them to a common time grid before stacking them. Check the feature axes before reusing `merged_axes` and inspect one transformed batch before training.
# 4. **Match the model to the target.** Every model here emits one scalar per row. If you predict several quantities, update the output shape, loss, and metric together. For a single SOH target, start by scoring the constant baseline, then compare the neural models on validation cells.
#
# 5. **Reuse the evaluation.** Add a model factory to `model_factories` to train
#    another architecture on the same splits and include it in the results table.
#
# For branched models or multiple data inputs, see [creating a ModelGraph](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/03_create_modelgraph.ipynb#creating-a-modelgraph).

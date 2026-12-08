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
# # Battery SOH with TensorFlow, JAX, or scikit-learn
#
# Fit an MLP to predict battery state of health from charge and discharge voltage
# traces. Each backend uses the same cell-level splits, training-only scaling,
# and two eight-unit hidden layers as the MLP in the
# [PyTorch battery SOH tutorial](02_battery_soh_draft.ipynb).
#
# [TensorFlow / Keras](#tensorflow--keras) | [JAX](#jax) | [scikit-learn](#scikit-learn) | [Compare results](#4-interpret-the-results)
#
# ### Before you start
#
# Use Python 3.12 and install the tutorial dependencies from PyPI in the Python
# environment you will use to run the notebook or script.
#
# ```sh
# python -m pip install --upgrade "modularml[examples]"
# ```
#
# In a hosted notebook, run the same install with `%pip install --upgrade` in a
# notebook cell. Restart the kernel after installing and select that environment
# if you are running locally. Use the ModularML release that accompanies this
# tutorial or a newer release.
#
# The base install includes scikit-learn. For the other backends, also install
# the corresponding package in the same environment.
#
# | Backend | Additional install command |
# | --- | --- |
# | TensorFlow / Keras | `python -m pip install tensorflow` |
# | JAX | `python -m pip install --upgrade "modularml[jax]"` |
#
# Run sections 1?3 up through the shared code, then your backend section and
# the results. Run All also fits the scikit-learn MLP and skips the optional
# examples if their dependencies are missing.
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
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.preprocessing import MinMaxScaler

from modularml import (
    AppliedLoss,
    EvalPhase,
    Experiment,
    FeatureSet,
    FitPhase,
    Loss,
    ModelGraph,
    ModelNode,
    Optimizer,
    TrainPhase,
)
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
# **Prepare a fresh FeatureSet.** The `prepare_features()` helper creates a new `FeatureSet` and fits the scalers on the training rows. Each backend example calls this function to ensure that the same split and scaling rules are applied.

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
# ## 3. Train an MLP
#
# Each backend uses the same Adam learning rate and training budget. The
# frameworks manage weight initialization and batch order independently.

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
def build_graph(features, model, optimizer=None):
    node = ModelNode(
        label="soh_regressor", #Graph node label
        model=model, #Model instance
        upstream_ref=features.reference(
            features=feature_keys, targets=target_key, rep="transformed" #Use the transformed features and targets
            #features=feature_keys, targets=target_key, rep="raw" #Use the raw features and targets
        ),
    )
    graph = ModelGraph(label="soh_graph", nodes=[node], optimizer=optimizer) #Graph label and optimizer for the node
    graph.build() #Check shapes and connect the node to the features and targets
    return node


# %% [markdown]
# **Training and evaluation phases.** JAX uses `TrainPhase` with shuffled batches of 32 rows for 25 epochs. `AppliedLoss` compares the regressor's output and target using mean squared error on scaled SOH. An `EvalPhase` collects predictions on each named split. Scikit-learn uses its own fitting phase, and Keras fits before the evaluation phases run.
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
# Each backend records its validation and test arrays in `results_by_backend`.
# The comparison and plot below use that same collection.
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

results_by_backend = {}


def record_results(backend, validation, test):
    """Save measured and predicted SOH by backend and split."""
    splits = {
        "val": prediction_arrays(validation),
        "test": prediction_arrays(test),
    }
    results_by_backend[backend] = splits
    print(f"{backend} validation RMSE: {rmse(*splits['val']):.2f} pp")
    print(f"{backend} test RMSE:       {rmse(*splits['test']):.2f} pp")


# %% [markdown]
# ### TensorFlow / Keras
#
# Install TensorFlow using the TensorFlow install command in **Before you start**. The [TensorFlow installation guide](https://www.tensorflow.org/install/pip) describes platform requirements.
#
# **Define the model.** Keras gets the voltage input shape from the transformed training array. Its graph flattens both traces, applies two eight-unit ReLU layers, and returns a single SOH estimate per row. This example uses Keras for fitting and ModularML for evaluation.
#
# See [the model hierarchy](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/02_create_modelnode.ipynb#the-model-hierarchy).

# %%
#Build and compile a Keras MLP for flattened voltage inputs.
def make_keras_mlp(input_shape):
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=input_shape),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(hidden_width, activation="relu"),
            tf.keras.layers.Dense(hidden_width, activation="relu"),
            tf.keras.layers.Dense(1),
        ]
    )
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss="mse") #Adam optimizer with learning rate 1e-3
    return model


# %% [markdown]
# **Fit on training rows.** Read transformed arrays from the training split only. Reshape the target to one scalar column per row to match the model output. This calls Keras directly with the same number of epochs and batch size as the PyTorch example.
#
# See [accessing data from a FeatureSet](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/01_create_featureset.ipynb#accessing-data).

# %%
#Fit Keras on the transformed training split.
def fit_keras_mlp(features):
    import tensorflow as tf

    tf.keras.utils.set_random_seed(model_seed) #Utilize set seed for reproducability
    train = features.get_split("train") #Get the training split from the FeatureSet
    x_train = train.get_features(fmt="numpy", features=feature_keys, rep="transformed") #Get the transformed features from the training split
    y_train = train.get_targets(
        fmt="numpy", targets=target_key, rep="transformed" #Get the transformed targets from the training split
    ).reshape(-1, 1)
    model = make_keras_mlp(x_train.shape[1:])
    model.fit(x_train, y_train, batch_size=batch_size, epochs=n_epochs, verbose=0)
    return model


# %% [markdown]
# **Evaluate the fitted model.** Wrap the trained Keras model and connect it to the same transformed FeatureSet. The TensorFlow node receives an optimizer when its graph builds. The plan contains only evaluation phases, so that optimizer takes no training steps.

# %%
#Run ModularML evaluation phases with the fitted Keras model.
def evaluate_keras_mlp(experiment, keras_features, model):
    from modularml.core.models import TensorflowModelWrapper #Wrap the Keras model for ModularML
    keras_node = ModelNode(
        label="soh_regressor",
        model=TensorflowModelWrapper(model=model, model_kwargs={}),
        upstream_ref=keras_features.reference(
            features=feature_keys, targets=target_key, rep="transformed"
        ),
        optimizer=Optimizer("adam", backend="tensorflow", opt_kwargs={"learning_rate": learning_rate}),
    )
    ModelGraph(label="soh_graph", nodes=[keras_node]).build() #Build the graph node connecting the model to the features and targets
    add_eval_phases(experiment, ("val", "test")) #Add evaluation phases for validation and test to the experiment's execution plan
    return experiment.run() #Run the experiment and capture the results for validation and testing splits


if find_spec("tensorflow") is not None:
    keras_experiment = Experiment(label="battery_tensorflow", registration_policy="overwrite")
    keras_features = prepare_features(dataset)
    keras_model = fit_keras_mlp(keras_features)
    keras_validation, keras_test = evaluate_keras_mlp(
        keras_experiment, keras_features, keras_model
    )
    record_results("TensorFlow", keras_validation, keras_test)
else:
    print("TensorFlow is missing. See the TensorFlow install command in Before you start.")


# %% [markdown]
# ### JAX
#
# Install both JAX and Optax using the JAX extra shown in **Before you start**. This section checks for both packages before fitting the model.
#
# **Define the model.** JAX represents the model as an initializer and a forward function. The initializer receives a one-row dummy batch and uses its size to set the first layer's input width. It creates a weight matrix and bias vector for each layer. The forward function flattens each row, applies ReLU after the hidden layers, and returns an array of shape `(batch, 1)`. `JaxModelWrapper` gives ModularML access to the parameters that Optax Adam updates.
#
# See [JAX models](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/02_create_modelnode.ipynb#jax-models).

# %%
#Return a functional JAX MLP and Optax Adam configuration.
def make_jax_mlp():
    import jax
    import jax.numpy as jnp

    from modularml import JaxModelWrapper
    #Define the model initializer and forward function for a JAX MLP.
    def initialize(key, example):
        widths = (example.size, hidden_width, hidden_width, 1)
        keys = jax.random.split(key, len(widths) - 1)
        return tuple(
            (jax.nn.initializers.glorot_uniform()(layer_key, (n_in, n_out)), jnp.zeros(n_out))
            for layer_key, n_in, n_out in zip(keys, widths[:-1], widths[1:], strict=True)
        )
    #Flatten the traces and apply the MLP to return a scalar output per row.
    def predict(params, traces): 
        values = traces.reshape((traces.shape[0], -1))
        for weight, bias in params[:-1]:
            values = jax.nn.relu(values @ weight + bias)
        weight, bias = params[-1]
        return values @ weight + bias

    model = JaxModelWrapper(predict, init_fn=initialize, seed=model_seed) #Wrap the JAX model for ModularML
    optimizer = Optimizer("adam", backend="jax", opt_kwargs={"learning_rate": learning_rate})
    return model, optimizer


# %% [markdown]
# **Fit and evaluate.** Create a fresh experiment so the JAX graph has its own model and optimizer state. It uses the same split seed, scaling rules, and phase configuration as PyTorch. The shared training helper selects the JAX implementation of mean squared error from the node's backend.

# %%
if find_spec("jax") is not None and find_spec("optax") is not None:
    jax_experiment = Experiment(label="battery_jax", registration_policy="overwrite")
    jax_features = prepare_features(dataset)
    jax_model, jax_optimizer = make_jax_mlp()
    jax_node = build_graph(jax_features, jax_model, jax_optimizer)
    jax_experiment.execution_plan.add_phase(make_train_phase(jax_node))
    add_eval_phases(jax_experiment, ("val", "test"))
    _, jax_validation, jax_test = jax_experiment.run()
    record_results("JAX", jax_validation, jax_test)
else:
    print("JAX or Optax is missing. Install the ModularML JAX extra in this kernel.")


# %% [markdown]
# ### Scikit-learn
#
# **Define the model.** `MLPRegressor` uses the same two eight-unit ReLU
# hidden layers as the other examples and returns one SOH estimate per row.
# The ModularML wrapper flattens the two traces into a feature row. The
# adapter below also flattens the single target column to the one-dimensional
# array expected by scikit-learn. Scikit-learn is installed with ModularML.
#
# See [scikit-learn models](https://github.com/REIL-UConn/modular-ml/blob/main/docs/how_to/02_create_modelnode.ipynb#scikit-learn-models).

# %%
#Return a scikit-learn MLP with its own Adam training loop.
def make_scikit_mlp():
    from sklearn.neural_network import MLPRegressor

    from modularml.core.models import ScikitModelWrapper

    #Wrap the scikit-learn MLP to flatten the single target column to a 1D array.
    class ScalarTargetWrapper(ScikitModelWrapper):
        def fit(self, x, y):
            return super().fit(x, y.reshape(-1))

    model = MLPRegressor(
        hidden_layer_sizes=(hidden_width, hidden_width),
        activation="relu",
        solver="adam",
        batch_size=batch_size,
        learning_rate_init=learning_rate,
        alpha=0.0,
        max_iter=n_epochs,
        n_iter_no_change=n_epochs,
        random_state=model_seed,
    )
    return ScalarTargetWrapper(model, training_mode="batch_fit")


# %% [markdown]
# **Fit and evaluate.** `FitPhase` passes the full training split to
# `MLPRegressor.fit()`. Scikit-learn manages its own Adam optimizer and
# mini-batches. The shared epoch budget determines when we stop training.
# Scikit-learn may report that it reached the iteration limit before the loss converged.

# %%
scikit_experiment = Experiment(label="battery_scikit", registration_policy="overwrite")
scikit_features = prepare_features(dataset)
scikit_node = build_graph(scikit_features, make_scikit_mlp())
fit = FitPhase.from_split(label="fit", split="train", active_nodes=[scikit_node])
scikit_experiment.execution_plan.add_phase(fit)
add_eval_phases(scikit_experiment, ("val", "test"))
_, scikit_validation, scikit_test = scikit_experiment.run()
record_results("scikit-learn", scikit_validation, scikit_test)

# %% [markdown]
# ## 4. Interpret the results
#
# **Compare all completed runs.** The table uses one metric for every backend.
# The constant baseline predicts the mean SOH from the training rows. All completed
# runs use the same split, so the baseline is shared. Use validation scores to
# choose a model and reserve test scores for the final check.

# %%
train_mean = features.get_split("train").get_targets(
    fmt="numpy", targets=target_key, rep="raw"
).mean()

score_rows = [
    {
        "Backend": backend,
        "Validation RMSE (pp)": rmse(*splits["val"]),
        "Test RMSE (pp)": rmse(*splits["test"]),
    }
    for backend, splits in results_by_backend.items()
]

# The first completed run supplies the measured targets for the shared split.
shared_targets = next(iter(results_by_backend.values()))
score_rows.append(
    {
        "Backend": "Training-mean baseline",
        "Validation RMSE (pp)": rmse(shared_targets["val"][0], train_mean),
        "Test RMSE (pp)": rmse(shared_targets["test"][0], train_mean),
    }
)
display(pd.DataFrame(score_rows).round(2))

# %% [markdown]
# **Switch the backend or split.** Change `plot_backend` to any name in the
# list printed below, then rerun this cell. Set `plot_split` to `"val"` to
# inspect validation predictions or `"test"` for held-out test predictions.
# This uses saved predictions from the selected run without retraining it.
#
# Every dot is one pulse pair. Points above the diagonal overestimate SOH.
# Points below it underestimate SOH. For the selected split, all backend
# plots use the same axis limits.

# %%
print(f"Available backends: {', '.join(results_by_backend)}")
plot_backend = next(iter(results_by_backend))
plot_split = "test"

if plot_backend not in results_by_backend:
    raise ValueError(f"Run the {plot_backend} example first or choose a listed backend.")
if plot_split not in ("val", "test"):
    raise ValueError('Choose "val" or "test" for plot_split.')

measured, predicted = results_by_backend[plot_backend][plot_split]
result_arrays = [
    values for splits in results_by_backend.values() for values in splits[plot_split]
]
limits = (
    min(values.min() for values in result_arrays),
    max(values.max() for values in result_arrays),
)

#Plot measured vs predicted SOH for the selected backend and split.
fig, ax = plt.subplots(figsize=(4.5, 4.5))
ax.scatter(measured, predicted, s=16, alpha=0.55)
ax.plot(limits, limits, "k--", linewidth=1)
ax.set(
    xlabel="Measured SOH (%)",
    ylabel="Predicted SOH (%)",
    title=f"{plot_backend} | {plot_split} RMSE {rmse(measured, predicted):.2f} pp",
    xlim=limits,
    ylim=limits,
)
ax.set_aspect("equal", adjustable="box")
fig.tight_layout()
plt.show()


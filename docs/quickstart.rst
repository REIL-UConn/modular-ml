Quickstart Example
==================

Train a PyTorch model to estimate a battery cell's state of health (SOH) from
short charge and discharge voltage traces. The example runs on a CPU and
generates its own data. Run the Python blocks in order in the same session.

Install ModularML
-----------------

In a Python 3.10 or newer environment, install ModularML with its PyTorch extra.

.. code-block:: console

   python -m pip install "modularml[torch]"

Generate battery-like data
--------------------------

Each sample has four readings per voltage trace and one SOH target. SOH is
represented as a fraction, so 0.90 means 90% state of health. The generated
traces depend on SOH and include a little noise. They are for learning the
workflow.

.. code-block:: python

   import numpy as np
   import torch

   rng = np.random.default_rng(42)
   torch.manual_seed(42)

   n_samples = 128
   soh = rng.uniform(0.70, 1.00, size=(n_samples, 1))
   time = np.linspace(0, 1, 4)
   charge = 3.6 + 0.20 * time + 0.6 * (soh - 0.85)
   discharge = 3.5 - 0.20 * time + 0.8 * (soh - 0.85)
   data = {
       "chg_voltage": (charge + rng.normal(0, 0.01, charge.shape)).astype("float32"),
       "dchg_voltage": (discharge + rng.normal(0, 0.01, discharge.shape)).astype("float32"),
       "soh": soh.astype("float32"),
   }

Use a CSV instead
-----------------

This section is optional. Continue to **Build the experiment** to train
directly on the generated arrays.

``battery_pulses.csv`` is a local example file you can create from the
synthetic traces above. Run the following block once to write it in your
current directory. It uses exclusive creation to protect any existing
file with that name.

.. code-block:: python

   import pandas as pd

   columns = {
       **{f"chg_v{i}": data["chg_voltage"][:, i] for i in range(4)},
       **{f"dchg_v{i}": data["dchg_voltage"][:, i] for i in range(4)},
       "soh": data["soh"].ravel(),
   }
   pd.DataFrame(columns).to_csv("battery_pulses.csv", index=False, mode="x")

You can also supply your own CSV. Use one pulse pair per row, four columns
per trace in time order, and an ``soh`` column containing fractions. Set
the path below to your file. This replaces ``data`` for the rest of the
quickstart.

.. code-block:: python

   import pandas as pd

   pulses = pd.read_csv("battery_pulses.csv")
   data = {
       "chg_voltage": pulses[[f"chg_v{i}" for i in range(4)]].to_numpy(dtype="float32"),
       "dchg_voltage": pulses[[f"dchg_v{i}" for i in range(4)]].to_numpy(dtype="float32"),
       "soh": pulses[["soh"]].to_numpy(dtype="float32"),
   }

For other column layouts, see
:ref:`how to create a FeatureSet from your data <01-create-featureset-creating-a-featureset>`.
For measured battery pulse data, see the dataset setup in the
:doc:`Battery Health Estimation Tutorial <tutorials/battery_modeling>`.

Build the experiment
--------------------

The ``FeatureSet`` identifies the inputs and target and holds the train and test
splits. The ``ModelGraph`` connects the data to one small neural network.
Create the ``Experiment`` first so the feature set and graph register in its
context.

See how to
:ref:`create an Experiment <05-create-experiment-creating-an-experiment>`,
:ref:`change the split <01-create-featureset-splitting-data>`,
:ref:`add a model <02-create-modelnode-creating-a-modelnode>`, or
:ref:`build a ModelGraph <03-create-modelgraph-building-the-graph>`.

.. code-block:: python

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
   from modularml.models.torch import SequentialMLP
   from modularml.samplers import SimpleSampler

   experiment = Experiment(label="battery_quickstart", registration_policy="overwrite")
   feature_keys = ["chg_voltage", "dchg_voltage"]
   features = FeatureSet.from_dict(
       label="battery_pulses",
       data=data,
       feature_keys=feature_keys,
       target_keys="soh",
   )
   features.split_random(ratios={"train": 0.8, "test": 0.2}, seed=42)

   model = ModelNode(
       label="soh_model",
       model=SequentialMLP(output_shape=(1, 1), hidden_dim=16),
       upstream_ref=features.reference(features=feature_keys, targets="soh", rep="raw"),
   )
   graph = ModelGraph(
       label="battery_graph",
       nodes=[model],
       optimizer=Optimizer("adam", opt_kwargs={"lr": 0.01}, backend="torch"),
   )
   graph.build()

Train and evaluate
------------------

Train on the ``train`` split and measure the error on the held-out ``test``
split. Both phases explicitly use the CPU.

See how to
:ref:`define training and evaluation phases <05-create-experiment-defining-phases>`
and :ref:`run the execution plan <05-create-experiment-running-the-full-execution-plan>`.

.. code-block:: python

   loss = AppliedLoss(
       loss=Loss("mse", backend="torch"),
       on="soh_model",
       inputs=["outputs", "targets"],
   )
   train = TrainPhase.from_split(
       label="train",
       split="train",
       sampler=SimpleSampler(batch_size=16, shuffle=True, seed=42),
       losses=[loss],
       n_epochs=15,
       accelerator="cpu",
   )
   evaluate = EvalPhase.from_split(
       label="evaluate",
       split="test",
       losses=[loss],
       accelerator="cpu",
   )
   experiment.execution_plan.add_phase(train)
   experiment.execution_plan.add_phase(evaluate)
   _, evaluation = experiment.run()

   actual = evaluation.stacked_tensors(node="soh_model", domain="targets", fmt="np")
   predicted = evaluation.stacked_tensors(node="soh_model", domain="outputs", fmt="np")
   mae = np.mean(np.abs(actual.reshape(-1) - predicted.reshape(-1)))
   print(f"Test MAE: {100 * mae:.2f} percentage points across {actual.size} samples")

Look for a final line like ``Test MAE: 6.74 percentage points across 26 samples``.
It reports the average absolute difference between predicted and actual SOH.
The exact error may vary by PyTorch version.

Next steps
----------

* :ref:`Use your own dataset <01-create-featureset-creating-a-featureset>`
  by mapping your data columns to features, targets, and tags.
* :doc:`Understand the architecture <explanation/architecture_overview>`
  to see how the data, model graph, and experiment fit together.

If multiple rows come from the same physical cell, keep its identifier as a
tag and split by cell. The :doc:`Battery Health Estimation Tutorial <tutorials/battery_modeling>`
shows how to group splits by ``cell_id`` and run cross-validation on measured
battery data.

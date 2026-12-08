==========================================
Migrate an existing pipeline to ModularML
==========================================

Give your agent the training entry point, installed ModularML version,
dataset schema, saved split membership, preprocessing steps, model
configuration, and baseline evaluation. Include the prediction format,
metric units, and tolerance you expect the migration to meet.

Map the existing pipeline
-------------------------

#. Create an ``Experiment`` before constructing the objects for the migrated
   run. Create a ``FeatureSet`` from the existing data and map its inputs,
   targets, and sample identifiers to features, targets, and tags. See
   :doc:`the FeatureSet guide <01_create_featureset>`.
#. Carry over the original split assignments. For example, store them as a
   ``split`` tag and use ``split_by_condition()`` to register the same train and
   test rows. Preserve group boundaries and fit transforms on the same
   training rows as the baseline. See
   :ref:`the splitting guide <01-create-featureset-splitting-data>`.
#. Choose the model adapter and training phase below. Keep the original
   preprocessing, objective, and evaluation metric, including thresholds,
   sample weights, and inverse scaling where applicable.

Choose the backend
------------------

The snippets assume you have already imported your original model or
estimator. Each sets ``model`` and ``optimizer`` for the shared graph below.
The ``TrainPhase`` paths also set an example regression objective.
The optimizer settings shown are examples. Carry over your baseline settings
for a parity check.

PyTorch
~~~~~~~

Pass your existing ``torch.nn.Module`` directly to ``ModelNode`` and use
``TrainPhase`` with the PyTorch loss and optimizer. Move batching, epochs,
and evaluation into the corresponding ModularML phases.

.. code-block:: python

   from modularml import Loss, Optimizer

   model = torch_module
   backend = "torch"
   optimizer = Optimizer("adam", backend=backend, opt_kwargs={"lr": 0.001})
   objective = Loss("mse", backend=backend)

TensorFlow and Keras
~~~~~~~~~~~~~~~~~~~~

On Windows or Linux, install TensorFlow in the same environment as ModularML
with ``python -m pip install tensorflow``. The ModularML TensorFlow extra
installs TensorFlow on macOS only.

Pass your existing ``tf.keras.Model`` directly to ``ModelNode``. Replace the
``model.fit()`` call with ``TrainPhase``. Configure its loss, optimizer,
batch size, and epoch count explicitly from the original run.

.. code-block:: python

   from modularml import Loss, Optimizer

   model = keras_model
   backend = "tensorflow"
   optimizer = Optimizer(
       "Adam", backend=backend, opt_kwargs={"learning_rate": 0.001},
   )
   objective = Loss("MeanSquaredError", backend=backend)

JAX and Flax Linen
~~~~~~~~~~~~~~~~~~

Wrap a functional ``predict(params, x)`` with its existing parameter tree,
or supply ``init_fn(key, x)`` to initialize a fresh run. Replace your
gradient-update loop with ``TrainPhase`` and configure the Optax optimizer
through ``Optimizer``.

.. code-block:: python

   from modularml import JaxModelWrapper, Loss, Optimizer

   model = JaxModelWrapper(predict, params=initial_params)
   backend = "jax"
   optimizer = Optimizer(
       "adam", backend=backend, opt_kwargs={"learning_rate": 0.001},
   )
   objective = Loss("mse", backend=backend)

For a stateless Flax Linen module, use ``JaxModelWrapper(linen_module)``
to initialize its parameters during graph build. For mutable collections
or stochastic apply calls such as dropout, implement the model lifecycle
with ``JaxBaseModel``. See :doc:`the model guide <02_create_modelnode>`.

scikit-learn
~~~~~~~~~~~~

Use ``FitPhase`` for an estimator or pipeline that trains via ``fit()``.
Explicit batch mode also preserves a baseline that calls ``fit()`` on an
estimator that offers both methods. This path works without PyTorch.
For ``MLPRegressor``, the wrapper converts a single target column to a vector
and preserves all columns for multi-output regression.

.. code-block:: python

   from modularml.core.models import ScikitModelWrapper

   model = ScikitModelWrapper(estimator, training_mode="batch_fit")
   optimizer = None

If the baseline is incremental, keep its update loop and make the
``partial_fit()`` calls through the wrapper. Preserve batch order, epoch
count, and any class list passed on the first update. In this version,
``ModelNode.train_step()`` requires an optimizer even for incremental
estimators, so the original loop is needed to preserve incremental training.

.. code-block:: python

   from modularml.core.models import ScikitModelWrapper

   model = ScikitModelWrapper(estimator, training_mode="partial_fit")
   optimizer = None
   for features, targets in original_training_batches:
       model.partial_fit(features, targets)

The loop above illustrates regression. For either scikit-learn path, set
``output_method="predict_proba"`` when the baseline metric consumes
probabilities, and verify class order before scoring.

Wire the model and run the phases
---------------------------------

Use the chosen model with the ``experiment``, ``featureset``, and column
names from the first steps. This example assumes splits named ``train`` and
``test``, and a ``sample_id`` tag containing the original row identifiers.

.. code-block:: python

   from modularml import EvalPhase, ModelGraph, ModelNode

   node = ModelNode(
       label="model",
       model=model,
       upstream_ref=featureset.reference(
           features=feature_columns,
           targets=target_column,
           tags="sample_id",
       ),
       optimizer=optimizer,
   )
   graph = ModelGraph(label="pipeline", nodes=[node])
   graph.build()

For each ``TrainPhase`` path, bind the objective to the node outputs and
targets. Use a suitable loss for your model's prediction and target format.

.. code-block:: python

   from modularml import AppliedLoss, TrainPhase
   from modularml.samplers import SimpleSampler

   training = TrainPhase.from_split(
       label="train",
       split="train",
       sampler=SimpleSampler(batch_size=32, shuffle=True, seed=42),
       losses=[
           AppliedLoss(
               objective,
               on=node,
               inputs=["outputs", "targets"],
           ),
       ],
       n_epochs=10,
   )

For batch-fit scikit-learn, use this phase.

.. code-block:: python

   from modularml import FitPhase

   training = FitPhase.from_split(label="fit", split="train", active_nodes=[node])

If training is managed by ModularML, register it first with
``experiment.execution_plan.add_phase(training)``. For a fitted incremental
estimator, start with the evaluation phase.

.. code-block:: python

   experiment.execution_plan.add_phase(
       EvalPhase.from_split(label="evaluate", split="test"),
   )
   evaluation = experiment.run()[-1]

Use the evaluation result to collect predictions, targets, and sample IDs.
The ``sample_id`` tag lets you align rows with the baseline.

.. code-block:: python

   import numpy as np

   def collect(domain):
       batches = evaluation.tensors(node=node, domain=domain, fmt="np")
       return np.concatenate(list(batches.values()), axis=0)

   predictions = collect("outputs")
   targets = collect("targets")
   sample_ids = collect("tags").reshape(-1)

Compute the original metric in the same units on the same rows. Check
prediction shape and class order where applicable before interpreting any
metric difference.

Prompt to give your agent
-------------------------

.. code-block:: text

   Preserve the behavior of my current pipeline as you migrate it to ModularML.
   Read [training entry point] and the docs for ModularML [version].
   The backend is [backend] and the baseline is [run or artifact].
   Reuse the split membership, preprocessing fit scope, objective, and metric
   from the baseline. Show how the existing model maps to a ModelNode and
   which phase replaces the training loop. Run both versions on the same
   held-out rows and report any differences beyond [tolerance].

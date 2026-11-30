=========================
ModularML Documentation
=========================

ModularML is a Python framework for building reproducible machine learning
experiments in research and development. Prepare data, connect models, and
define training and evaluation phases as separate components. You can swap a
sampler, add a model stage, or change a loss without rebuilding the pipeline.

Version: |version|

.. button-ref:: quickstart
   :ref-type: doc
   :color: primary
   :shadow:

   Quickstart Example

Train and evaluate a battery health model on a CPU with PyTorch. The example
generates its own voltage traces and includes an option to use your CSV.

Find your next step
-------------------

.. grid:: 1 2 2 2
   :gutter: 3

   .. grid-item-card:: Estimate battery state of health
      :link: tutorials/01_basic_training
      :link-type: doc

      Train on measured battery voltage traces, run three-fold
      cross-validation grouped by cell, and plot state-of-health predictions.

   .. grid-item-card:: Solve a specific task
      :link: how_to/index
      :link-type: doc

      Load and split data, build or merge model nodes, apply scalers, or add
      callbacks.

   .. grid-item-card:: Understand the architecture
      :link: explanation/architecture_overview
      :link-type: doc

      See how data, model graphs, and execution phases fit together.

   .. grid-item-card:: Look up the API
      :link: reference/api
      :link-type: doc

      Find classes, constructor parameters, and methods.

How an experiment fits together
-------------------------------

.. image:: _static/figures/modularml_overview_diagram.png
   :alt: Data is organized into features, targets, and tags, then passed through
         a graph of model nodes that can be trained in separate phases.
   :width: 100%

#. **Prepare data.** A ``FeatureSet`` organizes features, targets, and tags.
   Named splits select rows, scalers apply transforms, and samplers turn
   selections into batches. :doc:`Create a FeatureSet <how_to/01_create_featureset>`.
#. **Connect models.** A ``ModelGraph`` wires model nodes and merge nodes into
   a pipeline. Use a single model or build branches that combine outputs.
   :doc:`Build a ModelGraph <how_to/03_create_modelgraph>`.
#. **Run and reproduce an experiment.** An ``Experiment`` runs fit, train, and
   evaluation phases in order and records their results. Save configuration
   and trained state to share or resume a run.
   :doc:`Create an experiment <how_to/05_create_experiment>`.

.. toctree::
   :maxdepth: 1
   :hidden:

   /quickstart
   /how_to/index
   /explanation/index
   /reference/index

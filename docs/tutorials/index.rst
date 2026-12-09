Tutorials
=========

End-to-end workflows
--------------------

Start with measured battery voltage traces, or choose the companion tutorial
to use TensorFlow, JAX, or scikit-learn.

Download the :download:`Battery Health Estimation notebook <battery_modeling.ipynb>`
to run the tutorial in your own project.

Download :download:`battery_pulse_data.py <battery_pulse_data.py>` and save it
next to your notebook or script. Install ModularML in that Python environment,
then run the tutorial's data loading cell. It fetches the study file into
``data/battery_pulses/`` in the notebook's working directory.

To fetch the data ahead of time, run ``python battery_pulse_data.py`` from your
project with ModularML installed. You can also use the helper from your own
Python script. Pass ``cache_dir`` to choose where the dataset is saved.

.. code-block:: python

   from battery_pulse_data import load_battery_pulse_data

   dataset = load_battery_pulse_data(cache_dir="data/battery_pulses")

.. toctree::
   :maxdepth: 1
   :titlesonly:

   battery_modeling
   battery_modeling_backends

Common tasks
------------

* :ref:`Use my own dataset <01-create-featureset-creating-a-featureset>` to
  assign feature, target, and tag columns.
* :ref:`Change my train/test split <01-create-featureset-splitting-data>` to
  adjust split ratios, the seed, or grouping. For multiple folds, see
  :doc:`Use Cross Validation <09_use_cross_validation>`.
* :ref:`Add a model <02-create-modelnode-creating-a-modelnode>` to wrap a model
  in a ``ModelNode`` and connect its inputs.
* :ref:`Save and reload a run <05-create-experiment-serialization>` to reopen a
  saved experiment. To resume training, see
  :ref:`Checkpointing <05-create-experiment-checkpointing>`.

Component guides
----------------

.. toctree::
   :maxdepth: 1
   :titlesonly:

   01_create_featureset
   02_create_modelnode
   03_create_modelgraph
   04_create_mergenode
   05_create_experiment
   06_create_scalers
   07_use_hardware_acceleration
   08_use_callbacks
   09_use_cross_validation

Working with a coding agent
---------------------------

* :doc:`Migrate an existing pipeline to ModularML <migrate_pipeline>` and
  compare it with your baseline on the same data.
* :doc:`Design a complex ModularML workflow <design_workflow>` by mapping
  data sources, model stages, and training phases before implementation.

.. toctree::
   :hidden:

   migrate_pipeline
   design_workflow

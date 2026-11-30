==============
How-To Guides
==============

Common tasks
------------

* :ref:`Use my own dataset <01-create-featureset-creating-a-featureset>` to
  assign feature, target, and tag columns when creating a ``FeatureSet``.
* :ref:`Change my train/test split <01-create-featureset-splitting-data>` to
  adjust the split ratios, seed, or grouping. For repeated folds, see
  :doc:`Use Cross Validation <09_use_cross_validation>`.
* :ref:`Add a model <02-create-modelnode-creating-a-modelnode>` to wrap a model
  in a ``ModelNode`` and connect its inputs.
* :ref:`Save and reload a run <05-create-experiment-serialization>` to reopen
  a saved experiment. For restoring state during training, see
  :ref:`Checkpointing <05-create-experiment-checkpointing>`.

End-to-end workflow
-------------------

.. toctree::
   :maxdepth: 1
   :titlesonly:

   Estimate battery state of health from voltage traces <../tutorials/01_basic_training>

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

Class and API guides
--------------------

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

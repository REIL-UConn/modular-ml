===================================
Design a complex ModularML workflow
===================================

Give your agent the prediction task, data sources, sample identifiers,
input and target shapes, intended model stages, and which stages train
together. Include the metric, target units, and any group boundaries the
splits need to respect.

Plan the graph and phases
-------------------------

#. For each data source, list the features, targets, tags, and the IDs
   used to align samples across sources. Record shapes per sample and
   decide how to handle missing or mismatched IDs. See
   :doc:`the FeatureSet guide <01_create_featureset>`.
#. Draw the input and output of each node. Mark where branches merge and
   which output supplies each prediction. Specify the backend and
   expected tensor shape at every connection. See
   :doc:`Model Graph Design <../explanation/model_graph_design>`.
#. List the phases in execution order. For each phase, specify the split,
   input bindings, sampler, active and frozen nodes, and the loss or
   metric. Mark which connections need gradients and review any backend
   transitions on those paths. See
   :doc:`Training Phases <../explanation/training_phases>`.
#. Validate the design on a tiny batch before full training. Check sample
   alignment, shapes at graph boundaries, loss and target bindings, and
   which parameters update. Run a held-out evaluation pass and confirm the
   metric is computed in the intended units. See
   :doc:`the ModelGraph guide <03_create_modelgraph>` and
   :doc:`the Experiment guide <05_create_experiment>`.

Prompt to give your agent
-------------------------

.. code-block:: text

   Show me the proposed graph and phase plan before writing the implementation.
   Use the ModularML [version] docs. My prediction task is [task].
   The inputs, target, and sample IDs are [schema and shapes].
   The stages are [stages], with [joint or separate training requirements].
   For each graph edge, list the data source or upstream node, shape, and
   backend. For each phase, list the split, input bindings, active and
   frozen nodes, and objective. Wait for my review of that plan, then
   validate an end-to-end run on a tiny batch before full training.

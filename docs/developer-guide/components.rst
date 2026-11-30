Scenario components
===================

A recipe declares the named artifacts of its snapshots, such as ``weights``, ``harness`` or ``prompt``: how Reef checks each one,
whether it takes imports, what a client pulls, and whether inference loads it. Declare your own for a new kind of artifact.

What you implement
------------------

Component declaration
~~~~~~~~~~~~~~~~~~~~~

- **Hook:** ``Recipe.build_components(scenario)``: a ``ComponentSpec`` with ``validator``, ``layout`` (imports), ``files`` (client pulls)
  and ``kind`` for each name. Inference loads the component of kind ``model`` or ``model_adapter``.
- **Called by:** every `service <../reference/services.rst>`__ when it loads the recipe.
  The training service validates each checkpoint, and control validates imports, synced trees and start artifacts.
- **Selected by:** the recipe class.
- **Contract:** `components.py <../../reef/artifact/components.py>`__.

A minimal example
-----------------

.. code:: python

   from reef.artifact.components import ComponentSpec, ScenarioComponents, TextFileTree
   from reef.recipe import Recipe


   class PromptRecipe(Recipe):
       def build_components(self, scenario: str) -> ScenarioComponents:
           return ScenarioComponents({"prompt": ComponentSpec(files=TextFileTree())})

Rules
-----

- Build the declaration from the recipe's configuration alone.
- A refused checkpoint fails its job, and its samples stay consumed. A refused import, tree or start returns HTTP 400.
- Reef does not validate a stored artifact again when it activates, restores, serves or trains from it.
- A commit of one component keeps the others and their IDs.

Test it
-------

Call ``ScenarioComponents.validate(directory, component)`` on a valid and an invalid directory.

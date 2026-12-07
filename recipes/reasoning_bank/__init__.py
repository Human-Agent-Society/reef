"""ReasoningBank (Ouyang et al., arXiv 2509.25140): one method, one package, one file for each service.

- ``recipe`` — ``ReasoningBankRecipe``: the class of each step of the loop. A deployment selects it as
  ``recipes.reasoning_bank.recipe:ReasoningBankRecipe``.
- ``samples`` — the samples service: ``RunSamples`` makes one unscored trace sample of each model call that ends
  a run.
- ``algorithm`` — the training service: ``ReasoningBank`` labels the runs of a job, extracts memory items, screens
  them, consolidates the bank and writes it as skills. ``prompts/`` holds the judge's and the extractor's prompts.
- ``memory`` — the memory item, the bank's file, and the skill that serves an item.

Control and evaluation use Reef's own classes: a report with a score (``ScoredRolloutReport``), one run for each
step (``TraceJobData``), and every valid tree kept (``NoEvaluationPolicy``). Retrieval is the agent's own choice
from the harness's skill list, by the description of each skill. ``examples/serve.yaml`` is an online deployment
on pi.
"""

from recipes.reasoning_bank.algorithm import ReasoningBank
from recipes.reasoning_bank.recipe import ReasoningBankRecipe
from recipes.reasoning_bank.samples import RunSamples

__all__ = ["ReasoningBank", "ReasoningBankRecipe", "RunSamples"]

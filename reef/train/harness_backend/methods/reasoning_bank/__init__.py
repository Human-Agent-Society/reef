"""ReasoningBank (Ouyang et al., arXiv 2509.25140), the built-in harness method ``reasoning_bank``.

A recipe names it as ``evolution.method: reasoning_bank`` with its settings in ``evolution.method.config``
(``ReasoningBankSettings``). It learns without ground truth: its recipe files name
``reef.samples.traces:FinishedRunSamples``, one unscored trace sample of each model call that ends a run, and keep
every valid tree (``evolution.evaluation.policy: none``). Retrieval is the agent's own choice from the harness's
skill list, by the description of each skill.

- ``algorithm`` — ``ReasoningBank`` labels the runs of a job, extracts memory items, screens them, consolidates the
  bank and writes it as skills. ``prompts/`` holds the judge's and the extractor's prompts.
- ``memory`` — the memory item, the bank's file, and the skill that serves an item.
"""

from reef.train.harness_backend.methods.reasoning_bank.algorithm import ReasoningBank, ReasoningBankSettings

__all__ = ["ReasoningBank", "ReasoningBankSettings"]

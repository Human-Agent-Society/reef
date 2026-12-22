"""What the reflection model reads about one run of a minibatch. Replace this file in a copy of the recipe directory.

GEPA learns from the feedback alone why a run scored what it did, and the score is weak feedback. A benchmark that can
say why an answer is wrong should say so here. ``examples/aime/rounds/feedback.py`` does, from the task's own files.
"""

from example import Example


def feedback(example: Example) -> str:
    """The text about ``example`` that the reflection model reads as ``Feedback``. A run that failed is not asked
    about: its error is its feedback."""
    return f"This response scored {example.score:.3f}. A better response would score higher."

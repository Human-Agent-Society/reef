"""The tasks of the OPSD quickstart: shop bills with a whole-number total, and the score of a reply.

``make_tasks`` gives the same tasks to ``write_hints.py``, which asks a stronger model for a hint of each task, and
to ``client.py``, which asks the served model to solve them. A reply is solved when its last ``Answer:`` line
holds the task's total.
"""

from __future__ import annotations

import random
import re

ITEMS = ("notebooks", "pens", "folders", "markers", "staplers", "rulers")
ANSWER_LINE = re.compile(r"Answer:\s*\$?\s*(-?\d[\d,]*)")
QUESTION = (
    "A shop sells {first_count} {first_item} at {first_price} dollars each and {second_count} {second_item} at "
    "{second_price} dollars each. A coupon takes {percent} percent off the {first_item} only, and delivery adds "
    "{delivery} dollars. What is the total bill in dollars? End your reply with a line 'Answer: <number>'."
)


def make_tasks(count: int, seed: int = 0) -> list[dict[str, object]]:
    """``count`` tasks, the same for the same ``seed``: each a ``name``, a ``question`` and its ``answer``, an int."""
    generator = random.Random(seed)
    tasks: list[dict[str, object]] = []
    for index in range(count):
        first_item, second_item = generator.sample(ITEMS, 2)
        first_count, second_count = generator.randint(3, 12), generator.randint(2, 9)
        # A price that is a multiple of 20 keeps each percentage a whole number of dollars.
        first_price, second_price = 20 * generator.randint(1, 4), generator.randint(3, 15)
        percent, delivery = generator.choice((10, 15, 25)), generator.randint(4, 12)
        answer = first_count * first_price * (100 - percent) // 100 + second_count * second_price + delivery
        question = QUESTION.format(
            first_count=first_count,
            first_item=first_item,
            first_price=first_price,
            second_count=second_count,
            second_item=second_item,
            second_price=second_price,
            percent=percent,
            delivery=delivery,
        )
        tasks.append({"name": f"bill-{index:03d}", "question": question, "answer": answer})
    return tasks


def final_answer(reply: str) -> int | None:
    """The number of the last ``Answer:`` line of ``reply``, or None when the reply has none."""
    found = ANSWER_LINE.findall(reply)
    return int(found[-1].replace(",", "")) if found else None


def score(reply: str, answer: int) -> float:
    """1.0 when ``reply`` ends with the task's ``answer``, else 0.0."""
    return 1.0 if final_answer(reply) == answer else 0.0

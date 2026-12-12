"""The tasks of the OPSD quickstart: shop bills with several discounts and a whole-number total, and the score of a
reply.

``make_tasks`` gives the same tasks to ``write_hints.py``, which asks a stronger model for a hint of each task, and
to ``client.py``, which asks the served model to solve them. A reply is solved when its last ``Answer:`` line
holds the task's total.
"""

from __future__ import annotations

import random
import re

ITEMS = ("notebooks", "pens", "folders", "markers", "staplers", "rulers")
# The number can follow markdown or a dollar sign: "Answer: **$1,209**".
ANSWER_LINE = re.compile(r"Answer:[\s*\\$]*(-?\d[\d,]*)")
QUESTION = (
    "A shop sells {first_count} {first_item} at {first_price} dollars each, {second_count} {second_item} at "
    "{second_price} dollars each and {third_count} {third_item} at {third_price} dollars each. A coupon takes "
    "{percent} percent off the {first_item} only. Every third one of the {second_item} is free. If the goods then "
    "cost {threshold} dollars or more, a member discount takes {member_discount} dollars off. Delivery adds "
    "{delivery} dollars at the end. What is the total bill in dollars? Show at most four short lines of working, "
    "then end your reply with a line 'Answer: <number>'."
)


def make_tasks(count: int, seed: int = 0) -> list[dict[str, object]]:
    """``count`` tasks, the same for the same ``seed``: each a ``name``, a ``question`` and its ``answer``, an int."""
    generator = random.Random(seed)
    tasks: list[dict[str, object]] = []
    for index in range(count):
        first_item, second_item, third_item = generator.sample(ITEMS, 3)
        first_count, second_count, third_count = (
            generator.randint(12, 48),
            generator.randint(7, 29),
            generator.randint(3, 9),
        )
        # A price that is a multiple of 20 keeps each percentage a whole number of dollars.
        first_price, second_price, third_price = (
            20 * generator.randint(2, 9),
            generator.randint(13, 49),
            generator.randint(55, 125),
        )
        percent, delivery = generator.choice((15, 35, 45)), generator.randint(15, 45)
        goods = (
            first_count * first_price * (100 - percent) // 100
            + (second_count - second_count // 3) * second_price
            + third_count * third_price
        )
        # The threshold is close to the cost of the goods, so the member discount applies to about half the tasks.
        threshold = 50 * round((goods + generator.randint(-400, 400)) / 50)
        member_discount = 10 * generator.randint(5, 20)
        answer = goods - (member_discount if goods >= threshold else 0) + delivery
        question = QUESTION.format(
            first_count=first_count,
            first_item=first_item,
            first_price=first_price,
            second_count=second_count,
            second_item=second_item,
            second_price=second_price,
            third_count=third_count,
            third_item=third_item,
            third_price=third_price,
            percent=percent,
            threshold=threshold,
            member_discount=member_discount,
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

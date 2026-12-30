"""The skills and replies consumed by the round script."""

import json
from dataclasses import FrozenInstanceError
from unittest import TestCase

from recipes.skill_library.recipe.src.algorithm import (
    MAX_DESCRIPTION_CHARS,
    LibraryStep,
    ReplayOutcome,
    Settings,
    Skill,
    induced,
)
from recipes.skill_library.recipe.src.runs import MAX_TRACE_CHARS, cut_middle

from .conftest import proposed


def test_a_reply_after_reasoning_gives_single_line_fields_and_a_cut_description() -> None:
    reply = json.dumps(
        {
            "skill": {
                "name": " Sum   the rows ",
                "description": "x " * 600,
                "procedure": "Add.",
                "check": "Recompute.",
                "known_bad": "A wrong sum.",
            }
        }
    )
    fields, implicated = induced("<think>{ignored}</think>" + reply)
    assert fields is not None and implicated == []
    assert fields["name"] == "Sum the rows" and len(fields["description"]) == MAX_DESCRIPTION_CHARS - 1


def test_a_closing_think_tag_inside_the_answer_stays_part_of_the_skill() -> None:
    # Found by test_induced_round_trips_a_well_formed_reply: the reply was cut at the last tag, inside the JSON.
    fields, _ = induced("</think>" + proposed("Alpha", check="Look for </think> in the answer."))
    assert fields is not None and fields["check"] == "Look for </think> in the answer."


GOOD_SKILL = {
    "slug": "alpha",
    "name": "Alpha",
    "description": "Use when alpha.",
    "procedure": "Do alpha.",
    "check": "Check alpha.",
    "known_bad": "Not alpha.",
    "verified": False,
    "wins": 0,
    "losses": 0,
    "step": 1,
}


def test_a_skill_md_names_the_skill_first_and_keeps_the_longest_slug_and_description_as_written() -> None:
    # The Agent Skills format allows a name of 64 characters, so "sl-" leaves the slug 61.
    slug, description = "a" * 61, "Use when café " + "d" * (MAX_DESCRIPTION_CHARS - 14)
    text = Skill(**{**GOOD_SKILL, "slug": slug, "description": description}).skill()
    assert text.startswith(f'---\nname: sl-{slug}\ndescription: "{description}"\n---\n')


def test_a_long_trace_loses_its_middle() -> None:
    text = "a" * MAX_TRACE_CHARS + "b" * 10
    cut = cut_middle(text)
    assert cut.startswith("a" * (MAX_TRACE_CHARS // 2)) and cut.endswith("b" * 10)
    assert "[... 10 characters cut ...]" in cut and cut_middle("short") == "short"
    assert cut_middle("a" * MAX_TRACE_CHARS) == "a" * MAX_TRACE_CHARS


class TestValidation(TestCase):
    def test_bad_replies(self):
        for reply, message in [
            ("no object here", "it holds no JSON object"),
            ("{not json}", "it is not JSON"),
            ('{"skill": ' + "[" * 10_000 + "]" * 10_000 + "}", "it is not JSON"),
            ('{"skill": null, "implicated": 3}', "implicated is not a list of skill names"),
            ('{"skill": 1}', "the skill is not an object"),
            (proposed("Alpha", procedure=[]), "the skill lacks procedure"),
            (proposed("Alpha", procedure=["Count.", " "]), "the skill lacks procedure"),
        ]:
            with self.subTest(reply=reply), self.assertRaisesRegex(ValueError, message):
                induced(reply)

    def test_bad_skills(self):
        for field, value, message in [
            ("slug", "Alpha", "a skill slug must match"),
            ("slug", "a" * 62, "a skill slug must match"),
            ("name", "two  spaces", "a skill name must be one non-empty line"),
            ("description", "d" * (MAX_DESCRIPTION_CHARS + 1), "a skill description has at most"),
            ("check", " padded", "a skill check must be non-empty text"),
            ("verified", 1, "a skill's verified flag must be a bool"),
            ("wins", True, "a skill's wins must be an integer of at least 0"),
            ("step", 0, "a skill's step must be an integer of at least 1"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                Skill(**{**GOOD_SKILL, field: value})

    def test_settings(self):
        for values in [
            {"max_losses": 0},
            {"min_margin": -0.5},
            {"success_score": float("nan")},
            {"repeats": 65},
            {"max_skills": -1},
            {"keep_unverified": "false"},
            {"max_ablations_per_step": True},
        ]:
            with self.subTest(values=values), self.assertRaises(ValueError):
                Settings(**values)

    def test_frozen_after_validation(self):
        with self.assertRaises(FrozenInstanceError):
            Skill(**GOOD_SKILL).wins = 5
        with self.assertRaises(FrozenInstanceError):
            ReplayOutcome.of_means(None, None, 0.0).better = True

    def test_retirement_and_cap_rank_by_net_wins(self):
        from unittest.mock import Mock

        skills = [
            Skill(**{**GOOD_SKILL, "verified": True, "wins": 2, "losses": 2}),
            Skill(**{**GOOD_SKILL, "verified": True, "slug": "beta", "wins": 1}),
            Skill(**{**GOOD_SKILL, "slug": "gamma", "losses": 2}),
        ]
        update = LibraryStep(Settings(max_skills=1), 2, skills, Mock())
        assert update.retire() == ["gamma"]
        assert update.drop() == ["alpha"]
        assert update.library == [skills[1]]

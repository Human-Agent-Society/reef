"""Artifact items: the content of the workspace artifact library's items (reef.storage.data.artifact_items)."""

from __future__ import annotations

from itertools import product

import pytest

from reef.core.evaluation.policy import ARTIFACT_KINDS
from reef.storage.data.artifact_items import artifact_item
from reef.storage.data.item_kinds import check_artifact_content

ROW = {"artifact_id": "a1", "component": "weights", "content_id": "c1"}


@pytest.mark.integration
def test_the_item_of_a_scenarios_artifact_names_where_it_came_from_and_where_its_files_are() -> None:
    item = artifact_item("coding", ROW, "model", "s3://bucket/coding/r1/")
    check_artifact_content(item.content, made_by_scenario=True)
    assert item.item_id == "coding/a1"
    assert item.content == {
        "source_uri": "s3://bucket/coding/r1/",
        "kind": "model",
        "component": "weights",
    }
    assert item.metadata == {
        "kind": "artifact",
        "origin": {"scenario": "coding", "artifact_id": "a1"},
    }
    # A repository that gives no URI, and a component without a kind, leave those null.
    assert artifact_item("coding", ROW, None, None).content["source_uri"] is None


@pytest.mark.property
def test_the_origin_determines_the_legal_shapes_of_an_artifact_item() -> None:
    for source, kind in product((None, "s3://bucket/u/"), (None, *ARTIFACT_KINDS)):
        produced = artifact_item("coding", ROW, kind, source)
        assert produced.content == {"source_uri": source, "kind": kind, "component": "weights"}
        check_artifact_content(produced.content, made_by_scenario=True)
        with pytest.raises(ValueError, match="no component"):
            check_artifact_content(produced.content, made_by_scenario=False)

        upload = {**produced.content, "component": None}
        with pytest.raises(ValueError, match="names its component"):
            check_artifact_content(upload, made_by_scenario=True)
        if source is None:
            with pytest.raises(ValueError, match="names its source_uri"):
                check_artifact_content(upload, made_by_scenario=False)
        else:
            check_artifact_content(upload, made_by_scenario=False)

        for content, origin in ((produced.content, True), (upload, False)):
            for key in content:
                missing = {k: v for k, v in content.items() if k != key}
                with pytest.raises(ValueError, match="holds exactly"):
                    check_artifact_content(missing, made_by_scenario=origin)
                for invalid in ("", 0, False, []):
                    with pytest.raises(ValueError, match="non-empty string or null"):
                        check_artifact_content({**content, key: invalid}, made_by_scenario=origin)
            with pytest.raises(ValueError, match="holds exactly"):
                check_artifact_content({**content, "extra": 1}, made_by_scenario=origin)
            with pytest.raises(ValueError, match=r"content\.kind"):
                check_artifact_content({**content, "kind": "dataset"}, made_by_scenario=origin)


def test_only_the_item_of_a_harness_tree_names_its_adapter() -> None:
    assert artifact_item("coding", ROW, "harness", None, "pi").metadata["adapter"] == "pi"
    assert "adapter" not in artifact_item("coding", ROW, "model", None, "pi").metadata
    assert "adapter" not in artifact_item("coding", ROW, "harness", None).metadata

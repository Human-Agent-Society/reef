"""Exhaustive finite models checked against the harness implementation."""

import json
from collections import defaultdict, deque
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from reef.harness.runners.native.artifact_client import HeadWatch
from reef.harness.tree.tree import HarnessTree, TreePatch


@pytest.mark.property
def test_every_minimum_patch_round_trips_on_disk_and_rolls_back_to_the_original_tree():
    """All four-path snapshots and patches, including an ancestor, grandchild and sibling.

    File contents range over absence, empty text and nonempty text. A patch also has the
    option to leave each path alone. Minimize over *all* successful edits for each result,
    independently of how diff computes its edit.
    """
    paths = ("skills", "skills/check", "skills/check/SKILL.md", "skills/extra.md")
    contents = (None, "", "review")
    keep = object()
    trees = {}
    for state in product(contents, repeat=4):
        parent, child, grandchild, sibling = state
        # This shape admits a parent file alone, or the sibling alongside at most
        # one of child and grandchild. Empty text still occupies a file.
        if parent is not None and (child, grandchild, sibling) != (None, None, None):
            continue
        if child is not None and grandchild is not None:
            continue
        files = {path: body for path, body in zip(paths, state, strict=True) if body is not None}
        trees[state] = HarnessTree(files)
    assert len(trees) == 17

    with TemporaryDirectory() as root:
        for index, (state, tree) in enumerate(trees.items()):
            directory = Path(root) / str(index)
            tree.write(directory)
            restored = HarnessTree.read(directory)
            assert restored == tree and restored.checksum() == tree.checksum()
            trees[state] = restored

    edits = {
        change: TreePatch({path: body for path, body in zip(paths, change, strict=True) if body is not keep})
        for change in product((*contents, keep), repeat=4)
    }
    assert len(edits) == 256
    accepted = rejected = 0
    for before, tree in trees.items():
        alternatives = defaultdict(list)
        for instructions, patch in edits.items():
            after = tuple(old if new is keep else new for old, new in zip(before, instructions, strict=True))
            if after not in trees:
                with pytest.raises(ValueError, match="is a file and also the directory"):
                    tree.apply(patch)
                rejected += 1
                continue
            result = tree.apply(patch)
            assert result == trees[after]
            assert tuple(result.files.get(path) for path in paths) == after
            alternatives[after].append(patch)
            accepted += 1
        assert tuple(tree.files.get(path) for path in paths) == before
        assert alternatives.keys() == trees.keys()
        for after, patches in alternatives.items():
            minimum = min(len(patch.changes) for patch in patches)
            best = [patch for patch in patches if len(patch.changes) == minimum]
            forward = tree.diff(trees[after])
            assert best == [forward]
            restored = tree.apply(TreePatch.from_json(json.loads(json.dumps(forward.to_json()))))
            assert restored == trees[after] and restored.apply(forward) == restored
            inverse = restored.diff(tree)
            assert restored.apply(inverse) == tree
            assert inverse.changes.keys() == forward.changes.keys()
    assert (accepted, rejected) == (1488, 2864)


def model_head_step(state, event):
    """The last observed head suppresses repeat notifications until a lost mount permits retry.

    A successful mount cancels this permit. A listener exception leaves no record of
    delivery. Neither an empty poll nor an unrelated loss changes delivery state.
    """
    mounted, last, retry = state
    action, head = event
    if action == "mount":
        return (head, last, False), ()
    if action == "lost":
        return (mounted, last, retry or head == last), ()
    if head is None or (head == last and not retry):
        return state, ()
    if head == mounted:
        return (mounted, head, False), ()
    delivered = None if action == "listener_error" else head
    return (mounted, delivered, False), ((head, "poll"),)


def replay_head_events(trace):
    """Reach the state via public operations, then check the callback and state at every step."""
    calls = []

    def notify(head, source):
        calls.append((head, source))
        if action == "listener_error":
            raise RuntimeError("listener unavailable")

    client = SimpleNamespace()
    listener = SimpleNamespace(new_head=notify)
    watch = HeadWatch(client, listener, None, 1, mounted=None)
    state = None, None, False
    for action, target in trace:
        calls.clear()
        state, expected = model_head_step(state, (action, target))
        if action == "mount":
            watch.mounted(target)
        elif action == "lost":
            watch.forget(target)
        else:
            client.poll = lambda head=target: head
            failed = action == "listener_error" and bool(expected)
            assert watch.poll_once() is not failed
        assert tuple(calls) == expected
        mounted, last, retry = state
        assert watch._mounted == mounted
        assert watch._announced == (None if retry else last)
        assert watch.forgotten_head == (last if retry else None)
    return state, tuple(calls)


@pytest.mark.property
def test_head_watch_can_recover_and_redeliver_after_failure_from_every_reachable_transition():
    """Close the sequential transition graph under every event on three distinct artifact IDs.

    Each state has a witness trace from an empty watch. The three state fields compare
    only identifiers for equality, so these IDs allow distinct mounted, last and next
    heads. Poll timing and concurrent callbacks are outside this model.
    """
    ids = ("a", "b", "c")
    alphabet = [*product(("mount", "poll"), (None, *ids)), *product(("lost", "listener_error"), ids)]
    initial = (None, None, False)
    traces = {initial: ()}
    frontier = deque([initial])
    checked = deliveries = retries = failures = 0
    while frontier:
        before = frontier.popleft()
        for event in alphabet:
            trace = (*traces[before], event)
            after, calls = replay_head_events(trace)
            checked += 1
            if calls:
                if event[0] == "listener_error":
                    failures += 1
                else:
                    deliveries += 1
                    if before[2] and event[1] == before[1]:
                        retries += 1
            # Exercise recovery from the actual history, even when a shorter witness reaches the same state.
            target = next(name for name in ids if name != after[0])
            suffix = (
                ("mount", None),
                ("poll", target),
                ("lost", target),
                ("listener_error", target),
                ("poll", target),
            )
            recovered, delivered = replay_head_events((*trace, *suffix))
            assert recovered == (None, target, False) and delivered == ((target, "poll"),)
            if after not in traces:
                traces[after] = trace
                frontier.append(after)
    # Four possible mounts, and either no prior observation or one of three heads with a retry bit.
    assert set(traces) == {
        (mounted, last, retry)
        for mounted, last, retry in product((None, *ids), (None, *ids), (False, True))
        if last is not None or not retry
    }
    assert (len(traces), checked, deliveries, retries, failures) == (28, 392, 54, 9, 54)

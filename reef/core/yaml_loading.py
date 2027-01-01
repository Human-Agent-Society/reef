"""A YAML loader that says where a value that does not parse is."""

from __future__ import annotations

from typing import Any, TextIO

import yaml

#: The tag of a date or time, whose error names the wrong part, such as the day, and not the text.
TIMESTAMP_TAG = "tag:yaml.org,2002:timestamp"


class MarkedSafeLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that raises a ``ConstructorError`` with the position for a scalar that its tag cannot hold.

    PyYAML itself lets the Python error of such a value pass, such as the ``ValueError`` of 30 February, and no
    handler of YAML errors catches it. The message leaves the text of the value out, because it can be a secret.
    """

    def construct_object(self, node: yaml.Node, deep: bool = False) -> object:
        """The value of ``node``, as ``yaml.SafeLoader`` makes it."""
        if not isinstance(node, yaml.ScalarNode):
            return super().construct_object(node, deep=deep)
        try:
            return super().construct_object(node, deep=deep)
        except (ValueError, OverflowError, LookupError, AttributeError) as exc:
            is_date = node.tag == TIMESTAMP_TAG and isinstance(exc, ValueError)
            reason = str(exc) if is_date else f"invalid {node.tag.rpartition(':')[2]} value"
            raise yaml.constructor.ConstructorError(None, None, reason, node.start_mark) from exc


def repeated_keys(node: yaml.Node, visited: set[yaml.Node], path: str = "") -> list[str]:
    """Describe every mapping key that appears twice, with the lines of both occurrences."""
    if node in visited:
        return []
    visited.add(node)
    repeated: list[str] = []
    if isinstance(node, yaml.MappingNode):
        first_lines: dict[tuple[str, bool], int] = {}
        for key_node, value_node in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            name = f"{path}.{key_node.value}" if path else key_node.value
            line = key_node.start_mark.line + 1
            # A YAML merge directive and a literal string "<<" have different meanings.
            identity = (key_node.value, key_node.tag == "tag:yaml.org,2002:merge")
            if identity in first_lines:
                repeated.append(f"{name} (lines {first_lines[identity]} and {line})")
            else:
                first_lines[identity] = line
            repeated.extend(repeated_keys(value_node, visited, name))
    elif isinstance(node, yaml.SequenceNode):
        for index, item in enumerate(node.value):
            repeated.extend(repeated_keys(item, visited, f"{path}[{index}]"))
    return repeated


def load_yaml_document(handle: str | TextIO) -> tuple[Any, list[str]]:
    """Load one YAML document as ``yaml.safe_load`` does, also reporting repeated mapping keys."""
    loader = MarkedSafeLoader(handle)
    try:
        node = loader.get_single_node()
        if node is None:
            return None, []
        # PyYAML expands merges in place. Only duplicate keys in the
        # original mapping are ambiguous, not explicit overrides.
        repeated = repeated_keys(node, set())
        return loader.construct_document(node), repeated
    finally:
        loader.dispose()


__all__ = ["MarkedSafeLoader", "load_yaml_document"]

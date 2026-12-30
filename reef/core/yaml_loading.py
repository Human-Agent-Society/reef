"""A YAML loader that says where a value that does not parse is."""

from __future__ import annotations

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


__all__ = ["MarkedSafeLoader"]

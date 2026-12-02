"""PyYAML's safe loader with YAML 1.2's booleans: only ``true`` / ``false``.

YAML 1.1, which PyYAML implements, also reads a plain ``yes`` / ``no`` /
``on`` / ``off`` (in any of three casings) as a boolean; YAML 1.2 -- which
the authoring documents are read as (:mod:`..authoring.persistence`, #1946)
and Compose's own parser follows (:mod:`..autoware_stack.devcontainer`,
#2736) -- reads them as text.  Everything else (nulls, numbers, timestamps)
resolves as PyYAML resolves it, and an explicit ``!!bool`` tag still makes a
boolean.

A module of its own, importing nothing but yaml, so that a reader of a
Compose file does not import the authoring models (pydantic) to get it.
"""

from __future__ import annotations

import re

try:  # The C parser when PyYAML was built with libyaml.
    from yaml import CSafeLoader as _SafeLoader
except ImportError:  # pragma: no cover -- depends on the installed PyYAML
    from yaml import SafeLoader as _SafeLoader  # type: ignore[assignment]

__all__ = ["BOOL_TAG", "Yaml12Loader"]

#: The tag PyYAML resolves a plain boolean scalar to.
BOOL_TAG = "tag:yaml.org,2002:bool"


class Yaml12Loader(_SafeLoader):  # type: ignore[misc,valid-type]
    """PyYAML's safe loader, the C one when there is one, with YAML 1.2's
    booleans: a plain ``yes`` / ``no`` / ``on`` / ``off`` stays text."""


Yaml12Loader.yaml_implicit_resolvers = {
    first: [(tag, regexp) for tag, regexp in resolvers if tag != BOOL_TAG]
    for first, resolvers in _SafeLoader.yaml_implicit_resolvers.items()
}
Yaml12Loader.add_implicit_resolver(
    BOOL_TAG, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF")
)

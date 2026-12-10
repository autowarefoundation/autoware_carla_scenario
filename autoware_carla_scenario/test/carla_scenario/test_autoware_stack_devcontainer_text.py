"""autoware_stack.devcontainer_text, split out of autoware_stack.devcontainer
(#763): JSONC's comments and trailing commas, Compose's ``${VAR}``
interpolation and a ``workspaceMount``'s target, with the values master's
devcontainer gave, and devcontainer still exporting every moved name, as the
same objects."""

from __future__ import annotations

import json
import re

import pytest

from autoware_carla_scenario.autoware_stack import devcontainer, devcontainer_text

#: What devcontainer held before the split that now lives in devcontainer_text.
_MOVED = ("_VARIABLE", "_interpolate", "_mount_target", "_strip_jsonc")

#: What devcontainer_text has gained since (#2664).
_ADDED = ("_DEVCONTAINER_VARIABLE", "_interpolate_devcontainer")

#: What devcontainer still takes from devcontainer_text: the parsers it calls
#: (``_VARIABLE`` is only _interpolate's, and no longer imported, #2217).
_USED = ("_interpolate", "_interpolate_devcontainer", "_mount_target", "_strip_jsonc")


@pytest.mark.parametrize("name", _USED)
def test_devcontainer_re_exports_each_moved_name(name: str) -> None:
    assert getattr(devcontainer, name) is getattr(devcontainer_text, name)


def test_devcontainer_text_exports_exactly_the_moved_and_added_names() -> None:
    assert sorted(devcontainer_text.__all__) == sorted(_MOVED + _ADDED)


# ---------------------------------------------------------------------------
# _strip_jsonc
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ('{"a": 1}', '{"a": 1}'),
        ('{"a": 1} // trailing', '{"a": 1} '),
        ('{\n  // a comment\n  "a": 1\n}', '{\n  \n  "a": 1\n}'),
        ('{"a": /* inline */ 1}', '{"a":  1}'),
        ('{"a": 1 /* multi\nline */}', '{"a": 1 }'),
        # Unterminated comments run to the end.
        ('{"a": 1} /* open', '{"a": 1} '),
        ('{"a": 1}//', '{"a": 1}'),
        # Comment markers inside strings are kept.
        ('{"url": "http://host/x"}', '{"url": "http://host/x"}'),
        ('{"glob": "a/*b*/c"}', '{"glob": "a/*b*/c"}'),
        # An escaped quote does not end the string.
        ('{"q": "say \\"//hi\\""}', '{"q": "say \\"//hi\\""}'),
        ('{"b": "back\\\\"} // c', '{"b": "back\\\\"} '),
        # Trailing commas before } and ], with or without whitespace.
        ('{"a": [1, 2,], "b": 3,}', '{"a": [1, 2], "b": 3}'),
        ('{"a": [1,\n  ],\n}', '{"a": [1\n  ]\n}'),
        ('{"a": 1, // c\n}', '{"a": 1 \n}'),
        # #2217: a comma before } or ] inside a string is kept.
        ('{"cmd": "echo {a,}", "b": [1,]}', '{"cmd": "echo {a,}", "b": [1]}'),
        ('{"s": "[x, ]"}', '{"s": "[x, ]"}'),
        ('{"q": "\\",}"}', '{"q": "\\",}"}'),
        # A comma closing nothing is kept.
        ("[1],", "[1],"),
        ("", ""),
    ],
)
def test_strip_jsonc(given: str, expected: str) -> None:
    assert devcontainer_text._strip_jsonc(given) == expected


def test_strip_jsonc_leaves_parseable_json() -> None:
    text = """{
      // The image.
      "image": "ghcr.io/x/y:latest", /* pinned */
      "mounts": ["source=a,target=/b",],
      "env": {"URL": "https://example.com//path",},
    }"""
    assert json.loads(devcontainer_text._strip_jsonc(text)) == {
        "image": "ghcr.io/x/y:latest",
        "mounts": ["source=a,target=/b"],
        "env": {"URL": "https://example.com//path"},
    }


# ---------------------------------------------------------------------------
# _interpolate
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("value", "env", "expected"),
    [
        ("plain", {}, "plain"),
        ("${A}", {"A": "x"}, "x"),
        ("${A}", {}, ""),
        ("${A}", {"A": ""}, ""),
        ("pre-${A}-post", {"A": "x"}, "pre-x-post"),
        ("${A}/${B_2}", {"A": "1", "B_2": "2"}, "1/2"),
        # ${VAR:-default}: the default when unset or empty.
        ("${A:-d}", {"A": "x"}, "x"),
        ("${A:-d}", {}, "d"),
        ("${A:-d}", {"A": ""}, "d"),
        ("${A:-}", {}, ""),
        ("${A:-a/b:c}", {}, "a/b:c"),
        # ${VAR-default}: the default only when unset.
        ("${A-d}", {"A": "x"}, "x"),
        ("${A-d}", {}, "d"),
        ("${A-d}", {"A": ""}, ""),
        # #2736: ${VAR:+alt}: the alternative when set and not empty.
        ("${A:+d}", {"A": "x"}, "d"),
        ("${A:+d}", {"A": ""}, ""),
        ("${A:+d}", {}, ""),
        # ${VAR+alt}: the alternative when set, even empty.
        ("${A+d}", {"A": "x"}, "d"),
        ("${A+d}", {"A": ""}, "d"),
        ("${A+d}", {}, ""),
        # ${VAR:?error} / ${VAR?error}: the value when there is one.
        ("${A:?must be set}", {"A": "x"}, "x"),
        ("${A?must be set}", {"A": "x"}, "x"),
        ("${A?must be set}", {"A": ""}, ""),
        # #3218: `$VAR` is a variable too, ending at its name's end.
        ("$A", {"A": "x"}, "x"),
        ("$A", {}, ""),
        ("img:$TAG-dev", {"TAG": "humble"}, "img:humble-dev"),
        ("$A$B", {"A": "1", "B": "2"}, "12"),
        # #3218: a default or alternative holds variables of its own.
        ("${IMG:-repo:${TAG:-humble}}", {}, "repo:humble"),
        ("${IMG:-repo:${TAG}}", {"TAG": "jazzy"}, "repo:jazzy"),
        ("${IMG:-repo:$TAG}", {"TAG": "jazzy"}, "repo:jazzy"),
        ("${IMG:-repo:${TAG}}", {"IMG": "mine"}, "mine"),
        ("${A:+${B}-x}", {"A": "1", "B": "2"}, "2-x"),
        ("${A:-$${B}}", {}, "${B}"),
        # A value from the environment is not resolved again.
        ("${A}", {"A": "${B}", "B": "x"}, "${B}"),
        ("$A", {"A": "$B", "B": "x"}, "$B"),
        # Not a variable: left as it is.
        ("$1A", {"1A": "x"}, "$1A"),
        ("a $ b", {}, "a $ b"),
        ("$", {}, "$"),
        ("${1A}", {"1A": "x"}, "${1A}"),
        ("${A", {"A": "x"}, "${A"),
        ("${A:=d}", {"A": "x"}, "${A:=d}"),
        # #2664: `$$` is Compose's escape for a literal `$`.
        ("$${A}", {"A": "x"}, "${A}"),
        ("a$$b", {}, "a$b"),
        ("$$$${A}", {"A": "x"}, "$${A}"),
        ("$$${A}", {"A": "x"}, "$x"),
        # A dev container variable is no Compose one.
        ("${localEnv:A}", {"A": "x"}, "${localEnv:A}"),
    ],
)
def test_interpolate(value: str, env: dict[str, str], expected: str) -> None:
    assert devcontainer_text._interpolate(value, env) == expected


@pytest.mark.parametrize(
    ("value", "env", "message"),
    [
        (
            "${A:?must be set}",
            {},
            "required variable A is missing a value: must be set",
        ),
        (
            "${A:?must be set}",
            {"A": ""},
            "required variable A is missing a value: must be set",
        ),
        ("x-${A?no A}", {}, "required variable A is missing a value: no A"),
        ("${A:?}", {}, "required variable A is missing a value"),
        # #3218: a default is resolved used or not, as Compose resolves it.
        (
            "${A:-${B:?unset}}",
            {"A": "x"},
            "required variable B is missing a value: unset",
        ),
    ],
)
def test_interpolate_refuses_a_missing_required_variable(
    value: str, env: dict[str, str], message: str
) -> None:
    """#2736: it reached the container as the literal text; Compose refuses
    the file."""
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        devcontainer_text._interpolate(value, env)


@pytest.mark.parametrize(
    ("value", "env", "expected"),
    [
        # #2664: the dev container specification's ${localEnv:VAR}, empty
        # when unset, and ${localEnv:VAR:default}, the default when unset.
        ("${localEnv:A}", {"A": "x"}, "x"),
        ("${localEnv:A}", {}, ""),
        ("${localEnv:A}", {"A": ""}, ""),
        ("${localEnv:A:d}", {}, "d"),
        ("${localEnv:A:d}", {"A": "x"}, "x"),
        ("${localEnv:A:d}", {"A": ""}, ""),
        ("${localEnv:A:}", {}, ""),
        # The CLI splits on `:`: the default ends at the next one.
        ("${localEnv:A:b:c}", {}, "b"),
        ("${localEnv:A:b:c}", {"A": "x"}, "x"),
        ("${localEnv:A:a/b}", {}, "a/b"),
        # A name no variable has is unset, as the CLI looks it up.
        ("${localEnv:}", {}, ""),
        ("${localEnv:A-B}", {"A-B": "x"}, "x"),
        ("${localEnv:A-B}", {}, ""),
        ("${localEnv:A-B:d}", {}, "d"),
        ("${env:A}", {"A": "x"}, "x"),
        ("pre-${localEnv:A}-${B}", {"A": "1", "B": "2"}, "pre-1-2"),
        # One pass: a host value holding a variable is kept as it is.
        ("${localEnv:A}", {"A": "a${B}b", "B": "x"}, "a${B}b"),
        # Compose's, as _interpolate has them.
        ("${A:-d}", {}, "d"),
        # `$$` is no escape in devcontainer.json, only in a Compose file.
        ("$${localEnv:A}", {"A": "x"}, "$x"),
        ("a$$b", {}, "a$$b"),
        ("plain", {}, "plain"),
        # What only a dev container tool resolves.
        ("${containerEnv:PATH}:/x", {"PATH": "/bin"}, None),
        ("${localWorkspaceFolder}/x", {}, None),
        ("${containerWorkspaceFolderBasename}", {}, None),
        ("${devcontainerId}", {}, None),
        # No name at all: the CLI refuses it.
        ("${localEnv}", {"localEnv": "x"}, None),
        ("${env}", {}, None),
        ("${containerEnv}", {}, None),
        # A Compose variable that only begins like one is a Compose variable.
        ("${localWorkspaceFolderX}", {"localWorkspaceFolderX": "x"}, "x"),
    ],
)
def test_interpolate_devcontainer(
    value: str, env: dict[str, str], expected: object
) -> None:
    assert devcontainer_text._interpolate_devcontainer(value, env) == expected


# ---------------------------------------------------------------------------
# _mount_target
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("", None),
        ("source=/a,target=/b,type=bind", "/b"),
        ("source=/a, target = /b ,type=bind", "/b"),
        ("src=/a,dst=/b", "/b"),
        ("source=/a,destination=/b", "/b"),
        ("source=/a,type=bind", None),
        # A target naming a variable only VS Code resolves is no answer.
        ("source=/a,target=${containerWorkspaceFolder}", None),
        ("target=${x},dst=/b", "/b"),
        ("target=/first,dst=/second", "/first"),
        ("target", ""),
    ],
)
def test_mount_target(spec: str, expected: str | None) -> None:
    assert devcontainer_text._mount_target(spec) == expected

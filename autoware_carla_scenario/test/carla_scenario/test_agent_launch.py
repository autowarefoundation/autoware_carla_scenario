"""How ``scenario-agent`` starts an agent, moved out of
:mod:`~autoware_carla_scenario.agent.cli` (agent-skill-installer, yaml,
``os.execv()``) into the checked :mod:`~autoware_carla_scenario.agent.launch`.

The code moved verbatim.  These tests hold it to the code it replaces over
many generated inputs, results and exceptions alike, and check that the
command still hands out the same objects under their old names.  One change
since: the prompt goes last, after ``--``, so a request starting with ``-``
is not read as one of the agent's options (#4168); the reference below
pins that shape.
"""

from __future__ import annotations

import dataclasses
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.agent import cli, launch
from autoware_carla_scenario.agent.launch import (
    AGENTS,
    Agent,
    first_prompt,
    launch_command,
)

# ---------------------------------------------------------------------------
# The code agent.cli ran before, verbatim but for the names -- and for the
# ``--`` before the prompt (#4168).
# ---------------------------------------------------------------------------

_OLD_AGENTS: list[tuple[str, str, str]] = [
    ("claude", "/", "https://code.claude.com/docs/en/setup"),
    ("codex", "$", "https://github.com/openai/codex"),
]


def _old_first_prompt(agent: Agent, skill: str, request: Sequence[str]) -> str | None:
    text = " ".join(request).strip()
    if not text:
        return None
    return f"{agent.skill_sigil}{skill} {text}"


def _old_launch_command(agent: Agent, prompt: str | None) -> list[str]:
    return [agent.name] if prompt is None else [agent.name, "--", prompt]


def _outcome(function: Any, *args: Any) -> tuple[str, Any]:
    try:
        return ("value", function(*args))
    except Exception as error:  # noqa: BLE001 - compared, not handled
        return (type(error).__name__, str(error))


# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------


def test_the_agents_are_the_old_ones_in_order() -> None:
    assert [dataclasses.astuple(agent) for agent in AGENTS.values()] == _OLD_AGENTS
    assert list(AGENTS) == ["claude", "codex"]


def test_an_agent_is_frozen() -> None:
    with pytest.raises(dataclasses.FrozenInstanceError):
        AGENTS["claude"].name = "other"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("request_words", "expected"),
    [
        (["stop at", "a stop sign"], "/write-scenario stop at a stop sign"),
        (["  padded  "], "/write-scenario padded"),
        ([], None),
        (["", "  "], None),
    ],
)
def test_first_prompt(request_words: list[str], expected: str | None) -> None:
    assert first_prompt(AGENTS["claude"], "write-scenario", request_words) == expected


def test_launch_command() -> None:
    codex = AGENTS["codex"]
    assert launch_command(codex, None) == ["codex"]
    assert launch_command(codex, "$review-scenario x") == [
        "codex",
        "--",
        "$review-scenario x",
    ]
    # An empty prompt is still a prompt: only None leaves it out.
    assert launch_command(codex, "") == ["codex", "--", ""]


_BRIDGE = ["/py", "-m", "bridge", "ws://x"]


@pytest.mark.parametrize("agent", ["claude", "codex"])
@pytest.mark.parametrize(
    "prompt",
    [
        "- add a pedestrian crossing",
        "-5 m/s lead",
        "--continue fixing the lead",
        "--",
        "-c",
        "--mcp-config",
        "resume",
    ],
)
def test_an_editor_request_is_the_last_argument_after_double_dash(
    agent: str, prompt: str
) -> None:
    """A request that looks like an option (or a Codex subcommand) is still
    the prompt: it comes last, after the ``--`` that ends option parsing in
    both CLIs and ends --mcp-config's variadic list in Claude Code (#4168)."""
    command = launch_command(AGENTS[agent], prompt, _BRIDGE)
    assert command[-2:] == ["--", prompt]
    # The agent's own options come before it, unchanged.
    assert command[:-2] == launch_command(AGENTS[agent], None, _BRIDGE)
    assert command.index("--") == len(command) - 2


@pytest.mark.parametrize("agent", ["claude", "codex"])
@pytest.mark.parametrize(
    ("request_args", "prompt"),
    [
        (["- add a pedestrian crossing"], "- add a pedestrian crossing"),
        (["--", "--continue fixing the lead"], "--continue fixing the lead"),
    ],
)
def test_scenario_agent_editor_passes_a_dash_request_as_the_prompt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    agent: str,
    request_args: list[str],
    prompt: str,
) -> None:
    """End to end through ``scenario-agent --editor``, with ``os.execv``
    replaced: no agent runs (#4168)."""
    fake = tmp_path / agent
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    executed: list[list[str]] = []
    monkeypatch.setattr(cli.shutil, "which", lambda _: str(fake))
    monkeypatch.setattr(cli.os, "execv", lambda _p, argv: executed.append(list(argv)))
    monkeypatch.setattr(cli, "find_repository_root", lambda _: None)
    url = "ws://127.0.0.1:41234/#t0k3n-abcdefghijklmnop"
    cli.main([agent, "--editor", url, *request_args])
    assert len(executed) == 1
    argv = executed[0]
    assert argv[0] == agent
    assert argv[-2:] == ["--", prompt]
    assert argv.index("--") == len(argv) - 2


@pytest.mark.parametrize("agent", ["claude", "codex"])
def test_no_editor_request_adds_no_double_dash(agent: str) -> None:
    command = launch_command(AGENTS[agent], None, _BRIDGE)
    assert "--" not in command
    assert command[0] == agent
    assert command[1] == ("--mcp-config" if agent == "claude" else "-c")


def test_cli_re_exports_the_same_objects() -> None:
    assert cli.AGENTS is launch.AGENTS
    assert cli.Agent is launch.Agent
    assert cli.first_prompt is launch.first_prompt
    assert cli.launch_command is launch.launch_command


# ---------------------------------------------------------------------------
# The differential check
# ---------------------------------------------------------------------------

_PIECES = [" ", "\t", "\n", "\u3000", "\xa0", "\u200b", "a", "Z", "/", "$", "é", "-"]
_SERVERS: list[list[str] | None] = [None, [], ["/py"], _BRIDGE]


def _text(rng: random.Random) -> str:
    return "".join(rng.choice(_PIECES) for _ in range(rng.randrange(0, 5)))


def test_first_prompt_and_launch_command_match_the_old_code() -> None:
    rng = random.Random(2026)
    for _ in range(5000):
        agent = (
            AGENTS[rng.choice(list(AGENTS))]
            if rng.random() < 0.3
            else Agent(_text(rng), _text(rng), _text(rng))
        )
        skill = _text(rng)
        words: Any = [_text(rng) for _ in range(rng.randrange(0, 4))]
        roll = rng.random()
        if roll < 0.05:
            words = "".join(words)
        elif roll < 0.08:
            words = [*words, rng.choice([None, 1, b"x"])]
        elif roll < 0.1:
            words = rng.choice([None, 3])
        prompt = _outcome(first_prompt, agent, skill, words)
        assert prompt == _outcome(_old_first_prompt, agent, skill, words), words
        given = prompt[1] if prompt[0] == "value" else rng.choice([None, "", "x"])
        assert _outcome(launch_command, agent, given) == _outcome(
            _old_launch_command, agent, given
        )
        # With the editor bridge too: its options, then ``--`` and the prompt.
        server = rng.choice(_SERVERS)
        with_server = launch_command(agent, given, server)
        options = launch_command(agent, None, server)
        if given is None:
            # The name may be any text here; no ``--`` follows it.
            assert with_server == options
            assert "--" not in options[1:]
        else:
            assert with_server == [*options, "--", given]

"""How ``scenario-agent`` starts a coding agent: the agents, the prompt, the command.

The coding agents :mod:`.cli` can install the skills into and start
(:class:`Agent`, :data:`AGENTS`), the first prompt that invokes a skill on the
user's request (:func:`first_prompt`), and the command line that starts the
agent's interactive session on it (:func:`launch_command`).  Kept apart from
:mod:`.cli`, which installs the skills with agent-skill-installer, reads their
frontmatter with yaml and hands the process to the agent with ``os.execv()``;
:mod:`.cli` re-exports them.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass

from ..text_escape import toml_string

__all__ = ["AGENTS", "EDITOR_SERVER", "Agent", "first_prompt", "launch_command"]

#: The name the editor's MCP server has in the agent (its tools show as
#: ``mcp__scenario_editor__get_scenario`` in Claude Code).
EDITOR_SERVER = "scenario_editor"


@dataclass(frozen=True)
class Agent:
    """A coding agent the skills can be installed into and started."""

    # Both agent-skill-installer's agent name and the command that starts the
    # agent's interactive session.
    name: str
    # How a prompt invokes a skill: ``/name`` in Claude Code, ``$name`` in Codex.
    skill_sigil: str
    # Where to get the agent when its command is missing.
    install_hint: str


AGENTS: dict[str, Agent] = {
    agent.name: agent
    for agent in (
        Agent("claude", "/", "https://code.claude.com/docs/en/setup"),
        Agent("codex", "$", "https://github.com/openai/codex"),
    )
}


def first_prompt(agent: Agent, skill: str, request: Sequence[str]) -> str | None:
    """Return the prompt that invokes ``skill`` on ``request``, if there is one.

    With no request, the agent starts without a prompt: the skills are
    installed and the user picks one from the session.
    """
    text = " ".join(request).strip()
    if not text:
        return None
    return f"{agent.skill_sigil}{skill} {text}"


def launch_command(
    agent: Agent, prompt: str | None, editor_server: Sequence[str] | None = None
) -> list[str]:
    """Return the command that starts ``agent``'s interactive session.

    With *editor_server* (the command that starts the editor bridge,
    :mod:`.editor_bridge`), the session has it as an MCP server, named
    :data:`EDITOR_SERVER`: Claude Code through ``--mcp-config`` (JSON),
    Codex through ``-c mcp_servers.<name>.*`` overrides (TOML values,
    quoted with :func:`~..text_escape.toml_string`: ``json.dumps`` writes a
    character outside the BMP as a surrogate pair, which TOML refuses,
    #4071).
    """
    command = [agent.name] if prompt is None else [agent.name, prompt]
    if editor_server:
        program, *args = editor_server
        if agent.name == "claude":
            # Last: --mcp-config takes every argument up to the next option,
            # so a prompt after it would be read as another config.
            config = {"mcpServers": {EDITOR_SERVER: {"command": program, "args": args}}}
            command += ["--mcp-config", json.dumps(config)]
        else:
            command += [
                "-c",
                f"mcp_servers.{EDITOR_SERVER}.command={toml_string(program)}",
                "-c",
                f"mcp_servers.{EDITOR_SERVER}.args=[{', '.join(map(toml_string, args))}]",
            ]
    return command

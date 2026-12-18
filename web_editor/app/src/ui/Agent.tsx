// "Edit with…": connect a local coding agent (Claude Code, Codex) to the
// document open here (#3635; src/agent/bridge.ts).

import { useEffect, useState } from "preact/hooks";
import {
  AGENT_LABELS,
  type AgentName,
  agentStore,
  connect,
  disconnect,
  launchCommand,
  localCommand,
  newPairing,
} from "../agent/bridge";
import { wheelsUrl } from "../preview/client";
import { toast } from "../state/app";
import { useSelector } from "../state/createStore";

/** The framework version the site's preview bundle holds: the release the
 *  command installs, so that the bridge's tools are the page's. */
async function bundledVersion(): Promise<string | null> {
  try {
    const res = await fetch(`${wheelsUrl()}bundle.json`);
    if (!res.ok) return null;
    const manifest = await res.json();
    const v = manifest?.packages?.["autoware-carla-scenario"]?.version;
    return typeof v === "string" && /^\d+\.\d+\.\d+$/.test(v) ? v : null;
  } catch {
    return null;
  }
}

async function copy(text: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text);
    toast("Command copied: paste it into a terminal");
  } catch {
    prompt("Copy this command", text);
  }
}

/** The top bar's button, which shows the connection too. */
export function AgentButton() {
  const { status, pairing, busy } = useSelector(agentStore, (s) => s);
  const label =
    status === "connected" && pairing
      ? `● ${AGENT_LABELS[pairing.agent]}${busy ? ` · ${busy}` : ""}`
      : status === "waiting"
        ? "○ Waiting for the agent…"
        : "Edit with…";
  return (
    <button
      type="button"
      class={`agent-button ${status}`}
      onClick={() => agentStore.set({ dialogOpen: true })}
      title="Edit this scenario with a coding agent in a terminal (Claude Code, Codex)"
    >
      {label}
    </button>
  );
}

export function AgentDialog(props: {
  Dialog: (p: {
    title: string;
    onClose: () => void;
    children: preact.ComponentChildren;
    wide?: boolean;
  }) => preact.JSX.Element;
}) {
  const { status, pairing } = useSelector(agentStore, (s) => s);
  const [version, setVersion] = useState<string | null>(null);
  useEffect(() => {
    void bundledVersion().then(setVersion);
  }, []);
  const close = () => agentStore.set({ dialogOpen: false });
  const choose = (agent: AgentName) => connect(newPairing(agent));
  const { Dialog } = props;
  return (
    <Dialog title="Edit with a coding agent" onClose={close} wide>
      <p class="muted small">
        A coding agent in a terminal on this computer edits the scenario open here: it reads and
        writes the document, validates it, runs the preview and asks about the map. You see each
        change at once, and Ctrl+Z undoes it. Nothing leaves this computer but what the agent itself
        sends.
      </p>
      <div class="inline wrap">
        {(Object.keys(AGENT_LABELS) as AgentName[]).map((agent) => (
          <button
            type="button"
            key={agent}
            class={pairing?.agent === agent ? "primary" : ""}
            onClick={() => choose(agent)}
          >
            {AGENT_LABELS[agent]}
          </button>
        ))}
        {pairing ? (
          <button type="button" onClick={disconnect}>
            Disconnect
          </button>
        ) : null}
      </div>
      {pairing ? (
        <>
          <p class="small">Run this in a terminal (it starts {AGENT_LABELS[pairing.agent]}):</p>
          <div class="command">
            <code>{launchCommand(pairing, version)}</code>
            <button type="button" onClick={() => void copy(launchCommand(pairing, version))}>
              Copy
            </button>
          </div>
          <p class="muted small">
            In a scenario package or a checkout of the framework, with the <code>agent</code> extra:
          </p>
          <div class="command">
            <code>{localCommand(pairing)}</code>
            <button type="button" onClick={() => void copy(localCommand(pairing))}>
              Copy
            </button>
          </div>
          <p class={`agent-status ${status}`}>
            {status === "connected"
              ? `● Connected: ${AGENT_LABELS[pairing.agent]} can edit this scenario. Ask it in the terminal.`
              : "○ Waiting for the agent: this page connects as soon as it starts. Keep the page open."}
          </p>
          <p class="muted small">
            The command needs <a href="https://docs.astral.sh/uv/">uv</a> and the agent's own
            command (<code>{pairing.agent}</code>). The browser may ask to let this site reach this
            computer: allow it. The link is this tab's: a reload reconnects; another tab needs its
            own.
          </p>
        </>
      ) : (
        <p class="muted small">Pick the agent to get the command that starts it.</p>
      )}
    </Dialog>
  );
}

// The page's end of the bridge to a local coding agent (#3635): the agent's
// MCP server (`scenario-agent <agent> --editor <url>`, which runs
// autoware_carla_scenario.agent.editor_bridge) listens on 127.0.0.1; this
// connects to it, says hello with the pairing's token, and runs the tools
// it is sent (./tools.ts).

import { toast } from "../state/app";
import { createStore } from "../state/createStore";
import { changeStore, summarise } from "./changes";
import { setAgentLabel, TOOLS, type Tool, type ToolArgs } from "./tools";

export type AgentName = "claude" | "codex";

export const AGENT_LABELS: Record<AgentName, string> = {
  claude: "Claude Code",
  codex: "Codex",
};

/** Where the bridge listens and the secret it checks, made here. */
export interface Pairing {
  agent: AgentName;
  port: number;
  token: string;
}

export interface AgentState {
  pairing: Pairing | null;
  status: "off" | "waiting" | "connected";
  /** The tool the agent is running now, for the top bar. */
  busy: string | null;
  dialogOpen: boolean;
}

export const agentStore = createStore<AgentState>({
  pairing: null,
  status: "off",
  busy: null,
  dialogOpen: false,
});

const KEY = "acs-editor.agent-pairing";

setAgentLabel(() => {
  const p = agentStore.get().pairing;
  return p ? AGENT_LABELS[p.agent] : "The agent";
});

/** A new pairing: a free-looking port and a 128-bit token. */
export function newPairing(
  agent: AgentName,
  random = crypto.getRandomValues.bind(crypto),
): Pairing {
  const bytes = random(new Uint8Array(18));
  const token = btoa(String.fromCharCode(...bytes))
    .replace(/\+/g, "-")
    .replace(/\//g, "_")
    .replace(/=+$/, "");
  const port = 20000 + (((bytes[0] << 8) | bytes[1]) % 40000);
  return { agent, port, token };
}

export function bridgeUrl(p: Pairing): string {
  return `ws://127.0.0.1:${p.port}/#${p.token}`;
}

/** The command that starts the agent connected to this page. With the
 *  framework's *version* (the bundle's), uvx installs that release. */
export function launchCommand(p: Pairing, version: string | null): string {
  const pin = version ? `==${version}` : "";
  return `uvx --from 'autoware-carla-scenario[agent]${pin}' scenario-agent ${p.agent} --editor '${bridgeUrl(p)}'`;
}

/** The same, from a checkout or a scenario package whose environment has
 *  the framework (and the `agent` extra). */
export function localCommand(p: Pairing): string {
  return `uv run scenario-agent ${p.agent} --editor '${bridgeUrl(p)}'`;
}

/** Run one call from the bridge; the reply to send back. */
export async function answer(
  message: { id?: unknown; tool?: unknown; args?: unknown },
  tools: Record<string, Tool> = TOOLS,
): Promise<{ id: unknown; result?: unknown; error?: string }> {
  const tool = typeof message.tool === "string" ? tools[message.tool] : undefined;
  if (!tool) return { id: message.id, error: `unknown tool ${String(message.tool)}` };
  try {
    const args = (message.args && typeof message.args === "object" ? message.args : {}) as ToolArgs;
    return { id: message.id, result: await tool(args) };
  } catch (e) {
    return { id: message.id, error: e instanceof Error ? e.message : String(e) };
  }
}

const RETRY_MS = 2000;
let socket: WebSocket | null = null;
let retry: ReturnType<typeof setTimeout> | null = null;

function savePairing(p: Pairing | null): void {
  try {
    if (p) sessionStorage.setItem(KEY, JSON.stringify(p));
    else sessionStorage.removeItem(KEY);
  } catch {
    /* storage unavailable: the pairing lasts for this page only */
  }
}

/** The pairing this tab made before a reload, if any: the agent's bridge is
 *  still listening for it. */
export function restorePairing(): void {
  try {
    const raw = sessionStorage.getItem(KEY);
    const p = raw ? (JSON.parse(raw) as Pairing) : null;
    if (p && (p.agent === "claude" || p.agent === "codex") && p.port && p.token) connect(p);
  } catch {
    /* nothing to restore */
  }
}

/** Keep connecting to the bridge of *p* until it answers, and stay connected. */
export function connect(p: Pairing): void {
  disconnect();
  savePairing(p);
  agentStore.set({ pairing: p, status: "waiting" });
  attempt(p);
}

export function disconnect(): void {
  if (retry) clearTimeout(retry);
  retry = null;
  const s = socket;
  socket = null;
  s?.close();
  savePairing(null);
  agentStore.set({ pairing: null, status: "off", busy: null });
}

function attempt(p: Pairing): void {
  if (agentStore.get().pairing !== p) return;
  let ws: WebSocket;
  try {
    ws = new WebSocket(`ws://127.0.0.1:${p.port}/`);
  } catch {
    retry = setTimeout(() => attempt(p), RETRY_MS);
    return;
  }
  socket = ws;
  ws.onopen = () => ws.send(JSON.stringify({ type: "hello", token: p.token }));
  ws.onmessage = async (event) => {
    let message: { type?: string; id?: unknown; tool?: unknown; args?: unknown };
    try {
      message = JSON.parse(String(event.data));
    } catch {
      return;
    }
    if (message.type === "welcome") {
      agentStore.set({ status: "connected" });
      toast(`${AGENT_LABELS[p.agent]} is connected: it can edit this scenario.`);
      return;
    }
    if (message.type !== "call") return;
    agentStore.set({ busy: String(message.tool) });
    const reply = await answer(message);
    agentStore.set({ busy: null });
    const edit = changeStore.get().edit;
    if (message.tool === "set_scenario" && !reply.error && edit)
      toast(
        `${AGENT_LABELS[p.agent]} changed ${summarise(edit.changes)}. Changes (top bar) shows the diff; Ctrl+Z undoes it.`,
        "info",
        8000,
      );
    if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(reply));
  };
  ws.onclose = (event) => {
    if (socket !== ws) return; // replaced or disconnected on purpose
    socket = null;
    if (agentStore.get().pairing !== p) return;
    if (event.code === 4401 || event.code === 4403) {
      agentStore.set({ status: "off", busy: null });
      toast(`The agent's bridge refused this page (${event.reason || event.code}).`, "error");
      return;
    }
    if (event.code === 4409) {
      // Another page paired with the same bridge (a duplicated tab copies
      // this one's sessionStorage). Let it keep the link: retrying would
      // take it back, and the two would replace each other forever.
      savePairing(null);
      agentStore.set({ pairing: null, status: "off", busy: null });
      toast(
        `${AGENT_LABELS[p.agent]} is now connected to another tab, so this one let go of it. To use an agent here, pair again and start it with the new command.`,
        "info",
        7000,
      );
      return;
    }
    if (agentStore.get().status === "connected")
      toast(`${AGENT_LABELS[p.agent]} disconnected; waiting for it again.`);
    agentStore.set({ status: "waiting", busy: null });
    retry = setTimeout(() => attempt(p), RETRY_MS);
  };
}

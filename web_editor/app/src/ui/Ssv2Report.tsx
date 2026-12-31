// What the import of a scenario_simulator_v2 scenario said (ssv2/import.ts):
// while it converts, a status line; then, by document, what it carried over
// differently and what it left out.

import { ssv2Store } from "../ssv2/import";
import { useSelector } from "../state/createStore";
import { Dialog } from "./Dialog";

export function Ssv2Status() {
  const status = useSelector(ssv2Store, (s) => s.status);
  return status ? <div class="toast ssv2-status">{status}</div> : null;
}

const ORDER = { error: 0, warning: 1, info: 2 } as const;

export function Ssv2ReportDialog() {
  const report = useSelector(ssv2Store, (s) => s.report);
  if (!report) return null;
  const close = () => ssv2Store.set({ report: null });
  return (
    <Dialog title={`Imported ${report.scenario}`} onClose={close} wide>
      <p class="muted small">
        Converted from scenario_simulator_v2: {report.documents.length} draft
        {report.documents.length === 1 ? "" : "s"}. An error is something the drafts leave out; a
        warning, something they do differently from ssv2. What a draft runs is the framework's:
        check it in the preview.
      </p>
      {report.documents.map((d) => {
        const said = [...d.diagnostics].sort((a, b) => ORDER[a.severity] - ORDER[b.severity]);
        return (
          <section key={d.id}>
            <h3>
              {d.title} <span class="muted small">({d.id})</span>
            </h3>
            {said.length ? (
              <ul class="ssv2-report">
                {said.map((m, i) => (
                  <li key={i} class={m.severity}>
                    <b>{m.severity}</b> <code>{m.path}</code> {m.message}
                  </li>
                ))}
              </ul>
            ) : (
              <p class="muted small">Nothing to say: every part of it was converted.</p>
            )}
          </section>
        );
      })}
      <div class="inline">
        <button type="button" class="primary" onClick={close}>
          OK
        </button>
      </div>
    </Dialog>
  );
}

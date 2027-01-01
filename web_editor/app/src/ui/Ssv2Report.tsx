// What an import of scenario_simulator_v2 scenarios said (ssv2/import.ts):
// while it converts, a status line; then, by scenario, why it was not
// converted, or by document, what it carried over differently and what it
// left out.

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
  const { scenarios } = report;
  const drafts = scenarios.reduce((n, s) => n + s.documents.length, 0);
  const failed = scenarios.filter((s) => s.error !== null).length;
  const title =
    scenarios.length === 1
      ? `Imported ${scenarios[0].scenario}`
      : `Imported ${scenarios.length} scenarios`;
  return (
    <Dialog title={title} onClose={close} wide>
      <p class="muted small">
        Converted from scenario_simulator_v2: {drafts} draft{drafts === 1 ? "" : "s"}
        {failed ? `; ${failed} scenario${failed === 1 ? "" : "s"} not converted` : ""}. An error is
        something the drafts leave out; a warning, something they do differently from ssv2. What a
        draft runs is the framework's: check it in the preview.
      </p>
      {report.notes.length > 0 && (
        <ul class="ssv2-report">
          {report.notes.map((n) => (
            <li key={n} class="warning">
              <b>warning</b> {n}
            </li>
          ))}
        </ul>
      )}
      {scenarios.map((s) => (
        <div key={s.scenario}>
          {scenarios.length > 1 && <h3>{s.scenario}</h3>}
          {s.error !== null && (
            <ul class="ssv2-report">
              <li class="error">
                <b>not converted</b> <pre class="small">{s.error}</pre>
              </li>
            </ul>
          )}
          {s.documents.map((d) => {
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
        </div>
      ))}
      <div class="inline">
        <button type="button" class="primary" onClick={close}>
          OK
        </button>
      </div>
    </Dialog>
  );
}

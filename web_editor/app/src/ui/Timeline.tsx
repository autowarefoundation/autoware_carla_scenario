// The arrangement: one track per entity and one for the environment, the
// actions as cards in step columns, and the PASS / FAIL rows below. A step
// is "a set of actions nothing orders", not a time: the trigger under each
// card decides when it fires (docs: the old editor's "What a step is").

import { describeAction, describeCondition } from "../model/describe";
import {
  type ActionNode,
  actorOrder,
  columnOf,
  dependenciesOf,
  entityColor,
  newCondition,
  type ScenarioDocument,
  setColumn,
  spawnS,
  trackOf,
  walkConditions,
} from "../model/doc";
import { actionSpec, conditionSpec } from "../model/schema";
import { app, edit, previewStore, select } from "../state/app";
import { useSelector } from "../state/createStore";
import { ConditionTypeSelect } from "./ConditionTree";
import { AddActionMenu, AddEntityMenu } from "./Inspector";

export function Timeline() {
  const doc = useSelector(app, (s) => s.doc);
  const selection = useSelector(app, (s) => s.selection);
  const frame = useSelector(previewStore, (s) => s.frame);
  if (!doc) return null;
  const tracks = [...actorOrder(doc), "@environment"];
  const byTrack = new Map<string, ActionNode[]>();
  for (const a of doc.actions) {
    const t = trackOf(doc, a);
    byTrack.set(t, [...(byTrack.get(t) ?? []), a]);
  }
  const maxCol = Math.max(0, ...doc.actions.map((a) => columnOf(doc, a.id)));
  const columns = Array.from({ length: maxCol + 2 }, (_, i) => i);
  const selectedId =
    selection.kind === "action" || selection.kind === "entity" || selection.kind === "condition"
      ? selection.id
      : null;
  const conditions = frame?.conditions ?? {};
  const states = frame?.actions ?? {};
  const unsupported = new Set(frame?.unsupported ?? []);
  const gridStyle = {
    gridTemplateColumns: `var(--head-w) repeat(${columns.length}, minmax(190px, 1fr))`,
  };

  const moveTo = (actionId: string, column: number) => {
    edit((d) => {
      setColumn(d, actionId, column);
      // Dependents may not share or precede a step they wait on.
      for (let pass = 0; pass < d.actions.length; pass++) {
        let changed = false;
        for (const a of d.actions) {
          for (const dep of dependenciesOf(a)) {
            if (d.actions.some((x) => x.id === dep) && columnOf(d, a.id) <= columnOf(d, dep)) {
              setColumn(d, a.id, columnOf(d, dep) + 1);
              changed = true;
            }
          }
        }
        if (!changed) break;
      }
    });
  };

  return (
    <div class="timeline">
      <div class="tl-grid" style={gridStyle}>
        <div class="tl-corner">
          <span>Step</span>
          <AddEntityMenu doc={doc} />
        </div>
        {columns.map((c) => (
          <div class={`tl-ruler${c % 2 ? " odd" : ""}`} key={c}>
            {c + 1}
          </div>
        ))}
        {tracks.map((track) => {
          const entity = doc.entities.find((e) => e.id === track);
          const color = entity ? entityColor(doc, entity.id) : "var(--muted)";
          const actions = byTrack.get(track) ?? [];
          const actor = frame?.actors.find((a) => a.id === track);
          return [
            <div
              class={`tl-head${selectedId === track ? " selected" : ""}`}
              key={`h-${track}`}
              style={{ "--track": color }}
              onClick={() => (entity ? select({ kind: "entity", id: entity.id }) : undefined)}
            >
              <div class="tl-head-title">
                <span class="dot" />
                <b>{entity ? entity.title || entity.id : "Environment"}</b>
                {entity ? <span class="muted small"> {entity.kind}</span> : null}
              </div>
              {entity ? (
                <div class="muted small">
                  {entity.spawn?.mode === "constraint_search" ? "searched · " : ""}lanelet{" "}
                  {entity.spawn?.lanelet_id} · s {spawnS(entity.spawn)}
                  {entity.goal ? ` → ${entity.goal.lanelet_id}` : ""}
                  {actor ? ` · ${(actor.speed * 3.6).toFixed(0)} km/h` : ""}
                </div>
              ) : (
                <div class="muted small">signals, traffic, weather, props</div>
              )}
              <div onClick={(e) => e.stopPropagation()}>
                <AddActionMenu doc={doc} track={track} />
              </div>
            </div>,
            ...columns.map((c) => (
              <div
                class={`tl-cell${c % 2 ? " odd" : ""}`}
                key={`${track}-${c}`}
                style={{ "--track": color }}
                onDragOver={(e) => {
                  if (e.dataTransfer?.types.includes(`acs/track-${track.toLowerCase()}`)) {
                    e.preventDefault();
                    (e.currentTarget as HTMLElement).classList.add("drop");
                  }
                }}
                onDragLeave={(e) => (e.currentTarget as HTMLElement).classList.remove("drop")}
                onDrop={(e) => {
                  (e.currentTarget as HTMLElement).classList.remove("drop");
                  const id = e.dataTransfer?.getData("text/plain");
                  if (id) moveTo(id, c);
                }}
              >
                {actions
                  .filter((a) => columnOf(doc, a.id) === c)
                  .map((a) => (
                    <ActionCard
                      key={a.id}
                      doc={doc}
                      action={a}
                      track={track}
                      selected={selectedId === a.id}
                      state={states[a.id]}
                      conditions={conditions}
                      unsupported={unsupported}
                    />
                  ))}
              </div>
            )),
          ];
        })}
        {(["pass", "fail"] as const).map((side) => [
          <div class={`tl-head verdict ${side}`} key={`h-${side}`}>
            <div class="tl-head-title">
              <b>{side.toUpperCase()}</b>
            </div>
            <div class="muted small">{side === "pass" ? "all must hold" : "any ends the run"}</div>
            <ConditionTypeSelect
              placeholder="+ condition…"
              onChange={(type) => {
                const node = newCondition(type);
                edit((d) => {
                  d.assertions[side].push(node);
                });
                select({ kind: "condition", id: node.id });
              }}
            />
          </div>,
          <div
            class={`tl-verdict ${side}`}
            key={`r-${side}`}
            style={{ gridColumn: `span ${columns.length}` }}
          >
            {doc.assertions[side].map((c) => {
              const live = conditions[c.id];
              const isReason = frame?.verdict?.reason === c.id;
              return (
                <button
                  type="button"
                  key={c.id}
                  class={`chip ${side}${selectedId && walkConditions(c).some((n) => n.id === selectedId) ? " selected" : ""}${live === true ? " live-true" : live === false ? " live-false" : ""}${isReason ? " reason" : ""}`}
                  onClick={() => select({ kind: "condition", id: c.id })}
                  title={conditionSpec(c.type)?.description || undefined}
                >
                  {live !== undefined ? <span class={`truth ${live ? "true" : "false"}`} /> : null}
                  {describeCondition(doc, c)}
                  {walkConditions(c).some((n) => unsupported.has(n.type)) ? (
                    <span class="badge warn">not previewed</span>
                  ) : null}
                </button>
              );
            })}
            {doc.assertions[side].length === 0 ? <span class="muted small">none</span> : null}
          </div>,
        ])}
      </div>
    </div>
  );
}

function ActionCard(props: {
  doc: ScenarioDocument;
  action: ActionNode;
  track: string;
  selected: boolean;
  state?: string;
  conditions: Record<string, boolean>;
  unsupported: Set<string>;
}) {
  const { doc, action } = props;
  const spec = actionSpec(action.type);
  const trigger = action.trigger;
  const leaves = walkConditions(trigger).filter((n) => conditionSpec(n.type)?.kind === "leaf");
  const deps = dependenciesOf(action);
  return (
    <div
      class={`card ${spec?.visual_kind ?? "instant"}${props.selected ? " selected" : ""}${props.state ? ` state-${props.state}` : ""}${action.enabled === false ? " disabled" : ""}`}
      draggable
      onDragStart={(e) => {
        e.dataTransfer?.setData("text/plain", action.id);
        e.dataTransfer?.setData(`acs/track-${props.track.toLowerCase()}`, "1");
      }}
      onClick={() => select({ kind: "action", id: action.id })}
      title={spec?.description}
    >
      <div class="card-title">
        <span class="glyph">{spec?.visual_kind === "continuous" ? "▬" : "◆"}</span>
        {describeAction(action)}
        {props.state ? <span class={`state-badge state-${props.state}`}>{props.state}</span> : null}
      </div>
      <div class="card-sub muted small">
        {[
          spec?.title && spec.title !== action.title ? spec.title : null,
          action.phase === "init" ? "init" : null,
          action.once === false ? "repeats" : null,
          action.overrides ? "overrides" : null,
        ]
          .filter(Boolean)
          .join(" · ")}
        {props.unsupported.has(action.type) ? <span class="badge warn">not previewed</span> : null}
      </div>
      {trigger ? (
        <div class="card-trigger">
          {conditionSpec(trigger.type)?.kind === "composite" ? (
            <div class="trigger-op">{conditionSpec(trigger.type)?.visual.metric}</div>
          ) : null}
          {(leaves.length ? leaves : [trigger]).slice(0, 4).map((n) => {
            const live = props.conditions[n.id];
            return (
              <div
                class={`trigger-leaf${live === true ? " live-true" : live === false ? " live-false" : ""}`}
                key={n.id}
                onClick={(e) => {
                  e.stopPropagation();
                  select({ kind: "action", id: action.id });
                  setTimeout(
                    () =>
                      document
                        .querySelector(`[data-cond="${n.id}"]`)
                        ?.scrollIntoView({ block: "center" }),
                    30,
                  );
                }}
              >
                {live !== undefined ? <span class={`truth ${live ? "true" : "false"}`} /> : null}
                {describeCondition(doc, n)}
              </div>
            );
          })}
          {leaves.length > 4 ? <div class="muted small">+{leaves.length - 4} more</div> : null}
        </div>
      ) : (
        <div class="card-trigger muted small">fires immediately</div>
      )}
      {deps.length ? (
        <div class="card-deps small">
          after: {deps.map((d) => doc.actions.find((a) => a.id === d)?.title || d).join(", ")}
        </div>
      ) : null}
    </div>
  );
}

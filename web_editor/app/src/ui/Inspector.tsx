// The right-hand inspector: the form for whatever is selected.

import { useState } from "preact/hooks";
import { otherThanNamed } from "../map/maps";
import { describeCondition } from "../model/describe";
import {
  type ActionNode,
  assertionList,
  columnOf,
  type Entity,
  findCondition,
  newAction,
  newCondition,
  newEntity,
  newId,
  removeAction,
  removeEntity,
  renameEntity,
  replaceCondition,
  type ScenarioDocument,
  setColumn,
} from "../model/doc";
import {
  actionSpec,
  actsAs,
  ENTITY_KINDS,
  type EntityKinds,
  groupBy,
  kindText,
  schema,
} from "../model/schema";
import { dumpDocumentYaml, loadDocumentYaml } from "../model/yaml";
import { app, edit, previewStore, select, setDraftMap, toast } from "../state/app";
import { useSelector } from "../state/createStore";
import { ConditionEditor, ConditionTypeSelect } from "./ConditionTree";
import { Fields, NumberInput, PickButton, Row, YamlInput } from "./fields";

const ID_PATTERN = /^[A-Za-z_][A-Za-z0-9_]*$/;

export function Inspector() {
  const doc = useSelector(app, (s) => s.doc);
  const selection = useSelector(app, (s) => s.selection);
  useSelector(app, (s) => s.picking); // re-render the Pick buttons
  if (!doc) return null;
  let body = null;
  if (selection.kind === "entity") {
    const e = doc.entities.find((x) => x.id === selection.id);
    body = e ? <EntityInspector doc={doc} entity={e} /> : null;
  } else if (selection.kind === "action") {
    const a = doc.actions.find((x) => x.id === selection.id);
    body = a ? <ActionInspector doc={doc} action={a} /> : null;
  } else if (selection.kind === "condition") {
    body = <ConditionInspector doc={doc} id={selection.id} />;
  } else if (selection.kind === "advanced") {
    body = <AdvancedInspector doc={doc} />;
  }
  return <div class="inspector">{body ?? <ScenarioInspector doc={doc} />}</div>;
}

function Section(props: {
  title: string;
  children: preact.ComponentChildren;
  actions?: preact.ComponentChildren;
}) {
  return (
    <section class="section">
      <header class="section-head">
        <h3>{props.title}</h3>
        <span class="spacer" />
        {props.actions}
      </header>
      {props.children}
    </section>
  );
}

function TextInput(props: {
  value: unknown;
  onInput: (v: string) => void;
  placeholder?: string;
  invalid?: boolean;
}) {
  return (
    <input
      type="text"
      class={props.invalid ? "invalid" : ""}
      value={props.value == null ? "" : String(props.value)}
      placeholder={props.placeholder}
      onInput={(e) => props.onInput((e.target as HTMLInputElement).value)}
    />
  );
}

// --- Scenario -----------------------------------------------------------------

function ScenarioInspector({ doc }: { doc: ScenarioDocument }) {
  const map = useSelector(app, (s) => s.map);
  const other = map ? otherThanNamed(doc.map, map) : null;
  return (
    <>
      <Section title="Scenario">
        <div class="fields">
          <Row
            label="Id"
            help="Names the scenario package; letters, digits and _."
            error={
              ID_PATTERN.test(doc.id) ? null : "letters, digits and _, not starting with a digit"
            }
          >
            <TextInput
              value={doc.id}
              onInput={(v) =>
                edit((d) => {
                  d.id = v;
                }, "doc.id")
              }
              invalid={!ID_PATTERN.test(doc.id)}
            />
          </Row>
          <Row label="Title">
            <TextInput
              value={doc.title}
              onInput={(v) =>
                edit((d) => {
                  d.title = v;
                }, "doc.title")
              }
            />
          </Row>
          <Row label="Description" wide>
            <textarea
              rows={3}
              value={doc.description ?? ""}
              onInput={(e) =>
                edit((d) => {
                  d.description = (e.target as HTMLTextAreaElement).value;
                }, "doc.description")
              }
            />
          </Row>
          <Row label="Timeout" unit="s" help="The run fails when it is reached.">
            <NumberInput
              value={doc.timeout_seconds}
              onChange={(v) =>
                edit((d) => {
                  d.timeout_seconds = v ?? 30;
                }, "doc.timeout")
              }
            />
          </Row>
        </div>
      </Section>
      <Section
        title="Map"
        actions={
          <button type="button" onClick={() => app.set({ mapDialogOpen: true })}>
            Change…
          </button>
        }
      >
        <p class="muted small">
          Drawn: <b>{map?.name ?? "none"}</b>
          {map ? ` · ${Object.keys(map.lanelets.lanelets).length} lanelets` : ""}
        </p>
        {other ? (
          <div class="note warn">
            The scenario names {other.title}, and its lanelet ids are that map's: on the map drawn
            they can be other roads.{" "}
            <button type="button" onClick={() => setDraftMap({ kind: "builtin", key: other.key })}>
              Use {other.title}
            </button>
          </div>
        ) : null}
        <div class="fields">
          {(["group", "name", "source", "directory", "lanelet2_path", "xodr_path"] as const).map(
            (k) => (
              <Row
                label={k}
                key={k}
                help={
                  k === "group" && (doc.map?.source || doc.map?.directory)
                    ? "Not used: a map named by its source or directory runs through a group of its own."
                    : k === "name"
                      ? mapNameHelp(doc.map)
                      : undefined
                }
              >
                <TextInput
                  value={doc.map?.[k] ?? ""}
                  onInput={(v) =>
                    edit((d) => {
                      // An empty group stays "": a map named by its source
                      // or directory has none.  Another empty field is unset.
                      d.map = {
                        ...(d.map ?? {}),
                        [k]: v === "" && k !== "name" && k !== "group" ? null : v,
                      };
                    }, `map.${k}`)
                  }
                />
              </Row>
            ),
          )}
        </div>
      </Section>
      <Section title="Entities" actions={<AddEntityMenu doc={doc} />}>
        <ul class="list">
          {doc.entities.map((e) => (
            <li key={e.id}>
              <button
                type="button"
                class="link"
                onClick={() => select({ kind: "entity", id: e.id })}
              >
                {e.title || e.id}
              </button>
              <span class="muted small">
                {" "}
                {kindText(e.kind)} · lanelet {e.spawn?.lanelet_id}
              </span>
            </li>
          ))}
        </ul>
      </Section>
      <Section title="Logical scenario">
        <p class="muted small">
          {(doc.parameters?.length ?? 0) > 0
            ? `${doc.parameters!.length} parameter(s)`
            : "No parameters"}
          {doc.sweep ? " · a sweep" : ""}
          {doc.route ? " · a route search" : ""}
          {doc.gate ? " · a gate" : ""}
        </p>
        <button type="button" onClick={() => select({ kind: "advanced" })}>
          Parameters, sweep and raw YAML…
        </button>
      </Section>
    </>
  );
}

/** The Map section's name hint: a map.name that is only its directory's
 *  folder name (an Autoware map folder's ``autoware``, say) is likely not the
 *  CARLA world the map is loaded as. */
export function mapNameHelp(
  map: { name?: string | null; directory?: string | null } | null | undefined,
): string | undefined {
  const folder = map?.directory
    ?.replace(/[\\/]+$/, "")
    .split(/[\\/]/)
    .pop();
  return folder && map?.name === folder
    ? "The directory's folder name: map.name should be the CARLA world the map is loaded as."
    : undefined;
}

export function AddEntityMenu({ doc }: { doc: ScenarioDocument }) {
  return (
    <select
      class="compact"
      value=""
      onChange={(e) => {
        const kind = (e.target as HTMLSelectElement).value;
        if (!kind) return;
        const entity = newEntity(doc, kind);
        edit((d) => {
          d.entities.push(entity);
        });
        select({ kind: "entity", id: entity.id });
      }}
    >
      <option value="">+ entity…</option>
      {ENTITY_KINDS.filter((k) => k !== "ego" || !doc.entities.some((e) => e.kind === "ego")).map(
        (k) => (
          <option value={k} key={k}>
            {k}
          </option>
        ),
      )}
    </select>
  );
}

// --- Entity -------------------------------------------------------------------

/** The Blueprint field's hint for an entity of *kind*: its default model,
 * and the models naming no blueprint its family may take. */
function blueprintHint(kinds: EntityKinds, kind: string): string {
  const model = kinds.default_models[kind];
  const family = kinds.blueprint_families[kind];
  const autos =
    family === "walker."
      ? kinds.pedestrian_auto_models
      : family === "vehicle."
        ? [kinds.auto_model]
        : [];
  return `e.g. ${[model, ...autos.filter((a) => a !== model)].join(", ")}`;
}

function EntityInspector({ doc, entity }: { doc: ScenarioDocument; entity: Entity }) {
  const [idText, setIdText] = useState(entity.id);
  const idTaken = idText !== entity.id && doc.entities.some((e) => e.id === idText);
  const idBad = !ID_PATTERN.test(idText) || idTaken;
  const set = (fn: (e: Entity) => void, key?: string) =>
    edit(
      (d) => {
        const e = d.entities.find((x) => x.id === entity.id);
        if (e) fn(e);
      },
      key ? `${entity.id}.${key}` : undefined,
    );
  const spawn = entity.spawn ?? ({} as Entity["spawn"]);
  const sValue =
    typeof spawn.s === "object" && spawn.s
      ? spawn.s
      : { mode: "fixed", value: Number(spawn.s ?? 0), binding: null };
  // A kind chosen for each case keeps its model in its choices (YAML).
  const kindChoice = typeof entity.kind === "object" ? entity.kind : null;
  const kind = typeof entity.kind === "string" ? entity.kind : null;
  const kinds = schema.entity_kinds;
  const colored = kind !== null && kinds.color_kinds.includes(kind);
  const sized = kind !== null && kinds.sized_kinds.includes(kind);
  return (
    <>
      <Section
        title={`Entity · ${entity.title || entity.id}`}
        actions={
          <button
            type="button"
            class="danger"
            onClick={() => {
              edit((d) => removeEntity(d, entity.id));
              select({ kind: "scenario" });
            }}
          >
            Delete
          </button>
        }
      >
        <div class="fields">
          <Row
            label="Id"
            error={idTaken ? "taken" : idBad ? "letters, digits and _" : null}
            help="Renaming updates every reference."
          >
            <span class="inline">
              <TextInput value={idText} invalid={idBad} onInput={setIdText} />
              <button
                type="button"
                disabled={idBad || idText === entity.id}
                onClick={() => {
                  edit((d) => renameEntity(d, entity.id, idText));
                  select({ kind: "entity", id: idText });
                }}
              >
                Rename
              </button>
            </span>
          </Row>
          <Row label="Title">
            <TextInput
              value={entity.title}
              onInput={(v) =>
                set((e) => {
                  e.title = v;
                }, "title")
              }
            />
          </Row>
          <Row
            label="Kind"
            help={
              kindChoice
                ? "chosen for each case: {by, choices: [{kind, vehicle_type, …}]}"
                : undefined
            }
          >
            {kindChoice ? (
              <YamlInput
                value={kindChoice}
                onChange={(v) =>
                  set((e) => {
                    e.kind = v as Entity["kind"];
                  })
                }
              />
            ) : (
              <select
                value={kind ?? ""}
                onChange={(ev) =>
                  set((e) => {
                    e.kind = (ev.target as HTMLSelectElement).value;
                  })
                }
              >
                {ENTITY_KINDS.map((k) => (
                  <option value={k} key={k}>
                    {k}
                  </option>
                ))}
              </select>
            )}
          </Row>
          {kind === null ? null : (
            <Row label="Blueprint" help={blueprintHint(kinds, kind)}>
              {typeof entity.vehicle_type === "object" ? (
                <YamlInput
                  value={entity.vehicle_type}
                  onChange={(v) =>
                    set((e) => {
                      e.vehicle_type = v as Entity["vehicle_type"];
                    })
                  }
                />
              ) : (
                <TextInput
                  value={entity.vehicle_type}
                  onInput={(v) =>
                    set((e) => {
                      e.vehicle_type = v;
                    }, "vt")
                  }
                />
              )}
            </Row>
          )}
          <Row label="Initial speed" unit="km/h">
            <NumberInput
              value={entity.initial_speed_kmh}
              onChange={(v) =>
                set((e) => {
                  e.initial_speed_kmh = v ?? 0;
                }, "speed")
              }
            />
          </Row>
          {entity.kind !== "ego" ? (
            <Row label="Enabled" help="false, or an expression over the parameters">
              <input
                type="checkbox"
                checked={entity.enabled !== false}
                onChange={(ev) =>
                  set((e) => {
                    if ((ev.target as HTMLInputElement).checked) delete e.enabled;
                    else e.enabled = false;
                  })
                }
              />
            </Row>
          ) : null}
          {colored ? (
            <Row label="Colour" help="R,G,B or a name (red, dark_grey, …)">
              <TextInput
                value={entity.color ?? ""}
                onInput={(v) =>
                  set((e) => {
                    if (v) e.color = v;
                    else delete e.color;
                  }, "color")
                }
              />
            </Row>
          ) : null}
          {!sized ? null : (
            <Row label="Size" unit="m" help="Length × width; empty for the blueprint's own">
              <span class="inline">
                <NumberInput
                  value={entity.size?.length ?? null}
                  placeholder="length"
                  onChange={(v) =>
                    set((e) => {
                      if (v === null && !e.size?.width) e.size = null;
                      else e.size = { length: v ?? 4.5, width: e.size?.width ?? 1.9 };
                    }, "size.l")
                  }
                />
                ×
                <NumberInput
                  value={entity.size?.width ?? null}
                  placeholder="width"
                  onChange={(v) =>
                    set((e) => {
                      if (v === null && !e.size?.length) e.size = null;
                      else e.size = { length: e.size?.length ?? 4.5, width: v ?? 1.9 };
                    }, "size.w")
                  }
                />
              </span>
            </Row>
          )}
          {entity.kind === "ego" ? (
            <Row
              label="Driven by"
              help="Autoware needs a goal. The browser preview always drives the ego with the STL driver."
            >
              <select
                value={entity.driven_by ?? "autopilot"}
                onChange={(ev) =>
                  set((e) => {
                    e.driven_by = (ev.target as HTMLSelectElement).value;
                  })
                }
              >
                <option value="autopilot">CARLA autopilot</option>
                <option value="autoware">Autoware</option>
              </select>
            </Row>
          ) : null}
        </div>
      </Section>
      <Section title="Spawn">
        <div class="fields">
          <Row
            label="Lanelet from"
            help="fixed: this lanelet. constraint search: every lanelet matching the constraints (a sweep); the id below is the one shown and previewed."
          >
            <select
              value={spawn.mode}
              onChange={(ev) =>
                set((e) => {
                  e.spawn.mode = (ev.target as HTMLSelectElement).value as Entity["spawn"]["mode"];
                })
              }
            >
              <option value="fixed">fixed lanelet</option>
              <option value="constraint_search">constraint search</option>
              <option value="derived">derived (binding)</option>
            </select>
          </Row>
          <Row label="Lanelet">
            <span class="inline">
              <NumberInput
                value={spawn.lanelet_id}
                integer
                onChange={(v) =>
                  set((e) => {
                    e.spawn.lanelet_id = typeof v === "number" ? v : 0;
                  }, "spawn.l")
                }
              />
              <PickButton
                label={`${entity.id}.spawn`}
                current={[spawn.lanelet_id]}
                onPick={(id) =>
                  set((e) => {
                    e.spawn.lanelet_id = id;
                  })
                }
              />
            </span>
          </Row>
          <Row
            label="s"
            unit="m"
            help={
              sValue.mode === "derived"
                ? "Derived by a binding; this is its stored value"
                : "Distance along the lanelet"
            }
          >
            <NumberInput
              value={sValue.value}
              onChange={(v) =>
                set((e) => {
                  const cur =
                    typeof e.spawn.s === "object" && e.spawn.s
                      ? e.spawn.s
                      : { mode: "fixed" as const, value: 0, binding: null };
                  e.spawn.s = { ...cur, value: v ?? 0 };
                }, "spawn.s")
              }
            />
          </Row>
          <Row label="t" unit="m" help="Lateral offset from the centreline">
            <NumberInput
              value={spawn.t}
              onChange={(v) =>
                set((e) => {
                  e.spawn.t = typeof v === "number" ? v : 0;
                }, "spawn.t")
              }
            />
          </Row>
          <Row
            label="Heading"
            unit="rad"
            help="Turned from the lane's direction, counter-clockwise."
          >
            <NumberInput
              value={spawn.heading}
              onChange={(v) =>
                set((e) => {
                  e.spawn.heading = typeof v === "number" ? v : 0;
                }, "spawn.h")
              }
            />
          </Row>
          {entity.kind !== "ego" ? (
            <Row label="Hidden" help="Not spawned at the start (a Spawn action brings it in)">
              <input
                type="checkbox"
                checked={!!spawn.hidden}
                onChange={(ev) =>
                  set((e) => {
                    e.spawn.hidden = (ev.target as HTMLInputElement).checked;
                  })
                }
              />
            </Row>
          ) : null}
          {spawn.mode !== "fixed" || (spawn.constraints?.length ?? 0) > 0 ? (
            <Row
              label="Constraints"
              wide
              help="The lanelet search, in the sweeper's constraint syntax"
            >
              <YamlInput
                value={spawn.constraints ?? []}
                onChange={(v) =>
                  set((e) => {
                    e.spawn.constraints = Array.isArray(v) ? v : [];
                  })
                }
              />
            </Row>
          ) : null}
          {spawn.mode === "derived" || spawn.binding ? (
            <Row label="Lanelet binding" wide>
              <YamlInput
                value={spawn.binding ?? null}
                onChange={(v) =>
                  set((e) => {
                    e.spawn.binding = (v as Entity["spawn"]["binding"]) ?? null;
                  })
                }
              />
            </Row>
          ) : null}
          <Row label="s from" help="fixed, or derived by a binding (e.g. a stop line offset)">
            <select
              value={sValue.mode}
              onChange={(ev) =>
                set((e) => {
                  const mode = (ev.target as HTMLSelectElement).value as "fixed" | "derived";
                  const cur =
                    typeof e.spawn.s === "object" && e.spawn.s
                      ? e.spawn.s
                      : { mode: "fixed" as const, value: 0, binding: null };
                  e.spawn.s = {
                    ...cur,
                    mode,
                    binding:
                      mode === "fixed"
                        ? null
                        : (cur.binding ?? {
                            type:
                              schema.bindings.find((b) => b.produces === "s")?.type_id ??
                              "stop_line_offset",
                            params: {},
                          }),
                  };
                })
              }
            >
              <option value="fixed">fixed</option>
              <option value="derived">derived</option>
            </select>
          </Row>
          {sValue.mode === "derived" ? (
            <Row label="s binding" wide>
              <YamlInput
                value={sValue.binding ?? null}
                onChange={(v) =>
                  set((e) => {
                    if (typeof e.spawn.s === "object" && e.spawn.s)
                      e.spawn.s = { ...e.spawn.s, binding: (v as never) ?? null };
                  })
                }
              />
            </Row>
          ) : null}
        </div>
      </Section>
      {entity.kind === "ego" ? (
        <Section
          title="Goal"
          actions={
            entity.goal ? (
              <button
                type="button"
                class="link"
                onClick={() =>
                  set((e) => {
                    e.goal = null;
                  })
                }
              >
                Remove
              </button>
            ) : (
              <button
                type="button"
                onClick={() =>
                  set((e) => {
                    e.goal = {
                      mode: "fixed",
                      constraints: [],
                      binding: null,
                      lanelet_id: e.spawn.lanelet_id,
                      s: 0.0,
                    };
                  })
                }
              >
                Add goal
              </button>
            )
          }
        >
          {entity.goal ? (
            <div class="fields">
              <Row label="Lanelet">
                <span class="inline">
                  <NumberInput
                    value={entity.goal.lanelet_id}
                    integer
                    onChange={(v) =>
                      set((e) => {
                        if (e.goal) e.goal.lanelet_id = typeof v === "number" ? v : 0;
                      }, "goal.l")
                    }
                  />
                  <PickButton
                    label={`${entity.id}.goal`}
                    current={[entity.goal.lanelet_id]}
                    onPick={(id) =>
                      set((e) => {
                        if (e.goal) e.goal.lanelet_id = id;
                      })
                    }
                  />
                </span>
              </Row>
              <Row label="s" unit="m">
                <NumberInput
                  value={entity.goal.s}
                  onChange={(v) =>
                    set((e) => {
                      if (e.goal) e.goal.s = typeof v === "number" ? v : 0;
                    }, "goal.s")
                  }
                />
              </Row>
            </div>
          ) : (
            <p class="muted small">No goal: the ego drives on. Autoware needs one.</p>
          )}
        </Section>
      ) : null}
      <Section title="Actions" actions={<AddActionMenu doc={doc} track={entity.id} />}>
        <ul class="list">
          {doc.actions
            .filter((a) => a.actor === entity.id)
            .map((a) => (
              <li key={a.id}>
                <button
                  type="button"
                  class="link"
                  onClick={() => select({ kind: "action", id: a.id })}
                >
                  {a.title || actionSpec(a.type)?.title || a.type}
                </button>
                <span class="muted small"> step {columnOf(doc, a.id) + 1}</span>
              </li>
            ))}
        </ul>
      </Section>
    </>
  );
}

/** The actions a track may hold: by its entity's kind, or the
 * environment's (plus the actor-optional ones, which act on props). */
export function actionsForTrack(doc: ScenarioDocument, track: string) {
  if (track === "@environment")
    return schema.actions.filter((a) => a.scope === "environment" || a.actor_optional);
  const entity = doc.entities.find((e) => e.id === track);
  if (!entity) return [];
  return schema.actions.filter((a) => a.scope === "actor" && actsAs(a.actor_kinds, entity.kind));
}

export function AddActionMenu({
  doc,
  track,
  column,
}: {
  doc: ScenarioDocument;
  track: string;
  column?: number;
}) {
  const specs = actionsForTrack(doc, track);
  return (
    <select
      class="compact"
      value=""
      title="Add an action to this track"
      onChange={(e) => {
        const type = (e.target as HTMLSelectElement).value;
        if (!type) return;
        const action = newAction(type, track === "@environment" ? null : track);
        edit((d) => {
          d.actions.push(action);
          const last = Math.max(
            -1,
            ...d.actions
              .filter(
                (a) =>
                  a.id !== action.id &&
                  (a.actor ?? "@environment") === (action.actor ?? "@environment"),
              )
              .map((a) => columnOf(d, a.id)),
          );
          setColumn(d, action.id, column ?? last + 1);
        });
        select({ kind: "action", id: action.id });
      }}
    >
      <option value="">+ action…</option>
      {groupBy(specs, (s) => s.category).map(([cat, items]) => (
        <optgroup label={cat} key={cat}>
          {items.map((s) => (
            <option value={s.type_id} key={s.type_id}>
              {s.title}
            </option>
          ))}
        </optgroup>
      ))}
    </select>
  );
}

// --- Action ---------------------------------------------------------------------

const PHASES = [
  { value: "init", label: "Initialization" },
  { value: "pre_tick", label: "Pre-tick" },
  { value: "post_tick", label: "Post-tick" },
];

function ActionInspector({ doc, action }: { doc: ScenarioDocument; action: ActionNode }) {
  const spec = actionSpec(action.type);
  const outcome = useSelector(previewStore, (s) => s.outcome);
  const set = (fn: (a: ActionNode) => void, key?: string) =>
    edit(
      (d) => {
        const a = d.actions.find((x) => x.id === action.id);
        if (a) fn(a);
      },
      key ? `${action.id}.${key}` : undefined,
    );
  const column = columnOf(doc, action.id);
  return (
    <>
      <Section
        title={`Action · ${action.title || spec?.title || action.type}`}
        actions={
          <>
            <button
              type="button"
              onClick={() => {
                const copy = structuredClone(action);
                copy.id = newId("a");
                edit((d) => {
                  d.actions.push(copy);
                  setColumn(d, copy.id, column);
                });
                select({ kind: "action", id: copy.id });
              }}
            >
              Duplicate
            </button>
            <button
              type="button"
              class="danger"
              onClick={() => {
                edit((d) => removeAction(d, action.id));
                select({ kind: "scenario" });
              }}
            >
              Delete
            </button>
          </>
        }
      >
        {spec?.description ? <p class="muted small">{spec.description}</p> : null}
        <div class="fields">
          <Row label="Title">
            <TextInput
              value={action.title}
              onInput={(v) =>
                set((a) => {
                  a.title = v;
                }, "title")
              }
            />
          </Row>
          <Row label="Type">
            <select
              value={action.type}
              onChange={(e) => {
                const type = (e.target as HTMLSelectElement).value;
                const fresh = newAction(type, action.actor ?? null);
                set((a) => {
                  a.type = type;
                  a.params = fresh.params;
                  if (actionSpec(type)?.scope === "environment") a.actor = null;
                });
              }}
            >
              {!spec ? <option value={action.type}>{action.type} (unknown)</option> : null}
              {groupBy(schema.actions, (s) => s.category).map(([cat, items]) => (
                <optgroup label={cat} key={cat}>
                  {items.map((s) => (
                    <option value={s.type_id} key={s.type_id}>
                      {s.title}
                    </option>
                  ))}
                </optgroup>
              ))}
            </select>
          </Row>
          {spec?.scope !== "environment" ? (
            <Row
              label="Actor"
              help={
                spec
                  ? `Performed by: ${spec.actor_kinds.join(", ")}${spec.actor_optional ? " (or none, for a prop)" : ""}`
                  : undefined
              }
            >
              <select
                value={action.actor ?? ""}
                onChange={(e) =>
                  set((a) => {
                    a.actor = (e.target as HTMLSelectElement).value || null;
                  })
                }
              >
                <option value="">— none —</option>
                {doc.entities
                  .filter((e) => !spec || actsAs(spec.actor_kinds, e.kind) || e.id === action.actor)
                  .map((e) => (
                    <option value={e.id} key={e.id}>
                      {e.title || e.id}
                    </option>
                  ))}
              </select>
            </Row>
          ) : null}
          <Row label="Step" help="Presentation only: the trigger decides when it fires.">
            <span class="inline">
              <button
                type="button"
                class="icon"
                disabled={column === 0}
                onClick={() => edit((d) => setColumn(d, action.id, column - 1))}
              >
                ←
              </button>
              <span class="step-no">{column + 1}</span>
              <button
                type="button"
                class="icon"
                onClick={() => edit((d) => setColumn(d, action.id, column + 1))}
              >
                →
              </button>
            </span>
          </Row>
          <Row label="Phase">
            <select
              value={action.phase ?? "pre_tick"}
              onChange={(e) =>
                set((a) => {
                  a.phase = (e.target as HTMLSelectElement).value;
                })
              }
            >
              {PHASES.map((p) => (
                <option value={p.value} key={p.value}>
                  {p.label}
                </option>
              ))}
            </select>
          </Row>
          <Row label="Fire only once">
            <input
              type="checkbox"
              checked={action.once !== false}
              onChange={(e) =>
                set((a) => {
                  a.once = (e.target as HTMLInputElement).checked;
                })
              }
            />
          </Row>
          <Row
            label="Override a running action"
            help="Stop another action on the same entity instead of failing"
          >
            <input
              type="checkbox"
              checked={!!action.overrides}
              onChange={(e) =>
                set((a) => {
                  a.overrides = (e.target as HTMLInputElement).checked;
                })
              }
            />
          </Row>
          <Row label="Enabled">
            <input
              type="checkbox"
              checked={action.enabled !== false}
              onChange={(e) =>
                set((a) => {
                  if ((e.target as HTMLInputElement).checked) delete a.enabled;
                  else a.enabled = false;
                })
              }
            />
          </Row>
        </div>
      </Section>
      {spec?.fields.length ? (
        <Section title="Parameters">
          <Fields
            fields={spec.fields}
            params={action.params ?? {}}
            idPrefix={`${action.id}.`}
            env={{ doc, params: action.params ?? {} }}
            onChange={(params) =>
              set((a) => {
                a.params = params;
              }, "params")
            }
          />
        </Section>
      ) : null}
      <Section
        title="Trigger"
        actions={
          action.trigger ? null : (
            <ConditionTypeSelect
              placeholder="+ trigger…"
              onChange={(type) =>
                set((a) => {
                  a.trigger = newCondition(type);
                })
              }
            />
          )
        }
      >
        {action.trigger ? (
          <ConditionEditor
            node={action.trigger}
            doc={doc}
            live={outcome?.conditions}
            onChange={(node) =>
              set((a) => {
                a.trigger = node;
              }, "trigger")
            }
          />
        ) : (
          <p class="muted small">No trigger: it fires on the first tick, wherever it is drawn.</p>
        )}
      </Section>
      {spec?.vertex_conditions || (action.advance_conditions?.length ?? 0) > 0 ? (
        <Section title="Waypoint conditions">
          <YamlInput
            value={action.advance_conditions ?? []}
            onChange={(v) =>
              set((a) => {
                a.advance_conditions = Array.isArray(v)
                  ? (v as ActionNode["advance_conditions"])
                  : [];
              })
            }
          />
        </Section>
      ) : null}
      {Object.keys(action.searches ?? {}).length ? (
        <Section title="Lanelet searches">
          <YamlInput
            value={action.searches}
            onChange={(v) =>
              set((a) => {
                a.searches = (v as Record<string, unknown>) ?? {};
              })
            }
          />
        </Section>
      ) : null}
    </>
  );
}

// --- Condition (an assertion, or a node of a trigger) ---------------------------------

function ConditionInspector({ doc, id }: { doc: ScenarioDocument; id: string }) {
  const outcome = useSelector(previewStore, (s) => s.outcome);
  const found = findCondition(doc, id);
  if (!found) return null;
  const owner = found.rootOwner;
  if (owner !== "pass" && owner !== "fail" && owner !== "invalid") {
    // A trigger node: edit it in its action.
    const action = doc.actions.find((a) => a.id === owner);
    return action ? <ActionInspector doc={doc} action={action} /> : null;
  }
  // The assertion root holding this node.
  const root =
    assertionList(doc, owner).find((r) => JSON.stringify(r).includes(`"${id}"`)) ?? found.node;
  return (
    <Section
      title={`${owner.toUpperCase()} condition`}
      actions={
        <button
          type="button"
          class="danger"
          onClick={() => {
            edit((d) => replaceCondition(d, root.id, null));
            select({ kind: "scenario" });
          }}
        >
          Delete
        </button>
      }
    >
      <p class="muted small">
        {owner === "pass"
          ? "The run passes as soon as any PASS condition holds (put them under an ALL to require every one)."
          : "The run fails as soon as any FAIL condition holds."}
      </p>
      <ConditionEditor
        node={root}
        doc={doc}
        live={outcome?.conditions}
        highlight={id}
        onChange={(node) => {
          edit((d) => replaceCondition(d, root.id, node), `cond.${root.id}`);
          if (!node) select({ kind: "scenario" });
          else if (node.id !== root.id && id === root.id)
            select({ kind: "condition", id: node.id });
        }}
      />
      <p class="muted small">{describeCondition(doc, root)}</p>
    </Section>
  );
}

// --- Advanced: the parts edited as YAML ------------------------------------------------

function AdvancedInspector({ doc }: { doc: ScenarioDocument }) {
  const [whole, setWhole] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const keyed = (key: string, help: string, empty: unknown) => (
    <Row label={key} help={help} wide key={key}>
      <YamlInput
        value={doc[key] ?? empty}
        onChange={(v) =>
          edit((d) => {
            if (v === null || (Array.isArray(v) && v.length === 0 && Array.isArray(empty))) {
              if (Array.isArray(empty)) d[key] = [];
              else d[key] = null;
            } else d[key] = v;
          })
        }
      />
    </Row>
  );
  return (
    <>
      <Section
        title="Logical scenario"
        actions={
          <button type="button" class="link" onClick={() => select({ kind: "scenario" })}>
            Back
          </button>
        }
      >
        <p class="muted small">
          Parameters, the sweep, the route search and the gate are edited as YAML here (docs:
          logical scenarios). A number field anywhere may hold an expression over the parameters,
          written <code>{"${name * 2}"}</code>.
        </p>
        <div class="fields">
          {keyed("parameters", "name, default, unit, description, min, max per parameter", [])}
          {keyed("sweep", "constraints, derived, relations, tags, samples, seed", null)}
          {keyed("route", "A route search (a logical scenario on a route)", null)}
          {keyed("gate", "Release gate thresholds", null)}
        </div>
      </Section>
      <Section title="Map signals">
        <div class="fields">
          <Row label="signal_groups" wide>
            <YamlInput
              value={doc.map?.signal_groups ?? []}
              onChange={(v) =>
                edit((d) => {
                  d.map = { ...(d.map ?? {}), signal_groups: v ?? [] };
                })
              }
            />
          </Row>
          <Row label="traffic_signal_controllers" wide>
            <YamlInput
              value={doc.map?.traffic_signal_controllers ?? []}
              onChange={(v) =>
                edit((d) => {
                  d.map = { ...(d.map ?? {}), traffic_signal_controllers: v ?? [] };
                })
              }
            />
          </Row>
        </div>
      </Section>
      <Section
        title="Whole document"
        actions={
          whole === null ? (
            <button
              type="button"
              onClick={() => {
                setWhole(dumpDocumentYaml(doc));
                setError(null);
              }}
            >
              Edit as YAML
            </button>
          ) : (
            <>
              <button type="button" onClick={() => setWhole(null)}>
                Cancel
              </button>
              <button
                type="button"
                class="primary"
                onClick={() => {
                  try {
                    const next = loadDocumentYaml(whole);
                    edit((d) => {
                      for (const k of Object.keys(d)) delete d[k];
                      Object.assign(d, next);
                    });
                    setWhole(null);
                    toast("Applied the YAML");
                  } catch (e) {
                    setError(e instanceof Error ? e.message : String(e));
                  }
                }}
              >
                Apply
              </button>
            </>
          )
        }
      >
        {whole !== null ? (
          <>
            <textarea
              class="code"
              rows={28}
              spellcheck={false}
              value={whole}
              onInput={(e) => setWhole((e.target as HTMLTextAreaElement).value)}
            />
            {error ? <div class="row-error">{error}</div> : null}
          </>
        ) : (
          <p class="muted small">
            Every key, including ones this editor has no form for, is kept as it is.
          </p>
        )}
      </Section>
    </>
  );
}

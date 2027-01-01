// One control per FieldSpec kind. The registry's closed set of kinds is the
// only thing switched on -- never a primitive's type -- so a new primitive
// gets its form for free.

import type { ComponentChildren } from "preact";
import { useEffect, useState } from "preact/hooks";
import { stringify } from "yaml";
import { egoStopDepartureIds, type ScenarioDocument } from "../model/doc";
import { actsAs, type FieldSpec, optionOf } from "../model/schema";
import { loadYaml } from "../model/yaml";
import { app } from "../state/app";

export interface FieldEnv {
  doc: ScenarioDocument;
  /** The sibling params (a signal_phase field reads its controller). */
  params: Record<string, any>;
  /** Entity kinds an entity field may name (actor pickers). */
  entityKinds?: string[];
}

const isExpr = (v: unknown) => typeof v === "string" && v.includes("${");

export function Row(props: {
  label: string;
  help?: string;
  unit?: string;
  children: ComponentChildren;
  error?: string | null;
  wide?: boolean;
}) {
  return (
    <label class={`row${props.wide ? " wide" : ""}`}>
      <span class="row-label" title={props.help || undefined}>
        {props.label}
      </span>
      <span class="row-control">
        {props.children}
        {props.unit ? <span class="unit">{props.unit}</span> : null}
      </span>
      {props.help ? <span class="row-help">{props.help}</span> : null}
      {props.error ? <span class="row-error">{props.error}</span> : null}
    </label>
  );
}

/** A number box that keeps what is being typed ("1.", "-", "${x}") while
 * storing numbers. Blank stores null; an expression stays text. */
export function NumberInput(props: {
  value: unknown;
  onChange: (v: number | string | null) => void;
  integer?: boolean;
  placeholder?: string;
  min?: number | null;
  max?: number | null;
}) {
  const shown = props.value === null || props.value === undefined ? "" : String(props.value);
  const [text, setText] = useState(shown);
  useEffect(() => {
    const parsed = text.trim() === "" ? null : Number(text);
    if (parsed !== props.value && text !== shown) setText(shown);
  }, [shown]);
  const bad =
    text.trim() !== "" &&
    !isExpr(text) &&
    (!Number.isFinite(Number(text)) || (props.integer && !Number.isInteger(Number(text))));
  const outOfRange =
    !bad &&
    text.trim() !== "" &&
    !isExpr(text) &&
    ((props.min != null && Number(text) < props.min) ||
      (props.max != null && Number(text) > props.max));
  return (
    <input
      class={`num${bad || outOfRange ? " invalid" : ""}`}
      type="text"
      inputMode="decimal"
      value={text}
      placeholder={props.placeholder}
      onInput={(e) => {
        const t = (e.target as HTMLInputElement).value;
        setText(t);
        if (t.trim() === "") props.onChange(null);
        else if (isExpr(t)) props.onChange(t.trim());
        else if (Number.isFinite(Number(t))) props.onChange(Number(t));
        else props.onChange(t);
      }}
    />
  );
}

/** Edit any JSON value as YAML text; applied when it parses. */
export function YamlInput(props: {
  value: unknown;
  onChange: (v: unknown) => void;
  rows?: number;
}) {
  const shown =
    props.value === undefined ? "" : stringify(props.value ?? null, { indentSeq: false }).trimEnd();
  const [text, setText] = useState(shown);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    setText(shown);
    setError(null);
  }, [shown]);
  return (
    <span class="yaml-input">
      <textarea
        rows={props.rows ?? Math.min(14, Math.max(3, shown.split("\n").length + 1))}
        spellcheck={false}
        value={text}
        class={error ? "invalid" : ""}
        onInput={(e) => setText((e.target as HTMLTextAreaElement).value)}
        onBlur={() => {
          if (text === shown) return;
          try {
            const v = text.trim() === "" ? null : loadYaml(text);
            setError(null);
            props.onChange(v);
          } catch (err) {
            setError(err instanceof Error ? err.message.split("\n")[0] : String(err));
          }
        }}
      />
      {error ? (
        <span class="row-error">{error}</span>
      ) : (
        <span class="row-help">YAML; applied when you leave the box</span>
      )}
    </span>
  );
}

export function PickButton(props: {
  label: string;
  multiple?: boolean;
  current: number[];
  onPick: (id: number) => void;
}) {
  const picking = app.get().picking;
  const active = picking?.label === props.label;
  return (
    <button
      type="button"
      class={`pick${active ? " active" : ""}`}
      title="Click a lanelet on the map"
      onClick={(e) => {
        e.preventDefault();
        if (active) app.set({ picking: null });
        else
          app.set({
            picking: {
              label: props.label,
              current: props.current,
              multiple: !!props.multiple,
              onPick: props.onPick,
            },
          });
      }}
    >
      {active ? "Picking…" : "Pick on map"}
    </button>
  );
}

function parseIdList(text: string): number[] | string {
  const t = text.trim();
  if (t === "") return [];
  if (isExpr(t)) return t;
  return t
    .split(/[\s,]+/)
    .filter(Boolean)
    .map((x) => Number(x));
}

function IdListInput(props: {
  value: unknown;
  onChange: (v: unknown) => void;
  allowRef?: boolean;
}) {
  const shown = Array.isArray(props.value)
    ? props.value.join(", ")
    : props.value == null
      ? ""
      : String(props.value);
  const [text, setText] = useState(shown);
  useEffect(() => setText(shown), [shown]);
  return (
    <input
      type="text"
      value={text}
      placeholder={props.allowRef ? "183, 184 or ${map.…}" : "183, 184"}
      onInput={(e) => {
        const t = (e.target as HTMLInputElement).value;
        setText(t);
        props.onChange(parseIdList(t));
      }}
    />
  );
}

export function FieldControl(props: {
  field: FieldSpec;
  value: unknown;
  onChange: (v: unknown) => void;
  env: FieldEnv;
  pickLabel?: string;
}) {
  const { field: f, value, onChange, env } = props;
  const pickLabel = props.pickLabel ?? f.label;
  switch (f.kind) {
    case "text":
      return (
        <input
          type="text"
          value={value == null ? "" : String(value)}
          placeholder={f.default != null ? String(f.default) : ""}
          onInput={(e) => onChange((e.target as HTMLInputElement).value)}
        />
      );
    case "int":
    case "number":
      return (
        <NumberInput
          value={value}
          integer={f.kind === "int"}
          onChange={onChange}
          min={f.minimum}
          max={f.maximum}
          placeholder={f.default != null ? String(f.default) : f.required ? "required" : "unset"}
        />
      );
    case "bool": {
      const checked =
        value === undefined || value === null
          ? Boolean(f.default)
          : value === true || String(value).toLowerCase() === "true";
      return (
        <input
          type="checkbox"
          checked={checked}
          onChange={(e) => onChange((e.target as HTMLInputElement).checked)}
        />
      );
    }
    case "select": {
      // An alias (`offside`) shows as the option it is read as (`opposite`).
      const v = value == null ? "" : (optionOf(f, String(value))?.value ?? String(value));
      const known = f.options.some((o) => o.value === v);
      return (
        <select value={v} onChange={(e) => onChange((e.target as HTMLSelectElement).value || null)}>
          {f.default == null || !known ? (
            <option value="">
              {v && !known ? `${v} (unknown)` : f.required ? "— choose —" : "— none —"}
            </option>
          ) : null}
          {f.options.map((o) => (
            <option value={o.value} key={o.value}>
              {o.label}
            </option>
          ))}
        </select>
      );
    }
    case "entity": {
      const v = value == null ? "" : String(value);
      const entities = env.doc.entities.filter(
        (e) => !env.entityKinds || actsAs(env.entityKinds, e.kind),
      );
      const selectors = env.doc.selectors ?? [];
      return (
        <select value={v} onChange={(e) => onChange((e.target as HTMLSelectElement).value || null)}>
          <option value="">— none —</option>
          {v && !entities.some((e) => e.id === v) && !selectors.some((s) => s.id === v) ? (
            <option value={v}>{v} (missing)</option>
          ) : null}
          {entities.map((e) => (
            <option value={e.id} key={e.id}>
              {e.title ? `${e.title} (${e.id})` : e.id}
            </option>
          ))}
          {selectors.length ? (
            <optgroup label="Picked each tick (selectors)">
              {selectors.map((s) => (
                <option value={s.id} key={s.id}>
                  {s.title ? `${s.title} (${s.id})` : s.id}
                </option>
              ))}
            </optgroup>
          ) : null}
        </select>
      );
    }
    case "entity_list": {
      const chosen = Array.isArray(value) ? value.map(String) : [];
      const entities = env.doc.entities.filter(
        (e) => !env.entityKinds || actsAs(env.entityKinds, e.kind),
      );
      const missing = chosen.filter((id) => !entities.some((e) => e.id === id));
      const toggle = (id: string, on: boolean) =>
        onChange(on ? [...chosen.filter((x) => x !== id), id] : chosen.filter((x) => x !== id));
      return (
        <span class="entity-list">
          {entities.map((e) => (
            <label key={e.id}>
              <input
                type="checkbox"
                checked={chosen.includes(e.id)}
                onChange={(ev) => toggle(e.id, (ev.target as HTMLInputElement).checked)}
              />
              {e.title ? `${e.title} (${e.id})` : e.id}
            </label>
          ))}
          {missing.map((id) => (
            <label key={id}>
              <input type="checkbox" checked onChange={() => toggle(id, false)} />
              {id} (missing)
            </label>
          ))}
        </span>
      );
    }
    case "action": {
      const v = value == null ? "" : String(value);
      return (
        <select value={v} onChange={(e) => onChange((e.target as HTMLSelectElement).value || null)}>
          <option value="">— choose —</option>
          {env.doc.actions.map((a) => (
            <option value={a.id} key={a.id}>
              {(a.title || a.type) + (a.actor ? ` · ${a.actor}` : "")}
            </option>
          ))}
          {egoStopDepartureIds(env.doc).map((id, i) => (
            <option value={id} key={id}>
              {`Departure from ego stop ${i + 1} · ego`}
            </option>
          ))}
        </select>
      );
    }
    case "signal_controller":
    case "signal_phase": {
      const controllers: { name: string; phases?: { name: string }[] }[] =
        env.doc.map?.traffic_signal_controllers ?? [];
      const names =
        f.kind === "signal_controller"
          ? controllers.map((c) => c.name)
          : (controllers.find((c) => c.name === env.params.controller)?.phases ?? []).map(
              (p) => p.name,
            );
      const v = value == null ? "" : String(value);
      return (
        <select value={v} onChange={(e) => onChange((e.target as HTMLSelectElement).value)}>
          <option value="">
            {names.length ? "— choose —" : "— none declared (Advanced → map) —"}
          </option>
          {v && !names.includes(v) ? <option value={v}>{v} (not declared)</option> : null}
          {names.map((n) => (
            <option value={n} key={n}>
              {n}
            </option>
          ))}
        </select>
      );
    }
    case "lanelet":
      return (
        <span class="inline">
          <NumberInput value={value} integer onChange={onChange} placeholder="lanelet id" />
          <PickButton
            label={pickLabel}
            current={typeof value === "number" ? [value] : []}
            onPick={(id) => onChange(id)}
          />
        </span>
      );
    case "lanelet_list":
      return (
        <span class="inline">
          <IdListInput value={value} onChange={onChange} />
          <PickButton
            label={pickLabel}
            multiple
            current={Array.isArray(value) ? value.map(Number) : []}
            onPick={(id) => {
              const cur = Array.isArray(app.get().picking?.current)
                ? app.get().picking!.current
                : [];
              const next = cur.includes(id) ? cur.filter((x) => x !== id) : [...cur, id];
              const p = app.get().picking;
              if (p) app.set({ picking: { ...p, current: next } });
              onChange(next);
            }}
          />
        </span>
      );
    case "int_list":
      return <IdListInput value={value} onChange={onChange} />;
    case "int_list_or_ref":
      return <IdListInput value={value} onChange={onChange} allowRef />;
    case "record":
      return (
        <div class="record">
          {value == null ? (
            <button type="button" onClick={() => onChange({})}>
              Set
            </button>
          ) : (
            <>
              <Fields
                fields={f.item_fields}
                params={(value as Record<string, any>) ?? {}}
                onChange={(p) => onChange(p)}
                env={env}
              />
              <button type="button" class="link" onClick={() => onChange(null)}>
                Clear
              </button>
            </>
          )}
        </div>
      );
    case "record_list": {
      const rows: Record<string, any>[] = Array.isArray(value) ? value : [];
      const set = (next: Record<string, any>[]) => onChange(next);
      return (
        <div class="record-list">
          {rows.map((row, i) => (
            <div class="record" key={i}>
              <div class="record-head">
                <span>#{i + 1}</span>
                <span class="spacer" />
                <button
                  type="button"
                  class="icon"
                  disabled={i === 0}
                  title="Move up"
                  onClick={() => set(swap(rows, i, i - 1))}
                >
                  ↑
                </button>
                <button
                  type="button"
                  class="icon"
                  disabled={i === rows.length - 1}
                  title="Move down"
                  onClick={() => set(swap(rows, i, i + 1))}
                >
                  ↓
                </button>
                <button
                  type="button"
                  class="icon danger"
                  title="Remove"
                  onClick={() => set(rows.filter((_, j) => j !== i))}
                >
                  ×
                </button>
              </div>
              <Fields
                fields={f.item_fields}
                params={row ?? {}}
                onChange={(p) => set(rows.map((r, j) => (j === i ? p : r)))}
                env={env}
              />
            </div>
          ))}
          <button type="button" onClick={() => set([...rows, defaultRecord(f.item_fields)])}>
            + Add
          </button>
        </div>
      );
    }
    default:
      // trajectory, relative_lane_trajectory, route_trajectory and anything
      // newer: data edited as YAML.
      return <YamlInput value={value ?? null} onChange={onChange} />;
  }
}

function swap<T>(list: T[], i: number, j: number): T[] {
  const out = list.slice();
  [out[i], out[j]] = [out[j], out[i]];
  return out;
}

function defaultRecord(fields: FieldSpec[]): Record<string, any> {
  const out: Record<string, any> = {};
  for (const f of fields) if (f.default != null) out[f.name] = structuredClone(f.default);
  return out;
}

/** The form for one primitive's params. */
export function Fields(props: {
  fields: FieldSpec[];
  params: Record<string, any>;
  onChange: (params: Record<string, any>) => void;
  env: FieldEnv;
  coalesceKey?: string;
  idPrefix?: string;
}) {
  const { fields, params, onChange } = props;
  const env = { ...props.env, params };
  const unknown = Object.keys(params ?? {}).filter((k) => !fields.some((f) => f.name === k));
  return (
    <div class="fields">
      {fields.map((f) => (
        <Row
          key={f.name}
          label={f.label}
          help={f.help}
          unit={f.unit}
          wide={[
            "record",
            "record_list",
            "trajectory",
            "route_trajectory",
            "relative_lane_trajectory",
          ].includes(f.kind)}
        >
          <FieldControl
            field={f}
            value={params?.[f.name]}
            env={env}
            pickLabel={`${props.idPrefix ?? ""}${f.name}`}
            onChange={(v) => {
              const next = { ...(params ?? {}) };
              if (v === null || v === undefined || v === "") {
                if (f.required) next[f.name] = v ?? null;
                else delete next[f.name];
              } else next[f.name] = v;
              onChange(next);
            }}
          />
        </Row>
      ))}
      {unknown.length ? (
        <Row
          label="Other keys"
          help="Not parameters of this type: the framework warns and drops them."
          wide
        >
          <YamlInput
            value={Object.fromEntries(unknown.map((k) => [k, params[k]]))}
            onChange={(v) => {
              const next = Object.fromEntries(
                Object.entries(params).filter(([k]) => !unknown.includes(k)),
              );
              onChange({ ...next, ...((v as Record<string, unknown>) ?? {}) });
            }}
          />
        </Row>
      ) : null}
    </div>
  );
}

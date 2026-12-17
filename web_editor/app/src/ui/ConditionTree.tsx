// Editing a condition tree: each node is a type and its params, and the
// composites (All / Any) and wrappers (Not, Sticky, Held for) hold
// children. A node can be wrapped in a composite, unwrapped, or replaced.

import { describeCondition } from "../model/describe";
import { type ConditionNode, newCondition, type ScenarioDocument } from "../model/doc";
import { type ConditionSpec, conditionSpec, groupBy, schema } from "../model/schema";
import { Fields } from "./fields";

export function ConditionTypeSelect(props: {
  value?: string;
  onChange: (type: string) => void;
  placeholder?: string;
  filter?: (spec: ConditionSpec) => boolean;
}) {
  const specs = schema.conditions.filter(props.filter ?? (() => true));
  return (
    <select
      value={props.value ?? ""}
      onChange={(e) => {
        const v = (e.target as HTMLSelectElement).value;
        if (v) props.onChange(v);
      }}
    >
      {!props.value ? <option value="">{props.placeholder ?? "— condition type —"}</option> : null}
      {props.value && !conditionSpec(props.value) ? (
        <option value={props.value}>{props.value} (unknown)</option>
      ) : null}
      {groupBy(specs, (s) => s.category).map(([category, items]) => (
        <optgroup label={category} key={category}>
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

export function ConditionEditor(props: {
  node: ConditionNode;
  doc: ScenarioDocument;
  onChange: (node: ConditionNode | null) => void;
  /** Live truth values from the preview, by node id. */
  live?: Record<string, boolean>;
  highlight?: string | null;
  depth?: number;
  unsupported?: string[];
}) {
  const { node, doc, onChange } = props;
  const spec = conditionSpec(node.type);
  const depth = props.depth ?? 0;
  const children = node.children ?? [];
  const canAdd = spec ? spec.max_children === null || children.length < spec.max_children : false;
  const liveValue = props.live?.[node.id];
  const setChild = (i: number, child: ConditionNode | null) => {
    const next = children.slice();
    if (child) next[i] = child;
    else next.splice(i, 1);
    onChange({ ...node, children: next });
  };
  const wrap = (type: string) => {
    const outer = newCondition(type);
    outer.children = [node];
    onChange(outer);
  };
  return (
    <div
      class={`cond depth-${Math.min(depth, 4)}${props.highlight === node.id ? " highlighted" : ""}`}
      data-cond={node.id}
    >
      <div class="cond-head">
        {liveValue !== undefined ? (
          <span
            class={`truth ${liveValue ? "true" : "false"}`}
            title={liveValue ? "holds" : "does not hold"}
          />
        ) : null}
        <ConditionTypeSelect
          value={node.type}
          onChange={(type) => {
            const fresh = newCondition(type);
            const s = conditionSpec(type);
            // Keep the children a composite or wrapper can still hold.
            const keep =
              s && s.kind !== "leaf" ? children.slice(0, s.max_children ?? undefined) : [];
            onChange({ ...node, type, params: fresh.params, children: keep });
          }}
        />
        {props.unsupported?.includes(node.type) ? (
          <span
            class="badge warn"
            title="The browser preview does not simulate this condition: it never holds there."
          >
            not previewed
          </span>
        ) : null}
        <span class="spacer" />
        <details class="menu">
          <summary title="More">⋯</summary>
          <div class="menu-items">
            <button type="button" onClick={() => wrap("all")}>
              Wrap in All
            </button>
            <button type="button" onClick={() => wrap("any")}>
              Wrap in Any
            </button>
            <button type="button" onClick={() => wrap("not")}>
              Wrap in Not
            </button>
            <button type="button" onClick={() => wrap("sticky")}>
              Wrap in Sticky
            </button>
            {children.length === 1 ? (
              <button type="button" onClick={() => onChange(children[0])}>
                Unwrap (keep the child)
              </button>
            ) : null}
            <button type="button" class="danger" onClick={() => onChange(null)}>
              Remove
            </button>
          </div>
        </details>
      </div>
      <div class="cond-summary">{describeCondition(doc, node)}</div>
      {spec?.fields.length ? (
        <Fields
          fields={spec.fields}
          params={node.params ?? {}}
          env={{ doc, params: node.params ?? {} }}
          idPrefix={`${node.id}.`}
          onChange={(params) => onChange({ ...node, params })}
        />
      ) : null}
      {spec && spec.kind !== "leaf" ? (
        <div class="cond-children">
          {children.map((c, i) => (
            <ConditionEditor
              key={c.id}
              node={c}
              doc={doc}
              live={props.live}
              highlight={props.highlight}
              unsupported={props.unsupported}
              depth={depth + 1}
              onChange={(child) => setChild(i, child)}
            />
          ))}
          {canAdd ? (
            <div class="add-cond">
              <ConditionTypeSelect
                placeholder="+ add condition…"
                onChange={(type) =>
                  onChange({ ...node, children: [...children, newCondition(type)] })
                }
              />
            </div>
          ) : null}
          {spec.min_children > children.length ? (
            <div class="row-error">
              needs {spec.min_children - children.length} more condition
              {spec.min_children - children.length > 1 ? "s" : ""}
            </div>
          ) : null}
        </div>
      ) : null}
    </div>
  );
}

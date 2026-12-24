// The modal every dialog of the editor is drawn in.

export function Dialog(props: {
  title: string;
  onClose: () => void;
  children: preact.ComponentChildren;
  wide?: boolean;
}) {
  return (
    <div class="backdrop" onClick={props.onClose}>
      <div
        class={`dialog${props.wide ? " wide" : ""}`}
        onClick={(e) => e.stopPropagation()}
        role="dialog"
      >
        <header class="section-head">
          <h2>{props.title}</h2>
          <span class="spacer" />
          <button type="button" class="icon" onClick={props.onClose} title="Close">
            ×
          </button>
        </header>
        {props.children}
      </div>
    </div>
  );
}

import { useRef } from "preact/hooks";
import { clampShare, DEFAULT_SHARE, shareAt } from "../state/layout";

/** The bar between the timeline and the preview: drag it (or focus it and
 *  use the arrow keys) to give the scenario more room or the preview more;
 *  a double click goes back to the default. */
export function Splitter(props: { share: number; onChange: (share: number) => void }) {
  const bar = useRef<HTMLDivElement>(null);
  const move = (y: number) => {
    const column = bar.current?.parentElement;
    if (!column) return;
    const box = column.getBoundingClientRect();
    props.onChange(shareAt(y, box.top, box.height));
  };
  return (
    <div
      ref={bar}
      class="splitter"
      role="separator"
      aria-orientation="horizontal"
      aria-label="Resize the scenario and the preview"
      aria-valuemin={15}
      aria-valuemax={85}
      aria-valuenow={Math.round(props.share * 100)}
      tabIndex={0}
      title="Drag to resize · double-click to reset"
      onPointerDown={(e) => {
        e.preventDefault();
        (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
      }}
      onPointerMove={(e) => {
        if ((e.currentTarget as HTMLElement).hasPointerCapture(e.pointerId)) move(e.clientY);
      }}
      onDblClick={() => props.onChange(DEFAULT_SHARE)}
      onKeyDown={(e) => {
        const step = e.shiftKey ? 0.1 : 0.03;
        if (e.key === "ArrowUp") props.onChange(clampShare(props.share - step));
        else if (e.key === "ArrowDown") props.onChange(clampShare(props.share + step));
        else return;
        e.preventDefault();
      }}
    />
  );
}

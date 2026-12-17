import { useEffect, useRef, useState } from "preact/hooks";

export interface Store<T> {
  get(): T;
  set(patch: Partial<T> | ((s: T) => Partial<T>)): void;
  subscribe(fn: (s: T) => void): () => void;
}

export function createStore<T extends object>(initial: T): Store<T> {
  let state = initial;
  const listeners = new Set<(s: T) => void>();
  return {
    get: () => state,
    set(patch) {
      const p = typeof patch === "function" ? patch(state) : patch;
      state = { ...state, ...p };
      for (const l of listeners) l(state);
    },
    subscribe(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
  };
}

/** Re-render when the selected slice changes (by identity). */
export function useSelector<T extends object, R>(store: Store<T>, select: (s: T) => R): R {
  const [, force] = useState(0);
  const selectRef = useRef(select);
  selectRef.current = select;
  const valueRef = useRef<R>(select(store.get()));
  valueRef.current = select(store.get());
  useEffect(
    () =>
      store.subscribe((s) => {
        const next = selectRef.current(s);
        if (!Object.is(next, valueRef.current)) {
          valueRef.current = next;
          force((n) => n + 1);
        }
      }),
    [store],
  );
  return valueRef.current;
}

import { useEffect, useState } from "react";

export function Loading({ what }: { what: string }) {
  return <p className="muted" role="status">Loading {what}…</p>;
}

export function ErrorNote({ error }: { error: unknown }) {
  const text = error instanceof Error ? error.message : String(error);
  return <p className="error" role="alert">Could not load: {text}</p>;
}

/** Load once per dependency change; returns [data, error]. */
export function useLoad<T>(load: () => Promise<T>, deps: unknown[]): [T | null, unknown] {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<unknown>(null);
  useEffect(() => {
    let live = true;
    setData(null);
    setError(null);
    load().then((d) => live && setData(d), (e) => live && setError(e));
    return () => {
      live = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
  return [data, error];
}

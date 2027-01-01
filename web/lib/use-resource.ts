"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { api, ApiProblem, messageOf } from "./api";

/** Loads something and keeps it fresh. `every` may look at the data and answer null to stop. */
export function useResource<T>(path: string | null, every?: (data: T) => number | null) {
  const [state, setState] = useState<{ data?: T; problem?: string; path?: string | null }>({});
  const [turn, setTurn] = useState(0);
  const again = useRef(every);
  useEffect(() => {
    again.current = every;
  });

  useEffect(() => {
    if (!path) return;
    const stop = new AbortController();
    let timer: ReturnType<typeof setTimeout> | undefined;
    const load = async () => {
      try {
        const data = await api<T>(path, { signal: stop.signal });
        setState({ data, path });
        const wait = again.current?.(data);
        if (wait) timer = setTimeout(load, document.hidden ? wait * 4 : wait);
      } catch (error) {
        if (stop.signal.aborted) return;
        if (error instanceof ApiProblem && error.status === 401) {
          window.location.assign(`/sign-in?next=${encodeURIComponent(window.location.pathname)}`);
          return;
        }
        setState((before) => ({ ...before, path, problem: messageOf(error) }));
        if (error instanceof ApiProblem && error.status === 0) timer = setTimeout(load, 5000);
      }
    };
    void load();
    return () => {
      stop.abort();
      clearTimeout(timer);
    };
  }, [path, turn]);

  const refresh = useCallback(() => setTurn((count) => count + 1), []);
  const current = state.path === path ? state : {};
  return { data: current.data, problem: current.data ? undefined : current.problem, loading: !current.data && !current.problem, refresh };
}

"use client";

import { useEffect, useState } from "react";

/** The secret after "#" in a link. It is taken out of the address bar as soon as it is read. */
export function useLinkToken(): string | null | undefined {
  const [token, setToken] = useState<string | null>();
  useEffect(() => {
    const found = window.location.hash.slice(1);
    if (found) window.history.replaceState(null, "", window.location.pathname);
    // eslint-disable-next-line react-hooks/set-state-in-effect -- the address bar exists only in the browser
    setToken((before) => before ?? (found || null));
  }, []);
  return token;
}

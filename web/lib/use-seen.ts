"use client";

import { useEffect, useState, type RefObject } from "react";

/** True once half of the element has been on the screen. */
export function useSeen(target: RefObject<HTMLElement | null>): boolean {
  const [seen, setSeen] = useState(false);
  useEffect(() => {
    const element = target.current;
    if (!element) return;
    const views = new IntersectionObserver(
      ([entry]) => {
        if (entry?.isIntersecting) {
          setSeen(true);
          views.disconnect();
        }
      },
      { threshold: 0.45 },
    );
    views.observe(element);
    return () => views.disconnect();
  }, [target]);
  return seen;
}

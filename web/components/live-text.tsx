"use client";

import { Fragment, useEffect, useRef } from "react";
import { makeLive } from "@/lib/live-letters";
import styles from "./live-text.module.css";

/** Text whose every letter reacts to the pointer. Screen readers get the plain sentence. */
export function LiveText({ children, quiet }: { children: string; quiet?: string }) {
  const root = useRef<HTMLSpanElement>(null);
  useEffect(() => (root.current ? makeLive(root.current) : undefined), []);
  const words = (text: string, soft: boolean) =>
    text.split(" ").map((word, index) => (
      <Fragment key={`${soft}${index}`}>
        <span className={`${styles.word} ${soft ? "muted" : ""}`}>
          {[...word].map((letter, place) => <span key={place} data-letter="">{letter}</span>)}
        </span>{" "}
      </Fragment>
    ));
  return (
    <>
      <span className={styles.plain}>{quiet ? `${children} ${quiet}` : children}</span>
      <span ref={root} className={styles.root} aria-hidden="true">
        {words(children, false)}
        {quiet && words(quiet, true)}
      </span>
    </>
  );
}

"use client";

import { setMotion, useMotion } from "@/lib/motion-switch";
import styles from "./motion-button.module.css";

/** Stops or starts everything that moves on the page. */
export function MotionButton() {
  const playing = useMotion();
  return (
    <button className={styles.button} type="button" aria-label={playing ? "Pause motion" : "Play motion"} onClick={() => setMotion(!playing)} onPointerDown={(event) => event.stopPropagation()}>
      <svg viewBox="0 0 20 20" aria-hidden="true"><path d={playing ? "M6 4h3v12H6zM11 4h3v12h-3z" : "M6 3.5 16 10 6 16.5z"} /></svg>
    </button>
  );
}

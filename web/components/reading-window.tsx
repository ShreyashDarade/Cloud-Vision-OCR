"use client";

import Image from "next/image";
import { useEffect, useRef, useState } from "react";
import reading from "@/content/sample-reading.json";
import { useMotion } from "@/lib/motion-switch";
import { useSeen } from "@/lib/use-seen";
import page from "@/public/samples/typed-page-1915.webp";
import styles from "./reading-window.module.css";

const LINES = reading.lines.slice(1, 15);

/** A real result: a page typed in 1915 and the text RapidOCR found on it, line by line. */
export function ReadingWindow() {
  const root = useRef<HTMLDivElement>(null);
  const seen = useSeen(root);
  const playing = useMotion();
  const [read, setRead] = useState(0);
  const [chosen, setChosen] = useState<number | null>(null);
  const done = read >= LINES.length;

  useEffect(() => {
    if (!seen || done) return;
    const next = setTimeout(() => setRead((count) => (playing ? count + 1 : LINES.length)), playing ? 190 : 0);
    return () => clearTimeout(next);
  }, [seen, read, done, playing]);

  const current = chosen ?? (done ? 2 : read);
  const beam = LINES[Math.min(read, LINES.length - 1)]?.box[1] ?? 0;
  return (
    <div ref={root} className={styles.window} role="group" aria-label="A page from 1915 beside the text read from it">
      <div className={styles.bar}>
        <span className={styles.name}>lincoln-address-1915.jpg</span>
        <span className={styles.chip}>{done ? "Ready" : "Reading"}</span>
        <span className={styles.facts}>Scanned page, {reading.engine} {reading.version}, {reading.confidence}% confidence</span>
      </div>
      <div className={styles.panes} onPointerLeave={() => setChosen(null)}>
        <div className={styles.page}>
          <div className={styles.sheet}>
            <Image src={page} alt="Typewritten page about the early life of Abraham Lincoln" sizes="(min-width: 1024px) 620px, 100vw" />
            {!done && seen && <span className={styles.beam} style={{ top: `${beam * 100}%` }} />}
            {LINES.map((line, index) => {
              const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = line.box;
              return (
                <span
                  key={index}
                  className={styles.mark}
                  data-on={index === current || undefined}
                  onPointerEnter={() => setChosen(index)}
                  style={{ left: `${x0 * 100}%`, top: `${y0 * 100}%`, width: `${(x1 - x0) * 100}%`, height: `${(y1 - y0) * 100}%` }}
                />
              );
            })}
          </div>
        </div>
        <ol className={styles.text}>
          {LINES.map((line, index) => (
            <li key={index} data-on={index === current || undefined} data-read={index < read || undefined} onPointerEnter={() => setChosen(index)}>
              {line.text}
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}

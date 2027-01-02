"use client";

import Image from "next/image";
import { useCallback, useEffect, useRef, useState } from "react";
import reading from "@/content/sample-reading.json";
import { motionIsOn } from "@/lib/motion-switch";
import { scramble } from "@/lib/scramble";
import page from "@/public/samples/typed-page-1915.webp";
import styles from "./product-film.module.css";

const LINES = reading.lines.slice(1, 13);
const FILE = "lincoln-address-1915.jpg";
const SEARCH = "Lincoln";

/** Five scenes on one clock, in seconds. Everything on screen is worked out from the time. */
const SCENES = [
  { name: "Upload", from: 0, to: 2.6 },
  { name: "Check the page", from: 2.6, to: 5.4 },
  { name: "Read", from: 5.4, to: 12.4 },
  { name: "Search", from: 12.4, to: 15.6 },
  { name: "Export", from: 15.6, to: 19 },
] as const;
const LENGTH = 19;
const FINISHED = 12.2;

const part = (time: number, from: number, to: number) => Math.min(Math.max((time - from) / (to - from), 0), 1);
const ease = (value: number) => 1 - (1 - value) ** 3;

/** Where the drawn pointer is, as shares of the stage. */
const PATH: [number, number, number][] = [
  [0, 0.84, 0.8], [1.3, 0.5, 0.52], [2.3, 0.5, 0.52], [4.2, 0.36, 0.6], [6, 0.3, 0.3], [11.8, 0.3, 0.86],
  [12.9, 0.78, 0.155], [14.6, 0.78, 0.155], [16.1, 0.925, 0.05], [16.9, 0.9, 0.36], [19, 0.9, 0.36],
];
function pointerAt(time: number): [number, number] {
  const next = PATH.findIndex(([at]) => at > time);
  if (next <= 0) return [PATH.at(-1)![1], PATH.at(-1)![2]];
  const [a, b] = [PATH[next - 1]!, PATH[next]!];
  const t = part(time, a[0], b[0]);
  const smooth = t * t * (3 - 2 * t);
  return [a[1] + (b[1] - a[1]) * smooth, a[2] + (b[2] - a[2]) * smooth];
}

/** The product working on a real page, played like a film. Made of live text, not video. */
export function ProductFilm() {
  const root = useRef<HTMLDivElement>(null);
  // Before it plays, and without scripts, the finished result is shown.
  const clock = useRef(0);
  const [time, setTime] = useState(FINISHED);
  const [playing, setPlaying] = useState(false);
  const [asked, setAsked] = useState(false);

  useEffect(() => {
    const element = root.current;
    if (!element || asked) return;
    const views = new IntersectionObserver(([entry]) => {
      if (!motionIsOn()) {
        clock.current = FINISHED;
        setTime(FINISHED);
      } else setPlaying(entry?.isIntersecting ?? false);
    }, { threshold: 0.5 });
    views.observe(element);
    return () => views.disconnect();
  }, [asked]);

  useEffect(() => {
    if (!playing) return;
    let frame = 0;
    let before = performance.now();
    const tick = (now: number) => {
      const step = Math.min((now - before) / 1000, 0.1);
      before = now;
      if (!document.hidden) {
        clock.current = (clock.current + step) % (LENGTH + 1.2);
        setTime(Math.min(clock.current, LENGTH));
      }
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [playing]);

  const jump = useCallback((to: number) => {
    clock.current = to;
    setTime(to);
    setAsked(true);
  }, []);

  const arrive = ease(part(time, 0.5, 1.5));
  const open = ease(part(time, 2.0, 2.7));
  const checked = part(time, 2.9, 5);
  const read = part(time, 5.6, 12);
  const typed = SEARCH.slice(0, Math.round(part(time, 13, 14) * SEARCH.length));
  const menu = time > 16.2 && time < 18.9;
  const saved = time > 17.3;
  const [px, py] = pointerAt(time);
  const beam = LINES[Math.min(Math.floor(read * LINES.length), LINES.length - 1)]!;
  const seed = Math.floor(time * 22);
  const scene = SCENES.findLast((item) => time >= item.from) ?? SCENES[0];
  const status = time < 2.6 ? "Uploading" : time < 5.4 ? "Checking" : read < 1 ? "Reading" : "Ready";

  return (
    <div ref={root} className={styles.film}>
      <div className={`${styles.stage} ui`} role="img" aria-label="Foliotext reading a page typed in 1915: the file is uploaded, checked, read line by line, searched for the word Lincoln and exported as a PDF.">
        <div className={styles.bar}>
          <span className={styles.name}>{open > 0 ? FILE : "Documents"}</span>
          {open > 0 && <span className={styles.chip} data-state={status}>{status}</span>}
          <span className={styles.export} data-on={menu || undefined}>Export</span>
        </div>

        {open < 1 && <div className={styles.drop} style={{ opacity: 1 - open }}>
          <div className={styles.zone} data-over={arrive > 0.9 || undefined}>
            <b>{scramble(arrive > 0.9 ? "Let go to upload" : "Drop files here", part(time, arrive > 0.9 ? 1.5 : 0, arrive > 0.9 ? 1.95 : 0.6), seed)}</b>
            <span>PDF, PNG, JPEG, TIFF, BMP, GIF or WEBP</span>
          </div>
        </div>}

        <div className={styles.panes} style={{ opacity: open }}>
          <div className={styles.page}>
            <div className={styles.sheet}>
              <Image src={page} alt="" sizes="(min-width: 1024px) 620px, 100vw" />
              {read > 0 && read < 1 && <i className={styles.beam} style={{ top: `${(beam.box[1] ?? 0) * 100}%` }} />}
              {LINES.map((line, index) => {
                const [x0 = 0, y0 = 0, x1 = 0, y1 = 0] = line.box;
                const at = line.text.indexOf(SEARCH);
                const now = part(read, index / LINES.length, (index + 1) / LINES.length);
                const found = typed.length === SEARCH.length && at >= 0;
                const width = x1 - x0;
                return (
                  <i key={index} className={styles.mark} data-found={found || undefined}
                    style={{
                      left: `${(found ? x0 + (width * at) / line.text.length : x0) * 100}%`,
                      width: `${(found ? (width * SEARCH.length) / line.text.length : width * now) * 100}%`,
                      top: `${y0 * 100}%`, height: `${(y1 - y0) * 100}%`,
                      opacity: found ? 1 : now > 0 && now < 1 ? 0.9 : 0,
                    }} />
                );
              })}
            </div>
            <div className={styles.facts}>
              {[`Page type: scanned`, "Already level", `Resolution: ${reading.dpi} DPI`, `Engine: ${reading.engine} ${reading.version}`].map((fact, index) => {
                const shown = part(checked, index * 0.22, index * 0.22 + 0.34);
                return shown > 0 && <span key={fact} style={{ opacity: Math.min(shown * 3, 1) }}>{scramble(fact, shown, seed)}</span>;
              })}
            </div>
          </div>
          <div className={styles.text}>
            <div className={styles.search} data-on={time > 12.7 || undefined}>{typed || <span>Search this document</span>}{time > 12.9 && time < 14.6 && <u />}</div>
            <ol>
              {LINES.map((line, index) => {
                const now = part(read, (index - 0.6) / LINES.length, (index + 1.25) / LINES.length);
                const at = typed.length === SEARCH.length ? line.text.indexOf(SEARCH) : -1;
                return (
                  <li key={index} data-now={(now > 0 && now < 1) || undefined}>
                    {at >= 0 ? <>{line.text.slice(0, at)}<mark>{SEARCH}</mark>{line.text.slice(at + SEARCH.length)}</> : now > 0 ? scramble(line.text, now, seed + index) : "\u00a0"}
                  </li>
                );
              })}
            </ol>
          </div>
        </div>

        {menu && (
          <div className={styles.menu}>
            {["Plain text", "Markdown", "JSON", "hOCR", "Searchable PDF"].map((format) => <span key={format} data-on={format === "Searchable PDF" || undefined}>{format}</span>)}
          </div>
        )}
        {saved && <div className={styles.toast}>{scramble("lincoln-address-1915.pdf saved", part(time, 17.3, 18), seed)}</div>}
        {open < 0.4 && (
          <div className={styles.file} style={{ left: `${px * 100}%`, top: `${py * 100}%`, opacity: 1 - open * 2.5, transform: `translate(-46%, -62%) scale(${1 - open * 0.75})` }}>
            <Image src={page} alt="" sizes="160px" loading="eager" />
          </div>
        )}
        <svg className={styles.pointer} style={{ left: `${px * 100}%`, top: `${py * 100}%` }} viewBox="0 0 24 24" aria-hidden="true"><path d="M4 2.5 20 12l-7.2 1.6L9 20.5z" /></svg>
      </div>

      <div className={styles.controls}>
        <button type="button" aria-label={playing ? "Pause the film" : "Play the film"} onClick={() => { setAsked(true); setPlaying(!playing); }}><svg viewBox="0 0 20 20" aria-hidden="true"><path d={playing ? "M6 4h3v12H6zM11 4h3v12h-3z" : "M6 3.5 16 10 6 16.5z"} /></svg></button>
        <div className={styles.scenes}>
          {SCENES.map((item) => (
            <button key={item.name} type="button" aria-current={scene.name === item.name ? "step" : undefined} onClick={() => jump(item.from + 0.05)}>
              <span><i style={{ transform: `scaleX(${part(time, item.from, item.to)})` }} /></span>
              {item.name}
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}

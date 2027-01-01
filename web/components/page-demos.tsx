"use client";

import Image from "next/image";
import { useEffect, useRef, useState, type CSSProperties, type PointerEvent } from "react";
import { useMotion } from "@/lib/motion-switch";
import { useSeen } from "@/lib/use-seen";
import form from "@/public/samples/form-w9.webp";
import hindi from "@/public/samples/hindi-page-1919.webp";
import receipt from "@/public/samples/receipt-photo.webp";
import typed from "@/public/samples/typed-page-1915.webp";
import styles from "./page-demos.module.css";

/** Where the pointer is over a card, 0 to 1. Without a pointer the card plays once by itself. */
function useStage(from: number, to: number) {
  const root = useRef<HTMLDivElement>(null);
  const seen = useSeen(root);
  const playing = useMotion();
  const [held, setHeld] = useState<{ x: number; y: number } | null>(null);
  const [own, setOwn] = useState(from);
  useEffect(() => {
    if (!seen) return;
    const start = setTimeout(() => setOwn(to), playing ? 350 : 0);
    return () => clearTimeout(start);
  }, [seen, to, playing]);
  const place = (event: PointerEvent<HTMLDivElement>) => {
    const box = event.currentTarget.getBoundingClientRect();
    setHeld({ x: (event.clientX - box.left) / box.width, y: (event.clientY - box.top) / box.height });
  };
  return { value: held?.x ?? own, held, stage: { ref: root, onPointerMove: place, onPointerDown: place, onPointerLeave: () => setHeld(null), "data-held": held ? "" : undefined } };
}
const style = (values: Record<string, string | number>) => values as CSSProperties;

/** Left of the line: the page. Right of it: the words the file already holds. */
function Digital() {
  const { value, stage } = useStage(1, 0.52);
  return (
    <div {...stage} className={styles.stage} style={style({ "--cut": `${value * 100}%` })}>
      <Image className={styles.cover} src={form} alt="A United States W-9 tax form" sizes="(min-width: 1024px) 628px, 100vw" />
      <div className={styles.layer} aria-hidden="true">
        <p>Form W-9</p><p>(Rev. March 2024)</p><p>Request for Taxpayer</p><p>Identification Number and Certification</p>
        <p>Department of the Treasury</p><p className={styles.long}>Internal Revenue Service</p>
      </div>
      <span className={styles.line} />
    </div>
  );
}

/** The pointer tilts the page. Let go and it finds level again. */
function Scanned() {
  const { value, held, stage } = useStage(0.94, 0.5);
  const tilt = (value - 0.5) * 17;
  return (
    <div {...stage} className={styles.stage} data-kind="scan" style={style({ "--tilt": `${tilt.toFixed(2)}deg` })}>
      <div className={styles.paper}><Image src={typed} alt="A typewritten page from 1915" sizes="(min-width: 1024px) 1080px, 100vw" /></div>
      <span className={styles.level} />
      <span className={styles.reading}>{held ? `${tilt > 0 ? "+" : ""}${tilt.toFixed(1)}°` : "0.0° level"}</span>
    </div>
  );
}

/** Move right to flatten the photographed paper. */
function Photographed() {
  const { value, stage } = useStage(0, 1);
  const flat = Math.min(Math.max((value - 0.12) / 0.7, 0), 1);
  return (
    <div {...stage} className={styles.stage} data-kind="photo" style={style({ "--flat": flat })}>
      <div className={styles.sheet}>
        <Image src={receipt} alt="A crumpled till receipt photographed on a patterned table" sizes="(min-width: 1024px) 628px, 100vw" />
        {["tl", "tr", "bl", "br"].map((corner) => <i key={corner} data-corner={corner} />)}
      </div>
    </div>
  );
}

const ALPHABETS = ["Devanagari", "Latin", "Arabic", "Cyrillic", "Tamil", "Han"];
/** A lens that follows the pointer, with the script it found. */
function Alphabets() {
  const { held, stage } = useStage(0, 1);
  const x = held?.x ?? 0.62;
  const y = held?.y ?? 0.34;
  return (
    <div {...stage} className={styles.stage} style={style({ "--x": `${x * 100}%`, "--y": `${y * 100}%` })}>
      <Image className={styles.cover} src={hindi} alt="A Hindi page printed in 1919" sizes="(min-width: 1024px) 628px, 100vw" />
      <div className={styles.lens} aria-hidden="true"><Image className={styles.cover} src={hindi} alt="" sizes="(min-width: 1024px) 942px, 150vw" /></div>
      <ul className={styles.scripts}>{ALPHABETS.map((name, index) => <li key={name} data-on={index === 0 || undefined}>{name}</li>)}</ul>
    </div>
  );
}

const DEMOS = [
  { title: "Digital documents keep their text", line: "A PDF made on a computer already holds its words. They are used as they are, with no OCR.", Demo: Digital },
  { title: "Scanned documents are straightened", line: "Tilted pages are turned level and drawn at the size the engine reads best.", Demo: Scanned },
  { title: "Photographed documents are cut out", line: "When the edges of the paper show, it is cut out of the picture, flattened and turned upright.", Demo: Photographed },
  { title: "Hindi documents go to a Hindi engine", line: "The alphabet is noticed, and an engine you enabled for it is picked. You can also name the languages.", Demo: Alphabets },
];

export function PageDemos({ from, to }: { from: number; to: number }) {
  return (
    <div className={`grid ${from > 0 ? styles.tall : ""}`}>
      {DEMOS.slice(from, to).map(({ title, line, Demo }) => (
        <article key={title} className={`span-6 ${styles.card}`}><h3>{title}</h3><p>{line}</p><Demo /></article>
      ))}
    </div>
  );
}

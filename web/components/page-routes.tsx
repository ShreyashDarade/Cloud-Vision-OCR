"use client";

import Image from "next/image";
import type { Engine } from "@/lib/server";
import { useMotion } from "@/lib/motion-switch";
import form from "@/public/samples/form-w9.webp";
import styles from "./page-routes.module.css";

const ROUTES: { group: Engine["group"]; place: string; rule: string }[] = [
  { group: "free", place: "This server", rule: "Free engines read your pages here. Nothing is sent anywhere." },
  { group: "own", place: "Your own computer", rule: "Pages go to the model server whose address you gave." },
  { group: "paid", place: "A provider you chose", rule: "Only after you connect your own account and pick the engine. Foliotext never switches to one by itself." },
];

/** One page and the three places it can go. */
export function PageRoutes({ engines }: { engines: Pick<Engine, "id" | "name" | "group">[] }) {
  const moving = useMotion();
  return (
    <div className={styles.map} data-diagram="routes" data-moving={moving || undefined}>
      <Image className={styles.page} src={form} alt="A tax form, as an example of a private page" sizes="(min-width: 1024px) 520px, 100vw" />
      <svg className={styles.lines} viewBox="0 0 200 600" preserveAspectRatio="none" aria-hidden="true">
        {ROUTES.map(({ group }, index) => {
          const path = `M0 300 C110 300 90 ${100 + index * 200} 200 ${100 + index * 200}`;
          return <g key={group} data-route={group}><path d={path} /><path className={styles.pulse} d={path} pathLength={100} /></g>;
        })}
      </svg>
      <ul className={styles.places}>
        {ROUTES.map(({ group, place, rule }) => {
          const here = engines.filter((engine) => engine.group === group);
          return (
            <li key={group} data-route={group}>
              <strong>{place}</strong>
              <p>{rule}</p>
              {here.length > 0 && <div>{here.map((engine) => <a key={engine.id} className="link" href={`/engines/${engine.id}`}>{engine.name}</a>)}</div>}
            </li>
          );
        })}
      </ul>
    </div>
  );
}

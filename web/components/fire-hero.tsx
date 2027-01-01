"use client";

import { useEffect, useRef, useState } from "react";
import reading from "@/content/sample-reading.json";
import { startFire, type Fire } from "@/lib/fire";
import { setMotion, useMotion } from "@/lib/motion-switch";
import styles from "./fire-hero.module.css";

type Spark = { x: number; y: number; vx: number; vy: number; age: number; life: number; size: number; turn: number; spin: number; letter: string };

// The sparks are letters read from the 1915 page further down.
const LETTERS = [...reading.lines.map((line) => line.text).join("").replace(/[^A-Za-z0-9&]/g, "")];
const MOST_SPARKS = 110;

/** Fire behind the first screen. The pointer feeds it, a press throws sparks. */
export function FireHero() {
  const fireCanvas = useRef<HTMLCanvasElement>(null);
  const sparkCanvas = useRef<HTMLCanvasElement>(null);
  const moving = useRef(true);
  const playing = useMotion();
  const [works, setWorks] = useState(true);

  useEffect(() => {
    moving.current = playing;
  }, [playing]);

  useEffect(() => {
    const canvas = fireCanvas.current;
    const overlay = sparkCanvas.current;
    const area = canvas?.closest("section");
    const pen = overlay?.getContext("2d");
    if (!canvas || !overlay || !area || !pen) return;

    const fire: Fire | null = startFire(canvas);
    if (!fire) {
      // eslint-disable-next-line react-hooks/set-state-in-effect -- only the browser knows whether it can draw this
      setWorks(false);
      return;
    }

    const sparks: Spark[] = [];
    const hand = { x: 0, y: 0, vx: 0, vy: 0, here: false, moved: 0 };
    let width = 0;
    let height = 0;
    let frame = 0;
    let before = 0;
    let visible = true;
    let debt = 0;

    const fit = () => {
      fire.resize();
      const box = overlay.getBoundingClientRect();
      const text = area.querySelector(".hero-text")?.getBoundingClientRect();
      const headline = area.querySelector("h1")?.getBoundingClientRect();
      if (text && headline) fire.keepClear((headline.right - box.left) / box.width, 1 - (text.bottom - box.top) / box.height);
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      [width, height] = [box.width, box.height];
      overlay.width = Math.round(width * ratio);
      overlay.height = Math.round(height * ratio);
      pen.setTransform(ratio, 0, 0, ratio, 0, 0);
      pen.textAlign = "center";
      pen.textBaseline = "middle";
    };
    const throwSpark = (x: number, y: number, force: number) => {
      if (sparks.length >= MOST_SPARKS) return;
      sparks.push({
        x, y,
        vx: (Math.random() - 0.5) * 70 * force,
        vy: -(50 + Math.random() * 110) * force,
        age: 0,
        life: 1.8 + Math.random() * 2.6,
        size: 11 + Math.random() * 15,
        turn: (Math.random() - 0.5) * 0.9,
        spin: (Math.random() - 0.5) * 2.4,
        letter: LETTERS[Math.floor(Math.random() * LETTERS.length)] ?? "a",
      });
    };

    const drawSparks = (dt: number) => {
      pen.clearRect(0, 0, width, height);
      debt += dt * (9 + (hand.here ? 16 + Math.min(hand.moved, 40) : 0));
      hand.moved *= Math.exp(-dt * 4);
      hand.vx *= Math.exp(-dt * 6);
      hand.vy *= Math.exp(-dt * 6);
      for (; debt > 1; debt--) {
        if (hand.here && Math.random() < 0.72) throwSpark(hand.x + (Math.random() - 0.5) * 34, hand.y - 12, 1.15);
        else throwSpark(Math.random() * width, height - 10, 1);
      }
      for (let index = sparks.length - 1; index >= 0; index--) {
        const spark = sparks[index]!;
        spark.age += dt;
        if (spark.age > spark.life || spark.y < -30) {
          sparks.splice(index, 1);
          continue;
        }
        const sway = Math.sin(spark.age * 2.3 + spark.size) * 26 + Math.sin(spark.age * 5.1 + spark.turn * 9) * 12;
        spark.vy -= 24 * dt;
        // Moving the pointer drags nearby sparks along, like a hand through smoke.
        const [dx, dy] = [spark.x - hand.x, spark.y - hand.y];
        const pull = hand.here ? Math.exp(-(dx * dx + dy * dy) / 16000) : 0;
        spark.vx += hand.vx * pull * dt * 9;
        spark.vy += hand.vy * pull * dt * 9;
        spark.spin += hand.vx * pull * dt * 0.05;
        spark.x += (spark.vx + sway) * dt;
        spark.y += spark.vy * dt;
        spark.turn += spark.spin * dt;
        const left = 1 - spark.age / spark.life;
        pen.save();
        pen.translate(spark.x, spark.y);
        pen.rotate(spark.turn);
        pen.globalAlpha = Math.min(left * 1.8, 1) * (0.78 + 0.22 * Math.sin(spark.age * 21));
        pen.fillStyle = left > 0.66 ? "#ffe2a6" : left > 0.33 ? "#ff9a3d" : "#c8502a";
        pen.font = `500 ${spark.size}px ${getComputedStyle(overlay).fontFamily}`;
        pen.fillText(spark.letter, 0, 0);
        pen.restore();
      }
    };

    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      const dt = Math.min((now - before) / 1000, 0.05);
      before = now;
      if (!visible || !moving.current || document.hidden) return;
      fire.step(dt);
      drawSparks(dt);
    };
    const place = (event: PointerEvent) => {
      const box = canvas.getBoundingClientRect();
      const x = event.clientX - box.left;
      const y = event.clientY - box.top;
      hand.moved += Math.hypot(x - hand.x, y - hand.y) * 0.25;
      hand.vx = hand.vx * 0.6 + (x - hand.x) * 14;
      hand.vy = hand.vy * 0.6 + (y - hand.y) * 14;
      Object.assign(hand, { x, y, here: y >= 0 && y <= box.height });
      return [x / box.width, 1 - y / box.height] as const;
    };
    const move = (event: PointerEvent) => fire.point(...place(event));
    const press = (event: PointerEvent) => {
      if (!moving.current) return;
      fire.burst(...place(event));
      for (let count = 0; count < 26; count++) throwSpark(hand.x, hand.y, 2.1);
    };
    const leave = () => {
      hand.here = false;
      fire.leave();
    };
    const lost = (event: Event) => {
      event.preventDefault();
      cancelAnimationFrame(frame);
      setWorks(false);
    };

    // The letters are drawn once the typeface has arrived.
    void document.fonts.ready.then(() => {
      canvas.width = 0;
      fit();
    });
    fit();
    before = performance.now();
    frame = requestAnimationFrame(tick);
    const sizes = new ResizeObserver(fit);
    sizes.observe(canvas);
    const views = new IntersectionObserver(([entry]) => (visible = entry?.isIntersecting ?? true));
    views.observe(canvas);
    area.addEventListener("pointermove", move);
    area.addEventListener("pointerdown", press);
    area.addEventListener("pointerleave", leave);
    area.addEventListener("pointercancel", leave);
    canvas.addEventListener("webglcontextlost", lost);
    return () => {
      cancelAnimationFrame(frame);
      sizes.disconnect();
      views.disconnect();
      area.removeEventListener("pointermove", move);
      area.removeEventListener("pointerdown", press);
      area.removeEventListener("pointerleave", leave);
      area.removeEventListener("pointercancel", leave);
      canvas.removeEventListener("webglcontextlost", lost);
    };
  }, []);

  return (
    <>
      <div className={styles.fire} data-still={!works || undefined} aria-hidden="true">
        {works && <canvas ref={fireCanvas} />}
        {works && <canvas ref={sparkCanvas} />}
      </div>
      {works && (
        <button className={styles.pause} type="button" onClick={() => setMotion(!playing)} onPointerDown={(event) => event.stopPropagation()}>
          {playing ? "Pause motion" : "Play motion"}
        </button>
      )}
    </>
  );
}

"use client";

import { useEffect, useRef, useState } from "react";
import { startFire, type Fire } from "@/lib/fire";
import { setMotion, useMotion } from "@/lib/motion-switch";
import styles from "./fire-hero.module.css";

type Spark = { x: number; y: number; vx: number; vy: number; age: number; life: number; size: number; sway: number };

const MOST_SPARKS = 190;

/** Filmed fire behind the first screen. The pointer carries a flame, and a press throws sparks. */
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

    const fire: Fire | null = startFire(canvas, "/fire/flames.mp4");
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
    let drawn = false;

    const fit = () => {
      fire.resize();
      const box = overlay.getBoundingClientRect();
      const text = area.querySelector(".hero-text")?.getBoundingClientRect();
      const headline = area.querySelector("h1")?.getBoundingClientRect();
      if (text && headline) fire.keepClear(headline.right - box.left, text.bottom - box.top);
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      [width, height] = [box.width, box.height];
      overlay.width = Math.round(width * ratio);
      overlay.height = Math.round(height * ratio);
      pen.setTransform(ratio, 0, 0, ratio, 0, 0);
      pen.lineCap = "round";
      // Light adds up where sparks cross.
      pen.globalCompositeOperation = "lighter";
    };
    const throwSpark = (x: number, y: number, force: number) => {
      if (sparks.length >= MOST_SPARKS) return;
      sparks.push({
        x, y,
        vx: (Math.random() - 0.5) * 70 * force,
        vy: -(50 + Math.random() * 110) * force,
        age: 0,
        life: 0.9 + Math.random() * 2.3,
        size: 0.7 + Math.random() ** 3 * 2.1,
        sway: Math.random() * 9,
      });
    };

    const drawSparks = (dt: number) => {
      pen.clearRect(0, 0, width, height);
      debt += dt * (16 + (hand.here ? 30 + Math.min(hand.moved, 90) : 0));
      hand.moved *= Math.exp(-dt * 4);
      hand.vx *= Math.exp(-dt * 6);
      hand.vy *= Math.exp(-dt * 6);
      for (; debt > 1; debt--) {
        if (hand.here && Math.random() < 0.6) throwSpark(fire.at().x + (Math.random() - 0.5) * 60, fire.at().y - 60 - Math.random() * 150, 1.1);
        else throwSpark(Math.random() * width, height - Math.random() * 120, 1);
      }
      for (let index = sparks.length - 1; index >= 0; index--) {
        const spark = sparks[index]!;
        spark.age += dt;
        if (spark.age > spark.life || spark.y < -30) {
          sparks.splice(index, 1);
          continue;
        }
        const sway = Math.sin(spark.age * 3.1 + spark.sway) * 30 + Math.sin(spark.age * 7.7 + spark.sway * 3) * 16;
        spark.vy -= 24 * dt;
        // Moving the pointer drags nearby sparks along, like a hand through smoke.
        const [dx, dy] = [spark.x - hand.x, spark.y - hand.y];
        const pull = hand.here ? Math.exp(-(dx * dx + dy * dy) / 16000) : 0;
        spark.vx += hand.vx * pull * dt * 9;
        spark.vy += hand.vy * pull * dt * 9;
        const [fromX, fromY] = [spark.x, spark.y];
        spark.x += (spark.vx + sway) * dt;
        spark.y += spark.vy * dt;
        // A spark is a short streak: the distance it covers while the eye is open.
        const left = 1 - spark.age / spark.life;
        const stretch = Math.min(0.032 / Math.max(dt, 0.008), 3);
        pen.globalAlpha = Math.min(left * 1.7, 1) * (0.72 + 0.28 * Math.sin(spark.age * 31 + spark.sway));
        pen.strokeStyle = left > 0.6 ? "#ffe9b8" : left > 0.3 ? "#ffa13c" : "#e0481a";
        pen.lineWidth = spark.size * (0.5 + left * 0.7);
        pen.beginPath();
        pen.moveTo(spark.x, spark.y);
        pen.lineTo(spark.x - (spark.x - fromX) * stretch, spark.y - (spark.y - fromY) * stretch + 0.5);
        pen.stroke();
      }
      pen.globalAlpha = 1;
    };

    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      const dt = Math.min((now - before) / 1000, 0.05);
      before = now;
      const run = visible && moving.current && !document.hidden;
      if (run && fire.film.paused) void fire.film.play().catch(() => undefined);
      if (!run && !fire.film.paused) fire.film.pause();
      if (!run && drawn) return;
      if (!run && fire.film.readyState < 2) return;
      if (!run) fire.light();
      drawn ||= fire.film.readyState >= 2;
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
      return [x, y] as const;
    };
    const move = (event: PointerEvent) => fire.point(...place(event));
    const press = (event: PointerEvent) => {
      if (!moving.current) return;
      fire.point(...place(event));
      fire.burst();
      for (let count = 0; count < 60; count++) throwSpark(hand.x, hand.y, 2.1);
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
      fire.stop();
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

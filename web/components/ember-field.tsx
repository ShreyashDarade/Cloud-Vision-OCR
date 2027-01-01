"use client";

import { useEffect, useRef } from "react";
import { useMotion } from "@/lib/motion-switch";
import styles from "./ember-field.module.css";

type Ember = { x: number; y: number; vx: number; vy: number; size: number; turn: number; spin: number; letter: string; heat: number; seed: number };
const LETTERS = "aeioulmnrstdhcfgpbyvkwAGRSENT&?";

/** Cooling letters that drift up behind the whole page. The pointer stirs and rekindles them. */
export function EmberField() {
  const canvas = useRef<HTMLCanvasElement>(null);
  const playing = useMotion();

  useEffect(() => {
    const element = canvas.current;
    const pen = element?.getContext("2d");
    if (!element || !pen || !playing) return;
    let [width, height, frame, before] = [0, 0, 0, performance.now()];
    const hand = { x: -999, y: -999, vx: 0, vy: 0 };
    const embers: Ember[] = [];
    const family = getComputedStyle(element).fontFamily;

    const fit = () => {
      const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
      [width, height] = [window.innerWidth, window.innerHeight];
      element.width = width * ratio;
      element.height = height * ratio;
      pen.setTransform(ratio, 0, 0, ratio, 0, 0);
      pen.textAlign = "center";
      pen.textBaseline = "middle";
      const wanted = Math.round(Math.min((width * height) / 15000, 90));
      while (embers.length < wanted) embers.push(born(Math.random() * height));
      embers.length = wanted;
    };
    const born = (y: number): Ember => ({
      x: Math.random() * window.innerWidth, y, vx: 0, vy: -(9 + Math.random() * 20), size: 11 + Math.random() * 15,
      turn: Math.random() * 6, spin: (Math.random() - 0.5) * 0.5, letter: LETTERS[Math.floor(Math.random() * LETTERS.length)] ?? "a", heat: 0, seed: Math.random() * 9,
    });
    const tick = (now: number) => {
      frame = requestAnimationFrame(tick);
      if (document.hidden) return;
      const dt = Math.min((now - before) / 1000, 0.05);
      before = now;
      pen.clearRect(0, 0, width, height);
      for (let index = 0; index < embers.length; index++) {
        const ember = embers[index]!;
        const [dx, dy] = [ember.x - hand.x, ember.y - hand.y];
        const near = Math.exp(-(dx * dx + dy * dy) / 22000);
        ember.vx += (hand.vx * near * 5 + Math.sin(now / 1700 + ember.seed) * 5 - ember.vx * 1.3) * dt;
        ember.vy += (hand.vy * near * 5 - near * 60 + (-16 - ember.vy) * 1.1) * dt;
        ember.heat += (near * 1.15 - ember.heat) * Math.min(dt * (near > ember.heat ? 8 : 0.9), 1);
        ember.x += ember.vx * dt;
        ember.y += ember.vy * dt;
        ember.turn += (ember.spin + ember.vx * 0.012) * dt;
        if (ember.y < -30 || ember.x < -60 || ember.x > width + 60) embers[index] = born(height + 20);
        const hot = Math.min(ember.heat, 1);
        pen.save();
        pen.translate(ember.x, ember.y);
        pen.rotate(ember.turn);
        pen.globalAlpha = 0.17 + hot * 0.83;
        pen.fillStyle = hot > 0.6 ? "#ffd894" : hot > 0.22 ? "#ff8a2b" : "#9a5a3c";
        pen.font = `500 ${ember.size * (1 + hot * 0.45)}px ${family}`;
        pen.fillText(ember.letter, 0, 0);
        pen.restore();
      }
      hand.vx *= Math.exp(-dt * 5);
      hand.vy *= Math.exp(-dt * 5);
    };
    const move = (event: PointerEvent) => {
      if (hand.x > -900) {
        hand.vx = hand.vx * 0.6 + (event.clientX - hand.x) * 16;
        hand.vy = hand.vy * 0.6 + (event.clientY - hand.y) * 16;
      }
      hand.x = event.clientX;
      hand.y = event.clientY;
    };
    fit();
    frame = requestAnimationFrame(tick);
    window.addEventListener("resize", fit);
    window.addEventListener("pointermove", move, { passive: true });
    return () => {
      cancelAnimationFrame(frame);
      pen.clearRect(0, 0, width, height);
      window.removeEventListener("resize", fit);
      window.removeEventListener("pointermove", move);
    };
  }, [playing]);

  return <canvas ref={canvas} className={styles.field} aria-hidden="true" />;
}

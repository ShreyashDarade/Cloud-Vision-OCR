"use client";

import { useEffect, useRef } from "react";
import { useMotion } from "@/lib/motion-switch";
import styles from "./ember-field.module.css";

type Ember = { x: number; y: number; vx: number; vy: number; size: number; heat: number; seed: number };

/** One soft glow, drawn once and stamped under every ember. */
function drawHalo(): HTMLCanvasElement {
  const stamp = document.createElement("canvas");
  stamp.width = stamp.height = 64;
  const pen = stamp.getContext("2d");
  if (pen) {
    const light = pen.createRadialGradient(32, 32, 0, 32, 32, 32);
    light.addColorStop(0, "rgb(255 120 30 / 0.9)");
    light.addColorStop(0.35, "rgb(255 90 20 / 0.22)");
    light.addColorStop(1, "rgb(255 80 10 / 0)");
    pen.fillStyle = light;
    pen.fillRect(0, 0, 64, 64);
  }
  return stamp;
}

/** Cooling embers that drift up behind the whole page. The pointer stirs and rekindles them. */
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
    const halo = drawHalo();

    const fit = () => {
      const ratio = Math.min(window.devicePixelRatio || 1, 1.5);
      [width, height] = [window.innerWidth, window.innerHeight];
      element.width = width * ratio;
      element.height = height * ratio;
      pen.setTransform(ratio, 0, 0, ratio, 0, 0);
      pen.globalCompositeOperation = "lighter";
      const wanted = Math.round(Math.min((width * height) / 15000, 90));
      while (embers.length < wanted) embers.push(born(Math.random() * height));
      embers.length = wanted;
    };
    const born = (y: number): Ember => ({
      x: Math.random() * window.innerWidth, y, vx: 0, vy: -(9 + Math.random() * 20), size: 0.8 + Math.random() ** 2 * 2.2, heat: 0, seed: Math.random() * 9,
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
        if (ember.y < -30 || ember.x < -60 || ember.x > width + 60) embers[index] = born(height + 20);
        const hot = Math.min(ember.heat, 1);
        const flicker = 0.75 + 0.25 * Math.sin(now / 130 + ember.seed * 7);
        const radius = ember.size * (1 + hot * 0.9);
        // A soft halo, then the ember itself.
        const reach = radius * (7 + hot * 8);
        pen.globalAlpha = (0.16 + hot * 0.5) * flicker;
        pen.drawImage(halo, ember.x - reach, ember.y - reach, reach * 2, reach * 2);
        pen.globalAlpha = (0.3 + hot * 0.7) * flicker;
        pen.fillStyle = hot > 0.6 ? "#ffe2a6" : hot > 0.22 ? "#ff9a3d" : "#b6481c";
        pen.beginPath();
        pen.arc(ember.x, ember.y, radius, 0, 7);
        pen.fill();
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

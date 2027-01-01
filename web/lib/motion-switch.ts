"use client";

import { useSyncExternalStore } from "react";

/** One switch for everything that moves. It starts off for people who asked for less motion. */
const KEY = "foliotext-motion";
const listeners = new Set<() => void>();
let chosen: boolean | null = null;

export function motionIsOn(): boolean {
  if (chosen === null) {
    const saved = window.localStorage.getItem(KEY);
    chosen = saved ? saved === "on" : !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  }
  return chosen;
}

export function setMotion(on: boolean) {
  chosen = on;
  window.localStorage.setItem(KEY, on ? "on" : "off");
  listeners.forEach((tell) => tell());
}

export const useMotion = () =>
  useSyncExternalStore((tell) => (listeners.add(tell), () => void listeners.delete(tell)), motionIsOn, () => true);

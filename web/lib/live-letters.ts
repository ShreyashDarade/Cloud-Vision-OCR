import { motionIsOn } from "./motion-switch";

/** Moves every registered letter near the pointer. One loop serves the whole page. */
type Letter = { element: HTMLElement; x: number; y: number; heat: number };
type Group = { root: HTMLElement; letters: Letter[]; seen: boolean; width: number };

const REACH = 150;
const groups = new Set<Group>();
const pointer = { x: -9999, y: -9999 };
let frame = 0;
let views: IntersectionObserver | null = null;

const measure = (group: Group) => {
  const box = group.root.getBoundingClientRect();
  group.width = box.width;
  for (const letter of group.letters) {
    letter.x = letter.element.offsetLeft - group.root.offsetLeft + letter.element.offsetWidth / 2;
    letter.y = letter.element.offsetTop - group.root.offsetTop + letter.element.offsetHeight / 2;
  }
};

function tick() {
  frame = 0;
  let busy = false;
  const on = motionIsOn();
  for (const group of groups) {
    if (!group.seen) continue;
    const box = group.root.getBoundingClientRect();
    if (Math.abs(box.width - group.width) > 1) measure(group);
    for (const letter of group.letters) {
      const dx = box.left + letter.x - pointer.x;
      const dy = box.top + letter.y - pointer.y;
      const away = Math.hypot(dx, dy);
      const wanted = on && away < REACH ? (1 - away / REACH) ** 1.5 : 0;
      const next = letter.heat + (wanted - letter.heat) * (wanted > letter.heat ? 0.3 : 0.055);
      if (Math.abs(next - letter.heat) < 0.002 && next < 0.004) {
        if (letter.heat) letter.element.removeAttribute("style");
        letter.heat = 0;
        continue;
      }
      busy = true;
      letter.heat = next;
      const push = (next * 16) / (away + 12);
      letter.element.style.transform = `translate(${(dx * push).toFixed(1)}px, ${(dy * push * 0.5 - next * 9).toFixed(1)}px) rotate(${(Math.sign(dx) * next * 13).toFixed(1)}deg)`;
      letter.element.style.color = `color-mix(in oklab, currentColor, ${next > 0.55 ? "#ffe2a6" : "#ff7a1a"} ${Math.round(Math.min(next * 1.7, 1) * 100)}%)`;
      letter.element.style.textShadow = `0 0 ${Math.round(next * 26)}px rgb(255 106 20 / ${next.toFixed(2)})`;
    }
  }
  if (busy) frame = requestAnimationFrame(tick);
}
const wake = () => (frame ||= requestAnimationFrame(tick));
const onMove = (event: PointerEvent) => {
  pointer.x = event.clientX;
  pointer.y = event.clientY;
  wake();
};

export function makeLive(root: HTMLElement): () => void {
  const letters = [...root.querySelectorAll<HTMLElement>("[data-letter]")].map((element) => ({ element, x: 0, y: 0, heat: 0 }));
  const group: Group = { root, letters, seen: false, width: 0 };
  if (groups.size === 0) window.addEventListener("pointermove", onMove, { passive: true });
  views ??= new IntersectionObserver((entries) => {
    for (const entry of entries) for (const item of groups) if (item.root === entry.target) item.seen = entry.isIntersecting;
  });
  groups.add(group);
  views.observe(root);
  return () => {
    groups.delete(group);
    views?.unobserve(root);
    if (groups.size === 0) window.removeEventListener("pointermove", onMove);
  };
}

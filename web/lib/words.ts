import type { DocumentView, Run } from "./api";

export const size = (bytes: number | null) => (bytes === null ? "" : bytes < 1e6 ? `${Math.max(Math.round(bytes / 1000), 1)} KB` : `${(bytes / 1e6).toFixed(1)} MB`);
export const day = (value: string) => new Intl.DateTimeFormat("en-GB", { dateStyle: "medium", timeStyle: "short" }).format(new Date(value));
export const pages = (count: number) => `${count} ${count === 1 ? "page" : "pages"}`;

export const KINDS: Record<string, string> = {
  blank: "Blank", damaged_text: "Damaged text", scanned_ocr: "Scanned, with earlier OCR", scanned: "Scanned",
  photographed: "Photographed", mixed: "Mixed", outlined: "Outlined letters", digital: "Digital", unsure: "Not sure",
};
export const FLAGS: Record<string, { text: string; tone?: "bad" | "busy" }> = {
  hidden_text: { text: "This page holds text that cannot be seen. It was left out.", tone: "bad" },
  invisible_characters: { text: "Invisible characters were removed." },
  no_text_found: { text: "No text was found." },
  low_confidence: { text: "The engine was unsure. Check this page.", tone: "bad" },
  repeats: { text: "The same line repeats many times. The engine may have got stuck.", tone: "bad" },
  cut_off: { text: "The answer was cut off before the end of the page.", tone: "bad" },
  read_by_ai: { text: "Read by an AI model, which can miss or make up words." },
  cross_checked: { text: "Compared with a second engine. They agree." },
  differs: { text: "A second engine read parts differently. Check this page.", tone: "bad" },
  not_cross_checked: { text: "Not cross-checked with a second engine.", tone: "busy" },
  reused: { text: "Copied from an earlier reading of the same file." },
};
export const SOURCES: Record<string, string> = { file_text: "The file's own text", engine: "Read by the engine", both: "The file's own text, with images read by the engine", blank: "Nothing to read", problem: "Not read" };

const OPEN = ["waiting", "reading"];
export const isOpen = (run?: Run | null) => !!run && OPEN.includes(run.status);
export function state(document: DocumentView, run = document.latest_run): { text: string; tone: "good" | "busy" | "bad"; share?: number } {
  if (document.status === "failed") return { text: "Failed", tone: "bad" };
  if (document.status === "fetching") return { text: "Fetching", tone: "busy" };
  if (document.status !== "ready") return { text: "Checking", tone: "busy" };
  if (!run) return { text: "Not read", tone: "busy" };
  if (isOpen(run)) return { text: run.pages_done ? `Reading ${run.pages_done} of ${document.page_count}` : "Waiting to read", tone: "busy", share: run.pages_done / (document.page_count || 1) };
  return ({ ready: { text: "Ready", tone: "good" }, partly_ready: { text: "Partly read", tone: "busy" }, cancelled: { text: "Stopped", tone: "busy" } } as const)[run.status as "ready"] ?? { text: "Failed", tone: "bad" };
}

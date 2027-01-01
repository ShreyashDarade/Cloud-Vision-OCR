import type { Engine } from "./api";

export const FAMILIES: Record<string, string> = {
  classical: "Classical OCR",
  neural: "Neural OCR",
  vision_model: "Vision model",
  cloud_ocr: "Cloud OCR service",
  framework: "Document framework",
};
export const RUNS: Record<Engine["group"], string> = {
  free: "On this server, free",
  paid: "At the provider, with your own account",
  own: "On a computer you run yourself",
};
export const LICENCES: Record<string, string> = {
  open: "Open licence",
  attribution: "Open, with credit",
  non_commercial: "Non-commercial use only",
  restricted: "Restricted licence",
  undeclared: "No licence published for the models",
};
export const POSITIONS = { word: "Every word", line: "Every line", block: "Blocks of text", none: "None" } as const;
export const HANDWRITING = { yes: "Yes", limited: "Poorly", no: "No", unknown: "Not stated" } as const;

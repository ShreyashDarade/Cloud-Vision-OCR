import type { Engine } from "./api";

export const FAMILIES: Record<Engine["family"], string> = {
  classical: "Classical OCR",
  neural: "Neural OCR",
  vision_model: "Vision model",
  cloud_ocr: "Cloud OCR service",
  framework: "Document framework",
};
export const RUNS_ON: Record<Engine["runs_on"], string> = {
  instance: "On this server",
  provider: "At the provider, with your own account",
  connector: "On your own computer",
};
export const LICENCES: Record<Engine["licence"]["kind"], string> = {
  open: "Open licence",
  attribution: "Open, with credit",
  non_commercial: "Non-commercial use only",
  restricted: "Restricted licence",
  undeclared: "No model licence published",
  service: "Provider's terms",
};
export const POSITIONS = { word: "Every word", line: "Every line", block: "Blocks of text", none: "None" } as const;
export const HANDWRITING = { yes: "Yes", limited: "Poorly", no: "No", unknown: "Not stated" } as const;

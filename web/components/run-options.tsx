"use client";

import { useState } from "react";
import type { Connection, Engine, EngineStatus } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import styles from "./run-options.module.css";

export type Choice = { engine: string; connection_id?: string; options: Record<string, unknown> };
export const AUTOMATIC: Choice = { engine: "automatic", options: {} };

const SWITCHES = [
  ["turn", "Turn the page", [["auto", "Automatic"], ["0", "Leave as it is"], ["90", "90°"], ["180", "180°"], ["270", "270°"]]],
  ["straighten", "Straighten", [["auto", "Automatic"], ["on", "On"], ["off", "Off"]]],
  ["flatten", "Flatten photos", [["auto", "Automatic"], ["on", "On"], ["off", "Off"]]],
  ["clean_up", "Even out light", [["auto", "Automatic"], ["on", "On"], ["off", "Off"]]],
  ["use_file_text", "Text already in the file", [["auto", "Use it"], ["never", "Ignore it and read again"]]],
] as const;

/** Which engine reads, and how. Everything starts on Automatic. */
export function RunOptions({ value, onChange }: { value: Choice; onChange: (choice: Choice) => void }) {
  const { data: mine } = useResource<EngineStatus[]>("/engines/mine");
  const { data: connections } = useResource<Connection[]>("/connections");
  const { data: engines } = useResource<Engine[]>("/engines");
  const [languages, setLanguages] = useState(((value.options.languages as string[]) ?? []).join(", "));
  const ready = mine?.filter((engine) => engine.status === "ready") ?? [];
  const working = connections?.filter((item) => item.status === "working") ?? [];
  const connection = working.find((item) => item.id === value.connection_id);
  const engine = engines?.find((item) => item.id === value.engine);
  const set = (options: Record<string, unknown>) => onChange({ ...value, options: { ...value.options, ...options } });

  function pick(key: string) {
    const found = working.find((item) => item.id === key);
    const { model: _model, ...rest } = value.options;
    if (!found) return onChange({ engine: key, options: rest });
    const suggested = engines?.find((item) => item.id === found.engine_id)?.suggested_models.find((id) => found.models.some((model) => model.id === id));
    onChange({ engine: found.engine_id, connection_id: found.id, options: { ...rest, model: suggested ?? found.models[0]?.id } });
  }
  return (
    <div className={styles.options}>
      <label>
        <span>Engine</span>
        <select value={value.connection_id ?? value.engine} onChange={(event) => pick(event.target.value)}>
          <option value="automatic">Automatic, from your free engines</option>
          {ready.length > 0 && <optgroup label="Free, on this server">{ready.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}</optgroup>}
          {working.length > 0 && <optgroup label="Your connections">{working.map((item) => <option key={item.id} value={item.id}>{item.engine_name}: {item.label}</option>)}</optgroup>}
        </select>
      </label>
      {connection && engine?.needs_model && (
        <label>
          <span>{engine.model_label}</span>
          {connection.models.length > 0 ? (
            <select value={String(value.options.model ?? "")} onChange={(event) => set({ model: event.target.value })}>
              {connection.models.map((model) => <option key={model.id} value={model.id}>{model.name}</option>)}
            </select>
          ) : (
            <input value={String(value.options.model ?? "")} onChange={(event) => set({ model: event.target.value })} />
          )}
        </label>
      )}
      <label>
        <span>Languages</span>
        <input value={languages} placeholder="en, hi" onChange={(event) => { setLanguages(event.target.value); set({ languages: event.target.value.split(",").map((code) => code.trim()).filter(Boolean) }); }} />
        <small>Codes, separated by commas. Leave empty to let Foliotext find out.</small>
      </label>
      {connection && engine && engine.group === "paid" && <p className={styles.note}>Pages go to {engine.maker}, and {engine.maker} bills your account.{engine.price ? ` ${engine.price}.` : ""} {engine.terms?.note}</p>}
      <details>
        <summary>Page corrections</summary>
        <div className={styles.grid}>
          {SWITCHES.map(([name, label, choices]) => (
            <label key={name}>
              <span>{label}</span>
              <select value={String(value.options[name] ?? "auto")} onChange={(event) => set({ [name]: event.target.value })}>
                {choices.map(([key, text]) => <option key={key} value={key}>{text}</option>)}
              </select>
            </label>
          ))}
          <label>
            <span>Resolution in DPI</span>
            <input type="number" min={72} max={600} placeholder="Automatic" value={String(value.options.dpi ?? "")} onChange={(event) => set({ dpi: event.target.value ? Number(event.target.value) : null })} />
          </label>
        </div>
      </details>
    </div>
  );
}

import "server-only";
import type { components } from "./api-types";

const API = `${process.env.FOLIOTEXT_API_ADDRESS ?? "http://127.0.0.1:8000"}/api/v1`;

export type Engine = components["schemas"]["EngineDescriptor"];
export type EngineWithEvidence = components["schemas"]["EngineWithEvidence"];
export type Instance = components["schemas"]["InstanceView"];

/** Public facts only: no cookie is ever passed on from here. */
async function read<T>(path: string): Promise<T | null> {
  try {
    const answer = await fetch(API + path, { next: { revalidate: 60 } });
    return answer.ok ? ((await answer.json()) as T) : null;
  } catch {
    return null;
  }
}

export const getInstance = () => read<Instance>("/instance");
export const getEngines = async () => (await read<Engine[]>("/engines")) ?? [];
export const getEngine = (id: string) => read<EngineWithEvidence>(`/engines/${encodeURIComponent(id)}`);

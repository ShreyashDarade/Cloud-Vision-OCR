import type { components } from "./api-types";

type Schemas = components["schemas"];
export type Computer = Schemas["ConnectorView"];
export type PairingCode = Schemas["Code"];
export type Account = Schemas["AccountView"];
export type DocumentDetail = Schemas["DocumentDetail"];
export type DocumentList = Schemas["DocumentList"];
export type DocumentView = Schemas["DocumentView"];
export type Engine = Schemas["EngineView"];
export type EngineStatus = Schemas["EngineStatus"];
export type Instance = Schemas["InstanceView"];
export type Connection = Schemas["ConnectionView"];
export type Invitation = Schemas["InvitationView"];
export type ApiKey = Schemas["KeyView"];
export type Usage = Schemas["Usage"];
export type SearchHit = Schemas["SearchHit"];
export type SignedInSession = Schemas["SessionView"];
export type PageResult = Schemas["PageResultView"];
export type Run = Schemas["RunView"];

/** An answer the API refused, in words meant for the person. */
export class ApiProblem extends Error {
  constructor(
    readonly status: number,
    readonly code: string,
    message: string,
    readonly fields: Record<string, string> = {},
    readonly requestId?: string,
  ) {
    super(message);
  }
}

const OFFLINE = "Foliotext cannot be reached. Check your connection and try again.";

export async function api<T = void>(path: string, options: { method?: string; body?: unknown; signal?: AbortSignal; key?: string } = {}): Promise<T> {
  const isForm = options.body instanceof FormData;
  let answer: Response;
  try {
    answer = await fetch(`/api/v1${path}`, {
      method: options.method ?? (options.body === undefined ? "GET" : "POST"),
      headers: {
        ...(options.body !== undefined && !isForm ? { "Content-Type": "application/json" } : {}),
        // The same key on a second try, so a lost answer never uploads a file twice.
        ...(options.key ? { "Idempotency-Key": options.key } : {}),
      },
      body: isForm ? (options.body as FormData) : options.body === undefined ? undefined : JSON.stringify(options.body),
      signal: options.signal,
      credentials: "same-origin",
    });
  } catch (error) {
    if (options.signal?.aborted) throw error;
    throw new ApiProblem(0, "offline", OFFLINE);
  }
  if (!answer.ok) throw await problemFrom(answer);
  const text = await answer.text();
  return (text ? JSON.parse(text) : undefined) as T;
}

async function problemFrom(answer: Response): Promise<ApiProblem> {
  try {
    const { error } = (await answer.json()) as { error: { code: string; message: string; fields?: Record<string, string>; request_id?: string } };
    return new ApiProblem(answer.status, error.code, error.message, error.fields, error.request_id);
  } catch {
    return new ApiProblem(answer.status, "server_error", answer.status >= 502 ? OFFLINE : "Something went wrong on our side. Try again.");
  }
}

export const messageOf = (error: unknown) => (error instanceof ApiProblem ? error.message : "Something went wrong. Try again.");

/** Only paths on this site, so a link cannot send someone elsewhere after signing in. */
export const safePath = (path: string | null) => (path && /^\/(?![/\\])[^\s\\]*$/.test(path) ? path : "/documents");

/** Exists only on servers with payments, so these are written by hand. */
export type Plan = { id: string; name: string; summary: string; monthly_pages: number; price: number; currency: string };
export type Billing = {
  plans: Plan[];
  free_pages: number | null;
  current: { plan: string; status: "active" | "trialing" | "past_due" | "paused" | "canceled" | "refunded"; period_end: string | null; ends: boolean; next_plan: string | null } | null;
};
export type Checkout = { transaction_id: string; client_token: string; environment: "live" | "sandbox" };

"use client";

import { useState } from "react";
import { Dialog } from "@/components/dialog";
import { Field, Notice, Submit, useSend } from "@/components/form";
import { api, messageOf, type ApiKey, type Connection } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { day } from "@/lib/words";

export default function ApiKeys() {
  const { data: keys, problem, refresh } = useResource<ApiKey[]>("/api-keys");
  const [making, setMaking] = useState(false);
  const [made, setMade] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  async function revoke(key: ApiKey) {
    try {
      await api(`/api-keys/${key.id}`, { method: "DELETE" });
      refresh();
    } catch (error) {
      setFailed(messageOf(error));
    }
  }
  return (
    <>
      <div className="ws-head">
        {/* eslint-disable-next-line @next/next/no-html-link-for-pages -- public pages load in full */}
        <div><h1>API keys</h1><p>For reading documents from your own programs. See the <a href="/developers">API reference</a>.</p></div>
        <button className="b main" type="button" onClick={() => setMaking(true)}>Create a key</button>
      </div>
      {(problem ?? failed) && <Notice>{problem ?? failed}</Notice>}
      {keys && keys.length > 0 && (
        <div className="list" style={{ maxWidth: 920 }}>
          {keys.map((key) => (
            <div key={key.id} style={{ display: "flex", flexWrap: "wrap", alignItems: "center", gap: "6px 20px", padding: "14px 18px" }}>
              <strong style={{ fontWeight: 500 }}>{key.name}</strong><code style={{ fontFamily: "var(--font-mono)" }}>{key.prefix}…</code>
              <span style={{ color: "var(--p-muted)", fontSize: 14, marginRight: "auto" }}>{key.last_used_at ? `Last used ${day(key.last_used_at)}` : "Never used"}{key.connection_ids.length ? `, may use ${key.connection_ids.length} connections` : ""}</span>
              <button className="b danger" type="button" onClick={() => revoke(key)}>Revoke</button>
            </div>
          ))}
        </div>
      )}
      {keys?.length === 0 && <div className="empty"><h2>No keys yet</h2><p>A key can upload documents and fetch results. It cannot change your account or your connections.</p></div>}
      {making && <NewKey onClose={() => setMaking(false)} onDone={(key) => { setMaking(false); setMade(key); setCopied(false); refresh(); }} />}
      {made && (
        <Dialog title="Copy your key now" onClose={() => setMade(null)}>
          <p style={{ margin: "12px 0" }}>It is shown only this once. Keep it where you keep passwords.</p>
          <p style={{ padding: 14, borderRadius: 8, background: "var(--p-bg)", fontFamily: "var(--font-mono)", overflowWrap: "anywhere", marginBottom: 18 }}>{made}</p>
          <div className="row-end"><button className="b" type="button" onClick={() => navigator.clipboard.writeText(made).then(() => setCopied(true))}>{copied ? "Copied" : "Copy key"}</button><button className="b main" type="button" onClick={() => setMade(null)}>I have saved it</button></div>
        </Dialog>
      )}
    </>
  );
}

function NewKey({ onClose, onDone }: { onClose: () => void; onDone: (key: string) => void }) {
  const { data: connections } = useResource<Connection[]>("/connections");
  const [allowed, setAllowed] = useState<string[]>([]);
  const { form, onSubmit, busy, fields, problem } = useSend(async ({ name, current_password }) => {
    onDone((await api<{ key: string }>("/api-keys", { body: { name, current_password, connection_ids: allowed } })).key);
  });
  return (
    <Dialog title="Create an API key" onClose={onClose}>
      <form ref={form} onSubmit={onSubmit} noValidate>
        {problem && <Notice>{problem}</Notice>}
        <Field label="Name" name="name" required maxLength={100} placeholder="Invoice import" error={fields.name} />
        {connections && connections.length > 0 && (
          <fieldset style={{ border: 0, margin: 0, padding: 0, display: "grid", gap: 8 }}>
            <legend style={{ fontWeight: 500, fontSize: 14, paddingBottom: 8 }}>Connections this key may use</legend>
            {connections.map((item) => (
              <label key={item.id} style={{ display: "flex", gap: 10, alignItems: "center", minHeight: 32 }}>
                <input type="checkbox" checked={allowed.includes(item.id)} onChange={(event) => setAllowed(event.target.checked ? [...allowed, item.id] : allowed.filter((id) => id !== item.id))} />{item.engine_name}: {item.label}
              </label>
            ))}
            <p style={{ fontSize: 14, color: "var(--p-muted)" }}>With none ticked, the key uses free engines only.</p>
          </fieldset>
        )}
        <Field label="Your password" name="current_password" type="password" autoComplete="current-password" required error={fields.current_password} />
        <div className="row-end"><button className="b" type="button" onClick={onClose}>Cancel</button><Submit busy={busy}>Create key</Submit></div>
      </form>
    </Dialog>
  );
}

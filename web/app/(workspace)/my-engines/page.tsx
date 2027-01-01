"use client";

import { useRouter, useSearchParams } from "next/navigation";
import { useState } from "react";
import { Computers } from "@/components/computers";
import { Dialog } from "@/components/dialog";
import { Field, Notice, Submit, useSend } from "@/components/form";
import { useAccount } from "@/components/workspace-shell";
import { api, messageOf, type Connection, type Engine, type EngineStatus } from "@/lib/api";
import { HANDWRITING, LICENCES } from "@/lib/engine-words";
import { useResource } from "@/lib/use-resource";
import { day } from "@/lib/words";
import styles from "./engines.module.css";

const GROUPS: { group: Engine["group"]; title: string; text: string }[] = [
  { group: "free", title: "Free, on this server", text: "Downloaded from their official source when you enable them. Your pages stay here." },
  { group: "own", title: "On your own computer", text: "Models you run yourself. Foliotext talks only to the address you enter." },
  { group: "paid", title: "With your own account", text: "Your key is sealed when it arrives and is never shown again. The company bills you, not Foliotext." },
];

export default function Engines() {
  const welcome = useSearchParams().has("welcome");
  const openRouterCode = useSearchParams().get("code");
  const { account, refresh: refreshAccount } = useAccount();
  const { data: engines } = useResource<Engine[]>("/engines");
  const { data: mine, refresh } = useResource<EngineStatus[]>("/engines/mine", (list) => (list.some((item) => ["waiting", "installing"].includes(item.status)) ? 1500 : null));
  const { data: connections, refresh: refreshConnections } = useResource<Connection[]>("/connections", (list) => (list.some((item) => item.status === "checking") ? 1500 : null));
  const [enabling, setEnabling] = useState<Engine | null>(null);
  const [connecting, setConnecting] = useState<Engine | null>(null);
  const [managing, setManaging] = useState<Connection | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  async function act(action: () => Promise<unknown>, after: () => void) {
    setProblem(null);
    try {
      await action();
      after();
    } catch (error) {
      setProblem(messageOf(error));
    }
  }
  return (
    <>
      <div className="ws-head"><div><h1>{welcome ? "Choose your first engine" : "Engines"}</h1><p>{welcome ? "RapidOCR is a good start. You can add others at any time." : "Only engines that have read a real page are listed."}</p></div></div>
      {problem && <Notice>{problem}</Notice>}
      <div className={styles.groups}>
        {GROUPS.map(({ group, title, text }) => {
          const list = engines?.filter((engine) => engine.group === group) ?? [];
          return list.length > 0 && (
            <section key={group} className="ws-block">
              <div><h2>{title}</h2><p>{text}</p></div>
              <div className="list">
                {list.map((engine) => {
                  const status = mine?.find((item) => item.id === engine.id);
                  const own = connections?.filter((item) => item.engine_id === engine.id) ?? [];
                  return (
                    <article key={engine.id} className={styles.engine}>
                      <div>
                        <h3>{engine.name}</h3>
                        <p>{engine.summary}</p>
                        <ul>
                          <li>{engine.abilities.languages}</li>
                          <li>Handwriting: {HANDWRITING[engine.abilities.handwriting ?? "unknown"].toLowerCase()}</li>
                          {engine.price && <li>{engine.price}</li>}
                          { }
                          <li><a href={`/engines/${engine.id}`}>See a real run</a></li>
                        </ul>
                        {status?.step && <p className={styles.step} role="status">{status.step}</p>}
                        {status?.problem_message && <p className={styles.bad}>{status.problem_message}</p>}
                      </div>
                      <div className={styles.side}>
                        {engine.needs_connection ? (
                          <button className={`b ${own.length ? "" : "main"}`} type="button" onClick={() => setConnecting(engine)}>{own.length ? "Add another" : "Connect"}</button>
                        ) : status?.status === "ready" ? (
                          <>
                            <span className="chip" data-tone="good">Ready</span>
                            {account.default_engine === engine.id ? (
                              <button className="b quiet" type="button" onClick={() => act(() => api("/account", { method: "PATCH", body: { default_engine: null } }), refreshAccount)}>Default. Clear</button>
                            ) : (
                              <button className="b quiet" type="button" onClick={() => act(() => api("/account", { method: "PATCH", body: { default_engine: engine.id } }), refreshAccount)}>Make default</button>
                            )}
                            <button className="b quiet" type="button" onClick={() => act(() => api(`/engines/${engine.id}/install`, { method: "DELETE" }), refresh)}>Turn off</button>
                          </>
                        ) : ["waiting", "installing"].includes(status?.status ?? "") ? (
                          <span className="chip" data-tone="busy">Installing</span>
                        ) : (
                          <button className="b main" type="button" onClick={() => setEnabling(engine)}>{status?.status === "failed" ? "Try again" : "Enable"}</button>
                        )}
                      </div>
                      {own.map((item) => (
                        <div key={item.id} className={styles.connection}>
                          <strong>{item.label}</strong>
                          <span>{item.last_four && `Key ending in ${item.last_four}`}</span>
                          <span className="chip" data-tone={item.status === "working" ? "good" : item.status === "checking" ? "busy" : "bad"}>{{ working: "Working", checking: "Checking", refused: "Not working", turned_off: "Turned off" }[item.status]}</span>
                          <button className="b quiet" type="button" onClick={() => setManaging(item)}>Manage</button>
                          {item.status_reason && <p className={styles.bad}>{item.status_reason}</p>}
                        </div>
                      ))}
                    </article>
                  );
                })}
                {group === "own" && <Computers onChange={refreshConnections} />}
              </div>
            </section>
          );
        })}
      </div>
      {enabling && (
        <Dialog title={`Enable ${enabling.name}`} onClose={() => setEnabling(null)}>
          <div className={styles.licence}>
            {enabling.licence && <p>{LICENCES[enabling.licence.kind]}. Code: {enabling.licence.code}.{enabling.licence.models ? ` Models: ${enabling.licence.models}.` : ""} <a href={enabling.licence.url} target="_blank" rel="noreferrer">Read the licence</a></p>}
            {enabling.licence?.note && <p>{enabling.licence.note}</p>}
            {enabling.needs.download_mb && <p>It downloads about {enabling.needs.download_mb} MB and uses up to {((enabling.needs.memory_mb ?? 1024) / 1024).toFixed(0)} GB of memory while reading.</p>}
            {enabling.needs.program && <p>It needs: {enabling.needs.program}.</p>}
          </div>
          <div className="row-end">
            <button className="b" type="button" onClick={() => setEnabling(null)}>Cancel</button>
            <button className="b main" type="button" onClick={() => act(() => api(`/engines/${enabling.id}/install`, { body: { licence_version: enabling.agreement } }), () => { setEnabling(null); refresh(); })}>Accept and enable</button>
          </div>
        </Dialog>
      )}
      {connecting && <Connect engine={connecting} onClose={() => setConnecting(null)} onDone={() => { setConnecting(null); refreshConnections(); }} />}
      {openRouterCode && <FinishOpenRouter code={openRouterCode} onDone={refreshConnections} />}
      {managing && <Manage connection={managing} onClose={() => setManaging(null)} onDone={() => { setManaging(null); refreshConnections(); }} />}
    </>
  );
}

const VERIFIER = "foliotext-openrouter";

/** OpenRouter's own sign-in. The secret half stays in this tab, so a stolen code is of no use. */
async function signInAtOpenRouter() {
  const encode = (bytes: Uint8Array) => btoa(String.fromCharCode(...bytes)).replace(/\+/g, "-").replace(/\//g, "_").replace(/=/g, "");
  const verifier = encode(crypto.getRandomValues(new Uint8Array(48)));
  const challenge = encode(new Uint8Array(await crypto.subtle.digest("SHA-256", new TextEncoder().encode(verifier))));
  window.sessionStorage.setItem(VERIFIER, verifier);
  const asked = new URLSearchParams({ callback_url: `${window.location.origin}/my-engines`, code_challenge: challenge, code_challenge_method: "S256" });
  window.location.assign(`https://openrouter.ai/auth?${asked}`);
}

function FinishOpenRouter({ code, onDone }: { code: string; onDone: () => void }) {
  const router = useRouter();
  const close = () => {
    window.sessionStorage.removeItem(VERIFIER);
    router.replace("/my-engines");
  };
  const { form, onSubmit, busy, fields, problem } = useSend(async (values) => {
    await api("/connections/openrouter", { body: { code, verifier: window.sessionStorage.getItem(VERIFIER) ?? "", ...values } });
    close();
    onDone();
  });
  return (
    <Dialog title="Finish connecting OpenRouter" onClose={close}>
      <form ref={form} onSubmit={onSubmit} noValidate>
        {(problem ?? fields.verifier) && <Notice>{problem ?? "This sign-in was started in another tab. Start it again."}</Notice>}
        <p>You signed in at OpenRouter. Enter your Foliotext password to save the connection.</p>
        <Field label="Your Foliotext password" name="current_password" type="password" autoComplete="current-password" required error={fields.current_password} />
        <div className="row-end"><button className="b" type="button" onClick={close}>Cancel</button><Submit busy={busy}>Connect</Submit></div>
      </form>
    </Dialog>
  );
}

function Connect({ engine, onClose, onDone }: { engine: Engine; onClose: () => void; onDone: () => void }) {
  const { form, onSubmit, busy, fields, problem } = useSend(async ({ label, current_password, ...credentials }) => {
    await api("/connections", { body: { engine_id: engine.id, label, current_password, credentials } });
    onDone();
  });
  return (
    <Dialog title={`Connect ${engine.name}`} onClose={onClose}>
      <form ref={form} onSubmit={onSubmit} noValidate autoComplete="off">
        {problem && <Notice>{problem}</Notice>}
        {engine.terms?.note && <p className={styles.note}>{engine.terms.note}</p>}
        {engine.id === "openrouter" && <p><button className="b main" type="button" onClick={signInAtOpenRouter}>Sign in at OpenRouter</button> No key to copy. Or paste a key below.</p>}
        <p className={styles.note}>Pages you send: kept {engine.data.kept.charAt(0).toLowerCase() + engine.data.kept.slice(1)} Training: {engine.data.training}</p>
        <Field label="Name for this connection" name="label" required maxLength={100} defaultValue={engine.name} error={fields.label} />
        {engine.credentials.map((item) =>
          item.choices ? (
            <label key={item.name} className={styles.field}><span>{item.label}</span><select name={item.name}>{item.choices.map((value) => <option key={value}>{value}</option>)}</select></label>
          ) : item.kind === "json" ? (
            <label key={item.name} className={styles.field}><span>{item.label}</span><textarea name={item.name} rows={6} spellCheck={false} placeholder="Paste the whole file" /><small>{item.help}</small></label>
          ) : (
            <Field key={item.name} label={item.label} name={item.name} type={item.secret ? "password" : "text"} autoComplete="off" spellCheck={false} placeholder={item.placeholder ?? undefined} hint={item.help ?? undefined} required={item.required} />
          ),
        )}
        {Object.entries(engine.links).slice(0, 1).map(([title, url]) => <p key={url}><a href={url} target="_blank" rel="noreferrer">{title} at {engine.maker}</a></p>)}
        <Field label="Your Foliotext password" name="current_password" type="password" autoComplete="current-password" required error={fields.current_password} hint="Asked so nobody else can add a connection from your open browser." />
        <div className="row-end"><button className="b" type="button" onClick={onClose}>Cancel</button><Submit busy={busy}>Connect</Submit></div>
      </form>
    </Dialog>
  );
}

function Manage({ connection, onClose, onDone }: { connection: Connection; onClose: () => void; onDone: () => void }) {
  const { form, onSubmit, busy, fields, problem } = useSend(async (values) => {
    await api(`/connections/${connection.id}`, { method: "PATCH", body: { label: values.label, monthly_page_cap: values.cap ? Number(values.cap) : null } });
    onDone();
  });
  const [failed, setFailed] = useState<string | null>(null);
  const act = async (action: () => Promise<unknown>) => {
    try {
      await action();
      onDone();
    } catch (error) {
      setFailed(messageOf(error));
    }
  };
  return (
    <Dialog title={connection.label} onClose={onClose}>
      <form ref={form} onSubmit={onSubmit} noValidate>
        {(problem ?? failed) && <Notice>{problem ?? failed}</Notice>}
        <p className={styles.note}>{connection.engine_name}{connection.checked_at ? `, last checked ${day(connection.checked_at)}` : ""}{connection.models.length ? `, ${connection.models.length} models` : ""}</p>
        <Field label="Name" name="label" required maxLength={100} defaultValue={connection.label} error={fields.label} />
        <Field label="Most pages a month" name="cap" type="number" min={1} defaultValue={connection.monthly_page_cap ?? ""} error={fields.monthly_page_cap} hint="Foliotext stops sending pages when this is reached. Leave empty for no limit." />
        <div className="row-end">
          {!connection.connector_id && (
            <>
              <button className="b danger" type="button" onClick={() => act(() => api(`/connections/${connection.id}`, { method: "DELETE" }))}>Remove</button>
              <button className="b" type="button" onClick={() => act(() => api(`/connections/${connection.id}/check`, { method: "POST" }))}>Check again</button>
            </>
          )}
          <Submit busy={busy}>Save</Submit>
        </div>
        <p className={styles.note}>{connection.connector_id ? "This engine runs on a paired computer. Change what it allows there." : `After removing it here, delete the key at ${connection.engine_name} as well.`}</p>
      </form>
    </Dialog>
  );
}

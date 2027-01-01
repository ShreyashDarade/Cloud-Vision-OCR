"use client";

import { useState } from "react";
import { Dialog } from "@/components/dialog";
import { Field, Notice, Submit, useSend } from "@/components/form";
import { api, messageOf, type Computer, type PairingCode } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { day } from "@/lib/words";
import styles from "./computers.module.css";

/** Computers that read pages with their own models, for a Foliotext that runs somewhere else. */
export function Computers({ onChange }: { onChange: () => void }) {
  const { data, problem, refresh } = useResource<Computer[]>("/connectors", () => 6000);
  const [adding, setAdding] = useState(false);
  const [removing, setRemoving] = useState<Computer | null>(null);
  const [failed, setFailed] = useState<string | null>(null);

  async function remove(computer: Computer) {
    try {
      await api(`/connectors/${computer.id}`, { method: "DELETE" });
      setRemoving(null);
      refresh();
      onChange();
    } catch (error) {
      setFailed(messageOf(error));
    }
  }
  return (
    <div className={styles.computers}>
      <div className={styles.head}>
        <p>Foliotext on another server? Connect this computer, and its models read your pages.</p>
        <button className="b" type="button" onClick={() => setAdding(true)}>Connect a computer</button>
      </div>
      {problem && <Notice>{problem}</Notice>}
      {data?.map((computer) => (
        <div key={computer.id} className={styles.computer}>
          <strong>{computer.name}</strong>
          <span>{computer.online ? "" : computer.last_seen_at ? `Last seen ${day(computer.last_seen_at)}` : "Not started yet"}</span>
          <span className="chip" data-tone={computer.online ? "good" : "busy"}>{computer.online ? "Online" : "Offline"}</span>
          <button className="b quiet" type="button" onClick={() => setRemoving(computer)}>Remove</button>
        </div>
      ))}
      {adding && <Add known={data?.length ?? 0} computers={data ?? []} onClose={() => { setAdding(false); refresh(); onChange(); }} />}
      {removing && (
        <Dialog title={`Remove ${removing.name}`} onClose={() => setRemoving(null)}>
          {failed && <Notice>{failed}</Notice>}
          <p>Its models can no longer read your pages. Documents waiting for it will stop.</p>
          <div className="row-end">
            <button className="b" type="button" onClick={() => setRemoving(null)}>Keep it</button>
            <button className="b danger" type="button" onClick={() => remove(removing)}>Remove</button>
          </div>
        </Dialog>
      )}
    </div>
  );
}

function Add({ known, computers, onClose }: { known: number; computers: Computer[]; onClose: () => void }) {
  const [code, setCode] = useState<PairingCode | null>(null);
  const [before] = useState(known);
  const { form, onSubmit, busy, fields, problem } = useSend(async (values) => {
    setCode(await api<PairingCode>("/connectors/codes", { body: values }));
  });
  const paired = code !== null && computers.length > before ? computers.at(-1) : undefined;
  return (
    <Dialog title="Connect a computer" onClose={onClose}>
      {code === null ? (
        <form ref={form} onSubmit={onSubmit} noValidate>
          {problem && <Notice>{problem}</Notice>}
          <p>You need Ollama, LM Studio or another model server on that computer.</p>
          <Field label="Your Foliotext password" name="current_password" type="password" autoComplete="current-password" required error={fields.current_password} />
          <div className="row-end"><button className="b" type="button" onClick={onClose}>Cancel</button><Submit busy={busy}>Get a code</Submit></div>
        </form>
      ) : (
        <>
          <p>Install Foliotext on that computer, as its README shows. Then type these three commands there. The code works once, for {code.minutes} minutes.</p>
          <pre className={styles.commands}>{`foliotext connect pair ${window.location.origin} ${code.code}\nfoliotext connect allow ollama\nfoliotext connect run`}</pre>
          <p role="status">{paired ? `${paired.name} is connected.` : "Waiting for the computer."}</p>
          <div className="row-end"><button className={`b ${paired ? "main" : ""}`} type="button" onClick={onClose}>{paired ? "Done" : "Close"}</button></div>
        </>
      )}
    </Dialog>
  );
}

"use client";

import { useState } from "react";
import { Dialog } from "@/components/dialog";
import { Field, Notice, Submit, useSend } from "@/components/form";
import { useAccount } from "@/components/workspace-shell";
import { api, messageOf, type Instance, type Invitation, type SignedInSession } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { day } from "@/lib/words";
import styles from "./settings.module.css";

type Member = { id: string; name: string; email: string; role: string };

export default function Settings() {
  const { account } = useAccount();
  const { data: instance } = useResource<Instance>("/instance");
  return (
    <>
      <div className="ws-head"><h1>Settings</h1></div>
      <div className="ws-stack">
        <Profile />
        <Password />
        <Sessions />
        {account.role === "owner" && instance?.mode === "private" && <Members />}
        <DeleteAccount />
      </div>
    </>
  );
}

function useSaved(send: (values: Record<string, string>) => Promise<void>, options?: { clear?: boolean }) {
  const [saved, setSaved] = useState(false);
  const form = useSend(async (values) => {
    setSaved(false);
    await send(values);
    setSaved(true);
  }, options);
  return { ...form, saved };
}

function Profile() {
  return (
    <section className="ws-block">
      <h2>Your account</h2>
      <NameForm />
      <AddressForm />
    </section>
  );
}

function NameForm() {
  const { account, refresh } = useAccount();
  const { form, onSubmit, busy, fields, problem, saved } = useSaved(async ({ name, days }) => {
    await api("/account", { method: "PATCH", body: { name, auto_delete_days: days ? Number(days) : null } });
    refresh();
  });
  return (
    <form ref={form} onSubmit={onSubmit} className={styles.form} noValidate>
      {problem && <Notice>{problem}</Notice>}
      {saved && <Notice tone="good">Saved.</Notice>}
      <Field label="Name" name="name" required maxLength={100} defaultValue={account.name} error={fields.name} />
      <Field label="Delete new documents after, in days" name="days" type="number" min={1} max={3650} defaultValue={account.auto_delete_days ?? ""} error={fields.auto_delete_days} hint="Leave empty to keep them until you delete them. Documents you already have are not affected." />
      <Submit busy={busy}>Save</Submit>
    </form>
  );
}

function AddressForm() {
  const { account } = useAccount();
  const { form, onSubmit, busy, fields, problem, saved } = useSaved(async ({ email, current_password }) => api("/account/email", { body: { email, current_password } }));
  return (
    <form ref={form} onSubmit={onSubmit} className={styles.form} noValidate>
      {problem && <Notice>{problem}</Notice>}
      {saved && <Notice tone="good">Open the link we sent to the new address. Until then, {account.email} stays in use.</Notice>}
      <Field label="New email address" name="email" type="email" autoComplete="email" required error={fields.email} hint={`Now: ${account.email}`} />
      <Field label="Current password" name="current_password" type="password" autoComplete="current-password" required error={fields.current_password} />
      <Submit busy={busy}>Change email address</Submit>
    </form>
  );
}

function Password() {
  const { form, onSubmit, busy, fields, problem, saved } = useSaved(async (values) => {
    await api("/account/password", { body: values });
  }, { clear: true });
  return (
    <section className="ws-block">
      <h2>Password</h2>
      <form ref={form} onSubmit={onSubmit} className={styles.form} noValidate>
        {problem && <Notice>{problem}</Notice>}
        {saved && <Notice tone="good">Your password is changed. Other browsers were signed out.</Notice>}
        <Field label="Current password" name="current_password" type="password" autoComplete="current-password" required error={fields.current_password} />
        <Field label="New password" name="password" type="password" autoComplete="new-password" required error={fields.password} hint="At least 12 characters." />
        <Field label="New password again" name="password_again" type="password" autoComplete="new-password" required error={fields.password_again} />
        <Submit busy={busy}>Change password</Submit>
      </form>
    </section>
  );
}

function Sessions() {
  const { data, refresh } = useResource<SignedInSession[]>("/account/sessions");
  const [problem, setProblem] = useState<string | null>(null);
  async function end(id: string) {
    try {
      await api(`/account/sessions/${id}`, { method: "DELETE" });
      refresh();
    } catch (error) {
      setProblem(messageOf(error));
    }
  }
  async function everywhere() {
    await api("/account/sessions", { method: "DELETE" }).catch(() => undefined);
    window.location.assign("/sign-in");
  }
  return (
    <section className="ws-block">
      <div><h2>Where you are signed in</h2></div>
      {problem && <Notice>{problem}</Notice>}
      <div className="list">
        {data?.map((item) => (
          <div key={item.id} className={styles.row}><div><strong>{item.device}</strong><span>{item.current ? "This browser" : `Last seen ${day(item.last_seen_at)}`}, {item.ip}</span></div>{!item.current && <button className="b quiet" type="button" onClick={() => end(item.id)}>Sign out</button>}</div>
        ))}
      </div>
      <div><button className="b" type="button" onClick={everywhere}>Sign out everywhere</button></div>
    </section>
  );
}

function Members() {
  const { account } = useAccount();
  const { data: members, refresh: refreshMembers } = useResource<Member[]>("/members");
  const { data: invitations, refresh } = useResource<Invitation[]>("/invitations");
  const [link, setLink] = useState<string | null>(null);
  const [removing, setRemoving] = useState<Member | null>(null);
  const { form, onSubmit, busy, fields, problem } = useSend(async ({ email }) => {
    setLink((await api<{ link: string }>("/invitations", { body: { email: email || null } })).link);
    refresh();
  });
  const open = invitations?.filter((item) => !item.used) ?? [];
  return (
    <section className="ws-block">
      <div><h2>People</h2><p>This Foliotext is private. People can join only with a link from you. Nobody can see anyone else&apos;s documents here, not even you.</p></div>
      <div className="list">
        {members?.map((member) => <div key={member.id} className={styles.row}><div><strong>{member.name}</strong><span>{member.email}{member.role === "owner" ? ", owner" : ""}</span></div>{member.id !== account.id && <button className="b quiet" type="button" onClick={() => setRemoving(member)}>Remove</button>}</div>)}
        {open.map((item) => <div key={item.id} className={styles.row}><div><strong>{item.email ?? "Anyone with the link"}</strong><span>Invited, until {day(item.expires_at)}</span></div><button className="b quiet" type="button" onClick={() => api(`/invitations/${item.id}`, { method: "DELETE" }).then(refresh)}>Withdraw</button></div>)}
      </div>
      <form ref={form} onSubmit={onSubmit} className={styles.form} noValidate>
        {problem && <Notice>{problem}</Notice>}
        {link && <Notice tone="good">Send this link yourself. It works once, for 7 days: <span style={{ overflowWrap: "anywhere" }}>{link}</span></Notice>}
        <Field label="Email address to invite" name="email" type="email" error={fields.email} hint="Optional. With an address, only that person can use the link." />
        <Submit busy={busy}>Create invitation link</Submit>
      </form>
      {removing && <RemoveMember member={removing} onClose={() => setRemoving(null)} onDone={() => { setRemoving(null); refreshMembers(); }} />}
    </section>
  );
}

function RemoveMember({ member, onClose, onDone }: { member: Member; onClose: () => void; onDone: () => void }) {
  const { form, onSubmit, fields, problem } = useSend(async (values) => {
    await api(`/members/${member.id}`, { method: "DELETE", body: values });
    onDone();
  });
  return (
    <Dialog title={`Remove ${member.name}?`} onClose={onClose}>
      <form ref={form} onSubmit={onSubmit} noValidate>
        <p>Their account, documents and connections will be deleted. This cannot be undone.</p>
        {problem && <Notice>{problem}</Notice>}
        <Field label="Your password" name="current_password" type="password" autoComplete="current-password" required error={fields.current_password} />
        <div className="row-end"><button className="b" type="button" onClick={onClose}>Cancel</button><button className="b danger" type="submit">Remove and delete everything</button></div>
      </form>
    </Dialog>
  );
}

function DeleteAccount() {
  const [asking, setAsking] = useState(false);
  const { form, onSubmit, fields, problem } = useSend(async (values) => {
    await api("/account", { method: "DELETE", body: values });
    window.location.assign("/");
  });
  return (
    <section className="ws-block">
      <div><h2>Delete your account</h2><p>Removes your documents, their text, your connections and your keys.</p></div>
      <div><button className="b danger" type="button" onClick={() => setAsking(true)}>Delete account</button></div>
      {asking && (
        <Dialog title="Delete your account?" onClose={() => setAsking(false)}>
          <form ref={form} onSubmit={onSubmit} noValidate>
            <p>Everything in it will be removed. This cannot be undone.</p>
            {problem && <Notice>{problem}</Notice>}
            <Field label="Your password" name="current_password" type="password" autoComplete="current-password" required error={fields.current_password} />
            <div className="row-end"><button className="b" type="button" onClick={() => setAsking(false)}>Keep my account</button><button className="b danger" type="submit">Delete everything</button></div>
          </form>
        </Dialog>
      )}
    </section>
  );
}

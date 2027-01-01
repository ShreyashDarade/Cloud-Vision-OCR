"use client";

import { useId, useRef, useState, type FormEvent, type InputHTMLAttributes, type ReactNode } from "react";
import { ApiProblem, messageOf } from "@/lib/api";
import styles from "./form.module.css";

/** Runs a form: one send at a time, errors under their own fields, focus on the first one. */
export function useSend(send: (values: Record<string, string>) => Promise<void>, { clear = false } = {}) {
  const [busy, setBusy] = useState(false);
  const [fields, setFields] = useState<Record<string, string>>({});
  const [problem, setProblem] = useState<string | null>(null);
  const form = useRef<HTMLFormElement>(null);

  async function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (busy) return;
    const values = Object.fromEntries([...new FormData(event.currentTarget)].map(([key, value]) => [key, String(value)]));
    setBusy(true);
    setProblem(null);
    setFields({});
    try {
      await send(values);
      if (clear) form.current?.reset();
    } catch (error) {
      const wrong = error instanceof ApiProblem ? { ...error.fields, ...fieldFor(error) } : {};
      setFields(wrong);
      if (Object.keys(wrong).length === 0) setProblem(messageOf(error));
      requestAnimationFrame(() => form.current?.querySelector<HTMLElement>("[aria-invalid=true]")?.focus());
    } finally {
      setBusy(false);
    }
  }
  return { form, onSubmit, busy, fields, problem };
}

const FIELD_OF: Record<string, string> = {
  passwords_differ: "password_again",
  password_length: "password",
  password_breached: "password",
  password_is_email: "password",
  password_wrong: "current_password",
  setup_code_wrong: "setup_code",
  invitation_other_email: "email",
  email_in_use: "email",
};
const fieldFor = (error: ApiProblem) => {
  const field = FIELD_OF[error.code];
  return field ? { [field]: error.message } : {};
};

export function Field({ label, name, error, hint, ...input }: { label: string; name: string; error?: string; hint?: ReactNode } & InputHTMLAttributes<HTMLInputElement>) {
  const id = useId();
  const [shown, setShown] = useState(false);
  const secret = input.type === "password";
  return (
    <div className={styles.field}>
      <label htmlFor={id}>{label}</label>
      <div className={styles.box}>
        <input
          {...input}
          id={id}
          name={name}
          type={secret && shown ? "text" : (input.type ?? "text")}
          aria-invalid={error ? true : undefined}
          aria-describedby={error || hint ? `${id}-note` : undefined}
        />
        {secret && (
          <button type="button" aria-pressed={shown} onClick={() => setShown(!shown)}>
            {shown ? "Hide" : "Show"}
          </button>
        )}
      </div>
      {(error || hint) && <p id={`${id}-note`} className={error ? styles.error : styles.hint}>{error ?? hint}</p>}
    </div>
  );
}

export function Submit({ busy, children }: { busy: boolean; children: ReactNode }) {
  return (
    <button className={`btn btn--primary ${styles.submit}`} type="submit" aria-disabled={busy || undefined}>
      {busy ? "One moment" : children}
    </button>
  );
}

export function Notice({ tone = "problem", children }: { tone?: "problem" | "good"; children: ReactNode }) {
  return <p className={tone === "good" ? styles.good : styles.problem} role={tone === "good" ? "status" : "alert"}>{children}</p>;
}

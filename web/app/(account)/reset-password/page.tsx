"use client";

import Link from "next/link";
import { useState } from "react";
import { Field, Notice, Submit, useSend } from "@/components/form";
import { api } from "@/lib/api";
import { useLinkToken } from "@/lib/use-link-token";

export default function ResetPassword() {
  const token = useLinkToken();
  const [done, setDone] = useState(false);
  const { form, onSubmit, busy, fields, problem } = useSend(async (values) => {
    await api("/auth/reset-password", { body: { ...values, token } });
    setDone(true);
  });
  if (token === undefined) return null;
  if (done) {
    return <><h1>Your password is changed</h1><p>You are signed out everywhere, and your API keys no longer work.</p><Link className="btn btn--primary" href="/sign-in">Sign in</Link></>;
  }
  if (!token) return <><h1>This link is incomplete</h1><p>Open the whole link from the email, or <Link href="/forgot-password">ask for a new one</Link>.</p></>;
  return (
    <>
      <h1>Choose a new password</h1>
      <form ref={form} onSubmit={onSubmit} noValidate>
        {problem && <Notice>{problem}</Notice>}
        <Field label="New password" name="password" type="password" autoComplete="new-password" required error={fields.password} hint="At least 12 characters. A few unrelated words work well." />
        <Field label="New password again" name="password_again" type="password" autoComplete="new-password" required error={fields.password_again} />
        <Submit busy={busy}>Change password</Submit>
      </form>
    </>
  );
}

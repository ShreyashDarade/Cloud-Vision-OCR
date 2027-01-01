"use client";

import Link from "next/link";
import { useState } from "react";
import { Field, Notice, Submit, useSend } from "@/components/form";
import { api } from "@/lib/api";

export default function ForgotPassword() {
  const [sentTo, setSentTo] = useState<string | null>(null);
  const { form, onSubmit, busy, fields, problem } = useSend(async (values) => {
    await api("/auth/forgot-password", { body: values });
    setSentTo(values.email ?? "");
  });
  if (sentTo) {
    return <><h1>Check your inbox</h1><p>If {sentTo} has an account, a link to choose a new password is on its way. It works once, for 30 minutes.</p><p><Link href="/sign-in">Back to sign in</Link></p></>;
  }
  return (
    <>
      <h1>Reset your password</h1>
      <p>Enter the address you signed up with.</p>
      <form ref={form} onSubmit={onSubmit} noValidate>
        {problem && <Notice>{problem}</Notice>}
        <Field label="Email address" name="email" type="email" autoComplete="username" required error={fields.email} />
        <Submit busy={busy}>Send the link</Submit>
      </form>
      <p><Link href="/sign-in">Back to sign in</Link></p>
    </>
  );
}

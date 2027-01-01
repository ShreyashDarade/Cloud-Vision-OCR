"use client";

import Link from "next/link";
import { useState } from "react";
import { Field, Notice, Submit, useSend } from "@/components/form";
import { api } from "@/lib/api";

export function SignUpForm({ kind, invitation }: { kind: "setup" | "open" | "invited"; invitation?: string }) {
  const [sentTo, setSentTo] = useState<string | null>(null);
  const { form, onSubmit, busy, fields, problem } = useSend(async (values) => {
    const result = await api<{ next: string }>("/auth/sign-up", { body: { ...values, invitation } });
    if (result.next === "signed_in") window.location.assign("/my-engines?welcome");
    else setSentTo(values.email ?? "");
  });
  if (sentTo) {
    return (
      <>
        <h1>Check your inbox</h1>
        <p>If {sentTo} can be used, an email with a link is on its way. Open it within 24 hours to confirm your address.</p>
        <p>Nothing there after a few minutes? Look in the spam folder, then <Link href="/sign-in">sign in</Link> to send it again.</p>
      </>
    );
  }
  return (
    <form ref={form} onSubmit={onSubmit} noValidate>
      {problem && <Notice>{problem}</Notice>}
      {kind === "setup" && (
        <Field label="Setup code" name="setup_code" autoComplete="off" required error={fields.setup_code} hint="Printed in the terminal when Foliotext started." />
      )}
      <Field label="Your name" name="name" autoComplete="name" required maxLength={100} error={fields.name} />
      <Field label="Email address" name="email" type="email" autoComplete="email" required error={fields.email} />
      <Field label="Password" name="password" type="password" autoComplete="new-password" required error={fields.password} hint="At least 12 characters. A few unrelated words work well." />
      <Field label="Password again" name="password_again" type="password" autoComplete="new-password" required error={fields.password_again} />
      <Submit busy={busy}>Create account</Submit>
    </form>
  );
}

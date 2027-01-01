"use client";

import Link from "next/link";
import { Field, Notice, Submit, useSend } from "@/components/form";
import { api } from "@/lib/api";

export function SignInForm({ next }: { next: string }) {
  const { form, onSubmit, busy, fields, problem } = useSend(async (values) => {
    await api("/auth/sign-in", { body: values });
    window.location.assign(next);
  });
  return (
    <form ref={form} onSubmit={onSubmit} noValidate>
      {problem && <Notice>{problem}</Notice>}
      <Field label="Email address" name="email" type="email" autoComplete="username" required error={fields.email} />
      <Field label="Password" name="password" type="password" autoComplete="current-password" required error={fields.password} hint={<Link href="/forgot-password">Forgot your password?</Link>} />
      <Submit busy={busy}>Sign in</Submit>
    </form>
  );
}

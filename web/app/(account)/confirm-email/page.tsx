"use client";

import Link from "next/link";
import { useState } from "react";
import { Notice } from "@/components/form";
import { api, messageOf } from "@/lib/api";
import { useLinkToken } from "@/lib/use-link-token";

export default function ConfirmEmail() {
  const token = useLinkToken();
  const [state, setState] = useState<"ready" | "sending" | "done">("ready");
  const [problem, setProblem] = useState<string | null>(null);

  async function confirm() {
    setState("sending");
    setProblem(null);
    try {
      await api("/auth/confirm-email", { body: { token } });
      setState("done");
    } catch (error) {
      setProblem(messageOf(error));
      setState("ready");
    }
  }
  if (token === undefined) return null;
  if (state === "done") {
    return <><h1>Your address is confirmed</h1><p>You can upload documents now.</p><Link className="btn btn--primary" href="/documents">Go to your documents</Link></>;
  }
  if (!token) return <><h1>This link is incomplete</h1><p>Open the whole link from the email. You can <Link href="/sign-in">sign in</Link> to send a new one.</p></>;
  return (
    <>
      <h1>Confirm your email address</h1>
      <p>Press the button to finish. This step keeps mail scanners from using up your link.</p>
      {problem && <Notice>{problem}</Notice>}
      <button className="btn btn--primary" type="button" onClick={confirm} aria-disabled={state === "sending" || undefined}>
        {state === "sending" ? "One moment" : "Confirm address"}
      </button>
    </>
  );
}

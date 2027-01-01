import type { Metadata } from "next";
import Link from "next/link";
import { connection } from "next/server";
import { ComingSoon } from "@/components/coming-soon";
import { SignUpForm } from "@/components/sign-up-form";

export const metadata: Metadata = { title: "Create an account" };

async function signUpKind(): Promise<"setup" | "open" | "invitation" | null> {
  await connection();
  try {
    const answer = await fetch(`${process.env.FOLIOTEXT_API_ADDRESS ?? "http://127.0.0.1:8000"}/api/v1/instance`, { cache: "no-store" });
    return answer.ok ? (await answer.json()).sign_up : null;
  } catch {
    return null;
  }
}

export default async function SignUp() {
  const kind = await signUpKind();
  if (kind === null) {
    return <><h1>Foliotext is starting</h1><p>The server is not answering yet. Reload this page in a moment.</p></>;
  }
  if (kind === "invitation") {
    return (
      <>
        <h1>You need an invitation</h1>
        <p>This Foliotext is private. Ask the person who runs it to send you an invitation link.</p>
        <p>Already have an account? <Link href="/sign-in">Sign in</Link></p>
      </>
    );
  }
  return (
    <>
      <h1>{kind === "setup" ? "Create the first account" : "Create your account"}</h1>
      <SignUpForm kind={kind} />
      <ComingSoon />
      <p>Already have an account? <Link href="/sign-in">Sign in</Link></p>
    </>
  );
}

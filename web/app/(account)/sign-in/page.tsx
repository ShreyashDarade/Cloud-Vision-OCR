import type { Metadata } from "next";
import Link from "next/link";
import { ComingSoon } from "@/components/coming-soon";
import { SignInForm } from "@/components/sign-in-form";
import { safePath } from "@/lib/api";

export const metadata: Metadata = { title: "Sign in" };

export default async function SignIn({ searchParams }: { searchParams: Promise<{ next?: string }> }) {
  const { next } = await searchParams;
  return (
    <>
      <h1>Sign in</h1>
      <SignInForm next={safePath(next ?? null)} />
      <ComingSoon />
      <p>New here? <Link href="/sign-up">Create an account</Link></p>
    </>
  );
}

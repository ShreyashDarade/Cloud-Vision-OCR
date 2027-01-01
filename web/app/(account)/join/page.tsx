"use client";

import Link from "next/link";
import { SignUpForm } from "@/components/sign-up-form";
import { useLinkToken } from "@/lib/use-link-token";

export default function Join() {
  const token = useLinkToken();
  if (token === undefined) return null;
  if (!token) {
    return <><h1>This invitation link is incomplete</h1><p>Open the whole link you were sent, or ask for a new one. Already joined? <Link href="/sign-in">Sign in</Link></p></>;
  }
  return <><h1>Join this Foliotext</h1><SignUpForm kind="invited" invitation={token} /></>;
}

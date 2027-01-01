import type { Metadata } from "next";
import { headers } from "next/headers";
import { PaddleCheckout } from "@/components/paddle-checkout";
import "@/styles/workspace.css";

export const metadata: Metadata = { title: "Payment", robots: { index: false } };

export default async function Pay() {
  return <PaddleCheckout nonce={(await headers()).get("x-nonce") ?? undefined} />;
}

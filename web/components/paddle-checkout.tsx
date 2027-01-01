"use client";

import Script from "next/script";
import { useState } from "react";
import type { Checkout } from "@/lib/api";

type Paddle = {
  Environment: { set: (name: "sandbox") => void };
  Initialize: (options: { token: string; eventCallback: (event: { name?: string }) => void }) => void;
  Checkout: { open: (options: { transactionId: string; settings: { theme: "dark"; successUrl: string } }) => void };
};

/** The only page that loads Paddle's script. The plan page leaves the transaction in this tab. */
export function PaddleCheckout({ nonce }: { nonce?: string }) {
  const [message, setMessage] = useState("Opening the payment form.");

  function open() {
    const left = window.sessionStorage.getItem("foliotext-checkout");
    const paddle = (window as unknown as { Paddle?: Paddle }).Paddle;
    if (!left || !paddle) {
      setMessage("There is nothing to pay here. Choose a plan first.");
      return;
    }
    const checkout = JSON.parse(left) as Checkout;
    if (checkout.environment === "sandbox") paddle.Environment.set("sandbox");
    paddle.Initialize({
      token: checkout.client_token,
      eventCallback: (event) => {
        if (event.name === "checkout.completed") window.sessionStorage.removeItem("foliotext-checkout");
        if (event.name === "checkout.closed") setMessage("The payment form was closed. Nothing was charged.");
      },
    });
    paddle.Checkout.open({ transactionId: checkout.transaction_id, settings: { theme: "dark", successUrl: `${window.location.origin}/plan?paid` } });
  }
  return (
    <main style={{ minHeight: "100svh", display: "grid", placeContent: "center", gap: 16, padding: 24, textAlign: "center" }}>
      <Script src="https://cdn.paddle.com/paddle/v2/paddle.js" nonce={nonce} onReady={open} onError={() => setMessage("Paddle could not be reached. Nothing was charged.")} />
      <h1>Payment</h1>
      <p role="status">{message}</p>
      <p><a href="/plan">Back to your plan</a></p>
    </main>
  );
}

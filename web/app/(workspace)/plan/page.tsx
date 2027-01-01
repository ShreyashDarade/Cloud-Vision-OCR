"use client";

import { useSearchParams } from "next/navigation";
import { useState } from "react";
import { Dialog } from "@/components/dialog";
import { Notice } from "@/components/form";
import { api, messageOf, type Billing, type Checkout, type Plan } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { day, pages } from "@/lib/words";

const money = (plan: Plan) => {
  const format = new Intl.NumberFormat("en", { style: "currency", currency: plan.currency });
  return format.format(plan.price / 10 ** (format.resolvedOptions().maximumFractionDigits ?? 2));
};
const STILL_PAID = ["active", "trialing", "past_due"];

export default function PlanPage() {
  const paid = useSearchParams().has("paid");
  // After paying, the plan changes when Paddle's message arrives, usually within seconds.
  const { data, problem, refresh } = useResource<Billing>("/billing", (now) => (paid && !now.current ? 2000 : null));
  const [choosing, setChoosing] = useState<Plan | null>(null);
  const [cancelling, setCancelling] = useState(false);
  const [failed, setFailed] = useState<string | null>(null);
  const [done, setDone] = useState<string | null>(null);
  if (problem) return <Notice>{problem}</Notice>;
  if (!data) return null;
  const current = data.current && STILL_PAID.includes(data.current.status) ? data.current : null;
  const mine = data.plans.find((plan) => plan.id === current?.plan);

  async function act(action: () => Promise<unknown>, message: string) {
    setFailed(null);
    try {
      await action();
      setDone(message);
      refresh();
    } catch (error) {
      setFailed(messageOf(error));
    }
    setChoosing(null);
    setCancelling(false);
  }
  async function start(plan: Plan) {
    try {
      const checkout = await api<Checkout>("/billing/checkout", { body: { plan: plan.id } });
      window.sessionStorage.setItem("foliotext-checkout", JSON.stringify(checkout));
      window.location.assign("/pay");
    } catch (error) {
      setFailed(messageOf(error));
    }
  }
  const goesUp = (plan: Plan) => !mine || plan.monthly_pages > mine.monthly_pages;
  return (
    <>
      <div className="ws-head"><div><h1>Plan</h1><p>{mine ? `${mine.name}, ${money(mine)} a month.` : data.free_pages ? `Free, with ${pages(data.free_pages)} a month.` : "Free."}</p></div></div>
      <div className="ws-stack">
        {failed && <Notice>{failed}</Notice>}
        {done && <Notice tone="good">{done}</Notice>}
        {paid && !data.current && <Notice tone="good">Thank you. Your plan starts as soon as Paddle confirms the payment.</Notice>}
        {current?.status === "past_due" && <Notice>Your last payment did not go through. Paddle will try again. Check your payment method.</Notice>}
        {current?.ends && <Notice>Your plan ends {current.period_end ? `on ${day(current.period_end)}` : "soon"}.</Notice>}
        {current?.next_plan && <Notice tone="good">You move to {data.plans.find((plan) => plan.id === current.next_plan)?.name} {current.period_end ? `on ${day(current.period_end)}` : "next month"}.</Notice>}
        <section className="ws-block">
          <div className="list">
            {data.plans.map((plan) => (
              <div key={plan.id} style={{ display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between", gap: "8px 24px", padding: "18px 20px" }}>
                <div><h3 style={{ margin: 0 }}>{plan.name}</h3><p>{pages(plan.monthly_pages)} a month. {plan.summary}</p></div>
                <div style={{ display: "flex", alignItems: "center", gap: 16 }}>
                  <strong>{money(plan)} a month</strong>
                  {plan.id === mine?.id && !current?.next_plan ? <span className="chip" data-tone="good">Yours</span> : <button className={`b ${goesUp(plan) ? "main" : ""}`} type="button" onClick={() => (mine ? setChoosing(plan) : start(plan))}>{plan.id === mine?.id ? "Stay" : "Choose"}</button>}
                </div>
              </div>
            ))}
          </div>
        </section>
        {data.current && (
          <section className="ws-block">
            <h2>Payments</h2>
            <p>Invoices and payment methods are on Paddle, which sells the plan and handles the tax.</p>
            <div className="row-end" style={{ justifyContent: "flex-start" }}>
              <button className="b" type="button" onClick={() => act(async () => window.location.assign((await api<{ address: string }>("/billing/customer-page", { method: "POST" })).address), "Opening Paddle.")}>Invoices and card</button>
              {current && (current.ends
                ? <button className="b main" type="button" onClick={() => act(() => api("/billing/keep", { method: "POST" }), "Your plan goes on.")}>Keep the plan</button>
                : <button className="b danger" type="button" onClick={() => setCancelling(true)}>Cancel the plan</button>)}
            </div>
          </section>
        )}
      </div>
      {choosing && (
        <Dialog title={`Move to ${choosing.name}`} onClose={() => setChoosing(null)}>
          <p>{choosing.id === mine?.id ? "You stay on this plan." : goesUp(choosing) ? "It starts now. Paddle charges only the difference for the rest of this month." : `It starts ${current?.period_end ? `on ${day(current.period_end)}` : "next month"}. Until then you keep what you paid for.`}</p>
          <div className="row-end"><button className="b" type="button" onClick={() => setChoosing(null)}>Back</button><button className="b main" type="button" onClick={() => act(() => api("/billing/plan", { method: "PUT", body: { plan: choosing.id } }), "Your plan was changed.")}>{goesUp(choosing) && choosing.id !== mine?.id ? "Change and pay" : "Change"}</button></div>
        </Dialog>
      )}
      {cancelling && (
        <Dialog title="Cancel the plan" onClose={() => setCancelling(false)}>
          <p>You keep it until {current?.period_end ? day(current.period_end) : "the end of the month"}. Your documents stay.</p>
          <div className="row-end"><button className="b" type="button" onClick={() => setCancelling(false)}>Keep it</button><button className="b danger" type="button" onClick={() => act(() => api("/billing/cancel", { method: "POST" }), "Your plan was cancelled.")}>Cancel the plan</button></div>
        </Dialog>
      )}
    </>
  );
}

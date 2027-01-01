"use client";

import { Notice } from "@/components/form";
import type { Engine, Usage } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { pages, size } from "@/lib/words";

export default function UsagePage() {
  const { data, problem } = useResource<Usage>("/usage");
  const { data: engines } = useResource<Engine[]>("/engines");
  const name = (id: string) => engines?.find((engine) => engine.id === id)?.name ?? id;
  if (problem) return <Notice>{problem}</Notice>;
  if (!data) return null;
  const month = new Intl.DateTimeFormat("en-GB", { month: "long", year: "numeric" }).format(new Date(data.since));
  const rows = Object.entries(data.by_engine).sort((a, b) => b[1] - a[1]);
  const most = rows[0]?.[1] ?? 1;
  return (
    <>
      <div className="ws-head"><div><h1>Usage</h1><p>{month}. A page counts when an engine reads it. Digital pages, blank pages and failed pages do not count.</p></div></div>
      <div className="ws-stack">
        <section className="ws-block">
          <h2>{pages(data.pages)} read{data.limit ? ` of ${data.limit}` : ""}</h2>
          {data.limit ? <div className="bar"><i style={{ width: `${Math.min(data.pages / data.limit, 1) * 100}%` }} /></div> : null}
          {rows.length > 0 ? (
            <div className="list">
              {rows.map(([id, count]) => (
                <div key={id} style={{ display: "grid", gridTemplateColumns: "180px 1fr 90px", alignItems: "center", gap: 16, padding: "14px 18px" }}>
                  <span>{name(id)}</span><div className="bar"><i style={{ width: `${(count / most) * 100}%` }} /></div><span style={{ textAlign: "right" }}>{pages(count)}</span>
                </div>
              ))}
            </div>
          ) : <p>No engine has read a page this month.</p>}
        </section>
        <section className="ws-block"><h2>Storage</h2><p>Your documents take up {size(data.stored_bytes)}.</p></section>
      </div>
    </>
  );
}

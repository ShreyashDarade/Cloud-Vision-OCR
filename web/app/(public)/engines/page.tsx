import type { Metadata } from "next";
import { ProsePage } from "@/components/prose-page";
import { FAMILIES, HANDWRITING, RUNS_ON } from "@/lib/engine-words";
import { getEngines } from "@/lib/server";

export const metadata: Metadata = { title: "OCR engines", description: "The OCR engines Foliotext offers, each with the record of a real run." };

export default async function Engines() {
  const engines = await getEngines();
  return (
    <ProsePage title="OCR engines" lead="An engine is listed here only after it has read a real page. Open one to see the page, the request and what came back.">
      {engines.length === 0 && <p>The list cannot be loaded right now. Reload this page in a moment.</p>}
      {engines.map((engine) => (
        <section key={engine.id}>
          <h2><a href={`/engines/${engine.id}`}>{engine.name}</a></h2>
          <div>
            <p>{engine.summary}</p>
            <table>
              <tbody>
                <tr><th scope="row">Type</th><td>{FAMILIES[engine.family]}</td></tr>
                <tr><th scope="row">Runs</th><td>{RUNS_ON[engine.runs_on]}</td></tr>
                <tr><th scope="row">Languages</th><td>{engine.abilities.languages}</td></tr>
                <tr><th scope="row">Handwriting</th><td>{HANDWRITING[engine.abilities.handwriting ?? "unknown"]}</td></tr>
              </tbody>
            </table>
          </div>
        </section>
      ))}
    </ProsePage>
  );
}

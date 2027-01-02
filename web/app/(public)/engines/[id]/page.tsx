import type { Metadata } from "next";
import { notFound } from "next/navigation";
import { ProsePage } from "@/components/prose-page";
import { FAMILIES, HANDWRITING, LICENCES, POSITIONS, RUNS } from "@/lib/engine-words";
import { getEngine } from "@/lib/server";

type Props = { params: Promise<{ id: string }> };

export async function generateMetadata({ params }: Props): Promise<Metadata> {
  const found = await getEngine((await params).id);
  return found ? { title: `${found.engine.name}: OCR result on a real page`, description: found.engine.summary } : {};
}

export default async function EnginePage({ params }: Props) {
  const found = await getEngine((await params).id);
  if (!found) notFound();
  const { engine, evidence } = found;
  return (
    <ProsePage title={engine.name} lead={engine.summary}>
      <section>
        <h2>At a glance</h2>
        <div>
          <table>
            <tbody>
              <tr><th scope="row">Made by</th><td>{engine.maker}</td></tr>
              <tr><th scope="row">Type</th><td>{FAMILIES[engine.family]}</td></tr>
              <tr><th scope="row">Runs</th><td>{RUNS[engine.group]}</td></tr>
              <tr><th scope="row">Languages</th><td>{engine.abilities.languages}</td></tr>
              <tr><th scope="row">Gives positions for</th><td>{POSITIONS[engine.abilities.positions]}</td></tr>
              <tr><th scope="row">Gives confidence</th><td>{engine.abilities.confidence ? "Yes" : "No"}</td></tr>
              <tr><th scope="row">Finds tables</th><td>{engine.abilities.tables ? "Yes" : "No"}</td></tr>
              <tr><th scope="row">Handwriting</th><td>{HANDWRITING[engine.abilities.handwriting ?? "unknown"]}</td></tr>
              {engine.needs?.download_mb ? <tr><th scope="row">Download</th><td>About {engine.needs.download_mb} MB</td></tr> : null}
              {engine.needs?.program ? <tr><th scope="row">Needs</th><td>{engine.needs.program}</td></tr> : null}
            </tbody>
          </table>
        </div>
      </section>
      <section>
        <h2>The recorded run</h2>
        <div>
          <p>Version {evidence.engine_version} read this page in {evidence.seconds} seconds on {evidence.ran_on}. Page: {evidence.sample_source}.</p>
          <p>Sent:</p><pre>{JSON.stringify(evidence.request, null, 2)}</pre>
          <p>Received, first line:</p><pre>{JSON.stringify(evidence.response, null, 2)}</pre>
          <p>Text it found, mistakes included:</p><pre>{evidence.text_start}</pre>
        </div>
      </section>
      <section>
        <h2>Your pages</h2>
        <div>
          <p>{engine.group === "free" ? "Read on this server. They go nowhere else." : engine.group === "own" ? "Sent to the model server whose address you enter." : `Sent to ${engine.maker}, with your own account.`}</p>
          <p>Kept: {engine.data.kept}</p>
          <p>Used for training: {engine.data.training}</p>
        </div>
      </section>
      {engine.limits && engine.limits.length > 0 && (
        <section><h2>Limits</h2><div><ul>{engine.limits.map((limit) => <li key={limit}>{limit}</li>)}</ul></div></section>
      )}
      <section>
        <h2>{engine.licence ? "Licence" : "Terms"}</h2>
        <div>
          {engine.licence && <p>{LICENCES[engine.licence.kind]}. Code: {engine.licence.code}.{engine.licence.models ? ` Models: ${engine.licence.models}.` : ""} <a href={engine.licence.url}>Read the licence</a></p>}
          {engine.licence?.note && <p>{engine.licence.note}</p>}
          {engine.terms && <p><a href={engine.terms.url}>Read {engine.maker}&apos;s terms</a>{engine.price ? `. Price: ${engine.price}.` : ""}</p>}
          {engine.terms?.note && <p>{engine.terms.note}</p>}
          <ul>{Object.entries(engine.links).map(([title, url]) => <li key={url}><a href={url}>{title}</a></li>)}</ul>
        </div>
      </section>
    </ProsePage>
  );
}

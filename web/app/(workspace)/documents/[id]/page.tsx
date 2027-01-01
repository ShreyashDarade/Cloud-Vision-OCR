"use client";

import Link from "next/link";
import { useParams, useRouter, useSearchParams } from "next/navigation";
import { useEffect, useMemo, useRef, useState } from "react";
import { Dialog } from "@/components/dialog";
import { Notice } from "@/components/form";
import { AUTOMATIC, RunOptions, type Choice } from "@/components/run-options";
import { api, messageOf, type DocumentDetail, type PageResult } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { day, FLAGS, isOpen, KINDS, pages, SOURCES, state } from "@/lib/words";
import styles from "./viewer.module.css";

const FORMATS = [["txt", "Plain text"], ["md", "Markdown"], ["json", "JSON with positions"], ["hocr", "hOCR"], ["pdf", "Searchable PDF"]] as const;
const CORRECTIONS: Record<string, string> = { turned: "Turned", flattened: "Flattened", straightened: "Straightened", evened_light: "Light evened out" };

export default function Viewer() {
  const { id } = useParams<{ id: string }>();
  const router = useRouter();
  const given = useSearchParams();
  const [chosenRun, setRun] = useState(given.get("run"));
  const [number, setNumber] = useState(Number(given.get("page")) || 1);
  const [find, setFind] = useState(given.get("find") ?? "");
  const [on, setOn] = useState<number | null>(null);
  const [again, setAgain] = useState<Choice | null>(null);
  const [against, setAgainst] = useState("");
  const [problem, setProblem] = useState<string | null>(null);
  const lines = useRef<HTMLOListElement>(null);

  const { data: document, problem: broken, refresh } = useResource<DocumentDetail>(`/documents/${id}`, (found) =>
    ["fetching", "waiting", "inspecting"].includes(found.status) ? 1500 : found.runs.some(isOpen) ? ((found.page_count ?? 1) > 30 ? 5000 : 1500) : null);
  const run = document?.runs.find((item) => item.id === chosenRun) ?? document?.runs[0];
  const page = document?.pages.find((item) => item.number === number);
  const done = run ? run.pages_done : 0;
  const { data: result } = useResource<PageResult>(run && page && done ? `/runs/${run.id}/pages/${number}?read=${number <= done || !isOpen(run)}` : null);
  const { data: difference } = useResource<{ only_first: number; only_second: number; numbers_only_first: string[]; numbers_only_second: string[] }>(
    run && against && against !== run.id ? `/runs/${run.id}/pages/${number}/compare?with=${against}` : null);

  const wanted = find.trim().toLowerCase();
  const hits = useMemo(() => (wanted && result ? result.lines!.flatMap((line, index) => (line.text.toLowerCase().includes(wanted) ? [index] : [])) : []), [wanted, result]);
  const count = document?.page_count ?? 0;
  const last = Math.max(count, 1);

  useEffect(() => {
    const move = (event: KeyboardEvent) => {
      if ((event.target as HTMLElement).closest("input, select, textarea, dialog")) return;
      if (event.key === "ArrowRight" || event.key === "PageDown") setNumber((now) => Math.min(now + 1, last));
      if (event.key === "ArrowLeft" || event.key === "PageUp") setNumber((now) => Math.max(now - 1, 1));
    };
    window.addEventListener("keydown", move);
    return () => window.removeEventListener("keydown", move);
  }, [last]);

  async function act(action: () => Promise<unknown>) {
    setProblem(null);
    try {
      await action();
      refresh();
    } catch (error) {
      setProblem(messageOf(error));
    }
  }
  const readAgain = () => act(async () => {
    const made = await api<{ id: string }>(`/documents/${id}/runs`, { body: again });
    setRun(made.id);
    setAgain(null);
  });

  if (broken) return <div className="empty"><h1>This document cannot be opened</h1><p>{broken}</p><Link className="b" href="/documents">Back to documents</Link></div>;
  if (!document) return null;
  const now = state(document, run);
  const finished = run && ["ready", "partly_ready"].includes(run.status);
  const others = document.runs.filter((item) => item.id !== run?.id && ["ready", "partly_ready"].includes(item.status));
  return (
    <div className={styles.viewer}>
      <header className={styles.head}>
        <Link href="/documents" className="b quiet">Back</Link>
        <div><h1>{document.file_name}</h1><p>{[count ? pages(count) : null, run && `${run.engine_name}${run.engine_version ? ` ${run.engine_version}` : ""}`, day(run?.created_at ?? document.created_at)].filter(Boolean).join(", ")}</p></div>
        <span className="chip" data-tone={now.tone}>{now.text}</span>
        <div className={styles.actions}>
          {run && isOpen(run) && <button className="b" type="button" onClick={() => act(() => api(`/runs/${run.id}/cancel`, { method: "POST" }))}>Stop</button>}
          {document.status === "ready" && <button className="b" type="button" onClick={() => setAgain(AUTOMATIC)}>Read again</button>}
          {finished && (
            <details className={styles.menu}>
              <summary className="b main">Export</summary>
              <div>{FORMATS.map(([format, name]) => <a key={format} href={`/api/v1/runs/${run.id}/export?format=${format}`} download>{name}</a>)}<a href={`/api/v1/documents/${document.id}/original`} download>Original file</a></div>
            </details>
          )}
        </div>
      </header>
      {problem && <Notice>{problem}</Notice>}
      {(document.problem_message ?? run?.problem_message) && <Notice>{document.problem_message ?? run?.problem_message}</Notice>}
      {document.runs.length > 1 && (
        <div className={styles.runs} role="group" aria-label="Readings">
          {document.runs.map((item) => <button key={item.id} type="button" aria-pressed={item.id === run?.id} onClick={() => setRun(item.id)}>{item.engine_name}<small>{state(document, item).text}</small></button>)}
        </div>
      )}
      {page && (
        <div className={styles.body}>
          <nav className={styles.strip} aria-label="Pages">
            {document.pages.map((item) => (
              <button key={item.number} type="button" aria-current={item.number === number ? "page" : undefined} onClick={() => setNumber(item.number)}>
                {/* eslint-disable-next-line @next/next/no-img-element -- private pictures come straight from the API */}
                <img src={`/api/v1/documents/${document.id}/pages/${item.number}/image`} alt="" loading="lazy" style={{ aspectRatio: `${item.width_pt} / ${item.height_pt}` }} />
                <span>{item.number}</span><small>{KINDS[item.kind]}</small>
              </button>
            ))}
          </nav>
          <section className={styles.picture} aria-label={`Picture of page ${number}`}>
            <div>
              {/* eslint-disable-next-line @next/next/no-img-element -- as above */}
              <img src={result && run ? `/api/v1/runs/${run.id}/pages/${number}/image` : `/api/v1/documents/${document.id}/pages/${number}/image`} alt={`Page ${number}`} />
              {result?.lines?.map((line, index) => line.box && (
                <i key={index} data-on={index === on || undefined} data-found={hits.includes(index) || undefined}
                  onPointerEnter={() => { setOn(index); lines.current?.children[index]?.scrollIntoView({ block: "nearest" }); }} onPointerLeave={() => setOn(null)}
                  style={{ left: `${line.box.x0 * 100}%`, top: `${line.box.y0 * 100}%`, width: `${(line.box.x1 - line.box.x0) * 100}%`, height: `${(line.box.y1 - line.box.y0) * 100}%` }} />
              ))}
            </div>
          </section>
          <section className={styles.text} aria-label={`Text of page ${number}`}>
            <div className={styles.tools}>
              <label><span className="sr">Search this page</span><input type="search" placeholder="Search this page" value={find} onChange={(event) => setFind(event.target.value)} /></label>
              {wanted && result && <span>{hits.length} found</span>}
              {result?.text && <button className="b" type="button" onClick={() => act(() => navigator.clipboard.writeText(result.text))}>Copy text</button>}
            </div>
            {!result ? (
              <p className={styles.wait}>{document.status === "failed" || run?.status === "failed" ? "This page was not read." : "Waiting for this page."}</p>
            ) : result.problem_message ? (
              <Notice>{result.problem_message}</Notice>
            ) : result.lines?.length ? (
              <ol ref={lines}>
                {result.lines.map((line, index) => (
                  <li key={index} data-on={index === on || undefined} data-sure={line.confidence !== null && line.confidence !== undefined && line.confidence < 0.6 ? "no" : undefined} onPointerEnter={() => setOn(index)} onPointerLeave={() => setOn(null)}><Found text={line.text} find={wanted} /></li>
                ))}
              </ol>
            ) : (
              <p className={styles.plain}>{result.text ? <Found text={result.text} find={wanted} /> : "No text was found on this page."}</p>
            )}
            {result?.tables?.map((table, place) => (
              <table key={place}><caption>Table {place + 1}</caption><tbody>{table.rows.map((row, y) => <tr key={y}>{row.map((cell, x) => <td key={x}>{cell}</td>)}</tr>)}</tbody></table>
            ))}
          </section>
          <aside className={styles.facts} aria-label="About this page">
            <dl>
              <div><dt>Page type</dt><dd>{KINDS[page.kind]}</dd><dd className={styles.why}>{page.reason}</dd></div>
              {result && <div><dt>Text from</dt><dd>{SOURCES[result.source]}</dd></div>}
              {result && result.source !== "blank" && <div><dt>Confidence</dt><dd>{result.confidence === null ? "Not reported" : `${Math.round(result.confidence * 100)}%`}</dd></div>}
              {result?.dpi && <div><dt>Resolution</dt><dd>{result.dpi} DPI</dd><dd className={styles.why}>{String(result.corrections.find((item) => item.name === "resolution")?.reason ?? "")}</dd></div>}
              {result?.corrections.filter((item) => CORRECTIONS[String(item.name)]).map((item) => <div key={String(item.name)}><dt>{CORRECTIONS[String(item.name)]}</dt><dd>{item.degrees ? `${item.degrees}°` : "Yes"}</dd></div>)}
              {result && result.milliseconds > 0 && <div><dt>Time</dt><dd>{(result.milliseconds / 1000).toFixed(1)} s</dd></div>}
            </dl>
            {result?.flags.map((flag) => FLAGS[flag] && <p key={flag} className={styles.flag} data-tone={FLAGS[flag].tone}>{FLAGS[flag].text}</p>)}
            {others.length > 0 && finished && (
              <label className={styles.compare}><span>Compare with</span>
                <select value={against} onChange={(event) => setAgainst(event.target.value)}><option value="">Choose a reading</option>{others.map((item) => <option key={item.id} value={item.id}>{item.engine_name}, {day(item.created_at)}</option>)}</select>
              </label>
            )}
            {difference && (
              <div className={styles.flag}>
                <p>{Math.round(difference.only_first * 100)}% of the words here are not in the other reading. {Math.round(difference.only_second * 100)}% of its words are not here.</p>
                {(difference.numbers_only_first.length > 0 || difference.numbers_only_second.length > 0) && <p>Numbers that differ: {[...difference.numbers_only_first, ...difference.numbers_only_second].slice(0, 20).join(", ")}</p>}
              </div>
            )}
          </aside>
        </div>
      )}
      {again && (
        <Dialog title="Read this document again" onClose={() => setAgain(null)}>
          <form onSubmit={(event) => { event.preventDefault(); void readAgain(); }}>
            <RunOptions value={again} onChange={setAgain} />
            <div className="row-end"><button className="b" type="button" onClick={() => setAgain(null)}>Cancel</button><button className="b main" type="submit">Read again</button></div>
          </form>
        </Dialog>
      )}
      {document.status === "failed" && <div className="row-end"><button className="b danger" type="button" onClick={() => act(async () => { await api(`/documents/${document.id}`, { method: "DELETE" }); router.push("/documents"); })}>Delete document</button></div>}
    </div>
  );
}

function Found({ text, find }: { text: string; find: string }) {
  if (!find) return <>{text}</>;
  const parts = [];
  let from = 0;
  for (let at = text.toLowerCase().indexOf(find); at >= 0; at = text.toLowerCase().indexOf(find, from)) {
    parts.push(text.slice(from, at), <mark key={at}>{text.slice(at, at + find.length)}</mark>);
    from = at + find.length;
  }
  return <>{parts}{text.slice(from)}</>;
}

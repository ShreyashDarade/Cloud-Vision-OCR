"use client";

import Link from "next/link";
import { useCallback, useEffect, useRef, useState, type DragEvent, type FormEvent } from "react";
import { Dialog } from "@/components/dialog";
import { Notice } from "@/components/form";
import { AUTOMATIC, RunOptions, type Choice } from "@/components/run-options";
import { api, messageOf, type DocumentList, type DocumentView, type EngineStatus, type Instance, type SearchHit } from "@/lib/api";
import { useResource } from "@/lib/use-resource";
import { day, isOpen, pages, size, state } from "@/lib/words";
import styles from "./documents.module.css";

const busy = (list: DocumentList) => list.documents.some((item) => ["fetching", "waiting", "inspecting"].includes(item.status) || (item.status === "ready" && isOpen(item.latest_run)));

export default function Documents() {
  const [query, setQuery] = useState("");
  const [asked, setAsked] = useState("");
  const [older, setOlder] = useState<DocumentView[]>([]);
  const [next, setNext] = useState<string | null | undefined>();
  const [dragging, setDragging] = useState(false);
  const [adding, setAdding] = useState<File[] | null>(null);
  const [removing, setRemoving] = useState<DocumentView | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const { data, problem: broken, loading, refresh } = useResource<DocumentList>("/documents?limit=30", (list) => (busy(list) ? 2000 : null));
  const { data: hits } = useResource<SearchHit[]>(asked ? `/search?query=${encodeURIComponent(asked)}` : null);
  const { data: engines } = useResource<EngineStatus[]>("/engines/mine");
  const noEngine = engines && !engines.some((engine) => engine.status === "ready");
  const more = next === undefined ? data?.next : next;
  const shown = [...(data?.documents ?? []), ...older.filter((item) => !data?.documents.some((other) => other.id === item.id))];

  useEffect(() => {
    const wait = setTimeout(() => setAsked(query.trim()), 300);
    return () => clearTimeout(wait);
  }, [query]);

  async function loadMore() {
    try {
      const list = await api<DocumentList>(`/documents?limit=30&before=${more}`);
      setOlder((before) => [...before, ...list.documents]);
      setNext(list.next);
    } catch (error) {
      setProblem(messageOf(error));
    }
  }
  async function remove() {
    if (!removing) return;
    try {
      await api(`/documents/${removing.id}`, { method: "DELETE" });
      setOlder((before) => before.filter((item) => item.id !== removing.id));
      refresh();
    } catch (error) {
      setProblem(messageOf(error));
    }
    setRemoving(null);
  }
  function drop(event: DragEvent) {
    event.preventDefault();
    setDragging(false);
    const files = [...event.dataTransfer.files];
    if (files.length) setAdding(files);
  }
  return (
    <div onDragOver={(event) => { event.preventDefault(); setDragging(true); }} onDragLeave={(event) => event.currentTarget === event.target && setDragging(false)} onDrop={drop} className={styles.area} data-dragging={dragging || undefined}>
      <div className="ws-head">
        <h1>Documents</h1>
        <button className="b main" type="button" onClick={() => setAdding([])}>Add documents</button>
      </div>
      {(problem ?? broken) && <Notice>{problem ?? broken}</Notice>}
      {noEngine && (
        <div className="empty" style={{ marginBottom: 20 }}>
          <h2>Enable an engine to read scans and photos</h2>
          <p>Digital PDFs work already. RapidOCR is free and a good first choice for everything else.</p>
          <Link className="b main" href="/my-engines">Choose an engine</Link>
        </div>
      )}
      {(shown.length > 0 || query) && (
        <label className={styles.search}><span className="sr">Search the text of every document</span><input type="search" value={query} placeholder="Search the text of every document" onChange={(event) => setQuery(event.target.value)} /></label>
      )}
      {asked ? (
        <div className="list">
          {hits?.map((hit) => (
            <Link key={`${hit.run_id}${hit.page}`} className={styles.hit} href={`/documents/${hit.document_id}?page=${hit.page}&run=${hit.run_id}&find=${encodeURIComponent(asked)}`}>
              <strong>{hit.file_name}</strong><span>Page {hit.page}</span><p><Excerpt text={hit.excerpt} /></p>
            </Link>
          ))}
          {hits?.length === 0 && <p className={styles.none}>No page contains all of these words.</p>}
        </div>
      ) : shown.length > 0 ? (
        <>
          <div className="list">{shown.map((item) => <Row key={item.id} item={item} onRemove={() => setRemoving(item)} />)}</div>
          {more && <p className={styles.more}><button className="b" type="button" onClick={loadMore}>Show older documents</button></p>}
        </>
      ) : (
        !loading && !broken && (
          <div className="empty">
            <h2>No documents yet</h2>
            <p>Drop files anywhere on this page, or add them with the button. PDF, PNG, JPEG, TIFF, BMP, GIF and WEBP all work.</p>
            <button className="b" type="button" onClick={() => setAdding([])}>Add documents</button>
          </div>
        )
      )}
      {adding && <AddDocuments first={adding} onClose={() => setAdding(null)} onDone={() => { setAdding(null); refresh(); }} />}
      {removing && (
        <Dialog title="Delete this document?" onClose={() => setRemoving(null)}>
          <p style={{ margin: "12px 0 22px" }}>{removing.file_name}, its page images and all its text will be removed. This cannot be undone.</p>
          <div className="row-end"><button className="b" type="button" onClick={() => setRemoving(null)}>Keep it</button><button className="b danger" type="button" onClick={remove}>Delete document</button></div>
        </Dialog>
      )}
    </div>
  );
}

function Row({ item, onRemove }: { item: DocumentView; onRemove: () => void }) {
  const now = state(item);
  const why = item.problem_message ?? item.latest_run?.problem_message;
  return (
    <div className={styles.row}>
      <Link href={`/documents/${item.id}`}>
        <strong>{item.file_name}</strong>
        <span>{[item.page_count && pages(item.page_count), size(item.size_bytes), day(item.created_at), now.tone === "good" && item.latest_run?.engine_name].filter(Boolean).join(", ")}</span>
        {why && now.tone !== "good" && <em>{why}</em>}
        {now.share !== undefined && <div className="bar"><i style={{ width: `${now.share * 100}%` }} /></div>}
      </Link>
      <span className="chip" data-tone={now.tone}>{now.text}</span>
      <button className="b quiet" type="button" onClick={onRemove} aria-label={`Delete ${item.file_name}`}>Delete</button>
    </div>
  );
}

/** Matches arrive between two control characters, so no HTML is ever needed. */
function Excerpt({ text }: { text: string }) {
  return <>{text.split("\u0002").map((part, index) => {
    const [found, rest] = part.split("\u0003");
    return index === 0 ? part : <span key={index}><mark>{found}</mark>{rest}</span>;
  })}</>;
}

function AddDocuments({ first, onClose, onDone }: { first: File[]; onClose: () => void; onDone: () => void }) {
  const [files, setFiles] = useState(first);
  const [link, setLink] = useState("");
  const [choice, setChoice] = useState<Choice>(AUTOMATIC);
  const [sending, setSending] = useState(false);
  const [problem, setProblem] = useState<string | null>(null);
  const { data: instance } = useResource<Instance>("/instance");
  const picker = useRef<HTMLInputElement>(null);
  const key = useRef(crypto.randomUUID());
  const add = useCallback((list: FileList | null) => {
    // Copied at once: clearing the picker afterwards empties its own list.
    const more = [...(list ?? [])];
    setFiles((before) => [...before, ...more]);
  }, []);
  const tooLarge = files.filter((file) => instance && file.size > instance.max_file_mb * 1024 * 1024);

  async function send(event: FormEvent) {
    event.preventDefault();
    if (sending) return;
    if (!files.length && !link.trim()) return setProblem("Choose files or paste a link.");
    setSending(true);
    setProblem(null);
    try {
      if (files.length) {
        const form = new FormData();
        files.forEach((file) => form.append("files", file));
        form.append("run", JSON.stringify(choice));
        await api("/documents", { body: form, key: key.current });
      }
      if (link.trim()) await api("/documents/from-link", { body: { link: link.trim(), run: choice } });
      onDone();
    } catch (error) {
      setProblem(messageOf(error));
      setSending(false);
    }
  }
  return (
    <Dialog title="Add documents" onClose={onClose}>
      <form onSubmit={send}>
        {problem && <Notice>{problem}</Notice>}
        <button className={styles.drop} type="button" onClick={() => picker.current?.click()}>
          <b>{files.length ? `${files.length} ${files.length === 1 ? "file" : "files"} chosen. Add more` : "Choose files"}</b>
          <span>{instance ? `Up to ${instance.max_file_mb} MB and ${instance.max_pages_per_file} pages each` : "PDF and images"}</span>
        </button>
        <input ref={picker} type="file" multiple hidden accept=".pdf,.png,.jpg,.jpeg,.tif,.tiff,.bmp,.gif,.webp" onChange={(event) => { add(event.target.files); event.target.value = ""; }} />
        {files.length > 0 && (
          <ul className={styles.files}>
            {files.map((file, index) => (
              <li key={`${file.name}${index}`} data-bad={tooLarge.includes(file) || undefined}>
                <span>{file.name}</span><small>{tooLarge.includes(file) ? "Too large" : size(file.size)}</small>
                <button className="b quiet" type="button" aria-label={`Remove ${file.name}`} onClick={() => setFiles(files.filter((_, place) => place !== index))}>Remove</button>
              </li>
            ))}
          </ul>
        )}
        <label className={styles.link}><span>Or paste a link to a file</span><input type="url" inputMode="url" value={link} placeholder="https://" onChange={(event) => setLink(event.target.value)} /></label>
        <RunOptions value={choice} onChange={setChoice} />
        <div className="row-end"><button className="b" type="button" onClick={onClose}>Cancel</button><button className="b main" type="submit" aria-disabled={sending || tooLarge.length > 0 || undefined}>{sending ? "Uploading" : "Read documents"}</button></div>
      </form>
    </Dialog>
  );
}

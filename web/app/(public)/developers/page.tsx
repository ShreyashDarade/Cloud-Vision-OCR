import type { Metadata } from "next";
import { ProsePage } from "@/components/prose-page";

export const metadata: Metadata = { title: "API reference", description: "Upload documents and get their text from your own programs." };

const BASE = process.env.FOLIOTEXT_PUBLIC_URL ?? "http://localhost:3000";

export default function Developers() {
  return (
    <ProsePage title="API reference" lead="Upload a document, wait for it, and fetch its text. Everything the website does with documents, a program can do too.">
      <section><h2>Your key</h2><div>
        <p>Create a key under API keys after signing in. It is shown once. Send it with every request:</p>
        <pre>Authorization: Bearer ft_...</pre>
        <p>A key uses free engines only, unless you allow it a paid connection when you create it. It cannot change your account.</p>
      </div></section>
      <section><h2>Read a document</h2><div>
        <p>1. Upload it. Leave out <code>run</code> to let Foliotext choose among the engines you enabled.</p>
        <pre>{`curl ${BASE}/api/v1/documents \\
  -H "Authorization: Bearer $FOLIOTEXT_KEY" \\
  -H "Idempotency-Key: invoice-2041" \\
  -F "files=@invoice.pdf" \\
  -F 'run={"engine":"rapidocr","options":{"languages":["en"]}}'`}</pre>
        <p>2. Ask for the reading named in <code>latest_run.id</code> until its status is <code>ready</code>, <code>partly_ready</code> or <code>failed</code>.</p>
        <pre>{`curl ${BASE}/api/v1/runs/$RUN_ID -H "Authorization: Bearer $FOLIOTEXT_KEY"`}</pre>
        <p>3. Fetch the result as <code>txt</code>, <code>md</code>, <code>json</code>, <code>hocr</code> or <code>pdf</code>.</p>
        <pre>{`curl "${BASE}/api/v1/runs/$RUN_ID/export?format=json" -H "Authorization: Bearer $FOLIOTEXT_KEY"`}</pre>
      </div></section>
      <section><h2>Errors</h2><div>
        <p>Every error has the same shape. Act on <code>code</code>, show <code>message</code>, and quote <code>request_id</code> when you ask for help.</p>
        <pre>{`{"error": {"code": "file_too_large", "message": "...", "request_id": "..."}}`}</pre>
        <p>After a 429, wait the number of seconds in <code>Retry-After</code>.</p>
      </div></section>
      <section><h2>All endpoints</h2><div><p>The <a href="/api/v1/openapi.json">OpenAPI description</a> lists every endpoint and field. Most languages can generate a client from it.</p></div></section>
    </ProsePage>
  );
}

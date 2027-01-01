import type { Metadata } from "next";
import { ProsePage } from "@/components/prose-page";

export const metadata: Metadata = { title: "Security", description: "How Foliotext protects passwords, documents and the keys to your other accounts." };

export default function Security() {
  return (
    <ProsePage title="Security" lead="What protects your documents and keys, and where the limits are.">
      <section><h2>Documents</h2><div>
        <p>Files have no public links. Every download passes a check that the document belongs to the person asking. Someone else&apos;s document looks exactly like one that does not exist.</p>
        <p>A file is opened in a separate process with a time and memory limit and no access to the database, to keys or to other documents. On Linux that process also has no network. On Windows it can still reach the network, so engines that run code from model files are refused there.</p>
      </div></section>
      <section><h2>Passwords and sign-in</h2><div>
        <p>Passwords are stored with Argon2id. A new one is checked against known breaches by sending the first five characters of a fingerprint, never the password.</p>
        <p>A session ends after 7 days without use and after 30 days in any case. Changing your password ends the others. Resetting it also revokes your API keys.</p>
      </div></section>
      <section><h2>Keys to other services</h2><div>
        <p>A key you add for a paid engine is encrypted with AES-256-GCM as it arrives, using a lock that the website can close but not open. It is tied to your account and to that provider&apos;s address. A copy moved to another account, or pointed at another address, does not open.</p>
      </div></section>
      <section><h2>Text written by AI models</h2><div>
        <p>A vision model can misread, leave out or invent words, and a document can contain text that tries to give it orders. Models get one page at a time and nothing else: no tools, no keys, no other documents.</p>
        <p>Text that is in a file but cannot be seen on the page is left out of results and exports, and the page is marked.</p>
      </div></section>
      <section><h2>What we cannot promise</h2><div>
        <p>Whoever runs this server can read the documents stored on it. If you run Foliotext yourself, that is you. No outside firm has audited this software.</p>
      </div></section>
    </ProsePage>
  );
}

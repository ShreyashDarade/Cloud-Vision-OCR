import type { Metadata } from "next";
import { ProsePage } from "@/components/prose-page";
import { getInstance } from "@/lib/server";

export const metadata: Metadata = { title: "Privacy" };

export default async function Privacy() {
  const instance = await getInstance();
  return (
    <ProsePage title="Privacy" lead="What is stored, why, and how to remove it.">
      <section><h2>Who runs this server</h2><div>
        {instance?.operator_name ? (
          <p>{instance.operator_name}{instance.operator_country ? `, ${instance.operator_country}` : ""}.{instance.operator_contact ? ` Contact: ${instance.operator_contact}` : ""}</p>
        ) : (
          <p>This is a private installation. Ask the person who invited you about how they run it.</p>
        )}
      </div></section>
      <section><h2>What is stored</h2><div><ul>
        <li>Your name, email address and a scrambled form of your password.</li>
        <li>The files you upload, pictures of their pages and the text read from them.</li>
        <li>Where and when you signed in, so you can spot someone else.</li>
        <li>How many pages you have read with each engine.</li>
      </ul></div></section>
      <section><h2>Who else sees your pages</h2><div>
        <p>Nobody, unless you choose an engine that runs at another company. That company then receives the page, under its own terms. Each engine&apos;s page says what it keeps.</p>
        <p>New passwords are checked with Have I Been Pwned, which receives five characters of a fingerprint and no name or address.</p>
      </div></section>
      <section><h2>Cookies</h2><div><p>One, which keeps you signed in. There is no advertising and no visitor tracking.</p></div></section>
      <section><h2>Removing it</h2><div>
        <p>Delete a document and its file, page pictures and text are removed. Delete your account in Settings and everything in it goes too. You can also have documents deleted after a number of days you choose.</p>
        <p>Copies in backups disappear when the operator&apos;s backups expire.</p>
      </div></section>
    </ProsePage>
  );
}

import type { Metadata } from "next";
import { ProsePage } from "@/components/prose-page";

export const metadata: Metadata = { title: "Terms" };

export default function Terms() {
  return (
    <ProsePage title="Terms" lead="The rules for using this installation of Foliotext.">
      <section><h2>Your documents</h2><div><p>They stay yours. Upload only what you are allowed to, and nothing meant to harm this server or other people.</p></div></section>
      <section><h2>Results</h2><div><p>OCR makes mistakes, and AI models can add words that were never on the page. Check anything important, above all numbers, against the original.</p></div></section>
      <section><h2>Engines</h2><div><p>Each engine and model has its own licence or terms, shown before you enable it. You agree to them yourself. When you connect an account at another company, that company bills you, not this server.</p></div></section>
      <section><h2>The software</h2><div><p>Foliotext is open source under the MIT licence and comes without a warranty.</p></div></section>
    </ProsePage>
  );
}

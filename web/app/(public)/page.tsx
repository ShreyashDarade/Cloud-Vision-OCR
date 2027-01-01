import { EmberField } from "@/components/ember-field";
import { EngineDuel } from "@/components/engine-duel";
import { FireHero } from "@/components/fire-hero";
import { LiveText } from "@/components/live-text";
import { PageDemos } from "@/components/page-demos";
import { ReadingWindow } from "@/components/reading-window";
import { SiteFooter } from "@/components/site-footer";
import { getEngine, type EngineWithEvidence } from "@/lib/server";
import styles from "./landing.module.css";

/* eslint-disable @next/next/no-html-link-for-pages -- public pages load in full, see layout.tsx */

const QUESTIONS = [
  ["Which files can I upload?", "PDF, PNG, JPEG, TIFF, BMP, GIF and WEBP, up to 50 MB and 500 pages each unless the person running this server sets other limits."],
  ["Do my documents leave the server?", "Only when you pick an engine that runs somewhere else. Each engine's page says where your pages go, and free engines read them here."],
  ["Does it read handwriting?", "The two free engines read print well and handwriting poorly. Look for engines marked for handwriting."],
  ["What happens to text I cannot see?", "Words hidden in a file, such as white text on white paper, are left out of the result and the page is marked."],
  ["How do I delete a document?", "Delete it from your list. The file, its page images and its text are removed from the server."],
] as const;

const side = ({ engine, evidence }: EngineWithEvidence) => ({
  id: engine.id,
  name: engine.name,
  seconds: evidence.seconds,
  text: evidence.text_start.split("\n").filter((line) => line.trim().length > 20).slice(0, 6).join(" "),
});

export default async function Landing() {
  const [rapid, tesseract] = await Promise.all([getEngine("rapidocr"), getEngine("tesseract")]);
  return (
    <>
      <EmberField />
      <main id="top">
        <section className={`hero ${styles.hero}`} data-enter="" aria-labelledby="hero-h">
          <FireHero />
          <div className="wrap">
            <div className="hero-text">
              <h1 id="hero-h"><LiveText>Document reader with a choice of OCR engines</LiveText></h1>
              <p className="hero__lead">Lift the words off a scan, photo or PDF of up to 500 pages. Search them, copy them, export them.</p>
              <div className="btn-row">
                <a className="btn btn--primary" href="/sign-up">Create a free account</a>
                <a className="btn btn--secondary" href="/engines">Compare engines</a>
              </div>
            </div>
          </div>
        </section>

        <section className="section" id="result" aria-labelledby="result-h">
          <div className="wrap">
            <div className="section-head">
              <h2 id="result-h"><LiveText quiet="Point at a line to find it.">The page beside its text.</LiveText></h2>
            </div>
            <div className={styles.stage}><ReadingWindow /></div>
          </div>
        </section>

        <section className={`section g2 ${styles.pages}`} id="pages" aria-labelledby="pages-h">
          <div className="wrap">
            <div className="group">
              <div className="section-head">
                <h2 id="pages-h"><LiveText quiet="One PDF can mix all four kinds.">Every page is checked before it is read.</LiveText></h2>
              </div>
              <PageDemos from={0} to={2} />
            </div>
            <PageDemos from={2} to={4} />
          </div>
        </section>

        {rapid && tesseract && (
          <section className="section" id="compare" aria-labelledby="compare-h">
            <div className="wrap">
              <div className="section-head">
                <h2 id="compare-h"><LiveText>Two engines on the same typed page</LiveText></h2>
              </div>
              <EngineDuel sides={[side(rapid), side(tesseract)]} />
            </div>
          </section>
        )}

        <section className={`section ${styles.statement}`} id="privacy" aria-label="Where your pages go">
          <div className="wrap">
            <p><LiveText>Free engines read your pages on this server. A paid engine gets a page only after you connect your own account and choose it. Foliotext never switches to one by itself.</LiveText></p>
          </div>
        </section>

        <section className="section" id="questions" aria-labelledby="questions-h">
          <div className="wrap">
            <div className="grid grid--top">
              <div className="span-5">
                <h2 id="questions-h"><LiveText>Questions</LiveText></h2>
                <p className="muted">More on storage, passwords and keys is on the <a className="link" href="/security">security page</a>.</p>
              </div>
              <div className="faq span-7">
                {QUESTIONS.map(([question, answer]) => (
                  <div className="faq__item" key={question}><h3>{question}</h3><p>{answer}</p></div>
                ))}
              </div>
            </div>
          </div>
        </section>
      </main>
      <SiteFooter />
    </>
  );
}

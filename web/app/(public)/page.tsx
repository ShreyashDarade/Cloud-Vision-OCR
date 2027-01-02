import Image from "next/image";
import { EmberField } from "@/components/ember-field";
import { EngineDuel } from "@/components/engine-duel";
import { FireHero } from "@/components/fire-hero";
import { LiveText } from "@/components/live-text";
import { MotionButton } from "@/components/motion-button";
import { PageDemos } from "@/components/page-demos";
import { PageRoutes } from "@/components/page-routes";
import { ProductFilm } from "@/components/product-film";
import { SiteFooter } from "@/components/site-footer";
import { getEngine, getEngines, type EngineWithEvidence } from "@/lib/server";
import receipt from "@/public/samples/receipt-1793.webp";
import styles from "./landing.module.css";

/* eslint-disable @next/next/no-html-link-for-pages -- public pages load in full, see layout.tsx */

const QUESTIONS = [
  ["Which document files can I upload?", "PDF, PNG, JPEG, TIFF, BMP, GIF and WEBP, up to 50 MB and 500 pages each unless the person running this server sets other limits."],
  ["Do my documents leave the server?", "Only when you pick an engine that runs somewhere else. Each engine's page says where your pages go, and free engines read them here."],
  ["Which OCR engines read handwriting?", "Among the free engines, TrOCR reads neat, modern English writing. AI models do better on hurried or old hands. Each engine's page says what it can do."],
  ["Is hidden text in a document read?", "Words hidden in a file, such as white text on white paper, are left out of the result and the page is marked."],
  ["How do I delete a document?", "Delete it from your list. The file, its page images and its text are removed from the server."],
] as const;

const side = ({ engine, evidence }: EngineWithEvidence) => ({
  id: engine.id,
  name: engine.name,
  seconds: evidence.seconds,
  text: evidence.text_start.split("\n").filter((line) => line.trim().length > 20).slice(0, 6).join(" "),
});

export default async function Landing() {
  const [rapid, tesseract, engines] = await Promise.all([getEngine("rapidocr"), getEngine("tesseract"), getEngines()]);
  return (
    <>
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
            <MotionButton />
          </div>
        </section>

        <section className="section" id="result" aria-labelledby="result-h">
          <div className="wrap">
            <div className="section-head">
              <h2 id="result-h"><LiveText quiet="A real page and its real result.">One page from 1915, start to finish.</LiveText></h2>
            </div>
            <ProductFilm />
          </div>
        </section>

        <section className={`section g2 ${styles.pages}`} id="pages" aria-labelledby="pages-h">
          <div className="wrap">
            <div className="group">
              <div className="section-head">
                <h2 id="pages-h"><LiveText quiet="One PDF can mix them all.">Four kinds of document page, each read its own way.</LiveText></h2>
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
                <h2 id="compare-h"><LiveText>Two OCR engines on the same typed page</LiveText></h2>
              </div>
              <EngineDuel sides={[side(rapid), side(tesseract)]} />
            </div>
          </section>
        )}

        <section className="section" id="privacy" aria-labelledby="privacy-h">
          <div className="wrap">
            <div className="section-head">
              <h2 id="privacy-h"><LiveText>Where each OCR engine sends your pages</LiveText></h2>
            </div>
            <PageRoutes engines={engines.map(({ id, name, group }) => ({ id, name, group }))} />
          </div>
        </section>

        <section className="section" id="questions" aria-labelledby="questions-h">
          <div className="wrap">
            <div className="grid grid--top">
              <div className="span-5">
                <h2 id="questions-h"><LiveText>Questions</LiveText></h2>
                <p className="muted">Storage, passwords and keys are covered under <a href="/security">security</a>.</p>
                <Image className={styles.receipt} src={receipt} alt="A handwritten receipt from 1793" sizes="(min-width: 1024px) 520px, 100vw" />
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
      <SiteFooter ground={<EmberField />} />
    </>
  );
}

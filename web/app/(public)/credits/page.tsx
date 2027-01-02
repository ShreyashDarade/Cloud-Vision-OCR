import type { Metadata } from "next";
import { ProsePage } from "@/components/prose-page";

export const metadata: Metadata = { title: "Images and footage" };

export default function Credits() {
  return (
    <ProsePage title="Images and footage" lead="The documents and the fire shown on this website are real, and free to use.">
      <section><h2>Sources</h2><div><ul>
        <li>Typed page: <a href="https://archive.org/details/careercharactero00choa_0">The Career and Character of Abraham Lincoln</a>, 1915, Internet Archive, public domain</li>
        <li>Hindi page: <a href="https://archive.org/details/in.ernet.dli.2015.340757">Sukhsagar Bhajanawali</a>, 1919, Internet Archive, public domain</li>
        <li>Receipt: <a href="https://commons.wikimedia.org/wiki/File:2007.08.15.Kassazettel.WienerWasser.JPG">photo on Wikimedia Commons</a>, public domain</li>
        <li>Handwritten receipt: <a href="https://commons.wikimedia.org/wiki/File:Asaph_Churchill_Receipt_December_2,_1793_-_NARA_-_192843.jpg">Asaph Churchill, 1793</a>, United States National Archives, public domain</li>
        <li>Handwritten page: <a href="https://commons.wikimedia.org/wiki/File:Blisscopy-1.jpg">Gettysburg Address, Bliss copy</a>, in Abraham Lincoln&apos;s hand, 1864, public domain</li>
        <li>Tax form: <a href="https://www.irs.gov/pub/irs-pdf/fw9.pdf">Form W-9</a>, United States Internal Revenue Service, public domain</li>
        <li>Fire: <a href="https://mixkit.co/free-stock-video/fire/">footage from Mixkit</a>, Stock Video Free License</li>
      </ul></div></section>
    </ProsePage>
  );
}

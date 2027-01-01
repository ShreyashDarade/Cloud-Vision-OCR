import type { Metadata, Viewport } from "next";
import { JetBrains_Mono, Schibsted_Grotesk } from "next/font/google";
import { connection } from "next/server";
import "@/styles/kit/system.css";
import "@/styles/kit/cards.css";
import "@/styles/kit/motion.css";
import "@/styles/kit/layout.css";
import "@/styles/tokens.css";
import "@/styles/public.css";

// Downloaded when the site is built and served from our own address.
const text = Schibsted_Grotesk({ subsets: ["latin", "latin-ext"], variable: "--font-schibsted" });
const mono = JetBrains_Mono({ subsets: ["latin"], variable: "--font-jetbrains" });

const description =
  "Foliotext turns scans, photos and PDFs into text you can search, copy and export, with the OCR engine you choose.";

export const metadata: Metadata = {
  metadataBase: new URL(process.env.FOLIOTEXT_PUBLIC_URL ?? "http://localhost:3000"),
  title: { default: "Foliotext: a document reader with a choice of OCR engines", template: "%s | Foliotext" },
  description,
  icons: { icon: { url: "/favicon.svg", type: "image/svg+xml" } },
  openGraph: {
    type: "website",
    title: "Foliotext: a document reader with a choice of OCR engines",
    description: "Turn scans, photos and PDFs into text you can search, copy and export.",
    images: ["/share.jpg"],
  },
  twitter: { card: "summary_large_image" },
  other: { "site-kind": "software", "page-type": "software" },
};

export const viewport: Viewport = { themeColor: "#0d0b0a", viewportFit: "cover" };

export default async function RootLayout({ children }: { children: React.ReactNode }) {
  // Every page is made for its request. A page built in advance cannot carry the one-time code in
  // proxy.ts that allows its scripts to run.
  await connection();
  return (
    <html
      lang="en"
      className={`${text.variable} ${mono.variable}`}
      data-type="software"
      data-radius="soft"
      data-buttons="arrow"
      data-motion=""
      suppressHydrationWarning
    >
      <body>{children}</body>
    </html>
  );
}

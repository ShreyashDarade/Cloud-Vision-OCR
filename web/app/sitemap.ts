import type { MetadataRoute } from "next";
import { connection } from "next/server";
import { getEngines } from "@/lib/server";
import { SITE } from "@/lib/site";

const PAGES = ["/", "/engines", "/developers", "/security", "/privacy", "/terms", "/credits"];

export default async function sitemap(): Promise<MetadataRoute.Sitemap> {
  // The address is known when the server runs, not when the site is built.
  await connection();
  const engines = (await getEngines()).map((engine) => `/engines/${engine.id}`);
  return [...PAGES, ...engines].map((path) => ({ url: new URL(path, SITE).href }));
}

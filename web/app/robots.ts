import type { MetadataRoute } from "next";
import { connection } from "next/server";
import { SITE } from "@/lib/site";

export default async function robots(): Promise<MetadataRoute.Robots> {
  // The address is known when the server runs, not when the site is built.
  await connection();
  return {
    rules: { userAgent: "*", allow: "/", disallow: "/api/" },
    sitemap: new URL("/sitemap.xml", SITE).href,
  };
}

import type { NextConfig } from "next";

const api = process.env.FOLIOTEXT_API_ADDRESS ?? "http://127.0.0.1:8000";

const config: NextConfig = {
  poweredByHeader: false,
  // A folder with everything needed to run, for the Docker image only.
  output: process.env.FOLIOTEXT_BUILD === "docker" ? "standalone" : undefined,
  // In production Caddy sends /api straight to the API. This keeps one address in development.
  rewrites: async () => [{ source: "/api/:path*", destination: `${api}/api/:path*` }],
  experimental: { proxyClientMaxBodySize: "510mb" },
};

export default config;

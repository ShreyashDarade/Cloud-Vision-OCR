import type { NextConfig } from "next";

const api = process.env.FOLIOTEXT_API_ADDRESS ?? "http://127.0.0.1:8000";

const config: NextConfig = {
  poweredByHeader: false,
  output: "standalone",
  // In production Caddy sends /api straight to the API. This keeps one address in development.
  rewrites: async () => [{ source: "/api/:path*", destination: `${api}/api/:path*` }],
  experimental: { proxyClientMaxBodySize: "510mb" },
};

export default config;

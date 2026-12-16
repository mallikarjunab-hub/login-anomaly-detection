import type { NextConfig } from "next";

/**
 * Two modes:
 *  - `npm run dev`   : Next.js dev server on :3000; /api and /health are proxied to the FastAPI backend
 *                      (LAD_API_URL, default http://127.0.0.1:8000), so the browser only talks to one origin.
 *  - `npm run build` : static export to ./out, which FastAPI serves at / (no Node.js server needed in production).
 * Rewrites are not allowed together with `output: "export"`, hence the split.
 */
const isBuild = process.env.NODE_ENV === "production";
const apiUrl = (process.env.LAD_API_URL || "http://127.0.0.1:8000").replace(/\/$/, "");

const config: NextConfig = isBuild
  ? {
      output: "export",
      trailingSlash: true,
      images: { unoptimized: true },
      poweredByHeader: false,
    }
  : {
      async rewrites() {
        return [
          { source: "/api/:path*", destination: `${apiUrl}/api/:path*` },
          { source: "/health", destination: `${apiUrl}/health` },
        ];
      },
    };

export default config;

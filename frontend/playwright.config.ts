import os from "node:os";
import path from "node:path";
import { defineConfig } from "@playwright/test";

// Browser tests against the production build (frontend/out) served by a real FastAPI process on its own port,
// with a fresh, throw-away data directory. Uses the installed Google Chrome (no browser download).
// Run `npm run build` first (make test-playwright does both).
const PORT = Number(process.env.E2E_PORT ?? 8123);
export const E2E_KEY = "playwright-admin-key";
// Test account (reserved example.com domain): created by the CLI before the server starts, like `make create-admin`.
export const E2E_EMAIL = "admin@example.com";
export const E2E_PASSWORD = "playwright-password-1";
const dataDir = path.join(os.tmpdir(), `lad-playwright-${PORT}`);
const root = path.resolve(__dirname, "..");

export default defineConfig({
  testDir: "tests/playwright",
  fullyParallel: false,
  workers: 1,
  retries: 0,
  timeout: 180_000,
  expect: { timeout: 15_000 },
  reporter: [["list"], ["html", { open: "never", outputFolder: "playwright-report" }]],
  use: {
    baseURL: `http://127.0.0.1:${PORT}`,
    channel: "chrome",
    headless: true,
    viewport: { width: 1440, height: 900 },
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  webServer: {
    command: `rm -rf "${dataDir}" && echo "${E2E_PASSWORD}" | "${root}/.venv/bin/python" -m app.cli create-account `
      + `--email ${E2E_EMAIL} --name "Test Admin" --password-stdin && "${root}/.venv/bin/uvicorn" app.main:app --port ${PORT} --log-level warning`,
    cwd: path.join(root, "backend"),
    url: `http://127.0.0.1:${PORT}/health`,
    reuseExistingServer: false,
    timeout: 120_000,
    env: {
      LAD_DATA_DIR: path.join(dataDir, "data"),
      LAD_ARTIFACTS_DIR: path.join(dataDir, "artifacts"),
      LAD_ADMIN_API_KEY: E2E_KEY,
      TF_CPP_MIN_LOG_LEVEL: "3",
    },
  },
});

import { expect, test, type Page } from "@playwright/test";
import { E2E_EMAIL, E2E_PASSWORD } from "../../playwright.config";

// One administrator journey on an empty server, in the order a new user follows it.
test.describe.configure({ mode: "serial" });

let page: Page;
const problems: string[] = [];
/** Error responses a test provokes on purpose (URL part + status); everything else from the API must succeed. */
const expectedErrors: Array<{ url: string; status: number }> = [];

test.beforeAll(async ({ browser }) => {
  page = await browser.newPage();
  // Chrome logs every non-2xx response as "Failed to load resource"; those are judged by the response listener below.
  page.on("console", (m) => {
    if (m.type() === "error" && !m.text().startsWith("Failed to load resource")) problems.push(`console: ${m.text()}`);
  });
  page.on("pageerror", (e) => problems.push(`page error: ${e.message}`));
  page.on("response", (r) => {
    // 401s are expected while testing a wrong key; everything else from the API must succeed
    if (r.url().includes("/api/") && r.status() >= 400 && r.status() !== 401
        && !expectedErrors.some((x) => r.url().includes(x.url) && r.status() === x.status)) problems.push(`HTTP ${r.status()} ${r.url()}`);
  });
});

test.afterEach(() => {
  const found = problems.splice(0);
  expect(found, "browser errors or failed API calls").toEqual([]);
});

test.afterAll(async () => { await page.close(); });

const nav = (name: string) => page.getByRole("navigation").getByRole("link", { name });
const toast = (text: string | RegExp) => page.getByText(text).first();

/** Select the option whose text contains `text` (option labels also carry ids and row counts). */
async function selectByText(select: ReturnType<Page["getByLabel"]>, text: string) {
  const value = await select.locator("option", { hasText: text }).first().getAttribute("value");
  await select.selectOption(value ?? "");
}

test("sign-in rejects a wrong password, then accepts the right email and password", async () => {
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Enter your email.")).toBeVisible();
  await expect(page.getByText("Enter your password.")).toBeVisible();
  await page.getByLabel("Email").fill(E2E_EMAIL);
  await page.getByLabel("Password").fill("not-the-password");
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(page.getByText("Email or password is incorrect.")).toBeVisible();
  await page.getByLabel("Password").fill(E2E_PASSWORD);
  const summary = page.waitForRequest((r) => r.url().includes("/api/summary"));
  await page.getByRole("button", { name: "Sign in" }).click();
  await expect(nav("Overview")).toBeVisible();
  await expect(page.locator(".account")).toContainText("Test Admin");
  await expect(page.locator(".account")).toContainText(E2E_EMAIL);
  // JWT session: requests carry a bearer token, and the password is never kept in the browser
  expect((await summary).headers()["authorization"]).toMatch(/^Bearer [\w-]+\.[\w-]+\.[\w-]+$/);
  const stored = await page.evaluate(() => JSON.stringify({ ...sessionStorage, ...localStorage }));
  expect(stored).not.toContain(E2E_PASSWORD);
  expect(stored).toContain("lad.session");
});

test("the session survives a reload", async () => {
  await page.reload();
  await expect(nav("Overview")).toBeVisible();
  await expect(page.getByRole("heading", { name: "Sign in" })).toHaveCount(0);
});

async function generateDataset(name: string, start: string, days: string) {
  await nav("Datasets").click();
  await page.getByRole("button", { name: /generate/i }).first().click();
  const dialog = page.getByRole("dialog", { name: "Generate synthetic dataset" });
  await dialog.getByLabel("Dataset name").fill(name);
  await dialog.getByLabel("Users").fill("30");
  await dialog.getByLabel("Days").fill(days);
  await dialog.getByLabel("Start date").fill(start);
  await dialog.getByRole("button", { name: "Generate" }).click();
  await expect(dialog).toHaveCount(0);
  await expect(page.getByText(name).first()).toBeVisible();
}

test("generate a training dataset and a later period", async () => {
  // invalid input is caught in the form, before any request
  await nav("Datasets").click();
  await page.getByRole("button", { name: /generate/i }).first().click();
  const dialog = page.getByRole("dialog", { name: "Generate synthetic dataset" });
  await dialog.getByLabel("Start date").fill("05/01/2026");
  await expect(dialog.getByText("Use YYYY-MM-DD")).toBeVisible();
  await expect(dialog.getByRole("button", { name: "Generate" })).toBeDisabled();
  await page.keyboard.press("Escape");
  await expect(dialog).toHaveCount(0);

  await generateDataset("pw-train", "2026-01-05", "30");
  await generateDataset("pw-later", "2026-02-10", "8");
});

test("train a model from the form with live progress", async () => {
  await nav("Models & evaluation").click();
  await selectByText(page.getByLabel("Training dataset"), "pw-train");
  // preset fills the thin-history settings, and "Project defaults" restores them
  await page.getByLabel("Settings preset").selectOption({ label: "Thin user history" });
  await expect(page.getByLabel("Min. history per user")).toHaveValue("1");
  await expect(page.getByLabel("Population features")).toHaveValue("on");
  await expect(page.getByLabel("Ignore signal groups")).toHaveValue("time+failure");
  await expect(page.getByLabel("Alert threshold")).toHaveValue("rate:0.02");
  await page.getByLabel("Population features").selectOption("off");
  await expect(page.getByLabel("Settings preset")).toHaveValue("custom");
  await page.getByLabel("Settings preset").selectOption({ label: "Project defaults" });
  await expect(page.getByLabel("Min. history per user")).toHaveValue("5");
  await expect(page.getByLabel("Alert threshold")).toHaveValue("f1");
  // hyperparameter search: the objective only applies when the search is on
  await expect(page.getByLabel("Objective")).toBeDisabled();
  await page.getByLabel("Search", { exact: true }).selectOption("on");
  await expect(page.getByLabel("Objective")).toBeEnabled();
  await page.getByLabel("Search", { exact: true }).selectOption("off");
  await page.getByLabel("Trees (n_estimators)").fill("40");
  await page.getByLabel("Max epochs").fill("5000");
  await expect(page.getByText("1 – 500")).toBeVisible();                  // range validation
  await expect(page.getByRole("button", { name: "Train model" })).toBeDisabled();
  await page.getByLabel("Max epochs").fill("6");
  await page.getByRole("button", { name: "Train model" }).click();
  await expect(page.getByText("Training in progress")).toBeVisible();
  await expect(toast(/trained and activated/)).toBeVisible({ timeout: 150_000 });
  await expect(page.getByText("Active").first()).toBeVisible();
  await expect(page.getByText("Model comparison · test split")).toBeVisible();
  await expect(page.getByText(/last run took [\d.]+ s for [\d,]+ records/)).toBeVisible();  // measured, not built-in text
});

test("run detection on the later period from the overview", async () => {
  await nav("Overview").click();
  await page.getByRole("button", { name: "Run detection" }).first().click();
  const dialog = page.getByRole("dialog", { name: "Run detection" });
  await selectByText(dialog.getByLabel("Dataset"), "pw-later");
  await dialog.getByRole("button", { name: /run detection/i }).click();
  await expect(toast(/Detection run #\d+ finished/)).toBeVisible({ timeout: 120_000 });
  await expect(page.getByText("Flagged for review").first()).toBeVisible();
  await expect(page.getByRole("img", { name: /suspicious/i }).first()).toBeVisible();
});

test("triage: filter by classification and open a login", async () => {
  await nav("Detections").click();
  const chip = (re: RegExp) => page.getByRole("button", { name: re });
  for (const [re, badge] of [[/^Suspicious ·/, "Suspicious"], [/^Review ·/, "Review"]] as const) {
    await chip(re).click();
    await expect(chip(re)).toHaveAttribute("aria-pressed", "true");
    const count = Number((await chip(re).innerText()).replace(/\D/g, ""));
    const rows = page.locator("tbody tr");
    if (badge === "Suspicious") expect(count, "the later period contains attacks").toBeGreaterThan(0);
    if (count === 0) continue;
    await expect(rows.first()).toBeVisible();
    await expect(rows.first().getByText(badge, { exact: true })).toBeVisible();
    await rows.first().click();
    await expect(page.getByText(badge === "Review" ? /unusual login hour/i : /suspicious/i).first()).toBeVisible();
    await expect(page).toHaveURL(/record=\d+/);
  }
  await chip(/^All/).click();
  await expect(page.locator("tbody tr").first()).toBeVisible();
});

test("train one model on its own, read its log, download it and re-import it", async () => {
  await nav("Models & evaluation").click();
  await selectByText(page.getByLabel("Training dataset"), "pw-train");
  await page.getByLabel("Models to train").selectOption("isolation_forest");
  await expect(page.getByText("Not used: training the Isolation Forest only.")).toBeVisible();  // AE section greyed out
  await expect(page.getByLabel("Max epochs")).toBeDisabled();
  await expect(page.getByLabel("Trees (n_estimators)")).toBeEnabled();
  await expect(page.getByLabel("Fusion weight α")).toBeDisabled();
  await page.getByLabel("Trees (n_estimators)").fill("40");
  // a model is already active, so the new one must not replace it unless asked to
  await expect(page.getByLabel("Activate after training")).not.toBeChecked();
  await page.getByRole("button", { name: "Train model" }).click();
  await expect(toast(/trained\. It is not active/)).toBeVisible({ timeout: 150_000 });
  const row = page.locator(".list-row", { hasText: "Isolation Forest only" }).first();
  await expect(row).toBeVisible();
  await expect(row.getByRole("button", { name: "Activate" })).toBeVisible();   // saved, not active

  // training log
  await row.getByRole("button", { name: /Training log of/ }).click();
  const dialog = page.getByRole("dialog", { name: "Training log" });
  await expect(dialog.getByText(/training mode: isolation_forest/)).toBeVisible();
  await expect(dialog.getByText(/\[stage\] Training Isolation Forest/)).toBeVisible();
  await dialog.getByRole("button", { name: "Close", exact: true }).click();

  // download the hand-over zip, then importing it again must be refused (it is already installed)
  const [download] = await Promise.all([page.waitForEvent("download"), row.getByRole("button", { name: /Download model/ }).click()]);
  expect(download.suggestedFilename()).toMatch(/^v\d{8}-\d{6}-[0-9a-f]{4}\.zip$/);
  const zip = await download.path();
  expectedErrors.push({ url: "/api/models/import", status: 409 });
  await page.getByLabel("Model zip to import").setInputFiles(zip);
  await expect(toast(/already exists in this installation/)).toBeVisible();
  expectedErrors.splice(0);

  // accessibility: a model is selected with a real, keyboard-reachable button; rows are not buttons wrapping buttons
  await expect(page.locator('.list-row[role="button"]')).toHaveCount(0);
  const select = page.getByRole("button", { name: /^Show model v/ }).last();
  await select.focus();
  await page.keyboard.press("Enter");
  await expect(select).toHaveAttribute("aria-pressed", "true");
});

test("users, reports and datasets pages render", async () => {
  await nav("User baselines").click();
  await expect(page.locator("main")).not.toContainText("Could not load this data");
  await nav("Reports").click();
  await expect(page.locator("main")).toContainText(/report/i);
  await expect(page.locator("main")).not.toContainText("Could not load this data");
  await nav("Datasets").click();
  await expect(page.getByText("pw-later").first()).toBeVisible();
});

async function signInAs(email: string, password: string) {
  await page.getByLabel("Email").fill(email);
  await page.getByLabel("Password").fill(password);
  await page.getByRole("button", { name: "Sign in" }).click();
}

test("accounts: add a person, they sign in and change their password; disabling ends their access", async () => {
  await nav("Accounts").click();
  await expect(page.getByText("Test Admin (you)")).toBeVisible();
  await page.getByRole("button", { name: "Add account" }).click();
  const add = page.getByRole("dialog", { name: "Add account" });
  await add.getByLabel("Name").fill("Meena Rao");
  await add.getByLabel("Email").fill("meena@example.com");
  await add.getByLabel("Temporary password").fill("short");
  await add.getByRole("button", { name: "Add account" }).click();
  await expect(add.getByText("At least 10 characters.")).toBeVisible();        // checked before sending
  await add.getByLabel("Temporary password").fill("temporary-pass-1");
  await add.getByRole("button", { name: "Add account" }).click();
  await expect(add).toHaveCount(0);
  await expect(page.getByText("meena@example.com · never signed in")).toBeVisible();

  // the new person signs in and changes the temporary password
  await page.getByRole("button", { name: "Sign out" }).click();
  await signInAs("meena@example.com", "temporary-pass-1");
  await expect(page.locator(".account")).toContainText("Meena Rao");
  await nav("Accounts").click();
  await page.getByRole("button", { name: "Change password" }).click();
  const change = page.getByRole("dialog", { name: "Change password" });
  await change.getByLabel("Current password").fill("temporary-pass-1");
  await change.getByLabel("New password", { exact: true }).fill("meena-own-pass-2");
  await change.getByLabel("Repeat the new password").fill("meena-own-pass-2");
  await change.getByRole("button", { name: "Change password" }).click();
  await expect(change).toHaveCount(0);
  await expect(nav("Overview")).toBeVisible();                                    // this session continues
  await page.getByRole("button", { name: "Sign out" }).click();
  await signInAs("meena@example.com", "temporary-pass-1");
  await expect(page.getByText("Email or password is incorrect.")).toBeVisible();  // the old password is gone

  // an administrator disables the account; the person can no longer sign in
  await signInAs(E2E_EMAIL, E2E_PASSWORD);
  await nav("Accounts").click();
  await page.getByRole("button", { name: "Disable Meena Rao" }).click();
  await page.getByRole("dialog", { name: "Disable Meena Rao?" }).getByRole("button", { name: "Disable account" }).click();
  await expect(page.getByRole("button", { name: "Enable Meena Rao" })).toBeVisible();
  expectedErrors.push({ url: "/api/auth/login", status: 403 });
  await page.getByRole("button", { name: "Sign out" }).click();
  await signInAs("meena@example.com", "meena-own-pass-2");
  await expect(page.getByText(/account is disabled/)).toBeVisible();
  expectedErrors.splice(0);
  await signInAs(E2E_EMAIL, E2E_PASSWORD);
  await expect(nav("Overview")).toBeVisible();
});

test("sign out returns to the sign-in screen and forgets the session", async () => {
  await page.getByRole("button", { name: "Sign out" }).click();
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
  await page.reload();
  await expect(page.getByRole("heading", { name: "Sign in" })).toBeVisible();
});

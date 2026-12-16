# Persona and UI/UX testing

Date: 16 December 2026 · Build: release with the fixes below · Tester: automated browser sessions (Playwright,
Google Chrome) driven persona by persona, every screen also reviewed by eye from full-page screenshots.

## Method

* **Where.** A second server (port 8200) on a *copy* of the demo database and models, so the tests could upload,
  train and activate without touching the real data. Demo state: 2 datasets (18,839 and 6,123 logins, 150 users),
  the tuned hybrid model active, detection run #8 on the unseen month.
* **Who.** Six personas, each with a goal and real tasks (below). Every step records pass/fail, time and notes.
* **Accessibility.** axe-core 4.14 (WCAG 2.x A/AA rules) on every page and on every dialog while open, plus
  keyboard-only journeys (focus visibility, tab order, focus trap, Escape).
* **Devices.** Every page at 1440×900, 1280×720 (laptop), 768×1024 (tablet) and 390×844 (phone), checking that
  nothing forces sideways scrolling.
* **Stability.** Browser console errors, page errors and any API response ≥ 500 are logged for every persona.

## Personas and tasks

| Persona | Role | Goal | Tasks |
|---|---|---|---|
| Priya | SOC analyst, daily user | Triage today's suspicious logins | Sign in · read the KPIs · open the worst login · understand *why* · filter Suspicious · search a user · open the baseline · export CSV |
| Arjun | Final-year student | Train and hand over a model | Read the comparison · train an Autoencoder-only model · read its log · download the zip · download the report and every chart |
| Dr. Rao | Examiner | Check the PRD outputs are visible | FR-01, FR-04, FR-08, FR-09, FR-10, section 6.3 checks on each page · both model scores in a login's detail |
| Meena | First-time administrator | Upload her own data | Upload a .txt, a CSV without timestamps, a CSV with bad rows, a header-only CSV; understand each message |
| Kiran | Keyboard-only and screen-reader user | Do the triage without a mouse | Keyboard sign-in · skip link · reach Detections · open a login with Enter · close it · use a dialog |
| Devices | Same admin on laptop, tablet, phone | Use every page | 6 pages × 3 sizes, no sideways scrolling |

## Results

| | First run | After the fixes |
|---|---|---|
| Persona steps passed | 45 / 51 (some failures were test-script mistakes, see below) | **51 / 51** |
| axe accessibility violations | **179** colour-contrast + 7 other (5 rules) | **0** on all 11 pages and dialogs |
| Browser console / page errors | 0 | 0 |
| Server errors (5xx) | 0 | 0 |
| Pages with sideways scrolling on a phone | 1 (Datasets) | 0 |

What worked well from the start: triage takes 2 clicks from sign-in to the worst login, with the reasons, all three
scores and the "not a confirmed incident" note; Suspicious counts match between Overview (180) and Detections (180);
search returns only the searched user; CSV exports mask IP addresses; upload errors are specific ("Missing required
column(s): timestamp. Found columns: …", "8 rows dropped · invalid timestamp · rows 8, 58, 108…", "The CSV has a header
but no data rows."); a single model trains in about 3 s, with its log and hand-over zip; every PRD output is visible.

## Bugs found and fixed

| # | Bug (how it was found) | Effect | Fix |
|---|---|---|---|
| 1 | Reports used a **fixed list of chart names** (Arjun) | Single models offered `alpha_search.png`, which does not exist (download 404); `activity_by_hour.png` was never listed | New `GET /api/models/{v}/charts` lists the files on disk; the page shows exactly those. Test: every listed chart downloads, per mode |
| 2 | Uploading after a rejected file **kept the old file's name** (Meena) | The bad-rows file was stored as "no_timestamp" | The name follows each chosen file until the user types their own |
| 3 | A rejected upload **left the previous file's report** on screen (Meena) | Two contradictory results visible | The old report is cleared when a new file is rejected |
| 4 | **Training replaced the live model** without asking (Arjun → Priya) | A student's test model silently became the model all detection used | "Activate after training" checkbox (design and code): on for the first model, off once one is active; the message says when a model is saved but not active |
| 5 | Overview and Detections opened the **newest run of any kind** (Priya, Dr. Rao) | After someone trained a model, the analyst saw that model's training run instead of the last real detection | Both pages default to the newest *detection* run, as the summary API already did |
| 6 | **Text contrast too low** (axe, 179 places) | Muted grey 2.57:1, red badges 4.44:1, green badges 3.7:1, amber 2.56:1 (minimum 4.5:1) | Tokens darkened in Figma and code: muted #667085, suspicious #B42318, normal #067647, warning #B54708; new text-only model tokens (autoencoder #9D6115, hybrid #067647) so charts keep their colours |
| 7 | **Dialogs let Tab escape** to the page behind (Kiran) | Keyboard users lose their place | Focus trap in the dialog component (Tab and Shift+Tab cycle inside); component test added |
| 8 | **Escape did not close** a login's detail panel (Kiran) | Keyboard users had to Tab to the × button | Escape closes it (unless a dialog is open on top) |
| 9 | Datasets **overflowed on phones** (Devices: 626 px page on a 390 px screen) | Whole page scrolled sideways | A screen-reader-only column label escaped the table's scroll box; scroll boxes are now positioning contexts (fixes every table) |
| 10 | Score bars had **no accessible name**; training-log text **could not be scrolled by keyboard**; upload area's spoken name differed from its text; loading placeholders were **duplicate landmarks**; **no skip link** (axe, Kiran) | Screen-reader and keyboard friction | Named meters with value text; focusable log; upload area named by its visible text; placeholders are `role=status`; "Skip to content" link as the first Tab stop |
| 11 | Chart legend said "Isolation Forest **only**" for the parts of a hybrid (screenshot review) | Contradicted the table next to it | The legend uses the table's names |

Test-script mistakes in the first run (not product bugs): the uploads were checked before clicking "Upload &
validate"; the report button was looked up by the wrong name; text shown in capitals by CSS was matched
case-sensitively; and the detail panel was read before it finished loading.

## Round 2: email + password sign-in and accounts (17 December 2026)

Sign-in moved from the administrator API key to personal email + password accounts (designed first in Figma:
06 · Sign in, the Sidebar's Administration → Accounts item and account footer, and the new 08 · Accounts screen).
The personas were re-run with their own test accounts on the reserved `example.com` domain.

| | Result |
|---|---|
| Persona steps | **56 / 56** (new: wrong password gives one generic message; the sidebar shows who is signed in; an administrator adds an account; nobody can disable themselves; keyboard-only sign-in tabs from Email to Password) |
| axe violations | **0** on 14 pages and dialogs, including Sign in, Accounts and Add account |
| Phone, tablet, laptop | Accounts fits every width |
| Browser / server errors | 0 / 0 |

The browser test suite gained a full accounts journey: add a person (a short password is refused before sending),
they sign in and change the temporary password (the old one then fails), an administrator disables them (they are
signed out and cannot sign in). The server side is covered by `tests/integration/test_accounts.py` (salted hashes,
generic errors, throttling, disable and reset ending sessions, self-disable and last-account guards, forged and stale
tokens, the API key still working for scripts).

## Not changed (by decision)

* Every `/api` error is JSON and unknown addresses need credentials (fixed earlier the same day).
* Training on the GPU: measured slower and less accurate on this Mac (README section 6, "Hardware").
* Dark mode and translations are not in the PRD.

All checks after the fixes: `make test-all` and `make audit` (see the README's release notes for the counts).

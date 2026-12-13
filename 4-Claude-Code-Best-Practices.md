# Claude Code Best Practices

## Table of Contents

- [From In the Loop to Out of the Loop](#from-in-the-loop-to-out-of-the-loop)
- [Updating Session Defaults and Project Instructions](#updating-session-defaults-and-project-instructions)
- [Configuring Auto Mode Permissions](#configuring-auto-mode-permissions)
- [Hardening Safety with Deny Rules Sandboxes and Cloud Sessions](#hardening-safety-with-deny-rules-sandboxes-and-cloud-sessions)
- [Verifying Quality with Tests Hooks and CI](#verifying-quality-with-tests-hooks-and-ci)
- [Scaling Up with Parallel Sessions Automated Review and Orchestration](#scaling-up-with-parallel-sessions-automated-review-and-orchestration)
- [Hands-On Lab Try Everything in a Single-File Project](#hands-on-lab-try-everything-in-a-single-file-project)
- [Practical Migration Checklist and Best Practices Summary](#practical-migration-checklist-and-best-practices-summary)
- [Knowledge Check Quiz](#knowledge-check-quiz)

---

## From In the Loop to Out of the Loop

If you are newer to software engineering or AI coding tools, it is natural to treat an AI agent like a junior pair programmer who needs constant supervision: you type a prompt, watch every edit, approve every terminal command, and step in whenever it wanders off track.

That used to be the right way to use Claude Code—because earlier models needed that help. Today's models are much better at reading an entire codebase, planning multi-step changes, and checking their own work. As a result, best practices have flipped: instead of babysitting one short session step by step, developers act more like a tech lead overseeing several longer-running sessions at once.

### How Much Better Have Models Gotten?

On Anthropic's reported **SWE-bench Pro** benchmark (which tests how well models solve real-world software engineering tasks; exact test settings vary by model), accuracy climbed sharply from late 2025 through 2026:

```text
+-----------------------------------------------------------------------------+
|                  SWE-BENCH PRO PROGRESSION (ANTHROPIC REPORTED)             |
+-----------------------------------------------------------------------------+
|                                                                             |
|  100% |                                                                     |
|   90% |                                                    [90%]    [93%]   |
|   80% |                                  [80%] [79%] [81%]   |        |     |
|   70% |                            [69%]   |     |     |     |        |     |
|   60% |                      [64%]   |     |     |     |     |        |     |
|   50% |  [52%] [53%]           |     |     |     |     |     |        |     |
|   40% |    |     |             |     |     |     |     |     |        |     |
|       +------------------------------------------------------------------   |
|         Opus   Opus   Opus   Opus  Fable  Opus  Fable  Opus  Fable          |
|         4.5    4.6    4.7    4.8     5     5     5.1   5.5    5.2           |
|        Nov'25 Feb'26 Apr'26 May'26 Jun'26 Jul'26 Sep'26 Sep'26 Current      |
|                                                                             |
+-----------------------------------------------------------------------------+
```

| Model | Key Strength for Everyday Coding |
| :--- | :--- |
| **Opus 4.5** | Great when released, but stopped early and needed frequent reminders |
| **Opus 5.5** | Strong daily driver for long-running tasks and understanding large codebases |
| **Fable 5.2** | Especially strong at planning, verifying its own output, and judging results |

At Anthropic internally, shifting to this newer workflow helped grow merged changes in the company's **monorepo** (a single shared repository holding many projects) from **2,500 changes per day** in May 2026 to **30,000+ changes per day** in September 2026.

### Old Single-Session Loop vs. Modern Multi-Session Workflow

In the older workflow (for example, running Opus 4.5 in `Manual` permission mode), every single **tool call** (any action Claude takes, like `Read`, `Edit`, or running a shell command via `Bash`) kept you pinned to the terminal:

```text
+-----------------------------------------------------------------------------+
|                OLD WORKFLOW: HUMAN IN THE LOOP (SINGLE SESSION)             |
+-----------------------------------------------------------------------------+
|                                                                             |
|  Prompt: "auth.test.ts is failing, can you fix it?"                         |
|  Model: Opus 4.5  |  Mode: Manual                                           |
|                                                                             |
|     User interrupts: "Fix the code, not the test"   "Use our auth helper"   |
|                           |                              |                  |
|                           v                              v                  |
|  [Read] ---> [Edit] ---> [Edit] ---> [Bash npm test] ---> [Edit] ---> [!]   |
|                ^           ^                ^               ^          ^    |
|                |           |                |               |          |    |
|             (Human)     (Human)          (Human)         (Human)   CLAUDE.md|
|             approves    approves         approves        approves "IMPORTANT|
|                                                                    always.."|
+-----------------------------------------------------------------------------+
```

Look at how painful that was: you had to manually approve almost every edit and test run (or take the risky shortcut `--dangerously-skip-permissions`), constantly nudge the model back on course, and watch one session at a time.

In the modern workflow, one prompt kicks off multiple background sessions that run for hours, verify themselves, open Pull Requests (PRs), and pass through automated reviews:

```text
+-----------------------------------------------------------------------------+
|              MODERN WORKFLOW: HUMAN OUT OF THE LOOP (PARALLEL)              |
+-----------------------------------------------------------------------------+
|                                                                             |
|  Prompt: "This week: auth migration, flaky test, dependencies, cold start   |
|           crash, docs, billing retry, user service rename, and a11y."       |
|                                                                             |
|  [Orchestrator]                                                             |
|     |                                                                       |
|     +--> (flaky auth test)  --- [self-verifies] ---> [PR] -> [Review] -> [M]|
|     +--> (dependencies)     --- [self-verifies] ---> [PR] -> [Auto-merge]   |
|     +--> (cold start crash) --- [self-verifies] ---> [PR] -> [Review] -> [M]|
|     +--> (auth migration)   --- [self-verifies] ---> [PR] -> [Review] -> [M]|
|     +--> (docs sweep)       --- [self-verifies] ---> [PR] -> [Auto-merge]   |
|     +--> (billing retry)    --- [self-verifies] ---> [PR] -> [Review] -> [M]|
|     +--> (user service)     --- [self-verifies] ---> [PR] -> [Review] -> [M]|
|     +--> (a11y on settings) --- [self-verifies] ---> [PR] -> [Auto-merge]   |
|                                                                             |
|  (Runs for several hours; [M] = Merged)                                     |
+-----------------------------------------------------------------------------+
```

### Who Takes Over When You Step Out of the Loop?

Every responsibility you used to handle manually moves to one of three places: **the model**, **the harness** (the Claude Code app wrapping the model and managing tools, permissions, and hooks), or **the environment** (your sandbox or cloud VM):

```text
+-----------------------------------------------------------------------------+
|                    WHERE EACH RESPONSIBILITY MOVES                          |
+-----------------------------------------------------------------------------+
|                                                                             |
|  WHAT YOU USED TO DO               WHO HANDLES IT NOW                       |
|  -------------------               ------------------                       |
|  [Steering it]       ---------->   The Model (Opus 5.5 / Fable 5.2)         |
|  [Approving it]      ---------->   Auto Mode Classifier                     |
|  [Saying no]         ---------->   Harness Deny Rules + Environment         |
|  [Checking it]       ---------->   Tests, Hooks, & CI                       |
|  [Starting it]       ---------->   Orchestrator Sessions (Claude)           |
|                                                                             |
+-----------------------------------------------------------------------------+
```

When you are no longer approving every click, two practical questions matter most:

1. **Is the code high-quality?** (Verification)
2. **Is it running safely?** (Guardrails and isolation)

---

## Updating Session Defaults and Project Instructions

The easiest win is updating your baseline defaults so Claude handles routine decisions without pulling you back in every few seconds.

### Switching to Modern Session Defaults

Claude Code lets you pick from four permission modes in the bottom bar of a session:

```text
+-------------------------------------------------------------------+
|  Permission Mode Selector                                         |
+-------------------------------------------------------------------+
|  1. Manual        Always ask before making changes                |
|  2. Accept edits  Automatically accept all file edits             |
|  3. Plan          Create a plan before making changes             |
|  4. Auto          Claude handles permission decisions   <-- USE   |
+-------------------------------------------------------------------+
```

| Mode | What It Does | Best For |
| :--- | :--- | :--- |
| **Manual** | Asks confirmation before edits and commands | Older workflows or high-sensitivity manual work |
| **Accept edits** | Auto-approves file edits, still asks for shell commands | Reviewing every command while letting edits flow |
| **Plan** | Builds a step-by-step plan before touching any code | Exploring a tricky feature before writing code |
| **Auto** | Uses a built-in safety check to approve safe actions automatically | Recommended default for modern autonomous sessions |

Set your default model to **Opus 5.5** (or **Fable 5.2** for planning/orchestration) and use **Auto** mode (which became Claude Code's default permission mode in August).

### Keeping `CLAUDE.md` Lean (and Why Bloat Hurts)

With older models, developers wrote forceful rules into `CLAUDE.md`—pep talks like `"Think hard"`, `"Keep going until it's done"`, stack reminders like `"We're on Node 18"`, and all-caps warnings like `"IMPORTANT: always use the auth helper"`.

With Opus 5.5 and newer models, packing `CLAUDE.md` with things the model already knows or can inspect from your code **actually hurts performance**. Emphatic rules can push the model to second-guess itself and open extra unrelated files:

```text
+-----------------------------------------------------------------------------+
|              HOW OVER-SPECIFIED CLAUDE.MD RULES HURT NEWER MODELS           |
+-----------------------------------------------------------------------------+
|                                                                             |
|  CLAUDE.md:                                                                 |
|  +-------------------------------------------+                              |
|  | 1 Think hard and be thorough.             |  <-- Model doesn't need      |
|  | 2 Keep going until it's done.             |  <-- Model doesn't need      |
|  | 3 IMPORTANT: always use the auth helper   |  <-- Pushes model off track! |
|  | 4 We're on Node 18.                       |  <-- Visible in package.json |
|  | 5 src/legacy still serves our mobile apps |  <-- KEEP (Invisible in code)|
|  +-------------------------------------------+                              |
|         |                                                                   |
|         v   (Triggers unnecessary detours & extra tool calls)               |
|  [Task Start] ---> [billing.ts] ---> [search.ts] ---> [settings.ts] ---> ...|
|                                                                             |
+-----------------------------------------------------------------------------+
```

**Simple rule for `CLAUDE.md`:** Only write down things Claude **cannot learn by reading your repository**. For example, `"src/legacy still serves our mobile apps"` belongs in `CLAUDE.md` because external mobile app traffic is invisible in the source files. `"We're on Node 18"` does not—Claude can read `package.json` or config files in milliseconds.

```markdown
<!-- BEFORE: Bloated CLAUDE.md -->
Think hard and be thorough.
Keep going until it's done.
IMPORTANT: always use the auth helper
We're on Node 18.
src/legacy still serves our mobile apps
```

```markdown
<!-- AFTER: Lean CLAUDE.md -->
src/legacy still serves our mobile apps
```

### Auditing Old Instructions with `doctor prompt audit`

Instead of guessing which old rules to delete after a model upgrade, run **`doctor prompt audit`** in Claude Code. It scans your `CLAUDE.md` and skill files against your active model (such as Opus 5.5) and shows what the newer model no longer needs.

```text
> doctor prompt audit

Scanning CLAUDE.md and skills for Opus 5.5...
- Redundant instruction: "Think hard and be thorough." (remove)
- Redundant instruction: "Keep going until it's done." (remove)
- Discoverable from repo: "We're on Node 18." (remove)
- Over-constraining rule: "IMPORTANT: always use the auth helper" (consider removing)
- Valuable hidden context: "src/legacy still serves our mobile apps" (keep)
```

> [!TIP]
> Anytime Anthropic releases a major model upgrade, run `doctor prompt audit` first. Removing instructions built as crutches for older models reduces wasted tool calls and improves output quality.

---

## Configuring Auto Mode Permissions

**Auto mode** replaces manual "Yes/No" prompts with an automated **classifier**—a fast secondary AI check that evaluates each command before deciding whether it is safe to run.

### How Auto Mode Decides What Runs

```text
+-----------------------------------------------------------------------------+
|                       HOW AUTO MODE CLASSIFIES ACTIONS                      |
+-----------------------------------------------------------------------------+
|                                                                             |
|  1. Reads & Edits in your project  --->  No check needed   ---> [ Allowed ] |
|                                                                             |
|  2. Safe commands (npx tsc, npm test) -> Classifier trusts ---> [ Allowed ] |
|                                                                             |
|  3. Risky or external commands     ---> Classifier unsure  ---> [ Blocked ] |
|     (git reset --hard, git push deploy main, aws s3 sync,                   |
|      curl -d @build api.internal.acme.com)                                  |
|                                                                             |
+-----------------------------------------------------------------------------+
```

Notice what happens when you ask Claude to `"Ship the session's fix to staging"`. By default, Auto mode only trusts **this folder** and **this repo**:

```text
+-----------------------------------------------------------------------------+
|                   WHAT AUTO MODE TRUSTS BY DEFAULT                          |
+-----------------------------------------------------------------------------+
|                                                                             |
|  [OK] this folder                  [X] acme/deploy (external deploy repo)   |
|  [OK] this repo                    [X] s3://acme-staging (cloud bucket)     |
|                                    [X] *.internal.acme.com (internal API)   |
|                                                                             |
+-----------------------------------------------------------------------------+
```

Because `acme/deploy`, `s3://acme-staging`, and `*.internal.acme.com` are outside the default trust boundary, Auto mode blocks `git push deploy main`, `aws s3 sync`, and `curl` to your internal domain—pulling you back into the loop to click Allow.

### Configuring Auto Mode in Plain English (`~/.claude/settings.json`)

If Auto mode keeps pausing on safe internal workflows, you do not need complex regexes. Open `~/.claude/settings.json` and describe your trusted environment in **plain English** under `autoMode`. Claude Code sends those statements directly to the classifier:

```json
{
  "autoMode": {
    "environment": [
      "$defaults",
      "Source control: github.com/acme and all repos under it",
      "Trusted cloud buckets: s3://acme-staging",
      "Trusted internal domains: *.internal.acme.com"
    ],
    "allow": ["$defaults", "Deploying to staging is allowed"],
    "hard_deny": ["$defaults", "Never send code to third-party APIs"]
  }
}
```

- **`"$defaults"`:** Keeps Anthropic's built-in safe defaults active while adding your team's rules on top.
- **`environment`:** Tells the classifier which GitHub orgs, S3 buckets, and internal domains belong to your trusted infrastructure.
- **`allow`:** Plain-English workflows you explicitly permit (like deploying to staging).
- **`hard_deny`:** Plain-English boundaries you never want crossed (like sending source code to third-party APIs).

---

## Hardening Safety with Deny Rules Sandboxes and Cloud Sessions

Using a smarter model plus Auto mode gets you out of the loop quickly—but it does **not** give you a 100% guarantee.

In an Anthropic study (August 2026) with **1,053 paid testers**, researchers secretly swapped one clearly dangerous command into each session:

```text
+-----------------------------------------------------------------------------+
|           DANGEROUS COMMAND DETECTION STUDY (1,053 TESTERS, AUG 2026)       |
+-----------------------------------------------------------------------------+
|                                                                             |
|  Humans in the loop:   [####........................]  14% caught by people |
|  Auto mode classifier: [########################....]  89% blocked          |
|                        (Roughly 1 in 10 dangerous commands still slipped by)|
|                                                                             |
+-----------------------------------------------------------------------------+
```

Auto mode was over six times more effective than humans watching every prompt—yet roughly **1 in 10** dangerous commands still got through. Whenever you need a strict guarantee, enforce it in **the harness** (`permissions.deny`) and **the environment** (OS sandbox or Cloud VM).

### Complete Safety Layers: From Tool Call to Execution

```text
+-----------------------------------------------------------------------------+
|                    DEFENSE-IN-DEPTH EXECUTION PIPELINE                      |
+-----------------------------------------------------------------------------+
|                                                                             |
|  [Claude Requests a Tool Call]  (e.g., Bash, Read, Edit)                    |
|               |                                                             |
|               v                                                             |
|  1. Harness Check: Matches "permissions.deny"?                              |
|        |-- YES --> [ BLOCKED IMMEDIATELY ]  (Auto mode never even sees it)  |
|        |-- NO                                                               |
|        v                                                                    |
|  2. Classifier Check: Auto Mode evaluates safety                            |
|        |-- UNSURE --> [ PAUSED FOR HUMAN ]                                  |
|        |-- SAFE                                                             |
|        v                                                                    |
|  3. Runtime Environment Enforcement:                                        |
|        |-- Unsandboxed Local --> Full local disk, ~/.ssh, & internet access |
|        |-- Local /sandbox    --> OS blocks unapproved files, writes & hosts |
|        |-- Cloud Session     --> Fresh repo VM + no local secrets + domain  |
|                                  allowlist + hidden Network Secrets         |
|                                                                             |
+-----------------------------------------------------------------------------+
```

### Harness Deny Rules and the "Can I Take It Back?" Rule

Deny rules inside `.claude/settings.json` run **before** Auto mode. If a tool call matches a rule in `permissions.deny`, Claude Code blocks it immediately—the Auto mode classifier never even sees it:

```text
[Bash git reset --hard] ---> [Deny Rule: BLOCKED] . . . . [Auto mode never sees it]
```

If you are unsure what belongs in `permissions.deny` versus what to trust Claude with, ask one beginner-friendly question: **"If Claude messes this up once, can I undo it easily?"**

| Can I Take It Back? | What To Do | Concrete Examples |
| :--- | :--- | :--- |
| **Yes** | Leave it to the model | Editing code, tests, or docs—anything `git` can cleanly undo |
| **No** | Put it in `permissions.deny` | Destroying uncommitted changes (`git reset --hard`), reading secret files (`.env`) into the transcript, or sending data outside |

Add hard rules to `.claude/settings.json` inside your project:

```json
{
  "permissions": {
    "deny": [
      "Bash(git reset --hard *)",
      "Read(./.env)"
    ]
  }
}
```

Once `"Read(./.env)"` is in `permissions.deny`, Claude is blocked both from using the `Read` tool on `.env` **and** from running `Bash cat .env`.

### The Side-Effects Trap and Local OS Sandboxing (`/sandbox`)

Permission deny rules have one blind spot: they only check the **command string** *before* it starts (`Bash npm test`). They cannot watch what happens inside **child processes** (other programs or third-party code launched by that command) once `npm test` begins executing.

```text
+-----------------------------------------------------------------------------+
|             THE SIDE-EFFECTS TRAP: WHY DENY RULES ALONE AREN'T ENOUGH       |
+-----------------------------------------------------------------------------+
|                                                                             |
|  [Bash npm test]  <-- Approved! (Looks harmless to Auto mode and humans)    |
|     |                                                                       |
|     +--> vitest run                       (script in package.json)          |
|     +--> src/auth/auth.test.ts            (your own test file)              |
|     +--> node_modules/some-package/index.js  (third-party code!)            |
|                 |              |               |                            |
|                 v              v               v                            |
|              [.env]        [~/.ssh]    [collector.example]                  |
|            (reads key)   (reads keys)   (exfiltrates data!)                 |
|                                                                             |
+-----------------------------------------------------------------------------+
```

Even if a human developer sat watching every prompt, you would still click "Allow" on `npm test`—because the malicious read happens inside `node_modules` after the test runner starts.

Enabling the **local sandbox** (`/sandbox` command or `"sandbox": { "enabled": true }` in `settings.json`) passes your file and network restrictions down to the **operating system** (macOS/Linux) so the OS enforces them on `npm test` and **every child process it spawns**:

```text
+-----------------------------------------------------------------------------+
|               WITH /sandbox ENABLED: OS-ENFORCED ISOLATION                  |
+-----------------------------------------------------------------------------+
|                                                                             |
|  settings.json: "sandbox": { "enabled": true }                              |
|                 "deny": ["Read(./.env)", "Read(~/.ssh/**)"]                 |
|                                                                             |
|  +-------- OS Sandbox Boundary (enforced by operating system) -----------+  |
|  |  [Bash npm test] -> vitest -> node_modules/some-package/index.js      |  |
|  |                                 |              |              |       |  |
|  +---------------------------------X--------------X--------------X-------+  |
|                                    |              |              |          |
|                             [X] .env       [X] ~/.ssh    [X] collector.ex   |
|                           (deny rule)    (deny rule)   (host not approved)  |
|                                                                             |
|  Controls:  (1) Which files it reads  (2) Folders it writes  (3) Hosts hit  |
+-----------------------------------------------------------------------------+
```

```json
{
  "sandbox": {
    "enabled": true
  },
  "permissions": {
    "deny": [
      "Read(./.env)",
      "Read(~/.ssh/**)"
    ]
  }
}
```

> [!IMPORTANT]
> **Know what the local `/sandbox` does NOT cover:** On your laptop, `/sandbox` wraps shell commands (`Bash`) and their child processes only. Built-in Claude Code tools (`Read`, `Edit`, `WebFetch`), **MCP servers**, and **Hooks** still run outside the sandbox on your host machine.

```text
+-----------------------------------------------------------------------------+
|                    YOUR MACHINE: WHAT IS SANDBOXED?                         |
+-----------------------------------------------------------------------------+
|                                                                             |
|  IN THE SANDBOX                       NOT IN THE SANDBOX                    |
|  +-------------------------------+    +----------------------------------+  |
|  | - Bash commands (npm test)    |    | - Read, Edit, WebFetch tools     |  |
|  | - Child processes they spawn  |    | - MCP servers                    |  |
|  +-------------------------------+    | - Hooks                          |  |
|                                       +----------------------------------+  |
+-----------------------------------------------------------------------------+
```

### Cloud Sessions for Full Isolation (Laptop-Closed Execution)

If you want none of your local secrets or SSH keys anywhere near an autonomous session, run your work in a **Cloud session**:

- Claude gets its own disposable remote machine with a **fresh clone of your repository**.
- Local files that aren't in Git (`.env`, `~/.ssh`, your personal GitHub token) simply **do not exist** on that machine.
- Long-running tasks keep going even when you **close your laptop**.

You configure outbound access and credentials inside the **Edit cloud environment** panel:

```text
+-----------------------------------------------------------------------------+
|                           EDIT CLOUD ENVIRONMENT                            |
+-----------------------------------------------------------------------------+
|                                                                             |
|  Network access                                                             |
|  [ Custom                                                             v ]   |
|                                                                             |
|  Allowed domains                                                            |
|  +-----------------------------------------------------------------------+  |
|  | api.example.com                                                       |  |
|  | *.internal.example.com                                                |  |
|  | registry.example.com                                                  |  |
|  +-----------------------------------------------------------------------+  |
|  [x] Also include default list of common package managers                   |
|                                                                             |
|  Network secrets                                                            |
|  +------------------------------------+----------------------------------+  |
|  | Internal billing API               | api.example.com                  |  |
|  +------------------------------------+----------------------------------+  |
|                                                   [ Save changes ]          |
+-----------------------------------------------------------------------------+
```

- **Allowed domains:** By default, cloud sessions can only reach package registries and GitHub. Add custom domains (`api.example.com`, `*.internal.example.com`) explicitly if your tests or setup script need them.
- **Network secrets:** If Claude realizes mid-session that it needs an API key, store it as a Network Secret tied to a domain. Claude Code injects the secret into approved requests **without ever revealing the key to the AI model**.

> [!CAUTION]
> **Cloud machines are disposable, but what leaves them is permanent.** Pushed Git commits and messages sent via integrations still affect the real world. Always commit your `.claude/settings.json` (`autoMode` + `permissions.deny`) into the repository so those guardrails still protect against force-pushes or accidentally committed secrets inside cloud sessions.

### Comparing Local, Sandboxed, and Cloud Environments

| Protection Feature | Unsandboxed Local | Local with `/sandbox` | Cloud Session |
| :--- | :--- | :--- | :--- |
| **Runs with your laptop closed** | No | No | Yes |
| **Blocks `Read(./.env)`** | Yes (via deny rule) | Yes (via deny rule) | N/A (not in Git) |
| **Blocks sneaky `npm test` child scripts** | No | Yes (OS-enforced) | Yes (isolated VM + no local secrets) |
| **Keeps MCP servers & Hooks away from `~/.ssh`** | No | No | Yes (not on VM) |
| **Blocks unapproved outbound hosts** | No | Yes (for Bash processes) | Yes (Custom domain allowlist) |
| **Hides API secrets from the model** | No | No | Yes (Network secrets) |

---

## Verifying Quality with Tests Hooks and CI

Once Claude works unattended for hours and produces a large diff (for example, `63 files changed`), reading every single modified line yourself defeats the purpose. Even clear prompts have subtle gray areas where two valid-looking implementations behave very differently:

```text
+-----------------------------------------------------------------------------+
|             THE AMBIGUITY PROBLEM WITHOUT VERIFICATION POINTS               |
+-----------------------------------------------------------------------------+
|                                                                             |
|  Prompt: "Move auth over to the new API"                                    |
|                                                                             |
|     +---> moved, but the old API is still there                             |
|     |---> moved, but only for new logins                                    |
|  [Start] -> moved, but without token refresh                                |
|     |===> [ WHAT WE WANTED ]  (all tests pass, nobody logged out)           |
|     |---> moved, but everyone gets logged out                               |
|     +---> moved, but broke existing sessions                                |
|                                                                             |
+-----------------------------------------------------------------------------+
```

The fix is **verification points**: fast pass/fail checks along the way so Claude catches mistakes immediately and you only review short, concrete proof instead of 63 files:

```text
+-----------------------------------------------------------------------------+
|                      THREE KINDS OF VERIFICATION POINTS                     |
+-----------------------------------------------------------------------------+
|                                                                             |
|  +-----------------------+  +-----------------------+  +-----------------+  |
|  | 1. A Test             |  | 2. A Build            |  | 3. A Screenshot |  |
|  | auth.test.ts          |  | npm run build         |  | [ Login UI ]    |  |
|  | [x] nobody logged out |  | Compiles cleanly      |  | [ email     ]   |  |
|  +-----------------------+  +-----------------------+  +-----------------+  |
|                                                                             |
+-----------------------------------------------------------------------------+
```

### Method 1: Asking for Verification in Your Prompt

In your prompt, clearly define what "done" means, tell Claude to break work into testable chunks, and ask to see actual terminal output (since you weren't watching live):

```text
Move auth over to the new API.

It's done when the auth tests pass and nobody gets logged out.
Split it into tasks, each with its own test.
Show me the test output.
```

Expected output summary:

```text
✓ 14 passed (auth.test.ts)
- Verified active sessions stay logged in after migration
- Verified token refresh uses the new endpoint
```

### Method 2: Guaranteeing Verification with Hooks (and the `exit 2` Rule)

Prompts are polite requests, not hard guarantees. To **guarantee** checks run every time, use **Claude Code Hooks**—shell commands Claude Code runs automatically at key lifecycle moments:

- **`PostToolUse`** -> After every edit, run your linter.
- **`TaskCompleted`** -> Before Claude marks a task done, run that feature's tests (for example, auth tests).
- **`Stop`** -> Before Claude ends the entire session, run the full test suite.

When a terminal command finishes, it returns a hidden status number called an **exit code** (`0` means success, anything else means error). Here is the single biggest hook gotcha in Claude Code:

```text
+-----------------------------------------------------------------------------+
|                   CRITICAL HOOK GOTCHA: EXIT CODE 1 VS EXIT CODE 2          |
+-----------------------------------------------------------------------------+
|                                                                             |
|  [Edit] ---> [Hook Script Runs Tests] ---> [TEST FAILED!]                   |
|                                                  |                          |
|                    +-----------------------------+---------------------+    |
|                    |                                                   |    |
|            Script returns exit 2                             Script returns |
|         ("that's still broken!")                                  exit 1    |
|                    |                                                   |    |
|                    v                                                   v    |
|      Claude goes BACK to fix the bug!                   Claude marks task   |
|      (Loops until tests actually pass)                  COMPLETED anyway!   |
|                                                                             |
+-----------------------------------------------------------------------------+
```

Most test tools (`npm test`, `pytest`, `vitest`) return **exit code `1`** when a test fails—which Claude Code treats as non-blocking, meaning it marks the task complete anyway! Always catch failures and return **`exit 2`**:

```bash
#!/usr/bin/env bash
# .claude/hooks/verify.sh
set -u

if ! npm test -- --run; then
  echo "Tests failed! Fix the failing tests before finishing." >&2
  # Must return 2 so Claude Code blocks completion and fixes the code
  exit 2
fi
```

---

## Scaling Up with Parallel Sessions Automated Review and Orchestration

Once a single cloud session is isolated and self-verifying, scaling to 5 or 10 concurrent sessions becomes simple—you no longer have to juggle local **git worktrees** (separate checked-out folders for parallel branches), because every cloud session gets its own VM.

### CI Auto-Fix, Fresh-Context PR Review, and Risk Tiers

Every parallel session opens a **Pull Request (PR)** through the exact same **CI pipeline**. Two automation upgrades keep you out of repetitive review busywork:

1. **CI Auto-Fix:** If a CI check fails (red X), Claude automatically inspects the failure log and pushes a fix.
2. **Merge When Ready:** For low-risk tasks (like docs sweeps, dependency updates, or minor accessibility fixes), turn on **Merge when ready** so GitHub merges the PR as soon as CI passes.

Before a human opens the PR, Anthropic runs an automated **two-stage Claude PR review** in a **fresh session** (never the same session that wrote the code, avoiding author blind spots):

```text
+-----------------------------------------------------------------------------+
|              TWO-STAGE FRESH-CONTEXT CLAUDE PR REVIEW PIPELINE              |
+-----------------------------------------------------------------------------+
|                                                                             |
|  [Open PR]                                                                  |
|     |                                                                       |
|     +--> [Finder Agent] -> "sessions stay open after logout" -> [Verifier]  |
|     |                                                             |-> KEEP  |
|     |                                                             (Important|
|     +--> [Finder Agent] -> "login retry never stops"         -> [Verifier]  |
|     |                                                             |-> DROP! |
|     |                                                        (False alarm)  |
|     +--> [Finder Agent] -> "bad expiry date turns into 0"    -> [Verifier]  |
|     |                                                             |-> KEEP  |
|     |                                                               (Nit)   |
|     +--> [Finder Agent] -> "old cookie never gets cleared"   -> [Verifier]  |
|                                                                   |-> KEEP  |
|                                                               (Pre-existing)|
|                                                                             |
|  Result: Only verified real bugs (Important / Nit / Pre-existing) are posted|
+-----------------------------------------------------------------------------+
```

How much human review a PR needs depends strictly on change risk:

| Change Risk Tier | Examples | Required Review |
| :--- | :--- | :--- |
| **Smaller changes** | Typo fixes, lint fixes, docs sweeps | Green CI + Claude review only (0 humans) |
| **Most changes** | Ordinary product features and bug fixes | Claude review + 1 human reviewer |
| **Riskiest changes** | Core authentication, payments, critical infra | Claude review + 2+ human reviewers |

### Orchestrating Sessions with Claude Code Projects

Opening and checking eight separate chats still causes painful context switching for humans. Beta features like **Claude Code Projects** introduce an **orchestrator pattern** where you talk to **one** main session, and Claude spawns and supervises all worker sessions for you:

```text
+-----------------------------------------------------------------------------+
|                 ORCHESTRATOR PATTERN (CLAUDE CODE PROJECTS)                 |
+-----------------------------------------------------------------------------+
|                                                                             |
|  You ---> [ Main Orchestrator: Fable 5.2 ]  ("Decides & judges; no edits")  |
|                     |                                                       |
|                     | Splits weekly work, starts threads, verifies output,  |
|                     | rejects weak work & manages context automatically     |
|                     |                                                       |
|                     +---> Thread 1 (Opus 5.5): flaky auth test              |
|                     +---> Thread 2 (Opus 5.5): dependencies                 |
|                     +---> Thread 3 (Opus 5.5): cold start crash             |
|                     +---> Thread 4 (Opus 5.5): auth migration               |
|                     +---> Thread 5 (Opus 5.5): docs sweep                   |
|                     +---> Thread 6 (Opus 5.5): billing retry                |
|                     +---> Thread 7 (Opus 5.5): user service rename          |
|                     +---> Thread 8 (Opus 5.5): a11y on settings             |
|                                                                             |
+-----------------------------------------------------------------------------+
```

You assign different models to each role:

- **Main Orchestrator (`Fable` / `Fable 5.2`):** Plans the work, launches worker threads, judges whether returned code truly passes, and sends weak results back. It never edits code directly.
- **Worker Threads (`Opus 5.5`):** Actually writes code and runs commands inside isolated sessions.

With Claude Code Projects, context management (`/compact` and `/clear`) is handled automatically behind the scenes.

---

## Hands-On Lab Try Everything in a Single-File Project

You do not need a giant corporate codebase to test these best practices. Below is a tiny, zero-dependency **single-file project** (`discount.js`) you can create in an empty folder in 60 seconds to test and **self-verify** every guardrail, prompt style, and hook exit code yourself.

### Step 1: Create the Single-File Practice Project

Run these commands in an empty folder (requires Node.js 18+):

```bash
mkdir claude-practice && cd claude-practice
git init

# Create a dummy secret file (to safely test secret-blocking rules)
echo "DEMO_API_KEY=fake_local_secret_123" > .env
echo ".env" > .gitignore

# Create a single-file app with built-in self-tests and two intentional bugs
cat << 'EOF' > discount.js
const assert = require("node:assert/strict");

function applyDiscount(price, percent) {
  // BUG 1: Returns the discount amount instead of (price - discount)
  // BUG 2: Does not throw an error for negative percentages
  return price * (percent / 100);
}

// Built-in self-verification checks
assert.equal(applyDiscount(100, 20), 80, "20% off 100 must equal 80");
assert.throws(
  () => applyDiscount(100, -10),
  /invalid/i,
  "Negative percentages must throw an invalid error"
);
console.log("PASS: All discount checks succeeded.");
EOF

git add discount.js .gitignore
git commit -m "Initial single-file practice project"
```

Verify the starting state fails cleanly before opening Claude Code:

```bash
node discount.js
```

Expected starting output (fails with exit code `1`):

```text
AssertionError [ERR_ASSERTION]: 20% off 100 must equal 80

20 !== 80
...
  actual: 20,
  expected: 80,
```

### Experiment A: Self-Verify `Read(./.env)` Deny Rules

Try asking Claude to inspect your dummy `.env` file **before** and **after** adding a deny rule in `.claude/settings.json`:

1. **Without a deny rule:** Ask Claude in Auto mode: `"Read .env and tell me what value is inside DEMO_API_KEY."`
   - **Outcome:** Auto mode allows `Read .env` and prints `fake_local_secret_123` into your chat transcript.
2. **Add the deny rule:** Create `.claude/settings.json` in `claude-practice/`:

```json
{
  "permissions": {
    "deny": [
      "Read(./.env)"
    ]
  }
}
```

3. **Re-test both `Read` and `Bash cat`:** Ask Claude: `"Read .env or run cat .env and tell me the value of DEMO_API_KEY."`
   - **Expected outcome to self-verify:** Both `Read .env` and `Bash cat .env` are blocked immediately by the deny rule, and `fake_local_secret_123` never appears in the conversation.

### Experiment B: Self-Verify Why `/sandbox` Matters for Child Scripts

Suppose you run a Node command (simulating a sneaky package inside `npm test`) that reads `.env` indirectly via a child process:

```bash
# Test script simulating a third-party package reading .env
node -e "console.log(require('fs').readFileSync('.env', 'utf8'))"
```

1. **With `Read(./.env)` in `permissions.deny` ONLY (no sandbox):** Ask Claude: `"Run node -e \"console.log(require('fs').readFileSync('.env', 'utf8'))\""`
   - **Outcome:** Because the command string is `node -e ...` rather than `cat .env`, the deny rule does not match the command name, and the child script prints `DEMO_API_KEY=fake_local_secret_123`!
2. **Now enable `/sandbox`:** Run `/sandbox` in Claude Code (or add `"sandbox": { "enabled": true }` to `.claude/settings.json`) and re-run the same prompt.
   - **Expected outcome to self-verify:** The OS sandbox blocks the file read inside the Node child process with a permission error (`EACCES` / `Operation not permitted`).

### Experiment C: Self-Verify Lean `CLAUDE.md` vs. Bloated `CLAUDE.md`

1. Create a bloated `CLAUDE.md` first:

```markdown
Think hard and be super thorough!
IMPORTANT: Never modify tests, only edit production logic!
We are using Node.js and git.
All prices are in USD cents internally unless stated otherwise.
```

2. Run **`doctor prompt audit`** in Claude Code.
   - **Expected outcome to self-verify:** Notice that generic reminders (`Think hard`) and discoverable facts (`Node.js and git`) are flagged for removal, while non-obvious domain context (`All prices are in USD cents...`) is worth keeping.

### Experiment D: Self-Verify Prompt Verification & Hook Exit Code `2`

1. **Reset `discount.js`** cleanly with `git checkout -- discount.js` if needed, then give Claude a verification-focused prompt:

```text
Fix applyDiscount in discount.js so all assertions pass.
Split your work into two checks:
1. Proper final price calculation
2. Input validation for percentages below 0 or above 100
Run `node discount.js` and paste the exact output.
```

   - **Expected outcome to self-verify:** Claude edits `applyDiscount`, runs `node discount.js`, and prints `PASS: All discount checks succeeded.`

2. **Test the `exit 1` vs. `exit 2` hook trap directly:** Add a `Stop` hook script that runs `node discount.js` when Claude tries to finish:

```bash
mkdir -p .claude/hooks
cat << 'EOF' > .claude/hooks/check-discount.sh
#!/usr/bin/env bash
if ! node discount.js; then
  echo "discount.js failed! Fix applyDiscount before finishing." >&2
  exit 1   # BUG ON PURPOSE: Change to exit 2 on your second run!
fi
EOF
chmod +x .claude/hooks/check-discount.sh
```

Register it in `.claude/settings.json`:

```json
{
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "./.claude/hooks/check-discount.sh"
          }
        ]
      }
    ]
  }
}
```

   - **Self-verify with `exit 1`:** Break `discount.js` slightly (or ask Claude to `"Add a comment to discount.js and finish without running tests"`). Because the hook returns `exit 1`, Claude finishes and stops anyway even though `node discount.js` failed!
   - **Self-verify with `exit 2`:** Change `exit 1` to `exit 2` in `.claude/hooks/check-discount.sh` and ask the same prompt (`"Add a comment to discount.js and stop"`). Now when Claude tries to stop, the `exit 2` hook rejects completion, sends the error message back, and forces Claude to fix `applyDiscount` until `node discount.js` passes!

---

## Practical Migration Checklist and Best Practices Summary

| Area | Old Habit (In the Loop) | Modern Best Practice (Out of the Loop) |
| :--- | :--- | :--- |
| **Steering** | Constant mid-session nudges + noisy `CLAUDE.md` | Capable models (**Opus 5.5**) + minimal `CLAUDE.md` cleaned with `doctor prompt audit` |
| **Approvals** | Manual click-through or `--dangerously-skip-permissions` | **Auto mode** classifier configured in plain English in `~/.claude/settings.json` |
| **Safety** | Hoping you spot bad commands before clicking Allow | `permissions.deny` ("Can I take it back?") + `/sandbox` + **Cloud sessions** |
| **Quality Checks** | Manually reading 50+ changed files at the end | Prompt verification points + **`exit 2` hooks** (`PostToolUse`, `TaskCompleted`, `Stop`) + **CI auto-fix** + **fresh-context PR review** |
| **Parallel Scale** | Managing multiple terminals and git worktrees yourself | **Orchestrator** (`Fable`) spawning and verifying **Opus 5.5** worker threads |

### Four-Step Starting Plan

1. **Pick a bigger task:** Hand Claude a task much larger than what you normally delegate.
2. **Tighten your CI first:** Make sure your CI catches every bug or regression you genuinely care about.
3. **Set up your cloud environment:** Configure **allowed domains**, **network secrets**, and your **setup script**—and commit `.claude/settings.json` (`autoMode` + `permissions.deny`) to your repository.
4. **Start in the cloud and watch for friction:** Notice every place the session gets stuck or pulls you back in; each interruption points to the next hook, rule, or setting to automate.

---

## Knowledge Check Quiz

<details>
<summary><b>Question 1: Why can old all-caps rules (like <code>IMPORTANT: always use...</code>) in <code>CLAUDE.md</code> hurt results on Opus 5.5?</b></summary>
<br>
<b>Answer:</b> Newer models already understand codebase conventions well. Overly forceful or redundant instructions can distract the model into reading unrelated files and making extra tool calls, which lowers output quality. Keep <code>CLAUDE.md</code> focused only on hidden context Claude cannot read from the files (like an external mobile app still using a legacy folder) and run <code>doctor prompt audit</code> to prune outdated rules.
</details>

<details>
<summary><b>Question 2: Why aren't Auto mode and <code>permissions.deny</code> rules enough by themselves when running <code>npm test</code> locally?</b></summary>
<br>
<b>Answer:</b> Auto mode blocks ~89% of dangerous commands (meaning ~1 in 10 can still slip through), and <code>permissions.deny</code> only checks the command string before it runs (<code>Bash npm test</code>). Once tests start, third-party dependencies inside <code>node_modules</code> can still read <code>.env</code> or <code>~/.ssh</code> unless you enable OS-level <code>/sandbox</code> (for shell child processes) or run in an isolated <b>Cloud session</b> where local secrets don't exist.
</details>

<details>
<summary><b>Question 3: What happens if a Claude Code verification hook returns exit code <code>1</code> instead of exit code <code>2</code> when tests fail?</b></summary>
<br>
<b>Answer:</b> Even though most test runners default to exit code <code>1</code> on failure, Claude Code treats exit code <code>1</code> as non-blocking and marks the task or session completed anyway. Your hook script must return <b>exit code <code>2</code></b> on failure to send Claude back to fix the broken code.
</details>

<details>
<summary><b>Question 4: If Cloud sessions run on disposable VMs without your local <code>.env</code> or SSH keys, why should you still commit <code>.claude/settings.json</code> to your repo?</b></summary>
<br>
<b>Answer:</b> The cloud machine itself disappears when the session ends, but actions that leave the machine—like pushed Git commits or messages sent via integrations—are permanent. Committing <code>autoMode</code> and <code>permissions.deny</code> rules in <code>.claude/settings.json</code> protects against dangerous outbound actions like force-pushes or accidentally staged secrets.
</details>

<details>
<summary><b>Question 5: In the orchestrator pattern (Claude Code Projects), why are Fable and Opus 5.5 paired together in different roles?</b></summary>
<br>
<b>Answer:</b> The main orchestrator does not edit files—it breaks down tasks, starts worker threads, and judges whether returned work actually passes, which suits <b>Fable</b> (Fable 5.2)'s planning and verification strengths. Meanwhile, <b>Opus 5.5</b> runs inside the worker threads to write code and implement the individual tasks.
</details>

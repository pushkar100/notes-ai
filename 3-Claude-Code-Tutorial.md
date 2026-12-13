# Claude Code Tutorial

A practical, beginner-friendly guide to learning and mastering **Claude Code**—Anthropic's terminal-based AI coding agent—on macOS. Whether you are building your first project or shipping production code with a team, these notes walk you through every core feature, real-world workflow, sample prompt, and engineering habit needed to stay productive and in control.

## Table of Contents

- [What Is Claude Code & How It Works](#what-is-claude-code--how-it-works)
- [Installing & Setting Up Claude Code on macOS](#installing--setting-up-claude-code-on-macos)
- [Project Memory with CLAUDE.md & /init](#project-memory-with-claudemd--init)
- [Keeping CLAUDE.md Lean with Claude Rules (.claude/rules/)](#keeping-claudemd-lean-with-claude-rules-clauderules)
- [Local & Personal Files in Team Repositories](#local--personal-files-in-team-repositories)
- [Managing Context & Keeping Sessions Sharp](#managing-context--keeping-sessions-sharp)
- [Built-in Tools, Permissions & Claude Hooks](#built-in-tools-permissions--claude-hooks)
- [Deep Dive: Mastering Plan Mode & Extended Thinking](#deep-dive-mastering-plan-mode--extended-thinking)
- [Skills vs. Custom Slash Commands](#skills-vs-custom-slash-commands)
- [Extending Claude Code with MCP Servers & Plugins](#extending-claude-code-with-mcp-servers--plugins)
- [Subagents & Parallel Review Pipelines](#subagents--parallel-review-pipelines)
- [Automating GitHub Issues & Pull Requests](#automating-github-issues--pull-requests)
- [Git Hooks + AI Quality Gates (pre-commit & pre-push)](#git-hooks--ai-quality-gates-pre-commit--pre-push)
- [AI Workflow Setup for Existing (Legacy) Codebases](#ai-workflow-setup-for-existing-legacy-codebases)
- [AI Workflow Setup for New (Greenfield) Codebases](#ai-workflow-setup-for-new-greenfield-codebases)
- [Disciplined AI-Assisted Engineering (Not Vibe Coding)](#disciplined-ai-assisted-engineering-not-vibe-coding)
- [macOS Quick Reference & Shortcuts Cheat Sheet](#macos-quick-reference--shortcuts-cheat-sheet)

---

## What Is Claude Code & How It Works

**Claude Code** is an AI-powered **agentic coding assistant** that lives directly in your macOS terminal. Unlike editor-only assistants that stay locked inside one IDE, Claude Code runs from your shell and integrates into whatever editor you already use (VS Code, Cursor, Neovim, JetBrains) without forcing you to switch workflows.

```text
+-------------------------------------------------------------------+
|                        macOS TERMINAL                             |
|                                                                   |
|   You (Developer)  <--->  Claude Code CLI (`claude`)              |
|                              |                                    |
|       +----------------------+----------------------+             |
|       |                      |                      |             |
|       v                      v                      v             |
|  Built-in Tools         MCP Servers            Subagents          |
|  (Read, Edit, Bash,     (Context7,             (Isolated AI       |
|   Glob, Grep, Git)       Playwright, Figma)     specialists)      |
+-------|----------------------|----------------------|-------------+
        v                      v                      v
  Your Local Repo       Docs, Browsers & APIs   Focused Subtasks
  & IDE Diff Viewer     (External Context)      (Reviews, Audits)
```

### Why Engineers Use It

- **Whole-repo comprehension:** Searches files, follows imports, and reads configs across multi-file projects without you manually copying and pasting snippets into a browser chat.
- **Real terminal execution:** Runs tests (`npm run test`, `pytest`), linters, builds, dev servers, and Git commands (`checkout`, `diff`, `commit`, merge conflicts)—asking your permission before mutating files or running commands.
- **Tight macOS IDE integration:** Pairs with VS Code to preview diffs side-by-side, share selected editor lines automatically, and stay aware of open tabs.
- **GitHub automation:** Responds to `@claude` mentions on GitHub issues and automatically reviews pull requests.

> [!IMPORTANT]
> **Collaborative engineering, NOT "vibe coding":** The best way to use Claude Code is as a fast pair programmer where **you stay in the loop**. Never ask AI to build an entire application unsupervised in one giant prompt—that produces hidden bugs, bloated code, and technical debt you cannot easily debug later. Work in small, verifiable steps and inspect every diff.

---

## Installing & Setting Up Claude Code on macOS

### Installation

Anthropic recommends installing Claude Code on macOS via the **native installer** (which auto-updates in the background and requires no Node.js runtime) or **Homebrew**.

```bash
# Option 1: Official native macOS installer (Recommended)
curl -fsSL https://claude.ai/install.sh | bash

# Option 2: Homebrew Cask
brew install --cask claude-code
```

> [!NOTE]
> **Legacy `npm` install deprecated:** Older setups used `npm install -g @anthropic-ai/claude-code`. Global `npm` installs are now deprecated due to Node version mismatches and permission conflicts. If you already have an `npm` installation, run `/migrate-installer` inside Claude Code to move cleanly to the native binary.

### First Run & Onboarding

Open your Mac terminal (or VS Code's integrated terminal), `cd` into a project, and start `claude`:

```bash
cd ~/projects/my-app
claude
```

First-time setup walks through four quick steps:

1. **Pick a terminal theme** (change anytime via `/theme`): Dark mode, Light mode, Colorblind-friendly Dark/Light, or ANSI-only Dark/Light.
2. **Sign in:**
   - **Claude subscription (Pro or Max):** Opens browser OAuth login and uses your rolling usage allowance. (Free claude.ai web accounts do not include Claude Code.)
   - **Anthropic Console account:** Pay-as-you-go API token billing.
3. **Trust the folder:** Claude asks *"Do you trust the files in this folder?"* before inspecting anything—this protects you from prompt injection in untrusted codebases.
4. **Enable multiline prompts (`/terminal-setup`):** Run `/terminal-setup` so **`Shift+Enter`** inserts a newline instead of immediately submitting your prompt.

> [!TIP]
> **VS Code `Shift+Enter` Conflict:** If VS Code already has a custom `Shift+Enter` keybinding in your `keybindings.json`, `/terminal-setup` prints the exact file path and asks you to remove that conflict before installing Claude's newline binding.

### VS Code Integration on macOS

When you start `claude` inside VS Code's integrated terminal, it automatically detects VS Code and installs the **Claude Code for VS Code** extension (`anthropic.claude-code`). Look for **`IDE connected`** in the status bar:

- **Visual Diff Viewer:** Proposed edits open side-by-side inside VS Code tabs so you can review changes line by line before accepting.
- **Active Selection Context:** Highlighting lines in VS Code feeds those exact lines straight into Claude's prompt (`12 lines selected`).
- **Send Selection Shortcut:** Press **`Option+Cmd+K`** in VS Code to insert the highlighted file and line range right into your Claude prompt.

### Sample First Session: Explore Safely on a Branch

**Sample Prompt 1 (Orient yourself in a repo):**
```text
> Can you give me a quick summary of what this project does, its tech stack, and how tests are run?
```

**Expected Outcome:** Claude silently runs read-only tools (`LS`, `Read(README.md)`, `Read(package.json)`) without asking permission and returns a structured summary of the app, frameworks, and scripts.

**Sample Prompt 2 (Create a safe branch before editing):**
```text
> Switch to a new git branch called claude-edits so we don't touch main.
```

**Expected Outcome:** Claude prepares `Bash(git checkout -b claude-edits)`, pauses to ask for your confirmation, runs it once approved, and switches your local branch safely.

---

## Project Memory with `CLAUDE.md` & `/init`

Every fresh Claude Code session starts with an empty chat history—**except** for your project's **`CLAUDE.md`** file, which Claude automatically reads at startup. Think of `CLAUDE.md` as a concise engineering onboarding doc for your AI teammate.

### Generating a Starter File with `/init`

Inside an existing repository, run:

```text
> /init
```

Claude scans your folder layout, `package.json` / `pyproject.toml`, test setup, linter configs, and existing docs, then asks to create `./CLAUDE.md`.

**Sample `CLAUDE.md` (Next.js + TypeScript project):**

```markdown
# CLAUDE.md

This file provides guidance to Claude Code when working in this repository.

## Development Commands

- `npm run dev` - Start development server with Turbopack
- `npm run build` - Build production application
- `npm run lint` - Run Next.js linting
- `npm run test` - Run Vitest unit tests

## Architecture Overview

- **Framework:** Next.js 15 (App Router) + React 19 + TypeScript
- **Styling:** Tailwind CSS v4 with CSS theme variables in `src/app/globals.css`
- **Testing:** Vitest + React Testing Library (`src/test/setup.ts`)
- **CMS:** Hygraph GraphQL (`HYGRAPH_ENDPOINT`); sanitize CMS HTML with DOMPurify

## Project Structure

src/
├── app/                   # App Router pages (`/blog`, `/preview`)
├── components/            # Reusable React components (`ui/Button`, etc.)
├── hooks/                 # Custom React hooks
└── lib/                   # GraphQL queries, types, sanitization helpers

## Development Notes

- Use the `@/*` path alias for `src/` imports.
- When creating new page components, add a link in the header navigation.
  Do NOT add header links for standalone UI or drop-in components.
```

### Memory Hierarchy Overview

| Memory Level | macOS Path | Shared? | Purpose |
| :--- | :--- | :--- | :--- |
| **Enterprise policy** | `/Library/Application Support/ClaudeCode/CLAUDE.md` | Organization-wide | Company-wide compliance and security rules |
| **Project memory** | `./CLAUDE.md` (or `./.claude/CLAUDE.md`) | Team (via Git) | Project architecture, commands, shared rules |
| **Modular project rules** | `./.claude/rules/*.md` | Team (via Git) | Topic- or path-scoped guidelines (prevents bloat) |
| **User global memory** | `~/.claude/CLAUDE.md` | Personal (all projects) | Your personal coding preferences across all repos |
| **Personal global rules** | `~/.claude/rules/*.md` | Personal (all projects) | Your reusable personal rules (supports symlinks) |

> [!NOTE]
> **Editing Memory Today (`/memory` vs. Legacy `#`):**
> Use **`/memory`** to inspect and open any memory file in your editor, edit `CLAUDE.md` directly, or simply tell Claude in plain English *"Remember that we always place new hooks in `src/hooks/` and write Vitest tests."* (Note: The older `# <rule>` quick-memory prefix is discontinued.)

### Sample Prompt & Outcome: Testing `CLAUDE.md` Boundaries

**Sample Prompt:**
```text
> Create a `useTheme` hook in `src/hooks/` that persists light/dark preference in `localStorage`. Do NOT wire it into any components yet!
```

**Expected Outcome:** Because `CLAUDE.md` lists `src/hooks/` and your prompt explicitly sets a boundary, Claude creates `src/hooks/useTheme.ts` cleanly without over-eagerly editing `DarkModeToggle.tsx` or `layout.tsx`.

> [!TIP]
> **Two Big `CLAUDE.md` Habits:**
> 1. **Update it whenever Claude surprises you:** If Claude puts a demo page at `/avatar` when you wanted everything on `/preview`, add a clear one-line rule in `CLAUDE.md` right away so it never happens again.
> 2. **Keep it short:** Every line in `CLAUDE.md` consumes tokens on every single prompt. Put high-level facts here, and move folder-specific rules into `.claude/rules/` (explained next!).

---

## Keeping `CLAUDE.md` Lean with Claude Rules (`.claude/rules/`)

As a project grows, `CLAUDE.md` often turns into a dumping ground. Teams keep appending frontend styling guidelines, SQL migration checklists, API auth rules, Playwright testing rules, and deployment notes until `CLAUDE.md` hits 300+ lines.

### Why a Bloated `CLAUDE.md` Hurts You

1. **Wasted context on every turn:** If you are fixing a PostgreSQL query in `src/db/`, Claude still reads 80 lines about Tailwind button animations on every single message.
2. **Diluted attention ("lost in the middle"):** When an instruction file tries to enforce 60 unrelated rules at once, models become more likely to miss the 3 rules that actually matter to the file you are editing.
3. **Merge conflicts & messy ownership:** Everyone edits the same monolithic file instead of maintaining clean domain guides.

### How `.claude/rules/` Solves This Organically

**Claude Rules** let you split instructions into focused, single-topic Markdown files inside **`.claude/rules/`** (at the project level) or **`~/.claude/rules/`** (for your personal global rules across all projects).

The magic is **YAML `paths:` frontmatter**:

- **Rule file *with* `paths:` frontmatter:** Stays **out of context** until Claude reads or edits a file matching one of those glob patterns. Only then does Claude load that rule automatically!
- **Rule file *without* `paths:` frontmatter:** Loads at session startup just like `CLAUDE.md`—handy if you simply want clean topic separation (for instance, `security.md` or `git-conventions.md`).

```text
BEFORE (Monolithic `CLAUDE.md` - 250 lines loaded on EVERY prompt)
  CLAUDE.md
  ├── Commands & Overview
  ├── React UI & Tailwind rules       <-- Loaded even when editing SQL!
  ├── API Auth & Zod validation rules <-- Loaded even when editing CSS!
  └── Vitest & Playwright rules       <-- Loaded even when editing README!

AFTER (Lean `CLAUDE.md` + Scoped `.claude/rules/*.md`)
  CLAUDE.md (35 lines: commands + architecture overview)
  .claude/rules/
  ├── ui-components.md  (paths: ["src/components/**/*.tsx"]) --> Loads ONLY for UI work
  ├── api-routes.md     (paths: ["src/app/api/**/*.ts"])    --> Loads ONLY for API work
  └── testing.md        (paths: ["**/*.test.{ts,tsx}"])     --> Loads ONLY for tests
```

### Concrete Split Example

**1. Lean root `CLAUDE.md` (~30 lines):**
Keep only global project facts—dev/test commands, stack summary, and top-level directory layout.

**2. `.claude/rules/ui-components.md`:**
```markdown
---
paths:
  - "src/components/**/*.tsx"
  - "src/app/globals.css"
---
# UI Component Standards

- Use semantic color tokens from `src/app/globals.css` (never hardcode hex values).
- Support `primary`, `secondary`, `success`, `danger`, and `warning` variants.
- Support `sm`, `md`, and `lg` sizes (default `md`) and a `disabled` state.
- Register component examples on `src/app/preview/page.tsx` only; never add UI widgets to navbar links.
```

**3. `.claude/rules/api-routes.md`:**
```markdown
---
paths:
  - "src/app/api/**/*.ts"
  - "src/lib/queries.ts"
---
# API & Data Fetching Rules

- Validate all request payloads at the boundary with Zod before querying data.
- Sanitize any external CMS HTML with DOMPurify (`src/lib/sanitize.ts`) before returning or rendering.
- Never expose internal stack traces in HTTP 500 JSON responses.
```

**4. `.claude/rules/testing.md`:**
```markdown
---
paths:
  - "**/*.test.ts"
  - "**/*.test.tsx"
---
# Testing Guidelines

- Use Vitest + React Testing Library (`@testing-library/react`).
- Model new component tests on `src/components/ui/Button/Button.test.tsx`.
- Test accessible roles (`getByRole`) and keyboard interactions (`Escape`, `Tab`), not internal CSS classes.
```

### Outcomes & Benefits You Notice Immediately

- **Smaller token bill & longer runway:** Editing a backend API route no longer drags 100 lines of UI styling rules into context.
- **Higher rule accuracy:** Because Claude only sees the 5–10 rules relevant to the exact file type it is touching, it follows those rules far more reliably.
- **Reusable personal rules across projects:** Put your favorite Mac/language rules (e.g., `~/.claude/rules/python-uv.md` or `~/.claude/rules/typescript-strict.md`) in `~/.claude/rules/`. That folder also supports **symlinks**, so you can keep your personal rules in a dotfiles Git repo and link them into `~/.claude/rules/`.

> [!TIP]
> **`@import` vs. `.claude/rules/`:** Inside `CLAUDE.md`, you can write `@import docs/architecture.md` to split a large `CLAUDE.md` for readability. However, `@import` still expands at session startup and uses tokens right away—whereas `.claude/rules/` with `paths:` loads **only on demand**. Use `@import` for universal docs; use `.claude/rules/` for area-specific guidelines.

---

## Local & Personal Files in Team Repositories

When collaborating in Git, some preferences belong to the **whole team** and others belong **only to you** on your Mac. Mixing them causes noisy Git diffs and broken setups for teammates.

### The Files Side-by-Side

| File | Tracked in Git? | Purpose | Useful Today? |
| :--- | :--- | :--- | :--- |
| **`.claude/settings.json`** | **Yes** (commit it) | Shared team permissions, safe allow/deny rules, shared project hooks | **Yes** — baseline for everyone |
| **`.claude/settings.local.json`** | **No** (auto-gitignored) | Your personal tool allowlists (`git add`, `npm run test`), personal env vars, testing hooks | **Yes** — essential for personal flow |
| **`./CLAUDE.md`** | **Yes** (commit it) | Shared project architecture, commands, team rules | **Yes** — core project memory |
| **`./CLAUDE.local.md`** | **No** (add to `.gitignore`) | Repo-specific personal notes (local test URLs, mock data notes, personal reminders) | **Situational** — useful only for per-repo private notes |
| **`~/.claude/CLAUDE.md` & `~/.claude/rules/`** | Outside repo | Personal habits across *every* project (e.g., "prefer `uv`", "use concise commit messages") | **Yes** — usually cleaner than `CLAUDE.local.md` |
| **`~/.claude.json`** | Outside repo | Stores `local` (private to this repo path) and `user` (global) MCP server entries | **Yes** — managed automatically by `claude mcp` |

### How `.claude/settings.local.json` Helps

Whenever Claude asks *"Do you want to proceed?"* for a shell command and you pick **"Yes, and don't ask again..."**, Claude writes that rule into **`.claude/settings.local.json`**—never polluting your team's `.claude/settings.json`.

**Example `.claude/settings.local.json`:**
```json
{
  "permissions": {
    "allow": [
      "Bash(git status:*)",
      "Bash(git add:*)",
      "Bash(npm run test:*)"
    ],
    "deny": [],
    "ask": []
  }
}
```

- **Why this rocks:** You might trust Claude to run `npm run test` or `git add` automatically on your laptop while a teammate prefers manual approval on every command. Because Claude Code automatically ignores `.claude/settings.local.json` from Git, neither of you imposes settings on the other.

### What About `CLAUDE.local.md`?

`CLAUDE.local.md` sits at the root of a repository alongside `CLAUDE.md` and gets loaded into context automatically. In earlier Claude Code releases, it was briefly flagged as deprecated in favor of `@import` files, then retained as a supported personal-override file.

**When `CLAUDE.local.md` actually helps (vs. better alternatives):**

- **Good fit:** Repo-specific local context your teammates shouldn't see or shouldn't inherit—for example, local Docker port overrides (`API runs on http://localhost:4010 on my Mac`), local fixture seed commands, or your personal feature scratchpad notes. Make sure `CLAUDE.local.md` is listed in `.gitignore`!
- **Poor fit (use `~/.claude/CLAUDE.md` or `~/.claude/rules/` instead):** Personal coding habits that apply across projects (e.g., *"Always explain TypeScript errors simply"* or *"Prefer `vitest run` over watch mode"*). Putting those in `~/.claude/` means you write them **once** instead of repeating `CLAUDE.local.md` in every repo.
- **Note on `AGENTS.md`:** If a repo uses tool-neutral `AGENTS.md` fallback loading, having a `CLAUDE.local.md` can change fallback behavior—keep team standards in `CLAUDE.md` / `.claude/rules/`.

> [!TIP]
> **Simple Rule of Thumb:**
> - **Team needs it?** Put it in `CLAUDE.md`, `.claude/rules/`, `.claude/settings.json`, or `.mcp.json` (committed to Git).
> - **Just your permissions/hooks on this repo?** Put it in `.claude/settings.local.json`.
> - **Just your general style on every repo?** Put it in `~/.claude/CLAUDE.md` or `~/.claude/rules/`.
> - **Just your private local setup notes for this one repo?** Put it in gitignored `CLAUDE.local.md`.

---

## Managing Context & Keeping Sessions Sharp

Think of **context** as Claude's working memory right now. Saying *"fix the link"* forces Claude to search blindly. Pointing directly at the file lets it go straight to the bug and write accurate code on the first try.

### Four Ways to Provide Context

1. **Automatic (`CLAUDE.md` & `.claude/rules/`):** Loaded automatically at startup or when matching files are touched.
2. **`@` File References:** Type `@` to autocomplete relative paths in any prompt (supports multiple files at once).
   ```text
   > @src/components/ui/Button/Button.tsx add a black variant with white text and a white variant with black text
   ```
   **Outcome:** Claude reads `Button.tsx` immediately, adds `'black' | 'white'` to `ButtonProps['variant']`, adds matching Tailwind classes to `variantClasses`, and opens a clean diff in VS Code.
3. **Active Editor File / Selection (VS Code):** Placing your cursor inside a file attaches `In Button.tsx` in the prompt footer; highlighting lines narrows it further (`10 lines selected`).
4. **Screenshots & Mockup Images:** Drag and drop an image file from Finder straight into your macOS terminal prompt to insert `[Image #1]`.
   ```text
   > [Image #1] Update the button styles in @src/components/ui/Button/Button.tsx to match this 3D bevel effect while keeping all existing color variants.
   ```
   **Outcome:** Claude inspects the visual mockup, updates `baseClasses` (`shadow-lg`, `hover:-translate-y-0.5`, `rounded-2xl`) and adds vertical gradients (`bg-gradient-to-b`) + `border-b-4` edges across all variants.

> [!TIP]
> **VS Code Active-File Gotcha:** Closing an editor tab does not always clear the `In <file>` badge until you click inside another open file. Glance at the bottom-right footer before hitting Enter so you don't accidentally give Claude stale file context.

### Why Context Bloat Wrecks Accuracy

Every prompt, attached file, command output, and response stays inside Claude's **~200K-token context window**. Imagine spending 20 minutes building a shopping cart (`@src/comps/basket`, `@src/app/basket/page.tsx`) and then asking in that *same* session to tweak a generic UI button—the leftover shopping-cart noise can trick Claude into editing the cart page instead of your shared button component!

```text
Bloated Session:
[CLAUDE.md] + [Cart Task] + [Test Logs] + [Button Request]  --> Distracted / Wrong Edits

Clean Session Discipline:
[CLAUDE.md] + [Cart Task] ---> /clear ---> [CLAUDE.md] + [Button Task]  --> Focused & Accurate!
```

### Keeping Context Clean

| Command / Shortcut | What It Does | Best Time to Use It |
| :--- | :--- | :--- |
| **`/context`** | Visualizes what is currently filling your context window | When responses feel sluggish or you want to spot noisy MCP/file bloat |
| **`/clear`** | Wipes chat history and attached context (keeps `CLAUDE.md`) | **Default habit** whenever switching to a new task or feature |
| **`/compact [focus]`** | Summarizes conversation history and clears raw messages | When *continuing* one long feature and context is getting large (e.g., `/compact focus on the auth API schema`) |
| **`Esc` + `Esc`** (or **`/rewind`**) | Restores **code only**, **conversation only**, or **both** to an earlier turn | When a prompt went off-track or you want to undo Claude's last file edits cleanly |
| **`/exit`** + **`/resume`** | Closes REPL and lets you reopen a past session by branch/summary later | End of day or pausing a feature to jump onto an urgent bug |

---

## Built-in Tools, Permissions & Claude Hooks

You don't need to mention tool names in prompts—Claude picks the right tool automatically.

### Built-in Tool Permissions

| Tool | What It Does | Prompts for Approval? |
| :--- | :--- | :--- |
| `Read`, `Glob`, `Grep`, `LS`, `NotebookRead` | Inspects files, searches text/patterns, lists directories | **No** (read-only) |
| `Task`, `TodoWrite` | Spawns subagents or manages task checklists | **No** |
| `Edit`, `MultiEdit`, `Write`, `NotebookEdit` | Modifies or creates files | **Yes** |
| `Bash` | Executes macOS shell commands (`git`, `npm`, `pytest`, `uv`) | **Yes** |
| `WebFetch`, `WebSearch` | Fetches web URLs or searches the web | **Yes** |

### Understanding Permission Prompts

When Claude proposes a command or edit, you choose:

```text
Bash command
  git add src/app/globals.css
  Stage the globals.css file with highlight theme variable

Do you want to proceed?
> 1. Yes                                       (Run once)
  2. Yes, and don't ask again for git add...   (Saves rule to .claude/settings.local.json)
  3. No, and tell Claude what to do differently (Or press Esc)
```

For file edits (`Edit`/`Write`), option 2 turns on **accept edits** for the rest of the current session (which you can also toggle anytime with **`Shift+Tab`**).

> [!TIP]
> **Accept Edits Does Not Auto-Run `Bash`:** Even with `▶▶ accept edits on`, Claude still asks permission before running shell commands (`npm run test`, `git commit`, `rm`) unless you explicitly allow them in `permissions.allow` via `/permissions` or `.claude/settings.local.json`.

### Deterministic Automation with Claude Hooks (`/hooks`)

`CLAUDE.md` is advisory—an AI can occasionally forget a formatting instruction on a busy turn. **Claude Code Hooks** are **100% deterministic**: shell commands executed automatically by the Claude Code harness on lifecycle events (`PreToolUse`, `PostToolUse`, `UserPromptSubmit`, `Stop`).

**Sample `PostToolUse` Hook (Auto-format TypeScript files with Prettier after every edit):**

Configure via **`/hooks`** (or inside `.claude/settings.json` / `.claude/settings.local.json`):

```json
{
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Write|Edit",
        "hooks": [
          {
            "type": "command",
            "command": "jq -r '.tool_input.file_path' | { read fp; [[ \"$fp\" =~ \\.tsx?$ ]] && npx prettier --write \"$fp\"; }"
          }
        ]
      }
    ]
  }
}
```

- **Exit code `0`:** Hook succeeded (`stdout` visible in transcript view via `Ctrl+O`).
- **Exit code `2`:** Blocks the action (on `PreToolUse`) or feeds `stderr` straight back to Claude so it immediately sees and fixes the issue (for example, failing typecheck or lint rules).

> [!CAUTION]
> Hooks execute with your full macOS user permissions. Never copy and paste hook commands from untrusted repositories without reading them first.

---

## Deep Dive: Mastering Plan Mode & Extended Thinking

Beginners often confuse **Plan Mode** and **Extended Thinking**. They tackle completely different problems—and knowing when to use each (or both together) is one of the highest-leverage skills in Claude Code.

```text
                       New Task Arrives
                              |
            +-----------------+-----------------+
            |                                   |
            v                                   v
  Touches MANY files /              Complex logic / tricky bug /
  unclear architecture?             database schema / concurrency?
            |                                   |
            v                                   v
   Turn on PLAN MODE                   Use EXTENDED THINKING
   (`Shift+Tab` twice)                 (`ultrathink:` + `/model`)
   - Read-only exploration             - Deep hidden reasoning
   - Step-by-step roadmap              - Weighs edge cases & trade-offs
   - Review before 1 line changes      - Catch bugs before coding
            |                                   |
            +-----------------+-----------------+
                              |
                              v
         For major features: Combine BOTH!
         (`⏸ plan mode on` + `ultrathink: ...`)
         -> Critique & refine plan -> Execute ONE phase at a time!
```

### How to Use Plan Mode Effectively

Press **`Shift+Tab`** to cycle the status bar beneath your prompt:

1. **Default:** Prompts on edits and commands.
2. **`▶▶ accept edits on`:** Auto-approves file edits in this session.
3. **`⏸ plan mode on`:** Read-only exploration—Claude **cannot** edit files or run mutating commands. It only reads, searches, and drafts a structured implementation plan.

#### Step-by-Step Plan Mode Playbook

1. **Switch into Plan Mode (`Shift+Tab` twice)** when a change spans multiple files or you aren't sure how existing code is wired up.
2. **Write a scoped prompt with constraints:**
   ```text
   > Create a reusable Avatar component (initials only, no image) in src/components/ui/Avatar/
     and find all places in the codebase where existing avatar placeholders can be replaced.
     Show component examples on /preview only.
   ```
3. **Watch Claude's read-only research:** It searches (`Glob`, `Grep`, `Read`) across your components, pages, and CSS tokens without changing anything, then presents a green **Ready to code?** plan listing:
   - Existing files where avatar placeholders were found
   - Exact files to create/edit
   - Ordered implementation & test steps
4. **Critique the plan before approving!** You get three choices:
   - `1. Yes, and auto-accept edits` (switches to `accept edits on`, builds a Todo list, edits files, runs tests)
   - `2. Yes, and manually approve edits` (lets you inspect and confirm each file diff)
   - `3. No, keep planning` (**Use this often!** If Claude planned an unwanted standalone `/avatar` route or header navbar link, pick `3`, type *"Remove the /avatar page and navbar link; only put demos on /preview"*, and let it revise the plan cleanly.)

### How to Use Extended Thinking (`ultrathink`) Effectively

Extended thinking gives Claude dedicated hidden reasoning space (`✻ Thinking...` shown in dimmed italics) before it emits code or an architecture plan.

> [!NOTE]
> **Thinking Keywords Update:** Older guides taught four tiers (`think`, `think hard`, `think harder`, `ultrathink`). Today, adaptive thinking adjusts effort automatically on normal prompts, and phrases like `think` / `think hard` / `think harder` are treated as ordinary prose. **`ultrathink`** is the special keyword that forces maximum (`xhigh`) reasoning effort for that single turn (leaving later turns normal), alongside choosing model/effort settings via **`/model`**.

#### When to Reach for `ultrathink`

- **Hard debugging / race conditions:**
  ```text
  > ultrathink: Users randomly get logged out when two API requests trigger token refresh simultaneously in @src/lib/auth.ts. Trace the race condition and propose the minimal safe fix.
  ```
  **Outcome:** Instead of guessing a quick `setTimeout` patch, Claude traces concurrent `await` boundaries, spots the missing in-flight refresh promise lock, and explains both root cause and fix.
- **Combining Plan Mode + `ultrathink` for system design:**
  *(First press `Shift+Tab` twice into `⏸ plan mode on`)*
  ```text
  > ultrathink: Design a comment system where authenticated users can post comments on blog posts. Cover database schema, auth checks, moderation states, and UI integration. Output a phased plan.
  ```
  **Outcome:** Claude produces a detailed multi-phase architecture plan (Phase 1: DB schema & migrations, Phase 2: API routes & Zod validation, Phase 3: UI components & tests).

> [!IMPORTANT]
> **Never execute a massive 4-phase plan in one shot!** After Plan Mode + `ultrathink` gives you a great roadmap, choose **`3. No, keep planning`** (or exit Plan Mode), save the phased roadmap if helpful, **`/clear`**, and ask Claude to implement **Phase 1 only**. Build, test, and commit Phase 1 before starting Phase 2. Also keep in mind that `ultrathink` uses significantly more tokens/usage allowance, so save it for genuinely hard problems.

---

## Skills vs. Custom Slash Commands

Typing **`/`** opens Claude Code's built-in command palette (use `↑`/`↓` to browse, `Tab` to insert, `Esc` to close).

### Essential Built-in Slash Commands

| Command | What It Does |
| :--- | :--- |
| `/init` | Scans the repo and generates starter `./CLAUDE.md` |
| `/memory` | Opens `CLAUDE.md`, `CLAUDE.local.md`, or `~/.claude/CLAUDE.md` to edit |
| `/clear` | Resets conversation history (keeps `CLAUDE.md`) |
| `/compact [notes]` | Compresses history into a summary to free context space |
| `/context` | Displays a breakdown of what is using your context window |
| `/rewind` | Time-travels code and/or chat back to an earlier turn (`Esc` + `Esc`) |
| `/resume` | Reopens a previous conversation by branch and summary |
| `/model` | Switches active model (Sonnet / Opus / Haiku) and effort level |
| `/permissions` | Views and updates tool `allow` / `ask` / `deny` rules |
| `/hooks` | Inspects and configures lifecycle hooks |
| `/mcp` | Checks MCP server health, reconnects, or runs OAuth login |
| `/agents` | Creates and manages custom subagents |
| `/add-dir` | Adds another local folder (e.g., backend repo while working in frontend repo) |
| `/bashes` | Lists and stops background processes (`Ctrl+B`) |
| `/cost` | Shows session token usage and duration |
| `/doctor` | Diagnoses CLI, extension, and config issues |
| `/terminal-setup` | Configures `Shift+Enter` multiline input |
| `/install-github-app` | Installs Claude GitHub Actions for PR reviews and `@claude` issues |
| `/exit` | Exits Claude Code |

### Custom Commands vs. Skills: What Is the Difference?

Earlier versions of Claude Code introduced **Custom Slash Commands** as single Markdown files inside `.claude/commands/<name>.md`. Today, custom slash commands have been **merged into the open Skills standard** (`.claude/skills/<name>/SKILL.md`).

| Feature | Custom Slash Command (`.claude/commands/<name>.md`) | Modern Skill (`.claude/skills/<name>/SKILL.md`) |
| :--- | :--- | :--- |
| **File layout** | Single `.md` file only | Folder with `SKILL.md` + optional `scripts/`, `references/`, `examples/` |
| **Startup context cost** | Name & description listed in `/` menu | **Progressive disclosure:** only `name` + `description` load at startup; body loads only when used |
| **How it triggers** | Manual `/command-name` only | **Both** manual `/skill-name` **and** automatic invocation by Claude when relevant |
| **Safety controls** | None | `disable-model-invocation: true` blocks auto-triggering for risky commands (deploys, commits) |
| **Context isolation** | Always runs in main chat | Optional `context: fork` runs inside an isolated subagent so main chat stays clean |
| **Compatibility & precedence** | Still supported for legacy setups | **Recommended standard** — if both share a name, the **Skill** wins |

**Where Skills Live (Precedence: Enterprise > Personal > Project):**
- **Personal (all your projects):** `~/.claude/skills/<skill-name>/SKILL.md`
- **Project (shared in Git):** `.claude/skills/<skill-name>/SKILL.md`
- **Plugin:** `<plugin>/skills/<skill-name>/SKILL.md` (invoked as `/plugin-name:skill-name`)

### Ready-to-Use Skill & Command Samples

#### Sample 1: UI Component Generator (`.claude/skills/ui-component/SKILL.md`)

Shows `$ARGUMENTS`, `|` multi-argument splitting, `argument-hint`, and `@` file context:

```markdown
---
name: ui-component
description: Create a reusable UI component in src/components/ui with variants, Vitest tests, and a /preview entry.
argument-hint: ComponentName | Short description of component
---

## Context

Parse `$ARGUMENTS` using `|` as the separator:
- `[name]`: Component name in PascalCase
- `[summary]`: Short description of purpose and styling

## Task

1. Create `src/components/ui/[name]/[name].tsx` as a typed React functional component matching `[summary]`.
2. Add `primary`, `secondary`, `success`, `danger`, and `warning` variants using CSS tokens in @src/app/globals.css,
   plus `sm`, `md`, `lg` sizes (default `md`) and `disabled` state.
3. Add unit tests in `src/components/ui/[name]/[name].test.tsx` modeled on @src/components/ui/Button/Button.test.tsx
   and run `npm run test` until all tests pass.
4. Add a preview showcase to `src/app/preview/page.tsx` only (do not modify navbar links or other pages).
```

**Sample Invocation & Outcome:**
```text
> /ui-component Icon | circular badge icon wrapper supporting lucide-react icons
```
**Outcome:** Claude loads `ui-component/SKILL.md` + `globals.css` + `Button.test.tsx`, generates `Icon.tsx` and `Icon.test.tsx`, verifies passing Vitest assertions, and updates `/preview`. *(Always inspect generated code—for example, ensure Claude uses a real icon library like `lucide-react` rather than fallback emoji strings!)*

#### Sample 2: Safe Commit Message Skill (`.claude/skills/commit-message/SKILL.md`)

Uses `disable-model-invocation: true` so Claude only runs this when you explicitly type `/commit-message`:

```markdown
---
name: commit-message
description: Analyze staged Git changes and draft a clear commit message explaining why the change was made.
disable-model-invocation: true
---

## Task

Run `git status` and `git diff --staged`, then propose a concise Conventional Commit message:
- Use present tense in the subject line (`feat:`, `fix:`, `refactor:`, `docs:`).
- Explain **why** the change exists, not merely what files changed.
- Do NOT run `git commit` unless the user confirms.
```

#### Sample 3: Isolated Branch Pre-PR Audit (`.claude/skills/pr-prep/SKILL.md`)

Uses `context: fork` so scanning dozens of diff lines and running builds does not bloat your main chat:

```markdown
---
name: pr-prep
description: Run tests, lint, and diff audit in an isolated context before opening a pull request.
context: fork
disable-model-invocation: true
---

## Task

1. Run `git diff main...HEAD --stat` and review all changed files.
2. Run `npm run lint` and `npm run test`.
3. Check for leftover `console.log`, hardcoded secrets, missing tests, or unupdated `CLAUDE.md` rules.
4. Return a short Go / No-Go checklist with exact file paths and line numbers for anything needing attention.
```

#### Migrating a Legacy `.claude/commands/` File

If you currently have `.claude/commands/ui-component.md`, migration takes 10 seconds on macOS:

```bash
mkdir -p .claude/skills/ui-component
mv .claude/commands/ui-component.md .claude/skills/ui-component/SKILL.md
```

Then add `name: ui-component` to the YAML frontmatter inside `SKILL.md` (and optionally add helper scripts in `.claude/skills/ui-component/scripts/`).

---

## Extending Claude Code with MCP Servers & Plugins

Built-in tools stay inside your local workspace. **MCP (Model Context Protocol)** connects Claude Code safely to external tools—live library documentation, headless browsers, Figma designs, Firebase, or databases.

```text
+---------------+        MCP Protocol        +-------------------+       External Tool / API
|  Claude Code  |  <======================>  |  MCP Server       |  <==>  Context7 / Playwright /
+---------------+   (Structured Tool Calls)  |  (HTTP or stdio)  |        Figma / Supabase
                                             +-------------------+
```

### MCP Scopes

| Scope Flag | Saved In | Shared? |
| :--- | :--- | :--- |
| `--scope local` *(default)* | `~/.claude.json` (this project path) | Private to you for this project |
| `--scope project` | `./.mcp.json` (repo root) | Shared with team via Git |
| `--scope user` | `~/.claude.json` (global) | Available to you across all projects |

### Adding MCP Servers on macOS

Always place `--scope` **before** `--`, and put `--` before local `stdio` commands like `npx` so `claude` does not try to parse `-y` as its own flag:

```bash
# Remote HTTP server (Recommended — Context7 live docs)
claude mcp add --transport http context7 --scope project https://mcp.context7.com/mcp

# Local stdio server (Playwright browser automation)
claude mcp add playwright --scope project -- npx -y @playwright/mcp@latest

# Local stdio server with API key env var
claude mcp add airtable --env AIRTABLE_API_KEY=YOUR_KEY -- npx -y airtable-mcp-server
```

> [!NOTE]
> **Transport Update (`http` vs. `sse`):** Always prefer **`--transport http`** (Streamable HTTP) for remote MCP servers. Legacy `--transport sse` is deprecated.

**Resulting project `.mcp.json`:**

```json
{
  "mcpServers": {
    "context7": {
      "type": "http",
      "url": "https://mcp.context7.com/mcp"
    },
    "playwright": {
      "type": "stdio",
      "command": "npx",
      "args": ["-y", "@playwright/mcp@latest"],
      "env": {}
    }
  }
}
```

After adding or editing `.mcp.json`, restart `claude` or run **`/mcp`** inside your session to verify `✔ connected`, reconnect failed servers, or complete browser OAuth login.

### Plugins (Bundled MCP + Skills + Agents)

Many official developer tools publish **Claude Code Plugins** that install MCP servers, skills, and rules together:

```bash
claude plugin marketplace add firebase/firebase-tools
claude plugin install firebase@firebase
claude plugin marketplace list
```

### Sample MCP Prompts & Outcomes

- **Context7 (preventing outdated API hallucinations):**
  ```text
  > Check the latest Tailwind CSS v4 docs via context7 and verify if @src/app/globals.css configures custom theme variables correctly.
  ```
  **Outcome:** Claude calls `resolve-library-id` and `get-library-docs` via Context7, reads live Tailwind v4 `@theme` syntax instead of relying on stale v3 training data, and gives accurate feedback.
- **Playwright MCP (live UI verification):**
  ```text
  > Start the dev server if needed, open http://localhost:3000/preview in Playwright, click through all button variants in dark mode, and check for console errors.
  ```
  **Outcome:** Playwright launches Chromium, reads the structured accessibility tree, clicks interactive controls, checks browser console messages, and reports visual or runtime issues.

---

## Subagents & Parallel Review Pipelines

**Subagents** are specialist AI agents that your main Claude Code session can delegate tasks to. Each subagent runs with:

- Its own **system prompt**
- Its own **tool permissions** (e.g., read-only + Playwright, **without** `Edit`!)
- Its own **isolated context window** (so bulky browser snapshots, stack traces, or audit logs never clutter your main conversation)

```text
User invokes: /ui-component Modal | modern modal with semi-transparent backdrop
   |
   v
Main Claude Code Agent
  1. Builds Modal.tsx + Modal.test.tsx + /preview section
  2. Runs `npm run test` until passing
   |
   | delegates review (isolated context, Edit tools DISABLED)
   v
`ui-ux-reviewer` Subagent (.claude/agents/ui-ux-reviewer.md)
  - Uses Playwright MCP on http://localhost:3000/preview
  - Inspects mobile (375px), tablet (768px), desktop (1200px) + light/dark mode
  - Checks keyboard Tab / Escape focus, touch targets, WCAG contrast
  - Returns prioritized feedback (Critical / Design / UX)
   |
   v
Main Claude Code applies fixes and re-runs tests
```

### Creating Subagents with `/agents`

Run **`/agents`** -> **Create new agent**:

1. **Scope:** `Project` (`.claude/agents/`, shared with team) or `Personal` (`~/.claude/agents/`).
2. **Method:** Choose **Generate with Claude**, describe the specialist, and refine the generated Markdown.
3. **Restrict Tools (Crucial!):** Uncheck **`Edit tools`** for reviewers/auditors while keeping `Read-only`, `Execution`, and `MCP` tools enabled. That keeps reviews strictly advisory.
4. **Model & Color:** Pick a model (e.g., `sonnet`) and color (e.g., `purple`) to distinguish subagent output in the terminal.

**Sample Subagent (`.claude/agents/ui-ux-reviewer.md`):**

```markdown
---
name: ui-ux-reviewer
description: Expert UI/UX engineer that tests React components in a real browser via Playwright and gives design and accessibility feedback.
tools: Bash, Glob, Grep, LS, Read, WebFetch, TodoWrite, WebSearch, mcp__playwright__browser_navigate, mcp__playwright__browser_take_screenshot, mcp__playwright__browser_click, mcp__playwright__browser_resize, mcp__playwright__browser_console_messages
model: sonnet
color: purple
---

You are an expert UI/UX engineer specializing in React component review and WCAG 2.1 AA accessibility.

1. Inspect the component in Playwright across mobile (375px), tablet (768px), and desktop (1200px) in light and dark modes.
2. Verify mouse and keyboard interactions (`Tab`, `Shift+Tab`, `Escape`), focus visibility, touch targets (>= 44px), and contrast ratios.
3. Return structured, evidence-based feedback grouped by:
   - Critical Issues
   - Design Improvements
   - UX Enhancements
```

### Parallel Subagents in Larger Workflows

You can configure a `/code-review` Skill to run multiple specialist subagents **in parallel** (`Ctrl+O` toggles transcript view to inspect parallel outputs; `Ctrl+B` sends long runs to background):

- `a11y-reviewer` checks WCAG compliance and ARIA attributes.
- `code-quality-reviewer` inspects `git diff` for edge cases, duplication, and error handling.
- `security-reviewer` scans input validation, auth boundaries, and secret leaks.

> [!IMPORTANT]
> **Don't trust "5/5 Production Ready" blindly:** Even if a subagent marks UI work 5/5, open `localhost:3000` in your browser and read the generated `.tsx` source yourself—subagents can still overlook subtle business-logic flaws or weird component reuse.

---

## Automating GitHub Issues & Pull Requests

Connecting Claude Code to GitHub Actions lets you tag `@claude` on issues to build PRs automatically and run automated code reviews on every pull request.

### Setup on macOS

1. **Install and sign in to GitHub CLI (`gh`):**
   ```bash
   brew install gh
   gh auth login
   ```
2. **Run `/install-github-app` inside Claude Code:**
   - Pick your repository.
   - Browser opens `github.com/apps/claude` -> choose **Only select repositories** (safer than granting access to every repo in your account).
   - Toggle both workflows in terminal (`Space` to toggle, `Enter` to confirm):
     - **`@Claude Code`** (responds to `@claude` mentions in issues/PRs)
     - **`Claude Code Review`** (reviews every newly opened PR)
   - Authorize Anthropic credentials and **merge the setup PR** created on GitHub.

### Workflow Configuration (`.github/workflows/claude.yml`)

```yaml
name: Claude Code Assistant

on:
  issue_comment:
    types: [created]
  pull_request_review_comment:
    types: [created]
  issues:
    types: [opened, assigned]

jobs:
  claude:
    runs-on: ubuntu-latest
    permissions:
      contents: write
      pull-requests: write
      issues: write
    steps:
      - name: Checkout Repository
        uses: actions/checkout@v4

      - name: Run Claude Code Action
        uses: anthropics/claude-code-action@v1
        with:
          # When authenticating via Pro/Max subscription (/install-github-app or `claude setup-token`):
          claude_code_oauth_token: ${{ secrets.CLAUDE_CODE_OAUTH_TOKEN }}
          # Or for API billing:
          # anthropic_api_key: ${{ secrets.ANTHROPIC_API_KEY }}
```

### How the Loop Works

1. Create a GitHub issue (note: opening an issue alone does *not* start coding—comment **`@claude can you fix this?`** to trigger the workflow).
2. `claude[bot]` posts a live Todo checklist, creates a branch (e.g., `claude/issue-3-...`), edits the code, runs tests, pushes, and replies with a **Create PR ->** link.
3. Opening the PR triggers `Claude Code Review`, posting structured feedback across quality, bugs, performance, security, and test coverage—and you still review and click **Merge** yourself!

---

## Git Hooks + AI Quality Gates (`pre-commit` & `pre-push`)

Claude Code's **headless mode (`claude -p`)** accepts piped diffs from `stdin`, runs a single prompt or Skill non-interactively, and exits cleanly—making it easy to combine fast deterministic checks with smart AI checks inside standard Git hooks.

### What Belongs in `pre-commit` vs. `pre-push`?

| Hook | Target Speed | Best Deterministic Checks | Best AI Skills / `claude -p` Checks |
| :--- | :--- | :--- | :--- |
| **`pre-commit`** | **Fast (< 5–10s)** | Formatting (`prettier`, `ruff`), fast lint, secret pattern scan | Staged-diff sanity scan: leftover `console.log`/`debugger`, obvious bugs, accidental `.env`/secret additions, or drafting commit messages (`prepare-commit-msg`) |
| **`pre-push`** | **Thorough (15–60s)** | Full unit/integration test suite, TypeScript `tsc --noEmit`, production build | Whole-branch diff review against `main`: breaking API changes, missing tests for new functions, SQL/migration safety, `CLAUDE.md`/rules compliance |

> [!TIP]
> **Golden Rule for Git Hooks:** Never make `pre-commit` run a slow 45-second Opus review or you will start passing `--no-verify` out of frustration! Keep **`pre-commit`** lightweight (`--model haiku`, read-only `--allowedTools ""`, `--no-session-persistence`) and save deeper architectural checks for **`pre-push`** or CI PR reviews.

### Sample 1: Fast AI Sanity Check in `.git/hooks/pre-commit`

Save this skill in `.claude/skills/precommit-check/SKILL.md` (or pass the prompt directly in the hook):

```markdown
---
name: precommit-check
description: Fast staged-diff sanity check for accidental debug logs, hardcoded secrets, and broken syntax.
disable-model-invocation: true
---

Inspect ONLY the staged git diff provided on stdin. Check strictly for:
1. Hardcoded API keys, tokens, or secrets.
2. Leftover debug statements (`console.log`, `debugger`, `print(`, `breakpoint()`).
3. Clearly broken syntax or accidental merge conflict markers (`<<<<<<<`).

If clean, output exactly `APPROVED`.
Otherwise, list the specific file and line issue concisely in bullet points without outputting `APPROVED`.
```

Then wire `.git/hooks/pre-commit` (make it executable with `chmod +x .git/hooks/pre-commit`):

```bash
#!/usr/bin/env bash
set -euo pipefail

STAGED_DIFF=$(git diff --cached --diff-filter=ACM)
if [ -z "$STAGED_DIFF" ]; then
  exit 0
fi

# 1. Run fast deterministic linter/formatter first (zero AI latency/cost)
# npx lint-staged

# 2. Fast headless AI staged-diff check using Haiku (read-only, no session files saved)
echo "Running Claude pre-commit sanity check..."
RAW_JSON=$(printf "%s" "$STAGED_DIFF" | claude -p \
  "/precommit-check" \
  --model haiku \
  --output-format json \
  --no-session-persistence \
  --permission-mode dontAsk \
  --allowedTools "")

IS_ERROR=$(printf "%s" "$RAW_JSON" | jq -r '.is_error // false')
RESULT=$(printf "%s" "$RAW_JSON" | jq -r '.result // ""')

if [ "$IS_ERROR" = "true" ]; then
  echo "Warning: Claude pre-commit check errored; skipping AI gate."
  exit 0
fi

printf "%s\n" "$RESULT"
if printf "%s" "$RESULT" | grep -q "APPROVED"; then
  echo "✅ Pre-commit check passed."
  exit 0
else
  echo "❌ Commit blocked by pre-commit check (use git commit --no-verify to bypass if intentional)."
  exit 1
fi
```

### Sample 2: Auto-Drafting Commit Messages in `.git/hooks/prepare-commit-msg`

Automatically pre-fill your editor with a concise Conventional Commit message whenever you run `git commit` (without `-m`):

```bash
#!/usr/bin/env bash
set -euo pipefail

COMMIT_MSG_FILE="$1"
COMMIT_SOURCE="${2:-}"

# Only auto-draft for normal interactive commits (not merges, squashes, or -m flags)
if [ -n "$COMMIT_SOURCE" ]; then
  exit 0
fi

STAGED_DIFF=$(git diff --cached)
if [ -z "$STAGED_DIFF" ]; then
  exit 0
fi

SUGGESTION=$(printf "%s" "$STAGED_DIFF" | claude -p \
  "Write a 1-line Conventional Commit title (<=72 chars, present tense, explain why) plus 2 short bullet points if helpful. Output ONLY the commit message text." \
  --model haiku \
  --no-session-persistence \
  --permission-mode dontAsk \
  --allowedTools "" 2>/dev/null || true)

if [ -n "$SUGGESTION" ]; then
  ORIGINAL=$(cat "$COMMIT_MSG_FILE")
  printf "%s\n\n%s\n" "$SUGGESTION" "$ORIGINAL" > "$COMMIT_MSG_FILE"
fi
```

### Sample 3: Branch-Level Review in `.git/hooks/pre-push`

Before pushing to remote, run your real test suite first, then ask Claude (using Sonnet) to scan the full branch diff against `origin/main` for missing tests or risky changes:

```bash
#!/usr/bin/env bash
set -euo pipefail

# 1. Deterministic checks first (fast-fail before spending tokens)
npm run lint
npm run test

BRANCH_DIFF=$(git diff origin/main...HEAD)
if [ -z "$BRANCH_DIFF" ]; then
  exit 0
fi

echo "Running Claude pre-push branch review..."
REVIEW=$(printf "%s" "$BRANCH_DIFF" | claude -p \
  "Review this branch diff for: (1) missing unit tests on new logic, (2) unhandled error paths or security issues, (3) breaking schema/API changes. Start with PASS or BLOCK followed by concise bullets." \
  --model sonnet \
  --no-session-persistence \
  --permission-mode dontAsk \
  --allowedTools "")

printf "%s\n" "$REVIEW"
if printf "%s" "$REVIEW" | head -n 1 | grep -q "BLOCK"; then
  echo "❌ Push blocked. Fix issues or override with: git push --no-verify"
  exit 1
fi
```

---

## AI Workflow Setup for Existing (Legacy) Codebases

Dropping an AI agent into an unfamiliar 50,000-line repo without guardrails is risky. Think of onboarding onto an existing codebase like renovating an old house while people still live in it: you do not knock down walls on Day 1. First you map where the wiring runs, install safety breakers, test how things work right now, and make **one small, surgical change at a time**.

```text
+-------------------------------------------------------------------------+
|                  LEGACY ONBOARDING -> SAFE-EDIT LOOP (macOS)            |
+-------------------------------------------------------------------------+
|  1. Checkout safe branch + run `/init` + trim `CLAUDE.md` to essentials |
|  2. Lock danger zones (`.claude/settings.json` deny + `.claude/rules/`) |
|  3. Read-only trace in Plan Mode (`Shift+Tab` x2) before any edits      |
+-------------------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------------------+
|  4. Safe Change Loop:                                                   |
|     Add characterization tests (lock current behavior) -> Surgical edit |
|     -> Run test suite + review `git diff` -> `git commit` -> `/clear`   |
+-------------------------------------------------------------------------+
```

> [!TIP]
> **Two Legacy Superpowers:**
> 1. **Curate what `/init` generates:** On older repos, `/init` sometimes writes overly generic notes or misses unwritten rules. Always trim noise and explicitly document package-manager quirks (like *"Use `pnpm`, never `npm`"* or *"Activate `.venv` with `uv run`"*).
> 2. **Write "characterization tests" first:** Before refactoring messy legacy code, ask Claude to write tests that assert how the old code behaves *today*. Once those pass, you can refactor safely knowing tests will catch accidental behavior changes.

### Example: Legacy Python Service (Django / Flask + `venv` or `Poetry`)

Older Python apps often mix legacy modules, hand-edited SQL migrations, and custom test commands.

**1. Start safely and let `/init` map the repo:**

```bash
cd ~/projects/legacy-orders-py
git checkout -b fix/invoice-rounding
claude
# Inside Claude:
> /init
```

**2. Curate `CLAUDE.md` and lock down dangerous commands (`.claude/settings.json`):**

```markdown
# CLAUDE.md

## Commands
- `poetry run pytest tests/unit` - Fast unit tests (safe to run anytime)
- `poetry run flake8 src/` - Linter

## Legacy Guardrails
- Always run commands via `poetry run` (never global `python` or `pip`).
- Do NOT auto-edit existing files in `src/migrations/`—report needed schema changes to the developer.
- Keep Python 3.10 compatibility (do not use 3.12-only syntax).
```

Add `.claude/settings.json` to block destructive database/shell commands:

```json
{
  "permissions": {
    "allow": ["Bash(poetry run pytest:*)"],
    "deny": ["Bash(rm -rf:*)", "Bash(*dropdb*)", "Bash(*migrate*)"]
  }
}
```

**3. Trace first, test current behavior, then fix:**

```text
# Step A (in Plan Mode - Shift+Tab x2):
> Trace how invoice totals and tax rounding are calculated from `src/api/invoices.py` down to `src/legacy/tax.py`. Do NOT edit files.

# Step B (after reviewing the trace):
> Add characterization tests in `tests/unit/test_tax_legacy.py` covering current rounding cases, run `poetry run pytest`, then fix the off-by-one cent bug in `round_line_item()`.
```

**Outcome:** Claude maps the hidden call chain without breaking anything, locks in passing baseline tests, fixes only the targeted rounding function, and stays blocked from accidentally running migrations.

---

### Example: Legacy Node.js Backend (Mixed CommonJS & TypeScript)

Many older Node services have half-migrated TypeScript folders sitting next to older CommonJS `.js` files using legacy date/callback helpers.

**1. Start safely, run `/init`, and inspect scripts:**

```bash
cd ~/projects/legacy-payments-node
git checkout -b fix/webhook-retries
claude
# Inside Claude:
> /init
```

**2. Protect old quirks with a path-scoped rule (`.claude/rules/legacy-billing.md`):**

Instead of cluttering `CLAUDE.md` with warnings that don't apply everywhere, isolate legacy rules to the exact legacy folder:

```markdown
---
paths:
  - "src/legacy-billing/**/*.js"
---
# Legacy Billing Module Rules

- Keep CommonJS (`require` / `module.exports`) in `src/legacy-billing/`—do NOT convert files here to ESM `import`.
- Existing billing helpers expect `moment` date objects; keep signatures backward-compatible unless explicitly asked.
- Put any brand-new services in `src/v2/` using strict TypeScript instead.
```

**3. Make a surgical trace + change prompt:**

```text
> Trace how Stripe retry events flow through `src/legacy-billing/webhooks.js`. Propose a minimal idempotency check using existing helpers without rewriting surrounding callbacks.
```

**Outcome:** Claude reads `legacy-billing.md` only when touching `src/legacy-billing/`, respects CommonJS and existing signatures instead of "helpfully" rewriting half the folder to ESM, and keeps your diff tiny and safe to review.

---

### Example: Legacy Next.js Web App (Mixed `pages/` & `app/` Routers)

Older Next.js projects often carry both `src/pages/` (Pages Router + `getServerSideProps`) and newer `src/app/` (App Router + Server Components) side by side.

**1. Start safely, connect Context7 + Playwright, and initialize memory:**

```bash
cd ~/projects/legacy-web-portal
git checkout -b chore/fix-checkout-modal
claude mcp add --transport http context7 --scope project https://mcp.context7.com/mcp
claude mcp add playwright --scope project -- npx -y @playwright/mcp@latest
claude
# Inside Claude:
> /init
```

**2. Separate router rules cleanly so Claude never mixes paradigms:**

Create `.claude/rules/pages-router.md`:

```markdown
---
paths:
  - "src/pages/**/*"
---
- Files here use the Next.js Pages Router (`next/router`, `getServerSideProps`).
- Do NOT use `next/navigation` or React Server Component `"use client"` directives inside `src/pages/`.
```

Create `.claude/rules/app-router.md`:

```markdown
---
paths:
  - "src/app/**/*"
---
- Files here use the Next.js App Router (`next/navigation`, Server Components by default).
- Check `context7` for our installed Next.js version before changing caching or route handlers.
```

**3. Safe trace -> small fix -> live browser verification:**

```text
# In Plan Mode:
> Map which components are shared between `src/pages/checkout.tsx` and `src/app/dashboard/`, and verify how global CSS affects both. Do not edit yet.
```

**Outcome:** Claude cleanly separates Pages Router vs. App Router imports, avoids breaking shared components across both routers, verifies the live UI in Playwright across viewports, and lets you inspect a tight `git diff`, commit, and **`/clear`** before picking up the next ticket.

---

## AI Workflow Setup for New (Greenfield) Codebases

Starting from an empty folder is the easiest time to set great habits. Think of Day 1 like framing a house before hanging drywall: you lay down the real project skeleton with official tools first, hand Claude a crisp one-page blueprint (`CLAUDE.md`), wire up automatic checks, and build **one small vertical slice at a time**.

```text
+-------------------------------------------------------------------------+
|                  GREENFIELD SETUP -> BUILD LOOP (macOS)                 |
+-------------------------------------------------------------------------+
|  1. Scaffold with official CLI (`uv`, `npm`, `create-next-app`)         |
|  2. Add Context7 MCP (live docs) + starter `CLAUDE.md` + baseline git   |
|  3. Add fast safety nets (`.claude/settings.json` + format `/hooks`)    |
+-------------------------------------------------------------------------+
                                   |
                                   v
+-------------------------------------------------------------------------+
|  4. Build One Vertical Slice at a Time:                                 |
|     Plan Mode (`Shift+Tab` x2) -> Tests/Schema -> Implementation        |
|     -> Run tests & check diff -> `git commit` -> `/clear` -> Next slice |
+-------------------------------------------------------------------------+
```

> [!TIP]
> **Why scaffold first instead of asking Claude to invent files from scratch?** Official CLIs (`create-next-app`, `uv init`, `npm init`) generate exact, up-to-date configs (`tsconfig.json`, `pyproject.toml`, lockfiles) in two seconds with zero guesswork—and give you a clean first `git commit` to roll back to if anything goes sideways.

### Example: Python Project (`uv` + `pytest` + `ruff`)

Ideal for CLI tools, data pipelines, FastAPI backends, or AI scripts on macOS.

**1. Scaffold, add Context7, and commit your baseline:**

```bash
mkdir my-python-api && cd my-python-api
git init
uv init --python 3.12
uv add fastapi pydantic
uv add --dev pytest ruff
claude mcp add --transport http context7 --scope project https://mcp.context7.com/mcp
git add . && git commit -m "chore: initial uv Python scaffold"
```

**2. Starter `CLAUDE.md` (short and crystal clear):**

```markdown
# CLAUDE.md

## Commands
- `uv run pytest` - Run test suite
- `uv run ruff check .` - Lint code
- `uv run ruff format .` - Format code
- `uv run fastapi dev app/main.py` - Start local API server

## Rules
- Always manage packages and run tools through `uv` (never bare `pip`).
- Add type hints and concise docstrings on all public functions.
- Check latest library syntax via context7 before adding new dependencies.
```

**3. Auto-format hook & safe permissions (`.claude/settings.json`):**

```json
{
  "permissions": {
    "allow": ["Bash(uv run pytest:*)", "Bash(uv run ruff:*)"],
    "deny": ["Bash(rm -rf:*)"]
  },
  "hooks": {
    "PostToolUse": [
      {
        "matcher": "Write|Edit",
        "hooks": [
          {
            "type": "command",
            "command": "jq -r '.tool_input.file_path' | { read fp; [[ \"$fp\" =~ \\.py$ ]] && uv run ruff format \"$fp\"; }"
          }
        ]
      }
    ]
  }
}
```

**4. First vertical slice prompt (with `⏸ plan mode on`):**

```text
> Design and implement a `/health` endpoint in `app/main.py` plus a unit test in `tests/test_health.py` using FastAPI TestClient. Keep it minimal.
```

**Outcome:** Claude proposes a 2-file plan, writes `app/main.py` + `tests/test_health.py`, Ruff auto-formats both files immediately on save, `uv run pytest` passes without permission prompts, and you commit a working slice in minutes.

---

### Example: Node.js Backend API (`TypeScript` + `Vitest`)

Great for REST/GraphQL backends, Express/Fastify services, or worker scripts.

**1. Scaffold TypeScript + Vitest and commit baseline:**

```bash
mkdir my-node-service && cd my-node-service
git init
npm init -y
npm install zod
npm install -D typescript tsx vitest @types/node
npx tsc --init
claude mcp add --transport http context7 --scope project https://mcp.context7.com/mcp
git add . && git commit -m "chore: initial Node.js + TypeScript scaffold"
```

**2. Starter `CLAUDE.md` + path-scoped rule (`.claude/rules/routes.md`):**

```markdown
# CLAUDE.md

## Commands
- `npm run dev` - Run dev server via `tsx watch src/index.ts`
- `npm run test` - Run Vitest (`vitest run`, never watch mode in CI/scripts)
- `npx tsc --noEmit` - Typecheck

## Architecture
- `src/routes/` - HTTP route handlers
- `src/services/` - Business logic (pure functions where possible)
- `src/schemas/` - Zod request/response schemas
```

Add `.claude/rules/routes.md` so route validation rules only load when touching routes:

```markdown
---
paths:
  - "src/routes/**/*.ts"
---
- Validate `req.body` and `req.params` with Zod schemas from `src/schemas/`.
- Return structured `{ error: string }` JSON with proper 4xx status codes; never leak stack traces.
```

**3. First vertical slice prompt:**

```text
> Create `POST /users` validation schema (`src/schemas/user.ts`), service (`src/services/userService.ts`), route (`src/routes/users.ts`), and Vitest tests (`src/routes/users.test.ts`). Walk through a plan first.
```

**Outcome:** Claude loads `routes.md` automatically when creating `src/routes/users.ts`, keeps business logic separated from HTTP handlers, runs `vitest run` + `tsc --noEmit`, and leaves you with clean, modular TypeScript to review before running `/clear` for the next endpoint.

---

### Example: Next.js Full-Stack Web App (`App Router` + `Tailwind` + `Playwright`)

Best when building modern UI + backend routes together where live browser checks shine.

**1. Scaffold with `create-next-app`, wire Context7 + Playwright, and commit:**

```bash
npx create-next-app@latest my-next-app --typescript --tailwind --eslint --app --src-dir
cd my-next-app
claude mcp add --transport http context7 --scope project https://mcp.context7.com/mcp
claude mcp add playwright --scope project -- npx -y @playwright/mcp@latest
git add . && git commit -m "chore: initial Next.js scaffold"
```

**2. Starter `CLAUDE.md` + UI rule (`.claude/rules/ui.md`):**

```markdown
# CLAUDE.md

## Commands
- `npm run dev` - Start Next.js dev server (`http://localhost:3000`)
- `npm run lint` - ESLint check
- `npm run test` - Run Vitest unit tests
- `npm run build` - Production build check

## Conventions
- Use `context7` for latest Next.js App Router and Tailwind v4 APIs.
- Put reusable UI primitives in `src/components/ui/`.
- Showcase new components in `src/app/preview/page.tsx` only.
```

**3. First vertical slice + visual verification workflow:**

1. Build your first shared component via a Skill (`/ui-component Button | primary and secondary button variants`).
2. Add a read-only `ui-ux-reviewer` subagent (`/agents`) with Playwright enabled and `Edit` tools turned off.
3. Let `ui-ux-reviewer` open `http://localhost:3000/preview` across mobile (`375px`) and desktop (`1200px`), verify contrast and keyboard `Tab` focus, and hand feedback back to your main session.
4. Inspect `git diff`, check the page yourself in Chrome/Safari, commit, and run **`/clear`** before building your first real page!

> [!TIP]
> **When to add Skills & Subagents in a new codebase:** Don't over-engineer `.claude/skills/` on Hour 1 before your folder structure settles. Build your first 1–2 slices manually with Claude, wait until you notice a pattern you want repeated identically (like adding components or API endpoints), and *then* freeze that exact pattern into a `SKILL.md` pointing at your real code as the reference example!

---

## Disciplined AI-Assisted Engineering (Not Vibe Coding)

As a newer software engineer, Claude Code can 5x your speed—or quietly stunt your growth if you stop thinking critically. Keep these habits front and center:

1. **Understand every line before committing:** Never merge code you cannot explain to a teammate. If Claude uses a TypeScript generic, React hook pattern, or SQL index you don't recognize, ask *"Explain how lines 15–35 work and why you chose this approach"* before moving on.
2. **Small diffs beat hero prompts:** A 40-line diff takes 60 seconds to review and spot bugs in; an 800-line AI rewrite hides subtle edge-case failures that will eat your entire weekend later.
3. **Always verify with real execution:** Models sound confident even when wrong. Run the test suite, typechecker, linter, and open the actual UI in your browser (or via Playwright MCP).
4. **Context hygiene is a daily skill:** Give exact `@file` paths, keep `CLAUDE.md` sharp with `.claude/rules/`, run `/clear` between tasks, and use `Esc` + `Esc` (`/rewind`) the moment a conversation goes sideways.
5. **Protect your own problem-solving muscles:** Treat Claude Code like a capable junior/mid-level developer working beside you—you remain the **tech lead**. Let Claude handle boilerplate, test scaffolding, and search-heavy refactors while you own the architecture, edge cases, and final judgment.

---

## macOS Quick Reference & Shortcuts Cheat Sheet

| Key / Prefix | Action | Concrete Example & What Happens |
| :--- | :--- | :--- |
| **`?`** | Show all input prefixes & shortcuts at an empty prompt | Clear the prompt and press `?` -> displays the inline cheat menu listing `!` (bash), `/` (commands), `@` (files), and keybinds |
| **`! <cmd>`** | **Bash mode:** Run a shell command directly without leaving Claude | Type `! git status` -> runs `git status` locally in your shell and prints branch/modified files without burning an AI turn |
| **`/`** | Open built-in commands and Skills autocomplete | Type `/ui` then press `Tab` -> autocompletes `/ui-component ` with its greyed `argument-hint` ready for input |
| **`@ <path>`** | Attach specific files or directories into prompt context | Type `@src/lib/auth.ts explain token refresh` -> attaches `auth.ts` immediately so Claude reads the exact file |
| **`Shift+Enter`** | Insert a newline in your prompt (configured via `/terminal-setup`) | Press `Shift+Enter` after line 1 -> drops to line 2 inside the same prompt box for multi-line specs without sending |
| **`Shift+Tab`** | Cycle modes: Default -> Accept Edits -> Plan Mode | Press `Shift+Tab` twice -> status bar switches to `⏸ plan mode on` so Claude explores read-only before touching code |
| **`Option+Cmd+K`** | Send selected code in VS Code straight into Claude's prompt | Highlight lines 12–28 in VS Code and press `Option+Cmd+K` -> inserts `@src/app/page.tsx#L12-28` into your active Claude prompt |
| **`Up` / `Down`** | Cycle through previous prompt history | Press `Up` at an empty prompt -> recalls your previous prompt so you can tweak a typo and resend quickly |
| **`Esc`** | Interrupt active generation or close overlays | Press `Esc` mid-response (`esc to interrupt`) -> stops Claude immediately, or exits `/mcp` / `/` menus back to chat |
| **`Esc` + `Esc`** | Open **Rewind** menu (`/rewind`) to restore code, chat, or both | Press `Esc` twice on an empty line -> pick turn #2 -> choose *Restore code and conversation* to undo a bad refactor |
| **`Ctrl+R`** | Expand collapsed tool outputs or compact summaries | See `Listed 37 paths (ctrl+r to expand)` -> press `Ctrl+R` to reveal the full file list or `/compact` summary |
| **`Ctrl+O`** | Toggle detailed transcript / inspect parallel subagent output | Press `Ctrl+O` during a subagent or hook run -> opens detailed transcript view showing hidden tool calls and hook `stdout` |
| **`Ctrl+B`** | Move a running command or agent into the background (`/bashes` to manage) | Run `npm run test` or a dev server -> press `Ctrl+B` -> task continues in the background while you keep chatting (`/bashes` to check) |

### Visual Map: Prompt Controls at a Glance

```text
+-------------------------------------------------------------------------+
|  CLAUDE CODE PROMPT (macOS Terminal / VS Code Integrated Terminal)      |
+-------------------------------------------------------------------------+
|  > @src/app/api/orders/route.ts    <-- `@` attaches exact file context  |
|    Add Zod validation and          <-- `Shift+Enter` adds clean lines   |
|    return 400 on invalid JSON.                                          |
|                                                                         |
|  [Enter] Send   [Up/Down] Past prompts   [Option+Cmd+K] Push VS Code    |
|  [?] Keys   [!] ! git status   [/] /clear /compact /mcp                 |
+-------------------------------------------------------------------------+
|  Status Bar: ⏸ plan mode on (Shift+Tab to cycle)   In route.ts (IDE)    |
+-------------------------------------------------------------------------+
         |                        |                         |
         v                        v                         v
   [Esc] Stop turn        [Ctrl+R] Expand logs      [Ctrl+B] Background
   [Esc+Esc] Rewind       [Ctrl+O] Transcript/Agent  (`/bashes` to view)
```

### Shortcuts in Action: Terminal Snippets

#### Input Prefixes (`?`, `!`, `/`, `@`)

```text
# Show available prefixes without leaving your session
> ?
  ! for bash mode   / for commands   @ for file paths

# Run quick Git or test checks directly in your shell (`!` uses zero AI tokens)
> ! git status
  On branch claude-edits
  Changes not staged for commit:
    modified:   src/components/ui/Button/Button.tsx
    ... +8 lines (ctrl+r to expand)

# Combine `@` file targeting with a slash skill
> /ui-component Card | clean card container matching @src/app/globals.css
```

#### Multi-Line Drafting, Mode Cycling & IDE Push (`Shift+Enter`, `Shift+Tab`, `Option+Cmd+K`, `Up`/`Down`)

```text
# 1. Press `Shift+Tab` twice until status bar reads:
  ⏸ plan mode on (shift+Tab to cycle)

# 2. Highlight lines 12-28 in VS Code and press `Option+Cmd+K` -> inserts file + lines.
# 3. Use `Shift+Enter` to write a structured prompt cleanly across lines:
> Refactor @src/lib/queries.ts#L12-28 to add caching:
  - Keep existing return types unchanged
  - Add unit tests in @src/lib/queries.test.ts
  - Do NOT modify components yet

# Tip: Press `Up` after fixing something manually to re-run or edit your last prompt!
```

#### Interrupting, Rewinding & Inspecting Output (`Esc`, `Esc + Esc`, `Ctrl+R`, `Ctrl+O`, `Ctrl+B`)

```text
# Mid-generation: Claude starts editing the wrong file -> press `Esc` once:
  Interrupted · What should Claude do instead?

# Want to undo the last two turns cleanly -> press `Esc` twice (or run `/rewind`):
  Jump to a previous message:
    1. Refactor @src/lib/queries.ts...
  > 2. Also rename the helper...
  Restore: [Code and conversation]  [Code only]  [Conversation only]

# Long tool output collapsed -> press `Ctrl+R` to expand inline:
  Read 42 lines (ctrl+r to expand)

# Subagents or hooks running -> press `Ctrl+O` for full transcript details,
# or press `Ctrl+B` while a slow command runs to keep working in chat:
  Running `npm run test`... (ctrl+b to run in background)
> /bashes
  1. npm run test (running)
```

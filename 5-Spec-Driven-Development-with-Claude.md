# Spec Driven Development with Claude

A practical, beginner-friendly guide to building software features reliably with **Claude Code** using a structured **Spec-Driven Development** workflow—moving cleanly from a non-technical feature specification, to a codebase-grounded technical plan, to verified implementation on an isolated Git branch.

## Table of Contents

- [What Is Spec-Driven Development and Why Use It](#what-is-spec-driven-development-and-why-use-it)
- [Core Architecture and Project Layout](#core-architecture-and-project-layout)
- [Building the Spec Template and Custom Slash Command](#building-the-spec-template-and-custom-slash-command)
- [Upgrading Custom Commands to Modern Claude Skills](#upgrading-custom-commands-to-modern-claude-skills)
- [Generating and Refining a Feature Spec](#generating-and-refining-a-feature-spec)
- [Creating a Technical Implementation Plan with Plan Mode](#creating-a-technical-implementation-plan-with-plan-mode)
- [Choosing Models and Configuring Extended Thinking](#choosing-models-and-configuring-extended-thinking)
- [Implementing, Verifying, and Merging the Feature](#implementing-verifying-and-merging-the-feature)
- [End-to-End Workflow Cheat Sheet and Common Pitfalls](#end-to-end-workflow-cheat-sheet-and-common-pitfalls)
- [Knowledge Check Quiz](#knowledge-check-quiz)

---

## What Is Spec-Driven Development and Why Use It

When beginners start coding with an AI agent, the most common habit is typing a short one-sentence request—such as *"Add login and signup forms to my app"*—and immediately letting the AI edit files. This ad-hoc style (often called **vibe coding**) works for tiny throwaway demos, but breaks down fast on real projects. Because your prompt left dozens of decisions unspoken, the AI has to **guess**: What validation rules do you want? Should it create reusable components or put everything in one giant page? Should it install a third-party form library or use React state? Where do tests live?

**Spec-Driven Development** solves that guesswork by splitting feature work into distinct, deliberate phases where you stay firmly in control as the engineer:

1. **High-Level Spec:** Describe *what* the feature should do from a user's perspective—without writing code—on a brand-new Git branch.
2. **Technical Plan:** Let Claude inspect your real codebase in read-only **Plan Mode** and produce a detailed, file-by-file blueprint of *how* to build it.
3. **Implement the Plan:** Switch to your strongest instruction-following model and reasoning settings to execute the agreed-upon plan, run tests, and fix lint/test errors.
4. **Code Review (Optional Final Gate):** Inspect the diff yourself (and optionally run a fresh-context AI review) before merging the branch back into `main`.

```text
AD-HOC PROMPTING ("Vibe Coding")
  Short prompt  --->  AI guesses requirements & code  --->  Bloated/wrong edits on main
                                                                    |
                                                        Hard to debug or undo cleanly

SPEC-DRIVEN DEVELOPMENT
  1. High-Level Spec (/spec + new Git branch)
        |   You define WHAT to build & answer open questions
        v
  2. Technical Plan (Plan Mode - Read-Only Research)
        |   Claude reads your repo & proposes HOW to build it -> You review & save
        v
  3. Implement the Plan (Opus + Extended Thinking)
        |   Claude writes code + tests, runs lint/tests, self-fixes failures
        v
  4. Human Review & Merge (Inspect code + browser test + git merge)
            Clean, predictable feature merged safely into main
```

### End-to-End Workflow Pipeline

```mermaid
flowchart TD
    A["Start with a clean Git working tree on main"] --> B["Run /spec with a short feature idea"]
    B --> C["Claude creates branch: claude/feature/slug"]
    C --> D["Claude writes non-technical spec in _specs/slug.md"]
    D --> E["Human review: edit requirements and answer Open Questions"]
    E --> F["Enter Plan Mode and attach _specs/slug.md"]
    F --> G["Parallel Explore subagents scan existing codebase conventions"]
    G --> H["Claude drafts technical plan in ~/.claude/plans/"]
    H --> I["Save plan to _plans/slug.md and review steps"]
    I --> J["Git checkpoint: commit _specs/slug.md and _plans/slug.md"]
    J --> K["Clear or refresh context, select Opus, verify Thinking mode"]
    K --> L["Prompt Claude to implement _plans/slug.md"]
    L --> M["Claude writes code and tests, then runs lint and test suite"]
    M --> N{"All tests and lint checks pass?"}
    N -- "No" --> O["Claude reads error output and fixes issues"]
    O --> M
    N -- "Yes" --> P["Human inspection: read diffs and test UI in browser"]
    P --> Q["Commit changes and merge feature branch into main"]
```

### Lightweight Spec Workflow vs. Heavyweight Spec Frameworks

Several open-source toolkits—most notably **GitHub Spec Kit**—popularized spec-first AI coding. Heavyweight spec frameworks generate large multi-file specification suites, automated templates, and rigid ceremonies around every change. While thorough, they can feel overly bureaucratic and make the developer feel detached from the actual code.

The lightweight workflow covered in this guide keeps the core insight of GitHub Spec Kit (**never code before agreeing on a spec**) while stripping away unnecessary overhead so you stay hands-on:

| Dimension | Ad-Hoc Prompting | Heavyweight Frameworks (e.g., Spec Kit) | Lightweight Spec-Driven Workflow |
| :--- | :--- | :--- | :--- |
| **Setup Overhead** | None | High (CLI tooling, rigid scaffolding) | Low (one template + one custom command/skill) |
| **Guesswork Risk** | Very high—AI invents requirements | Very low | Very low |
| **Developer Control** | Low—reacting to surprises after edits | Medium—process can feel detached from code | High—you answer questions, edit plans, and approve every phase |
| **Artifact Clutter** | None (chat history disappears) | Many generated governance files | Just two readable Markdown files (`_specs/` and `_plans/`) |
| **Best Use Case** | Single-line typo or quick question | Large multi-team enterprise governance | Everyday feature engineering in solo or team repos |

### Why Git Branch Isolation Is Built Into Step One

Before Claude writes even a single line of Markdown for a spec, the workflow checks that your repository is clean and switches you to a dedicated **feature branch** (such as `claude/feature/authentication-forms`).

For beginners, think of a **Git branch** as a safe parallel copy of your project's timeline:

```text
main branch:       (init) ---- (layout) ---- (navbar)              [Untouched & always working!]
                                                 \
feature branch:                                   (spec + plan) ---- (forms + tests)
                                                                            |
                                                  If things go badly: delete branch!
                                                  If everything works: merge back into main!
```

Because an AI coding agent can modify 20+ files in a couple of minutes, letting it work directly on `main` is risky. If an experiment spirals in the wrong direction, untangling mixed changes on `main` is painful. With branch isolation, recovery is a single command: discard the branch and `main` remains spotless.

> [!IMPORTANT]
> **Never skip version control with AI coding tools:** Always work inside a Git repository with clean commits before invoking an AI agent to modify files. Branch isolation and frequent checkpoints are your primary safety net.

---

## Core Architecture and Project Layout

A typical project using this workflow keeps its AI configuration, templates, specs, plans, and source code cleanly separated. For example, inside a Next.js + TypeScript + Vitest web application:

```text
my-project/
├── .claude/
│   ├── commands/
│   │   ├── spec.md                 # Custom /spec slash command (legacy location)
│   │   └── commit-message.md       # Helper command to generate commit messages
│   ├── skills/                     # Modern recommended location (Skills standard)
│   │   └── spec/
│   │       ├── SKILL.md            # Upgraded /spec skill definition
│   │       └── template.md         # Bundled spec template (optional)
│   └── settings.local.json         # Personal permission overrides (gitignored)
├── _specs/                         # Non-technical feature specifications
│   ├── template.md                 # Reusable blueprint for every new spec
│   └── authentication-forms.md     # Generated spec for a specific feature
├── _plans/                         # Detailed technical implementation plans
│   └── authentication-forms.md     # Generated plan saved from Plan Mode
├── app/                            # Application routes/pages (e.g., /login, /signup)
├── components/                     # Reusable UI components
├── tests/                          # Automated unit/integration tests (e.g., Vitest)
├── CLAUDE.md                       # Project-wide coding rules (e.g., "omit semicolons")
└── package.json
```

### Why Underscore Prefixes (`_specs/`, `_plans/`) Are Used

The leading underscore in `_specs/` and `_plans/` has no special meaning to Claude Code or Git—it is purely a **developer ergonomics trick**. In VS Code, Cursor, and macOS Finder, folders are sorted alphabetically, and punctuation like `_` sorts *before* letters `a`–`z` (right below dot-folders like `.claude/`). That pins your active specs and plans right at the top of the sidebar where you can open and click them effortlessly instead of scrolling past `app/`, `components/`, and `node_modules/`.

### Understanding the Boundary: Spec vs. Plan

Beginners often blur specifications and plans into one document. Keeping them strictly separate is what makes this workflow reliable:

```text
+--------------------------------------+       +--------------------------------------+
|          SPEC (_specs/*.md)          |       |         PLAN (_plans/*.md)           |
+--------------------------------------+       +--------------------------------------+
| Audience: Humans & Product Thinking  |       | Audience: Coding Agent & Reviewer    |
| Focus:    WHAT should happen         |       | Focus:    HOW to build it in code    |
| Contents:                            |       | Contents:                            |
|  - Summary of user goal              |       |  - Exact file paths to create/edit   |
|  - Functional behavior               |  ==>  |  - TypeScript interfaces & props     |
|  - Edge cases (empty input, Enter)   |       |  - CSS/Tailwind & icon conventions   |
|  - Acceptance criteria               |       |  - Step-by-step code patterns        |
|  - Open questions for human          |       |  - Design decisions & test specs     |
| NO code snippets or file paths!      |       | Grounded in real repo exploration!   |
+--------------------------------------+       +--------------------------------------+
```

**Why keep code out of the spec?** When you run `/spec`, Claude has *not* yet deeply analyzed every CSS module, helper utility, or component pattern in your codebase. If it guesses component names or code snippets inside the spec, those premature guesses can steer later implementation down the wrong path. Keep the spec focused purely on behavior, edge cases, and open questions, and let **Plan Mode** inspect the codebase to determine the exact technical implementation.

---

## Building the Spec Template and Custom Slash Command

To automate spec creation consistently every time you build a feature, you set up two files:

1. **`_specs/template.md`:** A consistent Markdown skeleton that every generated spec must follow.
2. **`.claude/commands/spec.md`:** A custom slash command instructing Claude how to validate Git state, create a feature branch, and populate that template from a short plain-English idea.

### Step One: Create the Spec Template (`_specs/template.md`)

Create the `_specs` directory at the root of your project and add `template.md`:

```markdown
# Spec for <feature-name>

branch: claude/feature/<feature-name>
figma_component (if used): <figma-component-name>

## Summary
...

## Functional Requirements
- ...

## Figma Design Reference (only if referenced)
- File: ...
- Component name: ...
- Key visual constraints: ...

## Possible Edge Cases
- ...

## Acceptance Criteria
- ...

## Open Questions
- ...

## Testing Guidelines
Create a test file(s) in the ./tests folder for the new feature, and create meaningful tests for the following cases, without going too heavy:
- ...
```

#### Every Section of the Template Explained

- **Header (`# Spec for <feature-name>`) & Metadata (`branch`, `figma_component`):** Records which Git branch owns this spec so anyone opening the file later knows immediately where the work lives. The optional `figma_component` line leaves a clean hook if you later connect Figma via an MCP server; when working without Figma, Claude leaves it blank or omits design details.
- **`## Summary`:** Restates your short feature prompt into a clear, readable paragraph describing the user-facing goal.
- **`## Functional Requirements`:** Lists every concrete capability the feature must provide (inputs, labels, buttons, navigation links, validation behavior, accessibility, responsiveness).
- **`## Figma Design Reference (only if referenced)`:** Reserved for visual design constraints (colors, spacing, layout) when a design file is supplied. Keeping `(only if referenced)` in the heading tells Claude not to invent fake Figma details when none were provided.
- **`## Possible Edge Cases`:** Forces Claude to brainstorm things users might do unexpectedly—submitting empty fields, entering invalid formats, double-clicking or rapidly toggling UI controls, pressing `Enter` to submit, or triggering browser autofill. Beginners frequently miss edge cases until bugs hit production; having Claude list them upfront catches them before coding starts.
- **`## Acceptance Criteria`:** Defines objective, testable "done" statements (e.g., *"Clicking the submit button logs form data to the browser console without reloading the page"*).
- **`## Open Questions`:** Arguably the most helpful section for beginners. Instead of silently guessing ambiguous details (such as *"Should we include a 'Remember Me' checkbox?"* or *"Should password length be enforced on the frontend?"*), Claude writes those questions here so you can review and answer them before any code is planned.
- **`## Testing Guidelines`:** Points Claude to your test directory (`./tests`) and instructs it to generate *meaningful* tests **"without going too heavy"**—preventing the common AI pitfall of writing dozens of noisy, brittle tests that break on minor UI tweaks.

---

### Step Two: Create the Custom `/spec` Command (`.claude/commands/spec.md`)

In Claude Code, placing a Markdown file inside `.claude/commands/` registers a reusable project-level slash command named after the filename. Creating `.claude/commands/spec.md` lets anyone on the project type `/spec <idea>` in the Claude Code prompt.

Create `.claude/commands/spec.md` with the following contents:

```markdown
---
description: Create a feature spec file and branch from a short idea
argument-hint: Short feature description
allowed-tools: Read, Write, Glob, Bash(git status *), Bash(git switch *)
---

You are helping to spin up a new feature spec for this application, from a short idea provided in the user input below. Always adhere to any rules or requirements set out in any CLAUDE.md files when responding.

User input: $ARGUMENTS

## High level behavior

Your job will be to turn the user input above into:

- A short, human-friendly feature title in Title Case (e.g., "New Heist Form")
- A git-safe kebab-case feature slug (e.g., `new-heist-form`)
- A safe git branch name not already taken (e.g., `claude/feature/new-heist-form`)
- A detailed markdown spec file under the `_specs/` directory

Then save the spec file to disk and print a short summary of what you did.

## Step 1. Check the current branch

Check the current Git branch and working tree status, and abort this entire process if there are any uncommitted, unstaged, or untracked files in the working directory. Tell the user to commit or stash changes before proceeding, and DO NOT GO ANY FURTHER.

## Step 2. Parse the arguments

From `$ARGUMENTS`, extract:

1. `feature_title`
   - A short, human readable title in Title Case.
   - Example: "Card Component for Dashboard Stats".

2. `feature_slug`
   - A git safe slug.
   - Rules:
     - Lowercase
     - Kebab-case
     - Only `a-z`, `0-9` and `-`
     - Replace spaces and punctuation with `-`
     - Collapse multiple `-` into one
     - Trim `-` from start and end
     - Maximum length 40 characters
   - Example: `card-component` or `card-component-dashboard`.

3. `branch_name`
   - Format: `claude/feature/<feature_slug>`
   - Example: `claude/feature/card-component`.

If you cannot infer a sensible `feature_title` and `feature_slug`, ask the user to clarify instead of guessing.

## Step 3. Switch to a new Git branch

Before creating any content, switch to a new Git branch using the `branch_name` derived from `$ARGUMENTS`. If the branch name is already taken, append a version number to it: e.g. `claude/feature/card-component-01`.

## Step 4. Draft the spec content

Create a markdown spec document that Plan mode can use directly and save it in the `_specs` folder using the `feature_slug` (for example, `_specs/<feature_slug>.md`). Use the exact structure defined in the spec template file here: @_specs/template.md. Do not add technical implementation details such as code examples.

## Step 5. Final output to the user

After the file is saved, respond to the user with a short summary in this exact format:

Branch: <branch_name>
Spec file: _specs/<feature_slug>.md
Title: <feature_title>

Do not repeat the full spec in the chat output unless the user explicitly asks to see it. The main goal is to save the spec file and report where it lives and what branch name to use.
```

> [!TIP]
> **Reloading Legacy Commands:** After creating a new file inside `.claude/commands/`, older Claude Code versions require you to exit your active session (`/exit`) and start or resume it (`claude` or `claude --resume`) before `/spec` appears in the `/` autocomplete menu. (If you place it under `.claude/skills/` instead, modern Claude Code detects skills dynamically.)

#### Expected Autocomplete Output

When you type `/spec` inside Claude Code, the built-in command palette displays your command using the `description` from its frontmatter:

```text
> /spec
  /spec            Create a feature spec file and branch from a short idea (project)
```

---

### Explaining Every Non-Trivial Sub-Concept in `spec.md`

Every part of `spec.md` uses a specific prompt-engineering or Claude Code mechanism. Understanding each piece lets you customize this pattern for your own team workflows:

#### YAML Frontmatter (`---` ... `---`)

The block wrapped between triple dashes (`---`) at the top of the file is **YAML frontmatter**—structured metadata that Claude Code reads before running the prompt:

- **`description`:** Shown in the `/` autocomplete menu so you remember what the command does.
- **`argument-hint`:** Displays helpful placeholder text next to the command (e.g., `Short feature description`) so anyone using `/spec` knows what kind of input to pass.
- **`allowed-tools`:** Pre-approves *only* the tools this command needs (`Read`, `Write`, `Glob`, `Bash(git status *)`, `Bash(git switch *)`). This follows the **principle of least privilege**: `/spec` can read templates, write Markdown specs, check Git status, and switch branches, without silently gaining permission to run arbitrary `rm` or `npm` commands.

> [!CAUTION]
> **Two Common `allowed-tools` Gotchas to Avoid:**
> 1. **Missing `git status`:** Step 1 instructs Claude to check for uncommitted/untracked files, which requires `git status`. If you only list `Bash(git switch *)` and omit `Bash(git status *)`, Claude has to pause and ask your permission to run `git status`.
> 2. **Space vs. Colon Wildcards:** Older tutorials write `Bash(git switch:*)` with a colon. Modern Claude Code standardizes on a **space before the asterisk** (`Bash(git switch *)`) so word boundaries match safely (for example, `Bash(ls *)` matches `ls -la` without accidentally matching `lsof`).

#### `$ARGUMENTS` Variable Injection

When you type `/spec Add login and signup forms`, Claude Code takes everything after `/spec` and substitutes it verbatim wherever `$ARGUMENTS` appears in the prompt file. Without `$ARGUMENTS`, your custom command would be static and unable to accept a feature idea dynamically.

#### Respecting `CLAUDE.md`

`CLAUDE.md` is Claude Code's persistent project memory file (holding coding rules, tech stack notes, and conventions). Reminding the command *"Always adhere to any rules or requirements set out in any CLAUDE.md files"* ensures that if your `CLAUDE.md` forbids certain libraries or defines project-wide constraints, the generated spec respects them right from the start.

#### The Clean Working Tree Guard (Step 1)

Beginner Git users often wonder what "uncommitted, unstaged, or untracked" files actually mean:

- **Untracked file:** A brand-new file Git has never tracked yet.
- **Unstaged change:** Edits made to a tracked file that haven't been added with `git add` yet.
- **Uncommitted (staged) change:** Edits added with `git add` that haven't been committed with `git commit` yet.

If you switch to a new branch while you have unfinished edits lying around, Git carries those dirty edits onto your new feature branch—mixing unrelated work together. Telling Claude **"abort this entire process... and DO NOT GO ANY FURTHER"** acts as a hard circuit breaker forcing you to run `git commit` or `git stash` before starting a new feature.

#### Kebab-Case Slugs and Branch Naming Conventions (Step 2)

A **slug** is a short, safe identifier used in filenames and branch names. **Kebab-case** joins lowercase words with hyphens (like `authentication-forms` instead of `Authentication Forms` or `authentication_forms`). Enforcing strict slug rules (`a-z`, `0-9`, `-`, max 40 characters) guarantees your filename (`_specs/authentication-forms.md`) and Git branch (`claude/feature/authentication-forms`) will never fail due to spaces, punctuation, or terminal truncation.

#### Inline Context with `@_specs/template.md` (Step 4)

The `@` prefix tells Claude Code to resolve and read `_specs/template.md` directly as context when executing the command. Combined with *"Do not add technical implementation details such as code examples"*, it enforces consistent structure while keeping the spec strictly non-technical.

#### Suppressing Chat Bloat (Step 5)

Without Step 5's instruction (*"Do not repeat the full spec in the chat output"*), LLMs happily print the entire 70-line spec into your terminal right after writing it to disk. Printing just three lines (`Branch`, `Spec file`, `Title`) keeps your terminal clean and saves precious tokens in your **context window** (the AI's working memory).

> [!NOTE]
> **Watch Out for Small Wording Contradictions in Custom Prompts:** When writing your own command prompts, keep labels consistent across sections. For example, don't write *"feature title in kebab-case"* in the overview if Step 2 asks for `feature_title` in *Title Case* and `feature_slug` in *kebab-case*, and make sure Step 5 prints `_specs/<feature_slug>.md` (with the underscore) rather than `specs/<feature_slug>.md`. Clear, consistent prompts produce far cleaner tool execution.

---

## Upgrading Custom Commands to Modern Claude Skills

While `.claude/commands/spec.md` continues to work for backward compatibility, Anthropic has merged custom slash commands into the modern **Skills** standard (`.claude/skills/<skill-name>/SKILL.md`).

### Why Skills Are Better Than `.claude/commands/*.md`

| Feature | Legacy Command (`.claude/commands/spec.md`) | Modern Skill (`.claude/skills/spec/SKILL.md`) |
| :--- | :--- | :--- |
| **File Structure** | Single standalone `.md` file only | Dedicated folder (`spec/`) holding `SKILL.md` plus supporting assets (like `template.md` or helper scripts) |
| **Context Efficiency** | Prompt menu loads command list | **Progressive disclosure:** only `name` and `description` load at startup; full instructions load only when invoked |
| **Invocation Control** | Manual `/spec` only | Supports manual `/spec` **and** optional `disable-model-invocation: true` to prevent accidental auto-triggering |
| **Context Isolation** | Always runs in main chat | Supports optional `context: fork` to run in an isolated subagent if desired |
| **Precedence** | Legacy fallback | Recommended standard—if both share a name, the **Skill** wins |

### Recommended Modern Setup: `.claude/skills/spec/SKILL.md`

If you want to follow the latest Claude Code convention, create `.claude/skills/spec/SKILL.md` (and either reference `@_specs/template.md` or keep `template.md` right inside `.claude/skills/spec/`):

```markdown
---
name: spec
description: Create a non-technical feature spec file and switch to a new Git feature branch from a short idea.
argument-hint: Short feature description
disable-model-invocation: true
allowed-tools: Read, Write, Glob, Bash(git status *), Bash(git switch *)
---

You are helping to spin up a new feature spec for this application from the user input below. Always adhere to any rules set out in CLAUDE.md.

User input: $ARGUMENTS

## Step 1. Check the current Git state
Run `git status` and abort immediately if there are any uncommitted, unstaged, or untracked files. Tell the user to commit or stash changes before proceeding, and DO NOT GO ANY FURTHER.

## Step 2. Parse arguments
Extract:
1. `feature_title`: Short Title Case name (e.g., "Authentication Forms").
2. `feature_slug`: Lowercase kebab-case (`a-z`, `0-9`, `-` only, max 40 chars, e.g., `authentication-forms`).
3. `branch_name`: `claude/feature/<feature_slug>`.

If you cannot infer a sensible title and slug, ask the user to clarify instead of guessing.

## Step 3. Create and switch to the feature branch
Switch to `branch_name` using `git switch -c`. If the branch already exists, append `-01` (or next available suffix).

## Step 4. Write the spec
Draft a non-technical specification (no code examples or implementation details) saved to `_specs/<feature_slug>.md` following the exact structure in @_specs/template.md.

## Step 5. Report summary
Reply only with:
Branch: <branch_name>
Spec file: _specs/<feature_slug>.md
Title: <feature_title>
```

> [!IMPORTANT]
> **Why `disable-model-invocation: true` Matters Here:** Because `/spec` runs `git switch -c` and creates a new branch, you only want it to run when *you* explicitly type `/spec`. Setting `disable-model-invocation: true` prevents Claude from deciding on its own mid-conversation to invoke the skill and switch branches unexpectedly.

---

## Generating and Refining a Feature Spec

With your command (or skill) and template in place, you are ready to generate your first specification. Suppose your app currently has empty placeholder pages at `app/(public)/login/page.tsx` and `app/(public)/signup/page.tsx`, and you want to build frontend-only authentication forms (logging submissions to the console until backend auth is wired up later).

### Providing Context Without Overloading the Prompt

Claude Code can receive file context in two ways:

1. **IDE Active-File Context (Automatic):** When running Claude Code inside VS Code or Cursor, notice the status indicator in the lower-right corner of the prompt box (for example, `In page.tsx` or `2 lines selected`). Whatever file or text selection is currently focused in your editor is automatically attached as context.
2. **Explicit `@` Mentions (Manual):** Typing `@app/(public)/login/page.tsx` forces Claude to inspect that exact path immediately.

- **Small repositories:** You often don't need manual `@` mentions because Claude can locate two route files in seconds.
- **Large repositories:** Explicitly mentioning key files with `@` prevents Claude from wasting time and tokens searching dozens of unrelated directories.

### Understanding Permission Modes (`Shift+Tab`)

Before hitting `Enter`, look at the mode indicator directly underneath your input box. Pressing **`Shift+Tab`** cycles through Claude Code's three interactive permission modes:

```text
Press Shift+Tab to cycle:

  [1] Default Mode             --->  Asks permission before editing files OR running Bash
          |
          v (Shift+Tab)
  [2] >> accept edits on       --->  Auto-approves file Write/Edit; still asks for unapproved Bash
          |
          v (Shift+Tab)
  [3] || plan mode on          --->  Read-only research & planning; CANNOT modify files
```

When running `/spec`, toggling **`accept edits on`** allows Claude to create `_specs/authentication-forms.md` smoothly without interrupting you to approve the Markdown file creation, while still respecting any `Bash` tool restrictions.

### Running `/spec` on a Real Feature

Invoke `/spec` with a plain-English description of the user experience, desired controls, and intentional scope limits:

```text
> /spec Let's spec the authentication forms on the /login and /signup pages. They need email and password fields, a 'hide password' icon, and a submit button (signup/login). The forms should only log details to the console for now when they are submitted. We should be able to easily switch between the two forms.
```

#### Expected Terminal Output Sample

```text
● Read(_specs/template.md)
  L Read 28 lines

● I'll help you create a feature spec for the authentication forms. Let me start by checking the current git branch status.

● Bash(git status)
  L On branch main
    nothing to commit, working tree clean

● Great! The working directory is clean. Now I'll proceed with creating the spec.

  Parsed arguments:
  - feature_title: "Authentication Forms"
  - feature_slug: "authentication-forms"
  - branch_name: "claude/feature/authentication-forms"

  Let me switch to the new branch:

● Bash(git switch -c claude/feature/authentication-forms)
  L Switched to a new branch 'claude/feature/authentication-forms'

● Now I'll create the spec file:

● Write(_specs/authentication-forms.md)
  L Wrote 63 lines to _specs/authentication-forms.md

● Perfect! Here's the summary:

  Branch: claude/feature/authentication-forms
  Spec file: _specs/authentication-forms.md
  Title: Authentication Forms
```

### Reviewing and Answering Open Questions Inside the Spec

Once `_specs/authentication-forms.md` is created, **do not rush immediately into planning or coding**. Open the spec file and spend 5–10 minutes reviewing every section carefully. Because the spec is written in plain English, catching a mistake here takes seconds instead of rewriting React components later.

Inside the generated `_specs/authentication-forms.md`, you will find the structured requirements, edge cases, acceptance criteria, open questions, and testing guidelines. Most importantly, answer every bullet in **`## Open Questions`** directly inside the file:

```markdown
# Spec for authentication-forms

branch: claude/feature/authentication-forms

## Summary

Implement functional authentication forms on the `/login` and `/signup` pages with email and password fields, password visibility toggle, and submit functionality. Forms should log credentials to the console on submission. Users should be able to easily navigate between login and signup forms.

## Functional Requirements
- Email input field with appropriate type and validation attributes
- Password input field with toggle visibility functionality
- Hide/show password icon that switches between masked and plain text
- Submit button labeled "Log In" on login page and "Sign Up" on signup page
- Form submission handler that logs email and password to console
- Prevent default form submission behavior (no page reload)
- Links or buttons to navigate between login and signup pages
- Form validation feedback for empty or invalid email/password fields
- Accessible form labels and ARIA attributes where appropriate
- Responsive design that works on mobile and desktop

## Possible Edge Cases
- User submits form with empty email field
- User submits form with empty password field
- User submits form with invalid email format
- User rapidly toggles password visibility
- User navigates between forms without clearing previous input
- User uses browser autofill for credentials
- User presses Enter key to submit form

## Acceptance Criteria
- Email and password fields render correctly on both pages
- Password visibility toggle icon changes state and reveals/hides password text
- Clicking submit button logs form data to browser console
- Form does not trigger page reload on submission
- Users can navigate between login and signup pages easily
- Form fields have appropriate HTML5 validation attributes
- All interactive elements are keyboard accessible
- Forms display consistent styling with existing design system

## Open Questions
- Should we validate email format before allowing submission? Light validation.
- Should we enforce minimum password length requirements? No.
- Should form inputs persist when navigating between login/signup? No.
- Do we need "Remember me" checkbox on login form? No.
- Should we include "Forgot password" link on login form? No.

## Testing Guidelines
Create test files in the ./tests folder for the authentication forms, and create meaningful tests for the following cases:
- Form renders with all required fields and submit button
- Password visibility toggle switches between hidden and visible states
- Form submission prevents default behavior and logs credentials to console
- Submit button displays correct label for login vs signup context
- Email field accepts valid email format
- Password field accepts text input and masks by default
- Navigation between login and signup forms works correctly
- Form validation prevents submission with empty required fields
```

Notice how powerful answering those five open questions is:
- If you hadn't answered them, Claude might have spent time inventing complex password-strength meters (even though a backend service like Firebase Auth will enforce password rules later), building unnecessary "Remember me" checkboxes, or adding dead "Forgot password" links.
- Answering `"Light validation."` and `"No."` right inside the Markdown file gives Plan Mode crisp constraints in seconds!

> [!TIP]
> **Latest Parallel Workflow Tip — Git Worktrees (`--worktree`):** If you frequently work on multiple features at the same time (or don't want your main editor window switching branches while background tasks run), modern Claude Code supports **Git worktrees** via `claude --worktree <name>`. Each worktree gives Claude its own isolated checkout directory and branch so parallel sessions never collide.

---

## Creating a Technical Implementation Plan with Plan Mode

Once your spec is refined and all open questions are answered, the next step is generating a detailed **technical implementation plan** using Claude Code's built-in **Plan Mode**.

### What Plan Mode Does Under the Hood

**Plan Mode** switches Claude Code into a **strictly read-only researcher and architect**. While in Plan Mode, Claude can read files, search patterns across directories, and inspect project dependencies, **but it cannot edit source files or execute destructive commands**.

When you ask Claude to plan a feature in Plan Mode, it uses a **multi-agent research architecture**:

```text
You (in Plan Mode: Shift+Tab -> "plan mode on")
  Prompt: "plan the feature described in this spec" (+ In authentication-forms.md)
      |
      v
Main Claude Agent (e.g., Sonnet)
  |
  +---> Explore Subagent 1 (Haiku) ---> Scans app/(public)/login & signup pages
  +---> Explore Subagent 2 (Haiku) ---> Inspects existing components/, CSS modules, icons
  +---> Explore Subagent 3 (Haiku) ---> Inspects tests/, Vitest config, & CLAUDE.md rules
      |
      v (Returns concise architectural findings—keeps main context clean!)
Main Claude Agent
  |
  +---> Writes full technical roadmap to ~/.claude/plans/<generated-slug>.md
  +---> Displays summary & asks: "Would you like to proceed?"
```

#### Non-Trivial Sub-Concepts Explained

1. **What Are Explore Subagents?**
   A **subagent** is a temporary, isolated helper AI instance spawned by the main Claude agent to perform a focused task. Plan Mode launches multiple **Explore** subagents in parallel—typically running on a fast, lightweight model like **Haiku**.
   - **Why this matters:** Reading 25 source files directly inside your main conversation would flood your working memory (context window) with thousands of lines of raw code. Instead, Explore subagents read those files inside their own isolated windows and send back only concise summaries of your project's patterns.

2. **Codebase-Grounded Planning vs. Blind Generation:**
   Because Plan Mode explores your real repository before designing anything, it picks up conventions that generic prompts miss:
   - **Existing CSS Classes:** It discovers global styles like `.btn` in `app/globals.css` and plans `Button.module.css` to extend `.btn` rather than reinventing button colors from scratch.
   - **Tailwind CSS Module Pattern:** It detects `@reference "../../app/globals.css";` so `@apply` utilities work properly inside CSS Modules.
   - **Component Folder Structure & Barrel Exports:** If existing components follow a 3-file folder layout (`Component.tsx`, `Component.module.css`, and `index.ts`), Plan Mode follows that exact pattern. *(Beginner note: a **barrel export** is simply an `index.ts` file containing `export { default } from "./Button"` so other files can write clean imports like `import Button from "@/components/Button"` instead of `"@/components/Button/Button"`.)*
   - **Installed Packages & `CLAUDE.md` Rules:** It uses the icon library you already have installed (`lucide-react`'s `Eye` and `EyeOff`) instead of installing duplicate packages, and catches style preferences in `CLAUDE.md` (such as omitting semicolons).
   - **Existing Bugs in Starter Files:** In the authentication example, exploring `app/(public)/login/page.tsx` reveals that the starter file accidentally named its exported component `SignupPage` instead of `LoginPage`—so the plan schedules fixing that typo automatically.

3. **Native Plan Storage (`~/.claude/plans/`) vs. Project Storage (`_plans/`):**
   By default, Claude Code writes its generated plan to a randomly named file inside your user home folder—for example, `~/.claude/plans/splendid-juggling-codd.md`—not inside your repository.
   - Pressing **`Ctrl+G`** opens that plan file directly in your editor (VS Code) so you can inspect or tweak it.
   - However, files in `~/.claude/plans/` are **not tracked by Git** and aren't tied to your project folder. Saving a copy into `_plans/<feature-slug>.md` keeps your architectural decisions version-controlled right beside `_specs/<feature-slug>.md`.

### Step-by-Step: Creating and Saving the Plan

1. Open `_specs/authentication-forms.md` in your editor so Claude sees `In authentication-forms.md` in the status bar (or tag it manually with `@_specs/authentication-forms.md`).
2. Cycle into Plan Mode by pressing **`Shift+Tab`** until the green indicator reads **`plan mode on (shift+tab to cycle)`** (or run **`/plan`** directly in modern Claude Code).
3. Prompt Claude:
   ```text
   > plan the feature described in this spec
   ```
4. Wait for the parallel Explore subagents to finish scanning your codebase (approve any read-only inspection commands if prompted).
5. When planning completes, Claude displays a verification checklist and prompts you with four choices:

```text
Would you like to proceed?

> 1. Yes, clear context and auto-accept edits (shift+tab)
  2. Yes, auto-accept edits
  3. Yes, manually approve edits
  4. Type here to tell Claude what to change

ctrl-g to edit in VS Code · ~/.claude/plans/splendid-juggling-codd.md
```

Instead of jumping straight into coding without reading the plan, select **Option 4** and instruct Claude to save the plan into your project's `_plans/` folder first:

```text
> 4. no, just save the plan to the _plans folder for later
```

*(Note: Even if you haven't created the `_plans/` directory yet, Claude will check for it and create `_plans/authentication-forms.md` automatically, or you can create the empty `_plans/` folder ahead of time.)*

### What a Complete Technical Plan Contains

Reviewing `_plans/authentication-forms.md` before coding gives you complete visibility into what Claude intends to build:

| Plan Section | What You Check During Review | Concrete Example from Authentication Forms |
| :--- | :--- | :--- |
| **Overview** | Confirms the high-level goal matches your spec | Functional `/login` and `/signup` forms with visibility toggle and console submit |
| **Critical Files** | Verifies new files, modified pages, and test locations match your repo layout | 5 new component folders (`Input`, `PasswordInput`, `Button`, `LoginForm`, `SignupForm`), 2 updated pages, 5 Vitest files |
| **Implementation Steps** | Inspects concrete file-by-file instructions, Tailwind/CSS rules, and component code | Create reusable `Input` + `PasswordInput` (`Eye`/`EyeOff`) + `Button` first; compose into `LoginForm`/`SignupForm`; update pages; write tests |
| **Design Decisions** | Verifies *why* Claude structured components a certain way | Separate `LoginForm` and `SignupForm` (Single Responsibility Principle so future divergence is easy), controlled React `useState` inputs, built-in HTML5 validation |
| **Technical Considerations** | Checks types, accessibility, and `CLAUDE.md` rules | TypeScript `InputProps` interface, `htmlFor`/`id` labels, `aria-label` on toggle button, omit semicolons per `CLAUDE.md` |
| **Verification Steps** | Provides a concrete checklist to confirm everything works after implementation | `npm test`, `npm run lint`, keyboard Tab/Enter testing, browser preview at `/login` and `/signup` |

> [!TIP]
> **Make a Git Checkpoint Commit Before Implementing:** Right after reviewing and refining `_specs/<slug>.md` and `_plans/<slug>.md`, commit both Markdown files to your feature branch (`git add _specs _plans && git commit -m "docs: add spec and plan for authentication forms"`). If the upcoming implementation goes badly, you can reset your code cleanly back to this commit without losing your spec or plan!

### Latest Plan Mode Upgrades to Know

- **Option 1 (`Yes, clear context and auto-accept edits`):** Newer versions of Claude Code include a built-in option to **clear the conversation context** before executing an approved plan. Clearing context removes noisy planning chatter and subagent summaries so the coding phase begins with a fresh, focused working memory containing only the approved plan and `CLAUDE.md`.
- **Break Massive Plans Into Phases:** If a feature plan spans 4+ big phases (e.g., database schema + API routes + auth + UI), **do not execute the entire plan in one giant run**. Save the plan, run `/clear`, implement Phase 1, test and commit it, then run `/clear` again before starting Phase 2.

---

## Choosing Models and Configuring Extended Thinking

Before executing the plan, two configuration choices dramatically affect implementation reliability: **which Claude model** executes the edits and **how deeply it reasons** before writing code.

### Plan Mode vs. Extended Thinking (Don't Confuse Them!)

Beginners often think Plan Mode and Extended Thinking are two names for the same feature. They operate on completely different layers:

```text
+----------------------------------+----------------------------------+
|            PLAN MODE             |        EXTENDED THINKING         |
+----------------------------------+----------------------------------+
| Controls: Permissions & Workflow | Controls: Model Reasoning Depth  |
| When:     BEFORE coding          | When:     DURING any turn        |
| Behavior:                        | Behavior:                        |
|  - Forces read-only exploration  |  - Opens a private reasoning     |
|  - Spawns Explore subagents      |    scratchpad before replying    |
|  - Outputs a Markdown roadmap    |  - Catches edge cases, flawed    |
|    for human approval            |    assumptions, & holes in plans |
+----------------------------------+----------------------------------+
```

In fact, **combining both**—drafting a solid plan in Plan Mode and then implementing it with Extended Thinking enabled—gives you both repository-grounded architecture *and* deep step-by-step problem solving when edge cases appear during coding.

### Selecting the Right Model (`/model`)

Run `/model` in Claude Code to switch models interactively (or start Claude with `claude --model opus`):

```text
> /model

Select model
Switch between Claude models. Applies to this session and future Claude Code
sessions. For other/previous model names, specify with --model.

  1. Opus    Most capable for complex work
> 2. Sonnet  Best for everyday tasks
  3. Haiku   Fastest for quick answers
```

| Phase | Recommended Model | Why It Fits |
| :--- | :--- | :--- |
| **Creating Specs (`/spec`)** | **Sonnet** | Fast, fluent, and inexpensive for turning short descriptions into clean Markdown specs |
| **Planning (Plan Mode)** | **Sonnet** (with **Haiku** subagents) | Fast orchestration while Haiku Explore subagents scan files cheaply in parallel |
| **Simple Plan Implementation** | **Sonnet** | Plenty fast and accurate for small UI components or straightforward single-file edits |
| **Complex / Multi-File Implementation** | **Opus** | Excels at adhering strictly to detailed multi-step plans without drifting or skipping steps |

> [!CAUTION]
> **Watch Your Token Budget with Opus + Extended Thinking:** Opus consumes usage quota faster than Sonnet, and Extended Thinking uses additional reasoning tokens on every turn. Use Sonnet for routine work and switch to Opus intentionally when executing multi-file implementation plans or debugging tricky architecture.

### Configuring Extended Thinking & Effort Levels

Extended Thinking gives Claude extra internal reasoning tokens before writing files or answering. In Claude Code, you can manage it in three ways:

1. **Global Toggle via `/config`:**
   Run `/config`, locate **`Thinking mode`** in the preferences list, and toggle `true` / `false` (`Enter` or `Space`). This saves globally across projects.
2. **Instant Keyboard Shortcut:**
   - **macOS:** Press **`Option + T`** (`⌥ + T`) to toggle Thinking mode on/off mid-session.
   - **Windows / Linux:** Press **`Alt + T`**.
3. **Single-Turn Trigger (`ultrathink`):**
   If you leave Thinking mode turned **off** by default to conserve tokens, include the word **`ultrathink`** inside a prompt whenever you need maximum reasoning for one hard turn:
   ```text
   > ultrathink: Implement @_plans/authentication-forms.md carefully and verify all edge cases.
   ```

> [!NOTE]
> **Latest Evolution — Adaptive Thinking and `/effort`:** Modern Claude Code models use **adaptive thinking**, automatically scaling how much internal reasoning they spend based on task difficulty rather than relying on older prompt magic words. Older keywords like `think`, `think hard`, and `think harder` are now treated as ordinary prose. You can tune baseline reasoning depth via **`/effort`** (or `/model` effort controls: `low`, `medium`, `high`), while **`ultrathink`** remains the special single-turn trigger that spikes effort to maximum (`xhigh`) for that prompt only.

---

## Implementing, Verifying, and Merging the Feature

With `_plans/authentication-forms.md` reviewed, your model set (`Opus` for complex plans, or `Sonnet` for smaller ones), and Thinking mode enabled, you are ready to build.

### Launching the Implementation

1. Start with a clean context (run `/clear` after saving the plan so old planning clutter doesn't weigh down context—remember to re-attach `@_plans/authentication-forms.md` right after clearing!).
2. Keep `_plans/authentication-forms.md` open in your editor (or mention it with `@`).
3. Toggle **`accept edits on`** using `Shift+Tab` so Claude can create and edit your planned files smoothly without prompting on every file write.
4. Send a clear, direct prompt:

```text
> can you implement this plan
```

### How the Agent Self-Healing Loop Works

Instead of dumping code blindly and stopping, Claude Code works through an iterative **write -> verify -> fix** loop:

```text
Read Plan (_plans/authentication-forms.md)
   |
   +--> 1. Create Reusable Components (Input, PasswordInput, Button)
   +--> 2. Create Feature Forms (LoginForm, SignupForm)
   +--> 3. Update Route Pages (app/(public)/login & signup)
   +--> 4. Create Vitest Test Files (tests/components/*.test.tsx)
   +--> 5. Run Linter & Tests (npm run lint && npm test)
              |
              +---[ Lint/Test Error Found! ]---> Read error, fix code, re-run!
              |
              +---[ All Checks Green! ]---------> Report summary of created files & tests
```

#### Expected Implementation Output Sample

```text
● Bash(npm run lint -- --ignore-pattern 'app/(dashboard)/heists/page.tsx' --ignore-pattern 'app/(public)/page.tsx')
  L No lint errors on the new code. Let me verify all tests still pass.

● Bash(npm test)
  > vitest
  L 5 test files, 27 tests pass

● Implementation complete. Here's a summary of what was created:

  New Components (5):
  - components/Input/ – Reusable text/email input with label
  - components/PasswordInput/ – Password input with visibility toggle (Eye/EyeOff icons)
  - components/Button/ – Reusable submit button extending the .btn class
  - components/LoginForm/ – Login form with email, password, submit, and link to signup
  - components/SignupForm/ – Signup form with email, password, submit, and link to login

  Updated Pages (2):
  - app/(public)/login/page.tsx – Now renders LoginForm (also fixed component name)
  - app/(public)/signup/page.tsx – Now renders SignupForm

  New Tests (5 files, 22 new tests):
  - tests/components/Input.test.tsx (4 tests)
  - tests/components/PasswordInput.test.tsx (3 tests)
  - tests/components/Button.test.tsx (5 tests)
  - tests/components/LoginForm.test.tsx (5 tests)
  - tests/components/SignupForm.test.tsx (5 tests)

  Results:
  - All 27 tests pass
  - No lint errors on new code

  You can test the forms by running npm run dev and visiting:
  - http://localhost:3000/login
  - http://localhost:3000/signup
```

### Key Implementation Concepts Beginners Should Inspect

Even when all 27 automated tests pass, **always read the generated files yourself**. Understanding the implementation prevents your codebase from drifting in a direction you don't understand. Here are the non-trivial patterns to verify in a React/TypeScript UI feature like this:

- **Controlled Inputs (`useState` + `value` + `onChange`):** In React, storing form field values inside `useState("")` and passing `value={email}` and `onChange={(e) => setEmail(e.target.value)}` ensures React always knows the current text—making validation, resetting, and logging straightforward.
- **Preventing Page Reloads (`e.preventDefault()`):** Standard HTML `<form>` elements reload the entire browser page on submit by default. Calling `e.preventDefault()` inside `handleSubmit` keeps the user inside the JavaScript app so state and console output stay intact.
- **Toggling Password Visibility Safely:** `PasswordInput` tracks boolean `visible` state (`const [visible, setVisible] = useState(false)`), swapping the `<input>` attribute between `type={visible ? "text" : "password"}` and flipping between `<Eye />` and `<EyeOff />` icons.
  - *Critical HTML gotcha:* The eye icon button **must** have `type="button"`. Inside a `<form>`, a `<button>` with no `type` defaults to `type="submit"`, which would accidentally submit the whole form whenever a user clicks the eye icon!
- **Accessibility (`htmlFor`/`id` and `aria-label`):** Clicking a `<label htmlFor={id}>` focuses its matching `<input id={id}>`, and adding `aria-label={visible ? "Hide password" : "Show password"}` ensures screen readers announce what an icon-only button does.
- **TypeScript Prop Interfaces (`ButtonProps`, `InputProps`):** Explicit TypeScript interfaces (such as restricting `Button` `type` to `"button" | "submit" | "reset"`) catch invalid prop mistakes in your editor before code even runs.

### Manual Browser Verification

Automated unit tests verify DOM behavior in memory, not visual layout or real browser UX. Start your dev server (`npm run dev`) and verify manually:

1. Visit `/login`: verify inputs render cleanly, type an email and password, click the eye icon to verify toggling reveals and masks text, submit the form, and check browser DevTools Console to confirm credentials log without a page reload.
2. Click the navigation link to `/signup` and repeat the same checks.
3. Verify keyboard navigation (`Tab` between fields and toggle icon, `Enter` to submit) and mobile viewport responsiveness in DevTools.

### Committing and Merging with Bash Mode (`!`)

Once you confirm everything works in code and in the browser, commit your work on the feature branch and merge it back into `main`.

#### Claude Code Bash Mode (`!` Prefix)

In Claude Code, typing **`!`** at the beginning of an empty prompt enters **Bash mode**. Bash mode executes shell commands directly on your machine **without sending anything to the AI model**—meaning instant execution and zero token cost.

1. Stage your changes in Bash mode (or VS Code's Source Control panel):
   ```text
   ! git add .
   ```
2. Generate a clean commit message (using a custom `/commit-message` command/skill, or asking Claude to commit staged changes):
   ```text
   > /commit-message
   ```
   Claude inspects your staged `git diff`, proposes a structured Conventional Commit message (e.g., `feat: add authentication forms with email/password inputs`), and runs `git commit` once you confirm `yes`.
3. Switch back to `main` and merge your feature branch locally using Bash mode (`!`):
   ```text
   ! git switch main
   ! git merge claude/feature/authentication-forms
   ```
   *(For team repositories or GitHub workflows, replace the local merge with `git push -u origin claude/feature/authentication-forms` and open a Pull Request for peer/CI review instead of merging locally.)*

### Latest Verification & Safety Upgrades

- **Fresh-Context Code Review Before Merging:** A Claude session that just spent 30 turns writing code carries blind spots and assumptions in its working memory. Run **`/clear`** (or open a second session) and run a review prompt—or a dedicated code-review skill/subagent—against `git diff main` before merging. Fresh context catches missed edge cases far more reliably.
- **Automated Verification Hooks (`PostToolUse` / `Stop`):** Instead of relying on Claude to remember `npm run lint` and `npm test`, Claude Code **Hooks** let you run deterministic shell scripts automatically whenever files are edited or before Claude finishes a task. Configure failing verification hooks to exit with **exit code `2`** so Claude receives the failure output and cannot stop until tests pass.
- **Session Checkpoints with `/rewind` (`Esc` `Esc`):** If an implementation step goes off the rails mid-session, press **`Escape` twice** (or run `/rewind`) to roll edited files and conversation state back to an earlier healthy turn instantly.

---

## End-to-End Workflow Cheat Sheet and Common Pitfalls

| Stage | Goal | Command / Mode | Recommended Model | Primary Output | Git Action | Latest Upgrade |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Spec** | Define *what* to build & surface ambiguities | `/spec <idea>` | Sonnet | `_specs/<slug>.md` | Guard clean tree -> `git switch -c claude/feature/<slug>` | Use `.claude/skills/spec/SKILL.md` with `disable-model-invocation: true` & `claude --worktree` |
| **2. Spec Review** | Lock down requirements & scope | Manual edit in editor | Human | Answered `## Open Questions` | Stay on feature branch | Keep answers concise so Plan Mode stays focused |
| **3. Plan** | Design *how* to build based on repo patterns | `Shift+Tab` to **Plan Mode** (`/plan`) | Sonnet + Haiku Explore subagents | `_plans/<slug>.md` (saved from `~/.claude/plans/`) | Commit `_specs/` + `_plans/` as rewind checkpoint | Use `Ctrl+G` to tweak plan; choose Option 1 (`clear context`) or `/clear` before coding |
| **4. Implement** | Write code + tests & pass lint/tests | `accept edits on` (`Shift+Tab`) | **Opus** (complex) or Sonnet (simple) | Components, routes, & tests | Iterate until green; preview in browser | Use Adaptive Thinking / `/effort` + `ultrathink` + `Esc Esc` (`/rewind`) + `Stop` hooks |
| **5. Review & Merge** | Verify diff quality & ship safely | `/clear` + review, then `!` Bash mode | Fresh context | Clean commit & merged `main` | `/commit-message` -> `! git switch main` -> `! git merge ...` (or PR) | Fresh-context diff review or GitHub PR review (`@claude`) |

### Common Beginner Pitfalls to Avoid

1. **Letting Claude execute the plan immediately after Plan Mode finishes:** Always review the plan (and save it to `_plans/`) first—catching a wrong architecture or unwanted component inside Markdown takes 2 minutes, whereas refactoring 15 files takes 20.
2. **Putting code examples inside `_specs/`:** Keep code out of the spec. Let Plan Mode discover your project's real patterns first.
3. **Leaving `## Open Questions` unanswered:** If you skip open questions, Claude guesses—and often builds features you asked it to leave out.
4. **Starting implementation without clearing bloated context or making a Git checkpoint:** Committing `_specs/` and `_plans/` before coding and starting implementation in a clean context keeps accuracy high and makes rollback effortless.
5. **Trusting passing AI tests without testing in the browser:** Tests written alongside code can share the same blind spots. Always inspect the generated code and test user interactions manually in your app.
6. **Using AI commands in normal chat when Bash mode (`!`) works:** Running `! git switch main` or `! git status` directly in Bash mode is instant and saves tokens.

---

## Knowledge Check Quiz

<details>
<summary><b>Question 1: What is the key difference between a Spec file (<code>_specs/</code>) and a Plan file (<code>_plans/</code>)?</b></summary>
<br>
<b>Answer:</b> A <b>Spec</b> is a high-level, non-technical document written from the user's perspective describing <i>what</i> the feature should do (requirements, edge cases, acceptance criteria, and open questions) with zero code snippets. A <b>Plan</b> is generated in read-only Plan Mode after inspecting the real codebase and details <i>how</i> to build it (exact file paths, TypeScript interfaces, styling rules, design decisions, and test cases).
</details>

<details>
<summary><b>Question 2: Why does the <code>/spec</code> command check for uncommitted, unstaged, or untracked files before creating a feature branch?</b></summary>
<br>
<b>Answer:</b> Switching branches with a dirty Git working tree carries unrelated edits onto your new feature branch, mixing changes together and making it hard to roll back cleanly. Enforcing a clean working tree ensures the new <code>claude/feature/&lt;slug&gt;</code> branch starts from a known good state while leaving <code>main</code> untouched.
</details>

<details>
<summary><b>Question 3: Why is <code>.claude/skills/spec/SKILL.md</code> preferred over <code>.claude/commands/spec.md</code> in modern Claude Code, and what does <code>disable-model-invocation: true</code> protect against?</b></summary>
<br>
<b>Answer:</b> Skills support progressive disclosure (saving startup context tokens), allow supporting templates/scripts inside the skill folder, and support fine-grained invocation controls. Setting <code>disable-model-invocation: true</code> ensures Claude only runs <code>/spec</code> when you type it explicitly—preventing Claude from spontaneously creating new Git branches on its own during unrelated chats.
</details>

<details>
<summary><b>Question 4: How do Plan Mode and Extended Thinking differ, and when should you combine them?</b></summary>
<br>
<b>Answer:</b> <b>Plan Mode</b> restricts Claude to read-only codebase exploration (using fast subagents like Haiku) to produce an editable roadmap before any code changes happen. <b>Extended Thinking</b> (toggled via <code>/config</code>, <code>Option+T</code> / <code>Alt+T</code>, <code>/effort</code>, or <code>ultrathink</code>) allocates extra internal reasoning tokens so the model can think through edge cases and spot flaws before emitting code. Combining them—planning with Plan Mode, clearing noisy context, and implementing complex plans with Opus + Extended Thinking—delivers codebase awareness alongside deep reasoning.
</details>

<details>
<summary><b>Question 5: Why should you save a Plan Mode roadmap into <code>_plans/</code> and commit both <code>_specs/</code> and <code>_plans/</code> before writing application code?</b></summary>
<br>
<b>Answer:</b> Plan Mode writes its initial draft to <code>~/.claude/plans/</code> outside your repository. Saving a copy into <code>_plans/&lt;slug&gt;.md</code> and committing it with <code>_specs/&lt;slug&gt;.md</code> makes both artifacts version-controlled for your team and creates a clean Git checkpoint—so if code implementation goes poorly, you can reset back to that commit without losing your spec or plan.
</details>

<details>
<summary><b>Question 6: What is Bash mode (<code>!</code>) in Claude Code, and why is it useful at the end of a feature workflow?</b></summary>
<br>
<b>Answer:</b> Typing <code>!</code> at an empty prompt lets you run terminal commands (such as <code>! git status</code>, <code>! git switch main</code>, or <code>! git merge claude/feature/authentication-forms</code>) directly on your machine without passing them through the AI model—making routine Git operations instantaneous and free of token cost.
</details>

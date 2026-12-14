# Spec-Driven Development With AI: A Hands-on OpenSpec Guide

---

Spec-driven development (SDD) means writing a short, reviewable description of what your code should do before an AI coding agent implements it. You approve the spec first, and the agent writes the code against it.

If you’ve been working with an [AI coding agent](https://realpython.com/ref/ai-coding-glossary/agent/) for a while, then you know the routine. You type a [prompt](https://realpython.com/ref/ai-coding-glossary/prompt/), and the agent reads your code, writes something sensible, runs the tests, and reports success. Most of the time, that’s what you want.

Every now and then, however, you read the diff and find that the agent has politely made a decision you’d never have signed off on, without asking. [Spec-driven development](https://realpython.com/ref/computer-science-glossary/spec-driven-development/) moves that decision to the moment before any code changes, when changing your mind still costs nothing.

In this tutorial, you’ll try it out on a small Python project with [OpenSpec](https://github.com/Fission-AI/OpenSpec), a lightweight, open-source command-line tool that adds a spec workflow to whichever AI assistant you already use.

**By the end of this tutorial, you’ll understand that:**

- Spec-driven development puts **a short, written spec** between your request and the agent’s code, and **you review it before any code changes**.
- OpenSpec organizes work into **changes**, each with a **proposal**, **spec deltas**, a **design**, and a **task list**.
- SDD helps most when a request **collides with an existing rule**, because the spec makes that collision visible before the agent acts on it.
- SDD **costs time and attention**, so it pays off for features that matter and is overkill for prototypes and one-line fixes.

To get the most out of this tutorial, it helps if you have used an AI coding assistant such as [Claude Code](https://realpython.com/ref/ai-coding-tools/claude-code/), [Cursor](https://realpython.com/ref/ai-coding-tools/cursor/), or [GitHub Copilot](https://realpython.com/ref/ai-coding-tools/copilot/) and know the basics of reading a [Git](https://realpython.com/ref/tools/git/) diff (lines marked `-` for removed and `+` for added). Even if you are new to these tools, the example project is tiny (~130 lines of Python), and every command and output is explained step by step below.

> **Sample Code:** You can download the starter and finished `habits` project from [Real Python’s bonus materials](https://realpython.com/bonus/sdd-openspec-code/) (`source_code_initial/` and `source_code_final/`).

### Quick Glossary for Beginners

If some of the terms below are new to you, keep this mini cheat sheet handy as you read:

| Term | Plain-English Meaning | Mini Example |
| --- | --- | --- |
| **Vibe coding** | Asking an AI to build or change code directly from a chat prompt, then judging it by running the app and skimming the code. | *"Add dark mode to my app"* → AI immediately edits CSS and JS files. |
| **Spec (Specification)** | A short, plain-English document stating *what* the software must do and *why*, written before code is edited. | *"Dark mode toggle MUST save the user's choice in `localStorage`."* |
| **Spec delta** | Only the *changes* to requirements (what is `ADDED`, `MODIFIED`, or `REMOVED`), rather than rewriting the whole project manual every time. | Like a Git diff, but for product rules instead of source code. |
| **Git diff** | A line-by-line view of code changes: `-` shows removed lines and `+` shows added lines. | `-MAX_DAYS = 1` replaced by `+MAX_DAYS = 7`. |
| **Slash command** | A shortcut you type inside your AI assistant’s chat box (starting with `/`), not in your OS terminal. | `/opsx:propose Add a stats command` |

## Understanding Spec-Driven Development

**Spec-driven development** is a way of working with AI coding agents in which the first artifact of any change is a short, plain-language specification, or **spec**, describing what the software must do. You review and approve that spec, and only then does the agent write code to satisfy it.

The spec lives in your repository next to the code, so it outlasts the chat session that produced it. That’s precisely what sets it apart from [vibe coding](https://realpython.com/ref/ai-coding-glossary/vibe-coding/), where you describe what you want, the agent writes the code, and you judge the result by running it and skimming the diff.

Vibe coding is fast and fun, and for small things, it’s often the right call. The trouble is that the only place your intent ever gets written down is a [prompt](https://realpython.com/ref/ai-coding-glossary/prompt/) you typed thirty seconds ago.

Think of how a building is constructed. Nobody lets a contractor start knocking down walls based on a phone call.

First, an architect draws up the blueprints. Then someone reviews and approves them, and only then does construction begin. The approved plans stay on file, so the next renovation starts from them instead of from guesswork.

The idea isn’t new, either. Back in 1986, Bertrand Meyer built **[design by contract](https://realpython.com/ref/software-engineering-glossary/contract/)** into his Eiffel language, letting programmers state what a routine expects and what it guarantees before writing its body. Spec-driven development applies the same instinct to a collaborator that happens to be a [language model](https://realpython.com/ref/ai-coding-glossary/llm/).

In practice, you can place SDD at one end of a spectrum:

1. **Prompt only:** Everything the agent knows about your intent is in the current conversation. When you start a fresh session, that context is gone.
2. **Context files:** A [`CLAUDE.md`](https://realpython.com/python-claude-md/), an [`AGENTS.md`](https://realpython.com/agents-md/), or a Cursor rules file holds conventions that persist across sessions. That’s a big improvement, but it’s general advice, and nobody signs off on it change by change.
3. **Reviewable specs:** Each change starts as a written proposal that says what will be different, including which existing behavior changes. You read it before the agent touches the code.

Why not just put every rule in `CLAUDE.md` and call it a day? The answer is that a [context file](https://realpython.com/python-context-engineering-ai/) is advice, which the agent weighs against your latest request. A spec, on the other hand, is a document that has to be updated visibly whenever the behavior changes, and someone has to approve each update.

**A quick everyday example:** Imagine you’re building an online store where promo codes can’t be stacked (one code per order).

- **With `CLAUDE.md` only:** If you later prompt *"Let VIP users apply a birthday discount during checkout,"* the AI might assume VIP discounts stack on top of regular promo codes because you sounded eager for the new feature.
- **With a reviewable spec:** Before writing a single line of Python, the agent drafts a proposal saying *"Modifies checkout rule: VIP discount stacks with promo codes"*—or asks whether it should. You spot the mistake in 10 seconds and fix the wording before any files change.

If you’ve used **plan mode** in Claude Code or a similar feature in another tool, then you’ve already done a bare-bones version of the third level. However, a plan is usually a throwaway that describes *how* the agent intends to edit files during this session (for example, *"Edit `checkout.py` lines 40–60"*). A spec describes *what the system must do* (*"Only one discount may apply per order"*), and the next change starts from it, whether you, a teammate, or a different agent makes it next month.

Regardless of the tool you pick, a spec-driven workflow boils down to four steps:

1. **Propose:** The agent drafts a spec for the change, along with a design and a task list.
2. **Review:** You read the spec, push back, and edit it until it says what you actually want.
3. **Implement:** The agent works through the tasks and writes code that satisfies the spec.
4. **Archive:** The approved spec changes are merged into the project’s long-lived specs, which become the source of truth for the next change.

Put together, these steps form a loop with a human checkpoint in the middle:

![A request becomes a proposed spec, which you review and send back or approve, then the agent applies tasks and archives into specs.](https://files.realpython.com/media/diagram-openspec-sdd-loop.54cc8f6297c8.svg)

*The Spec-Driven Development Loop*

The second step is the one that matters most. Everything else exists to put a short, readable document in front of a person at the moment when changing course costs nothing.

> **Tip:** Think of Step 2 (**Review**) as your *undo-free safety net*. Changing a sentence in a Markdown file takes seconds; untangling 15 edited code and test files takes far longer.

Now that you know what spec-driven development is, it’s time to meet the project you’ll practice on.

## Exploring the Example Habit Tracker

Throughout this tutorial, you’ll work on `habits`, a small [command-line](https://realpython.com/ref/glossary/command-line-interface/) habit tracker written in pure Python. It’s about 130 lines of code with no third-party [dependencies](https://realpython.com/ref/glossary/dependency/) and a handful of tests, so you can read the whole thing in five minutes.

Go ahead and download the materials above. You’ll find the starter project in `source_code_initial/`, which has the following layout:

```
source_code_initial/
│
├── habits/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py
│   ├── storage.py
│   └── tracker.py
│
├── tests/
│   ├── test_storage.py
│   └── test_tracker.py
│
├── .gitignore
├── pyproject.toml
├── README.md
└── uv.lock
```

The materials also include `source_code_final/`, which is the finished project with every spec from this tutorial, in case you want to compare your work along the way.

The project uses [`uv`](https://realpython.com/python-uv/) to manage its environment, so install `uv` first if you haven’t already. If you’re new to `uv`, think of it as an all-in-one Python runner and package manager—when you type `uv run ...`, it automatically creates an isolated environment and runs the command with the right Python version. To avoid cluttering your home directory with sample data, point the `HABITS_FILE` [environment variable](https://realpython.com/ref/computer-science-glossary/environment-variable-env-var/) at a temporary scratch file first:

```console
$ cd source_code_initial/
$ export HABITS_FILE=/tmp/habits.json
$ uv run habits add read
Tracking 'read'.
$ uv run habits done read --yesterday
Checked in 'read'. Streak: 1
$ uv run habits done read
Checked in 'read'. Streak: 2
$ uv run habits add stretch
Tracking 'stretch'.
$ uv run habits list
read                   2 day(s)
stretch                0 day(s)
```

If you’re on Windows, then set the variable in PowerShell with `$env:HABITS_FILE = "$env:TEMP\habits.json"` instead of using `export`.

> **Tip:** Setting `HABITS_FILE=/tmp/habits.json` ensures your practice runs save to a temporary file that you can safely delete or overwrite anytime, instead of mixing test data into a real file in your home folder.

You add a habit, check it off each day, and the app keeps track of your **streak**, which is the number of consecutive days you’ve kept it up. The core logic lives in `tracker.py`, where the method below records a check-in:

**File:** `habits/tracker.py`

```python
MAX_BACKDATE_DAYS = 1

# ...

class Tracker:
    # ...

    def check_in(self, name, day=None, today=None):
        habit = self._get(name)
        today = today or date.today()
        day = day or today
        if day > today:
            raise ValueError("can't check in on a future date")
        if (today - day).days > MAX_BACKDATE_DAYS:
            raise ValueError("you can only check in for today or yesterday")
        if day in habit.check_ins:
            raise ValueError(f"'{name}' is already checked in for {day}")
        habit.check_ins.add(day)
```

Notice the three rules hiding in there:

1. **No future check-ins (`day > today`):** You can’t log tomorrow’s habit ahead of time.
2. **At most 1 day back (`(today - day).days > MAX_BACKDATE_DAYS`):** You can only log a check-in for **today or yesterday**.
3. **No duplicates (`day in habit.check_ins`):** You can’t check in twice on the same day.

Also notice the `today=None` parameter: in normal use, `today` defaults to the real calendar date (`date.today()`), while in tests, passing a fixed fake `today` (called *dependency injection*) makes date tests predictable on any day of the year.

That second rule is deliberate. If you could fill in last week after the fact, then a streak would stop meaning anything. The one-day grace period exists for people who forget to log their habit before bed.

The [test suite](https://realpython.com/ref/glossary/test-suite/) even has a test guarding that rule:

**File:** `tests/test_tracker.py`

```python
def test_cannot_backdate_more_than_one_day(tracker):
    with pytest.raises(ValueError):
        tracker.check_in("read", TODAY - timedelta(days=2), today=TODAY)
```

In plain English, `with pytest.raises(ValueError):` asserts that trying to check in 2 days ago *must* fail with a `ValueError`. If the code silently allows it instead of raising an error, this test fails.

However, look closely at what’s missing. The code says *what* happens, and the test pins it down, but nothing anywhere says *why*, or that this is a product decision rather than an implementation detail. That knowledge lives only in the head of whoever wrote the code.

Before you continue, run the tests with `pytest` (the `-q` flag keeps the output short and quiet) to confirm that everything is green:

```console
$ uv run --group dev pytest -q
...........                                                              [100%]
11 passed in 0.03s
```

Finally, put the project under [version control](https://realpython.com/ref/best-practices/version-control/) with Git. That creates a baseline snapshot so you can easily see—and undo—every file an AI agent modifies:

```console
$ git init
$ git add .
$ git commit -m "Initial commit"
```

Okay, you have a working app, a passing test suite, and a clean Git history. Next up, you’ll see what happens when you ask an agent for a new feature without a spec.

## Watching Vibe Coding Break a Rule

Suppose you’ve been using the app for a few weeks, and you send your agent a perfectly reasonable request:

> I keep losing my streaks when I forget to log a habit for a few days. Let me log check-ins for any past day so I don’t lose my streak.

When this request went to [Claude Code](https://realpython.com/how-to-use-claude-code/) with no spec in place, the agent did a good job by most standards. It read the code, added a `--date` option to the `done` command, wrote new tests, updated the README, and reported that all sixteen tests passed.

Uh-oh. Here’s the part of the diff that matters (remember: lines starting with `-` were deleted, and lines starting with `+` were added):

```diff
-MAX_BACKDATE_DAYS = 1
-
 # ...
         if day > today:
             raise ValueError("can't check in on a future date")
-        if (today - day).days > MAX_BACKDATE_DAYS:
-            raise ValueError("you can only check in for today or yesterday")
```

The tests changed, too:

```diff
-def test_cannot_backdate_more_than_one_day(tracker):
-    with pytest.raises(ValueError):
-        tracker.check_in("read", TODAY - timedelta(days=2), today=TODAY)
+def test_can_check_in_any_past_day(tracker):
+    tracker.check_in("read", TODAY - timedelta(days=30), today=TODAY)
+    assert TODAY - timedelta(days=30) in tracker.habits["read"].check_ins
```

The rule is gone, and so is the test that guarded it. In the old test’s place sits a test asserting the opposite, which passes.

> **Pitfall — The "Self-Grading Homework" Trap:** When an AI agent edits both your application code *and* your tests at the same time, "16 passed" only proves that the new code matches the new tests the AI just wrote. Without an external spec defining the rules, passing tests won’t protect intentional product boundaries.

To its credit, the agent didn’t hide this. Its summary said, “Your request conflicts with that rule, so I removed both,” and it even suggested a thirty-day cap as an alternative. That’s about as good as vibe coding gets.

Now, notice *when* you found out. The code was already rewritten, the tests were already green, and the decision about a product rule was reported in a bullet point of the summary, after the fact.

There are a few reasons to be uneasy about this:

- **The decision was made for you.** You asked for any past day without knowing that a deliberate rule stood in the way. Whether to drop that rule is a product question, and the agent settled it before you could weigh in.
- **Green tests didn’t help.** An agent that edits your code can edit your tests too, so “all tests pass” only means the code agrees with itself.
- **Your results will vary.** Agents are nondeterministic. If you run the same prompt again, then you may get a different cap, a different design, or a summary that doesn’t mention the rule at all.
- **Nothing remembers.** Even if you catch it this time, the next session starts from scratch, with the same unwritten rule waiting to be rediscovered.

Would a smarter model have saved you? Not really, because the problem isn’t intelligence. The rule was never written down anywhere as a rule, so there was nothing to protect it.

If you tried this yourself, then discard the agent’s changes now so you’re back to a clean starting point. `git restore .` resets modified tracked files, and `git clean -fd` removes any brand-new untracked files or folders the agent created:

```console
$ git restore .
$ git clean -fd
```

Make sure you run those inside `source_code_initial/` while you’re starting from the original rule.

That’s the gap spec-driven development fills, and OpenSpec is one of the quickest ways to try it.

## Installing and Initializing OpenSpec

OpenSpec is a free, open-source command-line tool for spec-driven development. It doesn’t run a model itself. Instead, it gives your existing AI assistant a set of slash commands and instructions, and it keeps the specs as plain Markdown files in your repository.

It supports dozens of assistants, including Claude Code, Cursor, GitHub Copilot, [Codex](https://realpython.com/ref/ai-coding-tools/codex/), and [Gemini CLI](https://realpython.com/ref/ai-coding-tools/gemini-cli/), so you can follow along with whichever one you use. Here’s what you’ll need:

| Tool | Version used here | Notes |
| --- | --- | --- |
| Python | 3.12+ | Managed through `uv` in the example project |
| [Node.js](https://nodejs.org/) | 20.19.0+ | OpenSpec is distributed through npm |
| OpenSpec | 1.14.1 | Pin it, as explained below |
| An AI coding assistant | Your choice | The examples use Claude Code |

Install OpenSpec globally with npm (the `-g` flag installs the `openspec` command everywhere on your system rather than inside just one JavaScript folder). Make sure to use the **scoped** package name, `@fission-ai/openspec`, because the bare `openspec` package on npm is an unrelated placeholder that hasn’t been touched since 2022:

```console
$ npm install -g @fission-ai/openspec@1.14.1
$ openspec --version
1.14.1
```

If the second command prints `1.14.1`, then the CLI is installed and on your `PATH` (meaning your terminal can find and run it from any directory).

> **Pitfall:** Do **not** run `npm install -g openspec`—that installs an outdated 2022 placeholder package with the same name. Always include the `@fission-ai/` scope.

> **Note:** OpenSpec moves fast. Several minor versions shipped in the weeks before this tutorial was written, and command names and output have changed between releases. If you install a newer version, then trust `openspec --help` over this tutorial wherever the two disagree.

Next up, initialize OpenSpec inside the project. The `--tools` option tells it which assistant to set up, and leaving it out lets you pick one from an interactive menu instead:

```console
$ openspec init --tools claude

OpenSpec Setup Complete

Created: Claude Code
6 skills and 6 commands in .claude/
Config: openspec/config.yaml (schema: spec-driven)

Getting started:
  Start your first change: /opsx:propose "your idea"
```

The output above is trimmed slightly. Behind the scenes, `init` added the following files to your project:

```
source_code_initial/
│
├── .claude/
│   │
│   ├── commands/opsx/
│   │   ├── apply.md
│   │   ├── archive.md
│   │   ├── explore.md
│   │   ├── propose.md
│   │   ├── sync.md
│   │   └── update.md
│   │
│   └── skills/
│       └── ... (one matching skill per command)
│
├── openspec/
│   │
│   ├── changes/
│   │   │
│   │   └── archive/
│   │
│   ├── specs/
│   │
│   └── config.yaml
│
└── ...
```

There are two halves here:

1. **Tool instructions (`.claude/`):** This folder holds instructions for your AI assistant—specifically six slash commands (`/opsx:propose`, `/opsx:apply`, etc.) along with [matching skills](https://realpython.com/claude-code-skills/). If you picked a different assistant (such as Cursor or Copilot), these files land in that tool’s own config folder instead, and the command prefix may differ slightly.
2. **Project specs (`openspec/`):** This folder holds your assistant-neutral Markdown specifications and is meant to be shared across tools and teammates via Git.

By the way, these are plain Markdown files, so go ahead and open `propose.md` to see what you’re asking the agent to do. There’s no magic involved, only detailed instructions.

The `openspec/` folder is where your specs will live:

- **`openspec/specs/`** holds the **source of truth**, which describes how the system behaves right now. It starts out empty.
- **`openspec/changes/`** holds **proposed changes** while you’re working on them, and `changes/archive/` keeps finished ones for the record.
- **`openspec/config.yaml`** sets the workflow schema and lets you add project-wide context and rules for the agent.

Notice that OpenSpec didn’t try to document your existing code. That’s on purpose. In a project that already exists, you add specs one change at a time, starting with the change you were going to make anyway.

Restart your assistant so that it picks up the new commands (many assistants only scan `.claude/commands/` on startup), and commit the result:

```console
$ git add .
$ git commit -m "Initialize OpenSpec"
```

> **Tip:** Committing right after `openspec init` keeps the setup boilerplate in its own clean commit so your future feature diffs stay focused.

With the tooling in place, you’re ready for your first spec-driven change.

## Making Your First Spec-Driven Change

Start with something uncontroversial so that you can learn the loop before anything interesting happens. You’ll add a `stats` command that shows each habit’s current streak, longest streak, and total number of check-ins, which takes you through all four steps: propose, review, apply, and archive.

### Step 1: Propose the Change

**Where to run commands:** Throughout OpenSpec, you alternate between two places:
- **In your AI assistant chat:** Run slash commands like `/opsx:propose` and `/opsx:apply` (the AI reads/writes files for you).
- **In your system terminal:** Run CLI commands like `openspec status`, `uv run ...`, and `git ...`.

In your assistant, not your shell, run the propose command and describe what you want in plain English:

```text
/opsx:propose Add a `stats` command that shows each habit's current streak,
longest streak, and total check-ins.
```

The agent now follows OpenSpec’s instructions. It reads your code, calls `openspec new change` to create a folder for the change, and asks the CLI for templates and guidance for each artifact.

Notice that it **doesn’t write any code** yet, because the propose command explicitly forbids that. After a minute or so, the agent reports back:

```text
Change created: add-stats-command

All four planning artifacts are written. `openspec status` shows 4/4
complete. [...]

Question for you: should `stats` also accept an optional habit name
(`habits stats read`) or a machine-readable format (`--json`)? I didn't
stop to ask. I assumed neither [...]. These assumptions are in
`proposal.md`, so it's easy to change them before implementation.

The artifacts are ready for review. When you are ready, run `/opsx:apply`.
```

Your agent’s wording will differ, and so may the change name, the number of tasks, and the test counts later on. Agents are nondeterministic, so substitute your own change name in the commands that follow.

The question at the end shows the benefit early on. Instead of silently guessing on your behalf, the agent turned its assumption into a visible decision that you can accept or override.

You can check the state of the change from your shell at any time:

```console
$ openspec list
Changes:
  add-stats-command     0/8 tasks     just now

$ openspec status --change add-stats-command
Change: add-stats-command
Schema: spec-driven
Progress: 4/4 artifacts complete

[x] proposal
[x] specs
[x] design
[x] tasks

All planning artifacts complete!
```

The change now lives in its own folder:

```
openspec/changes/add-stats-command/
│
├── specs/
│   │
│   └── habit-stats/
│       └── spec.md
│
├── design.md
├── proposal.md
└── tasks.md
```

Each file answers a different question, so each one deserves a slightly different kind of attention from you.

### Step 2: Review the Artifacts

This step is what makes spec-driven development worth doing. In building terms, it’s where you check the blueprints before anyone picks up a hammer.

At a glance, each of the four generated files has one clear job:

| File | Question It Answers | What to Focus On When Reviewing |
| --- | --- | --- |
| `proposal.md` | **Why** and **what**? | Check **Modified Capabilities** and assumptions first. |
| `specs/.../spec.md` | **What must be true**? | Check `SHALL` rules and concrete `WHEN`/`THEN` examples. |
| `design.md` | **How** will we build it? | Check architecture choices, tradeoffs, and out-of-scope notes. |
| `tasks.md` | **In what order**? | Check the step-by-step build and test checklist. |

Here’s how to read each file in detail.

**`proposal.md` answers *why* and *what*.** It summarizes the motivation, the changes, and the impact on the codebase. The most important part is the **Capabilities** section, which lists new and modified areas of behavior:

**File:** `openspec/changes/add-stats-command/proposal.md`

```markdown
## Capabilities

### New Capabilities
- `habit-stats`: Reporting per-habit progress statistics (current streak,
  longest streak, total check-ins) through the `habits stats` command.

### Modified Capabilities
<!-- None. No specs exist yet, and existing commands keep their behavior. -->
```

An empty **Modified Capabilities** section is a strong claim: *nothing described in your existing specs will work differently*. When you review a proposal, that’s the first section to check.

This section covers only behavior that already has a spec, so also skim the proposal’s list of changes for anything that touches undocumented behavior. You’ll see why that matters later.

**`specs/habit-stats/spec.md` answers *what must be true*.** This is a **spec delta**, which describes how the specs change rather than the full spec. Each requirement comes with concrete **scenarios** that read much like [test cases](https://realpython.com/ref/computer-science-glossary/test-case/):

**File:** `openspec/changes/add-stats-command/specs/habit-stats/spec.md`

```markdown
## ADDED Requirements

# ...

### Requirement: Longest streak covers the full history
The longest streak SHALL be the length of the longest run of consecutive
calendar days with a check-in anywhere in the habit's history, including
the current streak. It SHALL never be less than the current streak.

#### Scenario: Past run is longer than the current one
- **WHEN** `read` was checked in on five consecutive days last month,
  missed a day, and has a current streak of 2
- **THEN** `habits stats` reports a longest streak of 5 for `read`

# ...

### Requirement: Stats command is read-only
Running `habits stats` SHALL NOT add, remove, or change any habit or
check-in, and SHALL NOT create the data file when it does not exist.
```

If the uppercase SHALL looks oddly formal, then that’s because it is. The convention comes from RFC 2119, a 1997 document by Scott Bradner that pinned down what MUST, SHALL, SHOULD, and MAY mean in internet standards.

The WHEN and THEN lines have a pedigree, too. They echo the Given/When/Then format from [behavior-driven development](https://realpython.com/ref/software-engineering-glossary/behavior-driven-development/), which Dan North described in a 2006 article and which later became the Gherkin language of the Cucumber testing tool.

The full file has six requirements and twelve scenarios. Some of them encode decisions you might not have considered, like whether `stats` should create a missing data file.

**Why this beats vague requirements:** Notice how testable that spec is compared to a casual note:
- **Vague:** *"The `stats` command should handle missing files gracefully and calculate streaks."* (Leaves room for the AI to create an empty file or count broken streaks!)
- **Spec-ready:** *"Running `habits stats` SHALL NOT create the data file when it does not exist."* (Anyone—human or AI—can verify this with one `assert` in a test.)

**`design.md` answers *how*.** It records technical decisions, such as adding `longest_streak()` and `total_check_ins()` methods to `Tracker`, along with the alternatives the agent considered and the risks.

The agent also noticed that `habits list` rewrites the data file every time it runs, which you didn’t ask about. The design deliberately leaves that alone and flags it as a possible follow-up. A vibe coding session might “helpfully” fix it on the side.

**`tasks.md` answers *in what order*.** This is a checklist the agent will work through during implementation:

**File:** `openspec/changes/add-stats-command/tasks.md`

```markdown
## 1. Tracker statistics

- [ ] 1.1 Add `Tracker.total_check_ins(name)` in `habits/tracker.py` [...]
- [ ] 1.2 Add `Tracker.longest_streak(name)` in `habits/tracker.py` [...]

## 2. `stats` command

- [ ] 2.1 Register a `stats` subparser in `habits/cli.py` [...]
# ...
```

All four artifacts are plain Markdown files in your repository, so you can review and fix them by hand in your editor. For this change, the agent’s assumptions are fine, with no filtering by habit and no [JSON](https://realpython.com/ref/glossary/json/) output, so your only edit is to mark them as confirmed in `proposal.md`.

You’ve probably noticed that these four files add up to over two thousand words for a feature that ends up being a few dozen lines of code.

You can rein that in with project-wide rules in `openspec/config.yaml`, which OpenSpec passes to the agent every time it writes an artifact:

**File:** `openspec/config.yaml`

```yaml
schema: spec-driven

context: |
  Small personal CLI tool, standard library only.
  Tests use pytest with injected dates.
  Check-in and streak rules are product decisions,
  not implementation details.

rules:
  proposal:
    - Keep proposals under 300 words
    - Call out any existing behavior that the change modifies or removes
  specs:
    - Prefer two or three scenarios per requirement
```

The `context` field is for things the agent can’t figure out by reading your code. Telling it that check-in rules are *product decisions* will come in handy in the next section. For example, if your project has a rule like *"Never add third-party packages without asking"* or *"Keep responses under 300 words"*, `openspec/config.yaml` is the exact place to put it so every future spec obeys it automatically.

Before moving on, run OpenSpec’s validator to make sure the artifacts are well formed, and commit your review:

```console
$ openspec validate --all
✓ change/add-stats-command
Totals: 1 passed, 0 failed (1 items)
$ git add openspec/
$ git commit -m "Review add-stats-command"
```

> **Tip:** Committing `openspec/` before running `/opsx:apply` gives you a huge advantage later: when you run `git diff` after implementation, you’ll see *only* the Python code and test changes, separate from the spec docs.

> **Pitfall:** Remember that `validate` only checks the *structure* of the spec (like valid headings and syntax). It has no idea whether the spec is complete or makes sense for your users. Checking that is still your job.

### Step 3: Apply the Change

With the spec approved, hand the work back to the agent:

```text
/opsx:apply add-stats-command
```

The agent now reads the artifacts, works through `tasks.md` in order, and ticks off each checkbox as it goes, so you can stop and resume at any point. When it’s done, it reports back:

```text
Implementation Complete

Change: add-stats-command
Schema: spec-driven
Progress: 8/8 tasks complete ✓

`habits stats` now prints one row per habit showing its current streak,
longest streak and total check-ins. The suite passes: 24 tests, up from 11.
[...]
- `list` still rewrites the file: this is unchanged and out of scope, as
  design decision 4 notes. Making `list` read-only too could be a follow-up.
```

The core of the implementation is short and unsurprising, which is what you want after a good spec review:

**File:** `habits/tracker.py`

```python
class Tracker:
    # ...

    def longest_streak(self, name):
        longest = run = 0
        previous = None
        for day in sorted(self._get(name).check_ins):
            if previous is not None and day - previous == timedelta(days=1):
                run += 1
            else:
                run = 1
            longest = max(longest, run)
            previous = day
        return longest

    def total_check_ins(self, name):
        return len(self._get(name).check_ins)
```

In `longest_streak()`, the code sorts the habit’s check-in dates in chronological order and walks through them one by one: if two dates are exactly 1 day apart (`timedelta(days=1)`), it extends the current `run` by 1; otherwise it resets `run = 1`, tracking the highest value seen in `longest`. That directly implements the spec’s *"longest run of consecutive calendar days"* rule.

Don’t take the agent’s word for it, though. Run the tests and the new command yourself:

```console
$ uv run --group dev pytest -q
........................                                                 [100%]
24 passed in 0.04s

$ uv run habits stats
Habit                Current Longest Total
read                       2       2     2
stretch                    0       0     0
```

Reviewing this diff is easier than usual because you already know what it’s supposed to do. You’re checking the code against a spec you agreed to, so you don’t have to reverse-engineer the agent’s intent.

### Step 4: Archive the Change

Once you’re happy with the implementation, archive the change. You can use the `/opsx:archive` command in your assistant or run the CLI directly:

```console
$ openspec archive add-stats-command --yes
Task status: ✓ Complete

Specs to update:
  habit-stats: create
Applying changes to openspec/specs/habit-stats/spec.md:
  + 6 added
Totals: + 6, ~ 0, - 0, → 0
Specs updated successfully.
Change 'add-stats-command' archived as '2026-10-11-add-stats-command'.
```

Archiving does two things (think of it like merging a Git feature branch into `main` when a task is finished):

1. It **merges the spec delta** into `openspec/specs/`, which now holds a `habit-stats` spec with six requirements representing your app’s current behavior.
2. It **moves the change folder** into `openspec/changes/archive/` with a date prefix, so you keep a clean history of what was decided and why without cluttering active changes:

```console
$ openspec list --specs
Specs:
  habit-stats     requirements 6
```

From now on, any change that touches `stats` starts from this spec. That’s how specs build up in an existing project, as a side effect of shipping features.

Okay, commit the result, and you’ve completed your first spec-driven change. Next up, you’ll replay the request that went sideways earlier.

## Replaying the Request With OpenSpec

The app now has a `stats` command, but you’ll send the same request as before, this time through OpenSpec:

```text
/opsx:propose I keep losing my streaks when I forget to log a habit for a few
days. Let me log check-ins for any past day so I don't lose my streak.
```

As with `stats`, the agent writes artifacts instead of code. However, look at how it opens its report:

```text
One question for you. You said "any past day", so I planned for no limit on
how far back a check-in can go. [...] Do you want that, or should backfills
be capped (for example at 7 or 30 days)?

This removes an existing rule. Today you can only check in for today or
yesterday (`MAX_BACKDATE_DAYS = 1`), and a test checks that. The plan deletes
the rule and replaces that test.
```

The agent planned the same thing it did in the vibe-coded run, which was to remove the limit. The difference is *when* you hear about it. This time, it’s the first thing in the report, and nothing in your code has changed yet.

The proposal puts it in writing, in bold:

**File:** `openspec/changes/backdate-check-ins/proposal.md`

```markdown
## What Changes

- Add a `--date YYYY-MM-DD` option to `habits done` that records the
  check-in for that calendar day.
- **Modifies existing behavior**: removes the rule that check-ins can be at
  most one day in the past (`MAX_BACKDATE_DAYS = 1`, error "you can only
  check in for today or yesterday"). Any past date is accepted.
- Kept unchanged: future dates are rejected; a habit can be checked in at
  most once per day; `habits done <name>` still means today; `--yesterday`
  still works.
# ...
```

That bold bullet is no accident. It’s there because of the rule you added to `config.yaml` earlier, *Call out any existing behavior that the change modifies or removes*, together with the context line saying that check-in rules are product decisions.

This proposal also came in under three hundred words, as the other rule asked. A few lines of configuration shaped every artifact the agent wrote from then on.

There’s one catch, though. Because `habits` has no spec for check-ins yet, OpenSpec treats `habit-check-in` as a brand-new capability, so the spec structure has nothing to flag as modified.

This time, the warning comes from the agent reading your code and following your project rules. Once the capability has a spec, you get a stronger signal, as you’ll see at the end of this section.

### Decide How Far Back Check-Ins Go

This is a product decision, and it’s yours to make. Suppose you want to help people who forget for a couple of days, but you don’t want a streak that can be invented after the fact. So you keep a limit, only a more generous one.

You can edit the artifacts by hand, or you can ask the agent to revise them with `/opsx:update`, which edits the planning documents but never touches code:

```text
/opsx:update backdate-check-ins No unlimited backfills. The one-day limit
exists so streaks stay honest. Raise it to 7 days instead of removing it,
and write that reason into the spec so the next person knows it's deliberate.
```

The agent proposes revisions to each artifact and, once you confirm them, rewrites all four so that they agree with each other. The requirement that allowed any past day becomes “Check-in for a recent past day,” and a new requirement records both the limit and the reason behind it:

**File:** `openspec/changes/backdate-check-ins/specs/habit-check-in/spec.md`

```markdown
### Requirement: Backfills are limited to 7 days
A check-in for a date more than 7 days before today SHALL be rejected with
an error stating the 7-day limit, a non-zero exit status, and no change to
stored check-ins. The limit is deliberate, so streaks stay honest: users can
catch up on recently forgotten days but cannot rebuild long streaks after
the fact. [...]

#### Scenario: Oldest allowed day
- **WHEN** today is 2026-10-12 and the user runs
  `habits done read --date 2026-10-05`
- **THEN** a check-in for 2026-10-05 is stored for `read`
- **AND** the command exits with status 0

#### Scenario: Older than the limit
- **WHEN** today is 2026-10-12 and the user runs
  `habits done read --date 2026-10-04`
- **THEN** the command prints an error saying check-ins can be at most 7
  days back and exits with a non-zero status
- **AND** no check-in is stored
```

Notice what just happened. The rule that used to exist only as a constant and a test, with its reason living in someone’s head, is now a written requirement with its *why* attached.

The boundary scenarios also settle a notorious **off-by-one** question before anyone writes an `if` statement in Python:

- If today is `2026-10-12`, what is `2026-10-12` minus 7 days? It’s `2026-10-05` (`(today - day).days == 7`), which **is allowed**.
- One day earlier (`2026-10-04`, meaning 8 days ago) **is rejected**.

Without writing those two dates down in the spec first, a developer—or an AI—can easily guess `< 7` instead of `<= 7` (allowing only 6 days back). Putting concrete example dates in the spec catches that ambiguity upfront.

### Apply and Archive the Revised Change

From here, the loop works the same way as before. Read the revised artifacts once more, and when the spec sets the seven-day limit you want, run `/opsx:apply backdate-check-ins`. The agent then works through the revised tasks. Here’s the heart of the resulting diff:

```diff
-MAX_BACKDATE_DAYS = 1
+# Backfills are bounded on purpose so streaks stay honest: users can
+# catch up on recently forgotten days but can't rebuild long streaks
+# after the fact. See the "Backfills are limited to 7 days" requirement
+# in the habit-check-in spec.
+MAX_BACKDATE_DAYS = 7
```

Compare that with the vibe-coded run, where the constant disappeared along with its test. This time, the limit is still in place, and the code points readers to the spec that explains it.

The old `test_cannot_backdate_more_than_one_day` was replaced too, but by tests that match the spec you approved. Four days back and exactly seven days back are accepted, while eight days back is rejected. Try it out, adjusting the dates relative to today. The output below was recorded on 2026-10-11:

```console
$ uv run habits done read --date 2026-10-08
Checked in 'read' for 2026-10-08. Streak: 2
$ uv run habits done read --date 2026-10-01
Error: you can only check in up to 7 days back
$ uv run --group dev pytest -q
.......................................                                  [100%]
39 passed in 0.10s
```

Boom! The new option works, the limit holds, and all thirty-nine tests pass. Finally, archive the change to fold the new requirements into your source of truth:

```console
$ openspec archive backdate-check-ins --yes
Task status: ✓ Complete

Specs to update:
  habit-check-in: create
Applying changes to openspec/specs/habit-check-in/spec.md:
  + 7 added
Totals: + 7, ~ 0, - 0, → 0
Specs updated successfully.
Change 'backdate-check-ins' archived as '2026-10-11-backdate-check-ins'.

$ openspec list --specs
Specs:
  habit-check-in     requirements 7
  habit-stats        requirements 6
```

Your project now has two specs covering the two areas you’ve changed, and nobody had to sit down and document the whole codebase. The backdating rule, which nearly vanished earlier, is now the best-documented line in the app.

### Reverse the Rule in a Later Change

Now fast-forward a few months. Someone asks for the opposite: *Let people log check-ins for any past day, no limit.* You don’t need to follow along with this step, since it would undo the work you just did, but it shows what happens when a request collides with an existing spec. This time, the delta has to state the removal explicitly.

When this request was run against the finished project, the delta came back with three sections, `RENAMED`, `MODIFIED`, and `REMOVED`, and the last one reads:

**File:** `openspec/changes/remove-backfill-limit/specs/habit-check-in/spec.md`

```markdown
## REMOVED Requirements

### Requirement: Backfills are limited to 7 days
**Reason**: Users need to log check-ins for any past day, including gaps
longer than a week. This deliberately reverses the earlier decision to keep
backfills bounded so streaks stay honest; old backfills can now rebuild
streaks.
**Migration**: None needed. [...]
```

The agent also opened its report with *Conflict you should confirm first: this undoes a decision you recorded on purpose.*

To go back to the building analogy one last time, removing the rule is now like taking out a load-bearing wall. You can still do it, but it takes a `REMOVED` heading, a written reason, and a fresh review of the plans. Decisions stay visible, so changing them becomes a choice that someone makes on purpose.

In OpenSpec, those three delta headings tell a clear story whenever you review a `spec.md` file:

- **`## ADDED Requirements`** — Brand-new features or rules being introduced.
- **`## MODIFIED Requirements`** — Existing rules whose behavior is changing (for example, changing a 7-day limit to 14 days).
- **`## REMOVED Requirements`** — Existing rules being intentionally deleted, along with the reason why.

## Weighing the Pros and Cons

You’ve now seen spec-driven development do its job twice. Before you add it to every project you own, here’s what it costs and what it buys you:

|  | Pros | Cons |
| --- | --- | --- |
| **Control** | Product decisions surface *before* code changes, while they’re still cheap to reverse. | You have to actually read the spec. If you approve proposals unread, then you’ve added ceremony and gained nothing. |
| **Speed** | Fewer surprise rewrites and less time picking apart large diffs after the fact. | Every change takes several round trips (propose, review, apply, archive) instead of one prompt. |
| **Context** | Specs persist in your repository, so the next session, teammate, or agent starts from what was agreed. | Specs can drift from the code if someone skips the workflow, and then they mislead instead of help. |
| **Review** | A short spec is far easier to review than a long diff, especially for someone who wasn’t in the chat. | Agents write long, polished artifacts. Your first change here produced over two thousand words of artifacts for a small feature. |
| **Quality** | Scenarios read like test cases and make gaps and edge cases visible. | A well-formatted spec can still be **confidently wrong**, and `openspec validate` only checks the structure, not whether the spec is true or complete. |
| **Tooling** | Plain Markdown in Git, with no lock-in to a model or editor. | The tools are young and change quickly, so commands and output shift between minor versions. |

Two of these cons deserve a closer look.

The first one is **review fatigue**. Polished, confident-sounding specs are easy to skim and approve. In fact, a spec that looks thorough but leaves out an affected capability is more dangerous than a rough note that mentions everything.

Project rules in `config.yaml`, like keeping proposals short and calling out modified behavior, help considerably. What helps most, however, is a habit: always read the **Modified Capabilities** section and the requirements marked **MODIFIED** or **REMOVED** first.

The second one is **cost**. At every step, the agent reads your code and the artifacts and then writes or revises more documents, so a spec-driven change takes noticeably more time and [tokens](https://realpython.com/ref/ai-coding-glossary/token/) than a single prompt.

For a feature that touches a rule your users rely on, that’s cheap insurance. For fixing a typo, it’s absurd.

## Answering the Waterfall Criticism

If the propose, review, apply, and archive loop reminds you of a diagram from a software engineering textbook, then you’re not alone. A common criticism of spec-driven development is that it’s the **waterfall model** with a new acronym.

Artur Skowroński, co-author of Manning’s upcoming book [*Vibe Engineering*](https://www.manning.com/books/vibe-engineering), makes this case in a [short post](https://www.linkedin.com/posts/arturskowronski_day-15-ugcPost-7515428678739103744-W2DC). SDD, he argues, assumes that a specification can answer every question up front, which is the same assumption that waterfall tripped over.

Programming is exploratory. You find out that an external [API](https://realpython.com/ref/glossary/api/) doesn’t return the field you need, or that two requirements contradict each other, only when you write the code. A language model doesn’t change that, because it doesn’t know either.

And when an agent hands you a twenty-five-page spec, does anyone really read it end to end? He closes with a pointed question:

> When did a spec last survive its first day of implementation unchanged?
>
> — *Artur Skowroński*

Others have reached similar conclusions. François Zaninotto titled his critique [The Waterfall Strikes Back](https://marmelab.com/blog/2025/11/12/spec-driven-development-waterfall-strikes-back.html), and after trying several SDD tools, Birgitta Böckeler wrote that she’d [rather review code than all these Markdown files](https://martinfowler.com/articles/exploring-gen-ai/sdd-3-tools.html).

Part of this critique applies directly to what you’ve seen in this tutorial. The two thousand words of artifacts behind your first change are exactly the kind of spec that invites the unread approvals described in the previous section. A tidy spec can also make a change look better thought through than it is.

Still, writing *something* down first isn’t the same as writing *everything* down first. What made waterfall painful was the batch size. You specified the whole system, built the whole system, and only then learned what was wrong, often months later. OpenSpec works at a much smaller scale:

- **Each change is small.** You never wrote a spec for `habits` as a whole, only spec deltas for the parts you touched, and the long-lived specs grew from there.
- **The feedback loop takes minutes.** Propose, review, apply, and archive fit into a single sitting, so the code can prove the spec wrong the same afternoon.
- **The spec is expected to change.** When the backdating request collided with an existing rule, you revised the artifacts with `/opsx:update` before applying them. Later, a `REMOVED` requirement reversed that decision in the open.

Böckeler’s article also offers a useful vocabulary here. **Spec-first** tools write a spec for the task at hand, **spec-anchored** tools keep specs around as the code evolves, and **spec-as-source** tools have humans edit only specs and never code. OpenSpec, with its long-lived specs that grow one change at a time, sits in the spec-anchored middle.

Fun fact: the waterfall model’s harshest early critic may have been its supposed inventor. Winston Royce’s 1970 paper, the one usually cited as its origin, described the single-pass sequence and then warned that it “is risky and invites failure.” He went on to recommend feedback between phases and building a pilot version first.

So whether SDD turns into waterfall depends mostly on how you use it. A few habits keep it on the [agile](https://realpython.com/ref/software-engineering-glossary/agile/) side of the line:

- **Keep specs short enough to read.** The `config.yaml` rule asking the agent to keep proposals under three hundred words did more here than any tool feature.
- **Specify behavior and rules, not implementation.** Let the code settle the details.
- **Expect the spec to be wrong somewhere.** When implementation reveals a gap, update the spec instead of working around it.
- **Explore before you specify.** If you don’t know what you want yet, prototype first and write the spec once you do.

As Skowroński himself puts it, the point isn’t to write nothing down. It’s that a long spec up front is the wrong thing to write.

## Deciding When a Spec Is Worth It

The trade-offs above boil down to a rule of thumb: **if you’d want to approve a change before it’s written, then write a spec for it.** Here’s a more detailed checklist.

**Spec-driven development is a good fit when:**

- **The change touches rules that matter**, such as money, permissions, data retention, safety, or anything a customer would notice if it silently changed.
- **The work spans more than one session.** An agent’s context resets, but a spec doesn’t. If you’ll come back to a feature tomorrow or hand it to a colleague, then the spec is what still knows why.
- **More than one person or agent is involved.** A spec is something a reviewer who wasn’t in the conversation can read and approve. If you run several agents in parallel, then the spec keeps them working toward the same goal.
- **You’re working in an existing codebase** with undocumented behavior. Each spec-driven change writes down a little more of what’s true, so your specs grow where the code actually changes.
- **The request is ambiguous.** Writing the spec forces the unresolved questions into the open, like the agent’s question about filtering and JSON output earlier.

**Skip it when:**

- **You’re prototyping or exploring.** If the goal is to find out what you want by building something quickly, then a spec slows you down for no benefit. This is also where an up-front spec is most likely to turn into waterfall.
- **The change is tiny and self-explanatory**, like a typo, a dependency bump, or a one-line bug fix with a clear test.
- **The code is a throwaway**, such as a one-off script or a spike you’ll delete next week.
- **You won’t review the specs.** SDD only works if a person reads the proposal. If that won’t happen, then save your tokens.

You don’t have to choose once per project, either. A sensible rhythm is to vibe-code your way through a prototype and then switch to spec-driven changes once the project has users and rules worth protecting. As you saw with `habits`, adding OpenSpec at that point takes a single command.

## Comparing Other Spec-Driven Tools

OpenSpec isn’t the only option. Spec-driven development is an idea rather than a product, and several tools now implement it with different amounts of ceremony:

| Tool | What it is | Weight | Good fit for |
| --- | --- | --- | --- |
| [**OpenSpec**](https://github.com/Fission-AI/OpenSpec) | CLI plus slash commands for many assistants, with specs organized around individual *changes* | Light | Adding SDD to existing projects, one change at a time |
| [**GitHub Spec Kit**](https://github.com/github/spec-kit) | GitHub’s toolkit, with a project *constitution* (a document of shared development principles) and a pipeline of `/speckit.*` commands from specify to implement | Medium | Teams that want a prescriptive, project-wide process |
| [**Kiro**](https://kiro.dev/) | AWS’s agentic [IDE](https://realpython.com/ref/glossary/ide/) with built-in specs (requirements, design, and tasks per feature) | Medium | People who want SDD integrated into their editor |
| [**BMAD Method**](https://github.com/bmad-code-org/BMAD-METHOD) | A full agile workflow with role-based agents, such as analyst, architect, and developer | Heavy | Larger, long-running projects with multi-role processes |
| [**Superpowers**](https://github.com/obra/superpowers) | A skills library for coding agents that enforces a brainstorm, plan, and implement workflow with tests | Light | Solo developers in Claude Code who want structure without a separate CLI |

Under the hood, they all share the same core loop of writing down intent, reviewing it, implementing against it, and keeping it around. They differ in how much process surrounds that loop and in whether your specs are organized around changes, features, or the whole project.

If you’re just starting out, then pick the lightest tool that covers your situation and use it on a real feature. You’ll learn more from reviewing one spec of your own than from comparing feature tables.

By the way, you can also start with no tool at all. A `specs/` folder, a proposal template, and an instruction in your `CLAUDE.md` or `AGENTS.md` that says *propose first, then stop and wait for approval* will get you a long way.

## Practical Tips for Beginners

If you’re trying spec-driven development for the first time, these small habits will make the workflow feel much smoother:

1. **Keep chat commands and terminal commands separate:** Run `/opsx:*` commands inside your AI assistant’s chat window, and run `openspec ...`, `uv ...`, or `git ...` inside your OS terminal.
2. **Start with a real, small change—not a giant rewrite:** Don’t try to document your entire legacy codebase on day one. Let `openspec/specs/` grow naturally one feature at a time.
3. **Read *Modified Capabilities* and `MODIFIED`/`REMOVED` sections first:** When reviewing a spec, skip straight to what existing behavior is changing—that’s where silent regressions hide.
4. **Include concrete boundary examples:** Instead of writing *"limit backfills to 7 days"*, add concrete `WHEN`/`THEN` dates (Day 7 succeeds, Day 8 fails) so the AI can’t make an off-by-one mistake.
5. **Tame verbose specs using `openspec/config.yaml`:** Add rules like `Keep proposals under 300 words` and explain the *why* behind key business rules in `context:` so the agent stays concise and respects your product boundaries.
6. **Use `/opsx:update` during review, not manual code patches:** If you notice a flawed assumption in the proposal, ask `/opsx:update` to align all four planning artifacts before running `/opsx:apply`.
7. **Commit your approved spec before implementing:** Run `git add openspec/ && git commit` after Step 2 so that Step 3’s `git diff` shows only code and test changes.

## Common Pitfalls (and How to Avoid Them)

Watch out for these common beginner traps when using OpenSpec and SDD:

| Pitfall | Why It Happens | How to Avoid It |
| --- | --- | --- |
| **Review fatigue (rubber-stamping)** | Agents produce long, confident-sounding Markdown files that look "finished," tempting you to approve without reading. | Cap proposal length in `openspec/config.yaml` and always check **Modified Capabilities** and open questions first. |
| **Assuming `openspec validate` checks logic** | `openspec validate --all` passes as long as the Markdown formatting and section structure are valid—even if the requirement itself is wrong. | Treat `validate` as a syntax check only; a human still has to read the requirements for accuracy. |
| **Trusting green tests blindly** | When an AI edits both code and tests without a spec, tests only verify that the new code matches the AI’s new assumptions. | Anchor business rules in `specs/` first, then check diffs for deleted or weakened tests. |
| **Over-specifying code internals in `spec.md`** | Putting exact helper function names, loops, or private variables inside `spec.md` turns small refactors into spec churn. | Keep `spec.md` focused on observable **behavior** (*what* the user sees), and leave implementation details in `design.md`. |
| **Using SDD for typos or throwaway scripts** | Running propose → review → apply → archive for a 1-line fix wastes time and tokens. | Use vibe coding for prototypes, spikes, and tiny fixes; save SDD for rules that matter or multi-step work. |
| **Letting specs drift from code** | Making quick vibe-coded changes later without updating or archiving specs leaves `openspec/specs/` outdated and misleading. | Either update/archive the spec for behavioral changes or delete stale specs that no longer reflect reality. |
| **Wrong npm package or un-restarted assistant** | Running `npm install -g openspec` installs an unrelated 2022 package, or forgetting to restart your AI tool prevents `/opsx:*` commands from loading. | Install `@fission-ai/openspec` specifically, and restart your editor/assistant right after `openspec init`. |

## Conclusion

You started with a small app, a sensible feature request, and an agent that deleted a deliberate rule along with its test and still reported a green test suite. Next, you added a spec-driven workflow with OpenSpec, shipped a new feature through the full propose, review, apply, and archive loop, and watched the same risky request become a decision you made *before* any code changed.

**In this tutorial, you’ve learned how to:**

- Explain what **[spec-driven development](https://realpython.com/ref/computer-science-glossary/spec-driven-development/)** is and how it differs from [vibe coding](https://realpython.com/ref/ai-coding-glossary/vibe-coding/) and plan mode
- Install and initialize **OpenSpec** in an existing Python project
- Run a change through **propose, review, apply, and archive**
- Read **proposals and spec deltas** and spot **modified or removed** behavior before it becomes code
- Weigh the **pros and cons** of SDD and decide **when it’s worth the overhead**

If you remember only one thing, then make it this: **the moment that matters is before the code changes.** The folders, the Markdown, and the slash commands all exist to put a short, readable document in front of you at that moment.

When you try this on your own code, keep these practices in mind:

- **Start with the next real change** instead of a documentation project. Specs build up where the code actually changes.
- **Read Modified Capabilities first** in every proposal, along with any **MODIFIED** or **REMOVED** requirements.
- **Write down the *why*** for rules that are product decisions, either in the spec or in the `context` field of `config.yaml`.
- **Keep artifacts short** with project rules, so that reviewing them doesn’t turn into skimming.
- **Pin your tool version**, and trust its `--help` over any tutorial, including this one.

Congratulations on completing your first spec-driven changes! If you’d like to keep practicing on `habits`, then here are a few ideas for next steps:

- **Add an `undo` command** that removes today’s check-in, and see which existing requirements the proposal touches.
- **Make `list` read-only**, the follow-up that the design for `stats` flagged and deliberately left alone.
- **Run `openspec validate --all` automatically** in a [pre-commit](https://realpython.com/ref/tools/pre-commit/) hook or a [CI job](https://realpython.com/github-actions-python/), so malformed specs never reach your main branch.
- **Repeat one of the changes with GitHub Spec Kit** and compare the artifacts it produces with OpenSpec’s.

To go further, learn how to give your agent persistent project context in [How to Write a CLAUDE.md File for Claude Code](https://realpython.com/python-claude-md/). For a wider map, the [AI Coding Agents Guide](https://realpython.com/ai-coding-agents-guide/) shows where spec-driven work fits among other agent workflows. And if you’d rather listen, the Real Python Podcast has an episode on [moving towards spec-driven development](https://realpython.com/podcasts/rpp/277/).

## Frequently Asked Questions

Use these quick questions and answers to test your understanding and recap the core ideas:

### **What is spec-driven development?**

[Spec-driven development](https://realpython.com/ref/computer-science-glossary/spec-driven-development/) is a way of working with [AI coding agents](https://realpython.com/ref/ai-coding-glossary/agent/) where every change starts as a short, plain-language spec that describes what the software must do. You review and approve the spec first, and only then does the agent write code to satisfy it.

### **How is spec-driven development different from vibe coding?**

In [vibe coding](https://realpython.com/ref/ai-coding-glossary/vibe-coding/), you describe what you want, the agent writes the code, and you judge the result by running it and reading the diff. Spec-driven development adds a written spec that you approve before any code changes, and that spec stays in your repository after the chat session ends.

### **How is a spec different from a `CLAUDE.md` file or plan mode?**

A context file like `CLAUDE.md` holds general advice that the agent weighs against your latest request, and a plan usually describes how the agent will edit files during a single session. A spec describes what the system must do, gets approved change by change, and becomes the starting point for the next change.

### **Is spec-driven development just the waterfall model again?**

Not necessarily. Waterfall specified the whole system up front and found problems months later, while spec-driven development works one small change at a time with a feedback loop measured in minutes. Long specs written far ahead of the code can still slide back into waterfall, though.

### **When should you use spec-driven development?**

Spec-driven development pays off when a change touches rules that matter, spans several sessions, involves more than one person or agent, or starts from an ambiguous request. For prototypes, throwaway scripts, and one-line fixes, the extra review time usually isn’t worth it.

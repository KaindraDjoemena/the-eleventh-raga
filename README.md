# The Eleventh Raga

An internship search-to-apply pipeline for the terminal. It does these tasks:

1. **Fetch** internship postings from job boards, company career pages, and job-alert emails.
2. **Score** each posting against your profile with an LLM.
3. **Tailor** a CV, a cover letter, and form answers for the best postings.
4. **Fact-check** each draft against your own profile and master CV.
5. **Pre-fill** the application form in a browser. You check it and click Submit.

The commands are `intern` (command line) and `intern-dash` (full-screen dashboard).

## Contents

1. [Set up](#1-set-up)
2. [The interview: collect your facts](#2-the-interview-collect-your-facts)
3. [The profile and the master CV](#3-the-profile-and-the-master-cv)
4. [Adjust the search](#4-adjust-the-search)
5. [Application manual](#5-application-manual)
6. [Dashboard](#6-dashboard)
7. [Tune the scoring](#7-tune-the-scoring-optional)
8. [Command reference](#8-command-reference)
9. [Privacy and safety](#9-privacy-and-safety)
10. [Development](#10-development)

## Quick start with a coding agent

Clone the repo, open your coding agent in the folder, and tell it:

> Read AGENTS.md and set up this project for me.

The agent installs the tool, interviews you, and writes your profile and master CV. You sign in to your LLM backend, put your keys in `.env`, and submit each application yourself. To do the setup by hand, follow the sections below.

## 1. Set up

You need:

- Python 3.12 or later, and [uv](https://docs.astral.sh/uv/).
- One LLM backend (see below).
- Linux for the "open folder" and "open URL" actions. They use `xdg-open`.

### Install

```bash
git clone https://github.com/KaindraDjoemena/the-eleventh-raga.git
cd the-eleventh-raga
uv sync --extra submit                 # includes Playwright for PDF export and form pre-fill
uv run playwright install chromium
uv run intern init
```

`intern init` creates `.env`, `profile/profile.yaml`, `profile/master_cv.md`, and `data/`. It never overwrites a file. Git ignores all of them.

You can use plain `uv sync` and skip Chromium. Then the drafts are HTML files, not PDF files, and `intern apply` does not work.

### Choose your LLMs

Each step (score, eligibility check, tailor, fact-check, and so on) has its own backend and model.

| Backend | What it uses | What you need |
|---|---|---|
| `agy` (default) | The `agy` CLI with your Antigravity subscription | `agy` installed and signed in |
| `claude` | The local `claude -p` command | Claude Code installed and signed in |
| `gemini` | The Gemini API | `GEMINI_API_KEY` in `.env` |
| Your own | Any CLI that takes a prompt and prints an answer | An entry in `models.yaml` |

Change them in tab `5` of `intern-dash`, or with these commands:

```bash
uv run intern models list                       # the settings, and if each model still exists
uv run intern models available agy              # what a backend offers now
uv run intern models set score agy <model>      # change one step
uv run intern models set all claude             # use one backend for everything
uv run intern models test score                 # one very small LLM call
```

Vendors rename and retire models. If one of yours is gone, the tool stops, shows the names that exist, and tells you how to change it.

Your choices are in `models.yaml`, which git ignores. To add a new vendor, add it under `backends:` in that file. `models.example.yaml` explains the format and has an example. You do not need to change the code.

### Add job sources

Many sources need no key. The sources below are optional. `fetch` skips a source if its key is empty.

| Keys in `.env` | Source |
|---|---|
| `GMAIL_EMAIL`, `GMAIL_APP_PASSWORD` | Job-alert emails from LinkedIn, JobStreet, Glints, and Kalibrr |
| `JOOBLE_API_KEY` | [Jooble](https://jooble.org/api/about) |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | [Adzuna](https://developer.adzuna.com/) |
| `FIRECRAWL_API_KEY` | [Hirebase through Firecrawl](https://alexandria.firecrawl.dev/go/jobtools). It uses credits, so `min_interval_hours` in `config.yaml` limits how often it runs. |

<details>
<summary>Gmail job alerts, step by step</summary>

1. Create job alerts on the job sites that you use.
2. In Gmail, create a label with the name `job-alerts`.
3. Create a filter for the senders, for example `from:(jobalerts-noreply@linkedin.com OR jobstreet OR glints OR kalibrr)`.
4. In the filter, select **Apply the label: `job-alerts`** and **Also apply filter to matching conversations**.
5. Turn on 2-Step Verification for your Google Account. Then create an [App Password](https://myaccount.google.com/apppasswords).
6. Put the address and the App Password in `.env`.
7. Run `uv run intern fetch --source gmail`.

The adapter opens only the `job-alerts` label, in read-only mode.

</details>

## 2. The interview: collect your facts

The pipeline can only use facts that you write down. An interview with an AI agent is a fast way to collect them. This is a manual step, not an `intern` command.

Open a coding agent (for example Claude Code) in the project folder and paste this prompt:

```text
Interview me to fill in profile/profile.yaml and profile/master_cv.md.
Read both files first and keep their structure.

Rules:
- Ask one group of questions at a time, then wait for my answers.
- Cover: contact details and links, work authorization, availability, education,
  experience, projects, skills, job preferences, and common form answers.
- For each job and project, ask what I built, which tools I used, what my own part
  was, and what the measured result was.
- If an answer is vague, ask a follow-up question.
- Never invent or estimate a fact, a number, or a date. Leave out what I do not know.
- Show me a draft of both files. Write them only after I approve the draft.
```

Give the agent your old CV or project links if you have them. Then read both files yourself. An error here goes into every application, and the fact-check cannot find it.

You can also skip the interview and edit both files by hand.

## 3. The profile and the master CV

| File | Purpose | Used by |
|---|---|---|
| `profile/profile.yaml` | Structured facts: contact, work authorization, availability, skills, preferences, form answers | Scoring, tailoring, fact-check, form pre-fill |
| `profile/master_cv.md` | The long version of your CV, with everything you have done | Tailoring, fact-check |

### Write a good master CV

The master CV is **not** the CV that you send. The `tailor` step selects from it and writes a one-page CV for each job.

- Include every relevant job, project, course, and skill. Length is not a problem.
- Start each bullet with what you did. Add the tools and a measured result: "Built X with Y. Result: Z."
- Write more bullets than one page can hold. Then the LLM can choose the best ones for each role.
- Group projects by field if you apply to more than one field.
- Use the section names and the style that you want in the final CV. The tailored CV copies them.
- Write only true statements. The fact-check compares drafts with these files, not with the real world.

### Important profile fields

- `work_authorization` and `location` decide which jobs you are eligible for.
- `availability` and the education end date are compared with the posting.
- `preferences.prefer` and `preferences.avoid` change the score.
- `answers` holds text for common form questions.

Update both files when you finish a project or learn a skill.

## 4. Adjust the search

Edit `config.yaml`. The defaults are for a student in Indonesia who looks for technical internships.

| Setting | What it does |
|---|---|
| `roles` | Keywords for each role family. A posting must match at least one. |
| `exclude_title` | Drops titles that contain these words. |
| `blocklist_companies` | Companies to hide. |
| `only_remote_outside_id` | `true` drops all non-remote jobs outside Indonesia. **Set it to `false` if you do not live in Indonesia.** |
| `region_priority` | The order in which jobs are scored. |
| `remote_foreign_bonus` | Points added to remote jobs outside Indonesia that you can apply to. |
| `sources` | Turns sources on or off, and sets their queries. Change the locations and countries to yours. |
| `seed_companies` | Company career pages to poll. |
| `scoring.min_score_to_tailor` | The lowest score that `tailor --top` accepts (default 65). |

After you change the filters, run `uv run intern retag`. It checks the unscored jobs again.

## 5. Application manual

Each job moves through these statuses:

```text
matched -> scored -> drafted -> approved -> applied -> interview -> offer
   |                                                       or rejected
   +-- dropped: the filter removed it          skipped: you removed it
```

### Step 1: Fetch

```bash
uv run intern fetch
```

This command gets new postings, removes duplicates, and applies your filters. It also finds new company career pages and polls them.

### Step 2: Score

```bash
uv run intern score
uv run intern list --min-score 65
uv run intern show <id>
```

The scorer reads the full posting. The score is from 0 to 100. A job that you are not eligible for gets 20 or less. `show` prints the reasons, the matched skills, the gaps, and the red flags.

### Step 3: Tailor

```bash
uv run intern tailor --top 5       # the best scored jobs
uv run intern tailor <id>          # one job
```

Before each draft, a cheap eligibility check reads the full posting again. It looks only for hard blockers: degree level, graduation date, citizenship or work permit, on-site only, and impossible dates.

- **Blocked:** you get no draft. The tool shows the exact sentence from the posting, and the score becomes 20 or less. With `--top`, the next best job takes its place. To draft the job anyway, use `intern tailor <id> --force`.
- **Unclear:** you get a draft and a warning. Check the point yourself before you apply.

The check can be wrong, so you must still read the posting. Its model is the `screen` step in the Models tab.

Each draft gets a folder in `data/applications/`:

| File | Content |
|---|---|
| `cv.md`, `cover_letter.md` | The draft text |
| `<Name>_<Position>_cv.pdf`, `..._cover_letter.pdf` | The files to upload (HTML if Playwright is not installed) |
| `form_answers.md` | Short answers to likely form questions |
| `fact_check.md` | Claims that your profile and master CV do not support |
| `ats_check.md` | Relevant skills that the CV left out, the page count, and a PDF text check |
| `job.md` | The posting and its score |

### Step 4: Review

```bash
uv run intern review
```

For each draft:

1. Read `fact_check.md`. Do not approve a draft that contains a false claim.
2. Read the CV and the cover letter in full.
3. Read `ats_check.md` for skills that you have but the CV does not show.
4. Open the original posting. Check that it is still open and that you are eligible.
5. Approve or reject the draft.

If a draft is wrong because a fact is missing, add the fact to your profile or master CV. Then run `intern tailor <id>` again. This replaces the draft.

You can also edit `cv.md` or `cover_letter.md` yourself. Then run `uv run intern fit <id>` to rebuild the PDFs.

The CV must fit on one page. The tool first uses slightly smaller text. If that is not enough, an LLM shortens the CV and the fact-check runs again. The long version stays in `cv.long.md`.

### Step 5: Apply

```bash
uv run intern apply          # all approved jobs
uv run intern apply <id>     # one job
```

Chromium opens the form. On a known application system (Greenhouse, Lever, Ashby, SmartRecruiters), the tool fills the fields that it knows. On any other site, it shows the address and asks you first. Then:

1. Check every field. Fill in the empty fields. Use `form_answers.md` for the questions.
2. Check that the correct CV file is attached.
3. Complete any login or CAPTCHA yourself.
4. Click Submit yourself.
5. Go back to the terminal. Answer `y` (submitted), `n` (skip this job), or `l` (later).

If the tool does not know the form, it prints the file paths. Upload the files by hand.

### Step 6: Follow up and track interviews

```bash
uv run intern stats                    # counts, and applications that need a follow-up
uv run intern mark <id> interview      # you got an interview
uv run intern mark <id> offer          # or: rejected
```

`stats` lists applications with no reply after `follow_up_days` (default 10).

Before an interview, read these files in the application folder:

- `job.md`: what the company asked for.
- The CV that you sent: be ready to explain every line.
- The gaps in `ats_check.md`: prepare an honest answer for each one.

### Run it every day

`intern run` does steps 1 to 3 and writes a digest to `data/`. It never submits an application. Cron example for 08:00 (use your own paths):

```cron
0 8 * * * cd /path/to/the-eleventh-raga && /path/to/uv run intern run >> data/cron.log 2>&1
```

## 6. Dashboard

```bash
uv run intern-dash
```

The dashboard does the full workflow in one screen. Press `?` for all keys.

| Key | Action |
|---|---|
| `1` `2` `3` `4` `5` | Overview, Review, Jobs, Tracker, Models |
| `F` / `S` / `T` | Fetch / score the next 24 / tailor the top 5 |
| `j` / `k` | Move down / up |
| `a` / `x` | Approve / skip |
| `ctrl+a` | Approve a draft that has fact-check issues |
| `A` | Open the form for an approved job |
| `m` / `n` | Set the status / edit notes |
| `o` / `u` | Open the folder / open the URL |
| `U` | Undo the last status change |
| `q` | Quit |

To start it from any folder, save this script as `~/.local/bin/intern-dash` and run `chmod +x` on it:

```bash
#!/usr/bin/env bash
export INTERN_HOME=/path/to/the-eleventh-raga
exec "$INTERN_HOME/.venv/bin/intern-dash" "$@"
```

## 7. Tune the scoring (optional)

The default scoring prompt is `prompts/score_system.example.txt`. It takes your facts from `profile.yaml`. To change it, copy it to `prompts/score_system.txt` and edit the copy. The tool uses the copy if it exists, and git ignores it.

You can also tune the prompt against your own decisions. The models to compare are under `benchmark:` in `models.example.yaml`. Put your own list in `models.yaml`. The `optimize` step uses `claude` by default.

```bash
uv run intern bench sample             # 20 real postings and 6 test cases
uv run intern bench survey             # label each one: yes, maybe, or no
uv run intern bench score              # compare models on your labels
uv run intern bench optimize --apply   # improve the prompt and save it to prompts/score_system.txt
uv run intern bench import-reviews     # later: add your real review decisions
```

The results go to `benchmark/`. `intern bench tailor` compares models for the CV and cover letter.

## 8. Command reference

```bash
uv run intern list --region remote-global        # filter by region
uv run intern list --role gamedev                # filter by role family
uv run intern score --rescore                    # score jobs again
uv run intern digest --days 1 --limit 100        # write a Markdown report
uv run intern companies list                     # company boards found so far
uv run intern companies add greenhouse <slug>    # also: lever, ashby, smartrecruiters
uv run intern --help                             # all commands
```

## 9. Privacy and safety

- Your profile, master CV, keys, database, and drafts stay in files that git ignores.
- **The tool sends your profile and master CV to the LLM backend that you choose.** Read the privacy terms of that provider.
- The tool never clicks the final Submit button and never solves a CAPTCHA.
- The tool does not automate LinkedIn or Indeed. It only reads the alert emails that they send you.
- With the `agy` backend, prompts are process arguments. Other users on the same computer can read them while a call runs.
- The fact-check uses an LLM and can miss errors. You are responsible for what you send.

## 10. Development

```bash
uv run pytest
```

The tests use saved fixtures. They need no API keys.

## License

[MIT](LICENSE)

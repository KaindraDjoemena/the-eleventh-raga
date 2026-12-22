"""`intern-dash`: full-screen Textual dashboard for the intern pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Callable

from rich.style import Style
from rich.text import Text
from textual import on, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.css.query import NoMatches
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import (Button, DataTable, Footer, Header, Input, Label, Markdown, OptionList,
                             RichLog, Select, Static, TabbedContent, TabPane, TextArea)
from textual.widgets.option_list import Option

from . import dash_data as dd
from . import models, pipeline
from .render import find_upload
from .core import STATUSES, connect, get_job, is_web_url, load_config, load_profile, now, update_job

BULK_SCORE = 24
BULK_TAILOR = 5

TAB_IDS = {"1": "overview", "2": "review", "3": "jobs", "4": "tracker", "5": "models"}
JOB_TABS = ("review", "jobs", "tracker")
SUB_TABS = ["rv-summary", "rv-cv", "rv-letter", "rv-answers", "rv-desc"]

HELP = """\
GLOBAL
  1 2 3 4 5   Overview / Review / Jobs / Tracker / Models
  F           Fetch all sources
  S           Score next 24 matched jobs
  T           Tailor top 5 scored jobs
  r           Refresh from the database
  l           Show or hide the activity log
  U           Undo the last status change
  ?           This help
  q           Quit

MOVE (Review, Jobs, Tracker)
  j / k       Down / up         g / G   Top / bottom

REVIEW QUEUE
  a           Approve (refused if the draft has fact-check issues)
  ctrl+a      Force-approve after confirm (also works in Jobs and Tracker)
  x           Skip, after confirm
  t           Tailor or re-tailor        v   Show scored, untailored jobs too
  o / u       Open folder / open URL
  A           Assisted apply (approved jobs only)
  [ / ]       Previous / next detail tab

JOBS
  /           Search            Esc  Back to the table
  s           Score this job    t    Tailor this job
  m           Set status        n    Edit notes        u   Open URL

TRACKER
  A           Assisted apply    m    Set status        n   Edit notes
  o / u       Open folder / URL

MODELS
  Enter       Change the backend and model of a step
  c           Check which models exist now
"""


# ---- small rendering helpers ------------------------------------------------

def cell(value, *, style: str = "", justify: str = "left") -> Text:
    """Plain Text cells: job titles may contain '[' which would break markup parsing."""
    return Text("" if value is None else str(value), style=style, justify=justify)


def score_style(score: int | None, threshold: int) -> str:
    if score is None:
        return "dim"
    return "bold green" if score >= threshold else ("yellow" if score >= threshold - 15 else "red")


def meta_text(row, issues: list[str], threshold: int) -> Text:
    t = Text()
    t.append(f"#{row['id']}  {row['title']}\n", style="bold")
    t.append(f"{row['company']}  ·  {row['location'] or '-'}\n")
    url = row["url"] or ""
    if url:
        t.append(url, style=Style(color="cyan", underline=True, meta={"@click": f"app.open_link({url!r})"}))
        t.append("\n")
    score = row["score"]
    t.append("score ")
    t.append(str(score) if score is not None else "-", style=score_style(score, threshold))
    t.append(f"   status {row['status']}   source {row['source']}\n")
    t.append(f"regions {', '.join(dd.loads_list(row['regions'])) or '-'}   "
             f"roles {', '.join(dd.loads_list(row['roles'])) or '-'}\n", style="dim")
    if row["notes"]:
        t.append(f"notes: {row['notes']}\n", style="italic")
    if issues:
        t.append(f"fact-check: {len(issues)} issue(s)\n", style="bold red")
    return t


def score_text(row) -> Text:
    s = dd.load_score(row)
    t = Text()
    if not s:
        t.append("Not scored yet.", style="dim")
        return t
    c = s.get("screen") or {}
    if c.get("verdict") in ("unclear", "blocked"):
        t.append("NOT ELIGIBLE: " if c["verdict"] == "blocked" else "Check eligibility: ", style="bold red")
        t.append(f"{c.get('reason', '')}\n")
        if c.get("quote"):
            t.append(f"The posting says: \"{c['quote']}\"\n", style="italic")
        t.append("\n")
    if "summary" not in s:
        return t
    t.append(f"{s.get('summary', '')}\n\n")
    ok = s.get("eligible")
    t.append("Eligible: ", style="bold")
    t.append("yes" if ok else "NO", style="green" if ok else "bold red")
    if s.get("eligibility_notes"):
        t.append(f"  {s['eligibility_notes']}")
    t.append("\n")
    for label, key, style in (("Matched skills", "matched_skills", "green"),
                              ("Gaps", "gaps", "yellow"), ("Red flags", "red_flags", "red")):
        items = s.get(key) or []
        t.append(f"\n{label}: ", style="bold")
        if items:
            t.append("\n")
            for it in items:
                t.append(f"  - {it}\n", style=style)
        else:
            t.append("none", style="dim")
    return t


# ---- widgets ------------------------------------------------------------------

class JobTable(DataTable):
    """DataTable whose rows are keyed by job id and keep their cursor across refreshes."""

    def __init__(self, **kw) -> None:
        super().__init__(cursor_type="row", zebra_stripes=True, **kw)

    def selected_id(self) -> int | None:
        rows = self.ordered_rows
        if not rows or not 0 <= self.cursor_row < len(rows):
            return None
        return int(rows[self.cursor_row].key.value)

    def fill(self, columns: list[str], rows: list[tuple[int, list[Text]]]) -> None:
        keep, index = self.selected_id(), self.cursor_row
        self.clear(columns=True)
        self.add_columns(*columns)
        for job_id, cells in rows:
            self.add_row(*cells, key=str(job_id))
        if not rows:
            return
        ids = [str(i) for i, _ in rows]
        target = ids.index(str(keep)) if keep is not None and str(keep) in ids else min(index, len(rows) - 1)
        self.move_cursor(row=target, animate=False)


class ConfirmModal(ModalScreen[bool]):
    BINDINGS = [Binding("y", "answer(True)", "Yes"), Binding("n,escape", "answer(False)", "No")]

    def __init__(self, message: str) -> None:
        super().__init__()
        self.message = message

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(Text(self.message), classes="dialog-text")  # untrusted text: no markup
            with Horizontal(classes="dialog-buttons"):
                yield Button("Yes (y)", variant="primary", id="yes")
                yield Button("No (n)", id="no")

    def action_answer(self, value: bool) -> None:
        self.dismiss(value)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        self.dismiss(event.button.id == "yes")


class StatusModal(ModalScreen[str]):
    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, current: str, choices: list[str]) -> None:
        super().__init__()
        self.current, self.choices = current, choices

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(f"Set status (now: {self.current})  Enter = confirm, Esc = cancel", classes="dialog-text")
            yield OptionList(*[Option(c, id=c) for c in self.choices], id="status-list")

    def on_mount(self) -> None:
        lst = self.query_one(OptionList)
        if self.current in self.choices:
            lst.highlighted = self.choices.index(self.current)
        lst.focus()

    @on(OptionList.OptionSelected)
    def _picked(self, event: OptionList.OptionSelected) -> None:
        self.dismiss(event.option.id)

    def action_cancel(self) -> None:
        self.dismiss(None)


class NotesModal(ModalScreen[str]):
    BINDINGS = [Binding("ctrl+s", "save", "Save"), Binding("escape", "cancel", "Cancel")]

    def __init__(self, notes: str) -> None:
        super().__init__()
        self.notes = notes

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog wide"):
            yield Label("Notes   Ctrl+S = save, Esc = cancel", classes="dialog-text")
            yield TextArea(self.notes, id="notes-area")
            with Horizontal(classes="dialog-buttons"):
                yield Button("Save", variant="primary", id="save")
                yield Button("Cancel", id="cancel")

    def on_mount(self) -> None:
        self.query_one(TextArea).focus()

    def action_save(self) -> None:
        self.dismiss(self.query_one(TextArea).text)

    def action_cancel(self) -> None:
        self.dismiss(None)

    @on(Button.Pressed)
    def _pressed(self, event: Button.Pressed) -> None:
        self.dismiss(self.query_one(TextArea).text if event.button.id == "save" else None)


class ModelModal(ModalScreen[tuple]):
    """Pick a backend and a model for one step. Any model name can be typed."""
    BINDINGS = [Binding("ctrl+s", "save", "Save"), Binding("escape", "cancel", "Cancel")]

    def __init__(self, step: str, backend: str, model: str, choices: dict[str, list[str]]) -> None:
        super().__init__()
        self.step, self.backend, self.model, self.choices = step, backend, model, choices

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog"):
            yield Label(f"{models.STEPS[self.step]}\nEnter = pick, Ctrl+S = save typed name, Esc = cancel",
                        classes="dialog-text")
            yield Select([(b, b) for b in self.choices], value=self.backend, allow_blank=False, id="mm-backend")
            yield Input(self.model, placeholder="model name (empty = backend default)", id="mm-model")
            yield OptionList(id="mm-list")

    def on_mount(self) -> None:
        self.fill()
        self.query_one("#mm-list").focus()

    def fill(self) -> None:
        lst = self.query_one("#mm-list", OptionList)
        lst.clear_options()
        lst.add_options([Text("(backend default)"), *(Text(m) for m in self.choices[self.backend])])
        names = ["", *self.choices[self.backend]]
        lst.highlighted = names.index(self.model) if self.model in names else 0

    @on(Select.Changed, "#mm-backend")
    def _backend(self, event: Select.Changed) -> None:
        if event.value == self.backend:
            return
        self.backend, self.model = str(event.value), ""
        self.query_one("#mm-model", Input).value = ""
        self.fill()

    @on(OptionList.OptionSelected, "#mm-list")
    def _picked(self, event: OptionList.OptionSelected) -> None:
        self.dismiss((self.backend, ["", *self.choices[self.backend]][event.option_index]))

    @on(Input.Submitted, "#mm-model")
    def action_save(self) -> None:
        self.dismiss((self.backend, self.query_one("#mm-model", Input).value.strip()))

    def action_cancel(self) -> None:
        self.dismiss(None)


class HelpModal(ModalScreen[None]):
    BINDINGS = [Binding("escape,question_mark,q", "close", "Close")]

    def compose(self) -> ComposeResult:
        with Vertical(classes="dialog wide"):
            with VerticalScroll():
                yield Static(Text(HELP))
            yield Label("Esc to close", classes="dialog-text")

    def action_close(self) -> None:
        self.dismiss(None)


# ---- the app ------------------------------------------------------------------

class InternDash(App):
    TITLE = "intern-dash"
    CSS_PATH = Path(__file__).with_name("dash.tcss")  # absolute: subclasses in other modules still find it
    BINDINGS = [
        Binding("1", "show_tab('overview')", "Overview"),
        Binding("2", "show_tab('review')", "Review"),
        Binding("3", "show_tab('jobs')", "Jobs"),
        Binding("4", "show_tab('tracker')", "Tracker"),
        Binding("5", "show_tab('models')", "Models"),
        Binding("c", "check_models", "Check models"),
        Binding("j", "cursor('down')", "Down", show=False),
        Binding("k", "cursor('up')", "Up", show=False),
        Binding("g", "cursor('top')", "Top", show=False),
        Binding("G", "cursor('bottom')", "Bottom", show=False),
        Binding("a", "approve", "Approve"),
        Binding("ctrl+a", "force_approve", "Force approve", show=False),
        Binding("x", "skip", "Skip"),
        Binding("t", "tailor", "Tailor"),
        Binding("s", "score_one", "Score"),
        Binding("m", "set_status", "Status"),
        Binding("n", "edit_notes", "Notes"),
        Binding("o", "open_dir", "Folder"),
        Binding("u", "open_url", "URL"),
        Binding("A", "apply", "Apply"),
        Binding("v", "toggle_scored", "+Scored"),
        Binding("slash", "search", "Search"),
        Binding("escape", "focus_table", show=False),
        Binding("left_square_bracket", "sub_tab(-1)", show=False),
        Binding("right_square_bracket", "sub_tab(1)", show=False),
        Binding("F", "fetch", "Fetch", show=False),
        Binding("S", "score_batch", "Score 24", show=False),
        Binding("T", "tailor_top", "Tailor 5", show=False),
        Binding("r", "refresh", "Refresh", show=False),
        Binding("U", "undo", "Undo"),
        Binding("l", "toggle_log", "Log"),
        Binding("question_mark", "help", "Help"),
        Binding("q", "quit", "Quit"),
    ]

    def __init__(self, db_path: Path | None = None) -> None:
        super().__init__()
        self.db_path = db_path
        self.cfg = load_config()
        self.min_score = self.cfg["scoring"]["min_score_to_tailor"]
        self.follow_up_days = self.cfg.get("follow_up_days", 10)
        self.include_scored = False
        self._busy: str | None = None
        self._undo: list[tuple[int, str, str | None]] = []
        self._fact_cache: dict[tuple[str, int], list[str]] = {}
        self._models: dict[str, tuple[list[str], bool]] = {}  # backend -> models.available()

    # -- layout --

    def compose(self) -> ComposeResult:
        yield Header()
        with TabbedContent(initial="overview", id="main-tabs"):
            with TabPane("1 Overview", id="overview"):
                with Horizontal(id="kpis"):
                    for key, label in (("matched", "Matched (unscored)"), ("scored", f"Scored (>={self.min_score})"),
                                       ("drafted", "Needs review"), ("approved", "Approved"),
                                       ("applied", "Applied"), ("interview_offer", "Interviews / offers"),
                                       ("companies", "Companies polled")):
                        yield Static(id=f"kpi-{key}", classes="kpi")
                with Horizontal(id="overview-tables"):
                    with Vertical():
                        yield Label("Matched by source", classes="section")
                        yield DataTable(id="by-source", cursor_type="row", zebra_stripes=True)
                    with Vertical():
                        yield Label("Follow-ups due", classes="section")
                        yield DataTable(id="follow-ups", cursor_type="row", zebra_stripes=True)
                with Horizontal(id="actions"):
                    yield Button("Fetch (F)", id="btn-fetch")
                    yield Button("Score 24 (S)", id="btn-score")
                    yield Button("Tailor 5 (T)", id="btn-tailor")
                    yield Button("Refresh (r)", id="btn-refresh")
            with TabPane("2 Review", id="review"):
                with Horizontal(classes="split"):
                    yield JobTable(id="review-table")
                    with Vertical(id="review-detail"):
                        yield Static(id="rv-banner")
                        yield Static(id="rv-meta")
                        with TabbedContent(id="rv-sub"):
                            with TabPane("Summary", id="rv-summary"):
                                with VerticalScroll():
                                    yield Static(id="rv-summary-body")
                            with TabPane("CV", id="rv-cv"):
                                with VerticalScroll():
                                    yield Markdown(id="rv-cv-body")
                            with TabPane("Cover letter", id="rv-letter"):
                                with VerticalScroll():
                                    yield Markdown(id="rv-letter-body")
                            with TabPane("Form answers", id="rv-answers"):
                                with VerticalScroll():
                                    yield Markdown(id="rv-answers-body")
                            with TabPane("Job desc", id="rv-desc"):
                                with VerticalScroll():
                                    yield Static(id="rv-desc-body")
            with TabPane("3 Jobs", id="jobs"):
                with Horizontal(id="filters"):
                    yield Select([(s, s) for s in dd.STATUS_FILTERS], value="actionable", allow_blank=False,
                                 id="f-status")
                    yield Select([(s, s) for s in dd.REGION_FILTERS], value="all", allow_blank=False, id="f-region")
                    yield Select([(s, s) for s in dd.ROLE_FILTERS], value="all", allow_blank=False, id="f-role")
                    yield Input("0", type="integer", id="f-min", tooltip="Minimum score")
                    yield Input(placeholder="search title, company, location, description  ( / )", id="f-search")
                with Horizontal(classes="split"):
                    yield JobTable(id="jobs-table")
                    with VerticalScroll(id="jobs-detail"):
                        yield Static(id="jobs-detail-body")
            with TabPane("4 Tracker", id="tracker"):
                yield JobTable(id="tracker-table")
                yield Static(id="tracker-detail")
            with TabPane("5 Models", id="models"):
                yield DataTable(id="models-table", cursor_type="row", zebra_stripes=True)
                yield Static(id="models-info")
        yield RichLog(id="log", wrap=True, markup=False)
        yield Footer()

    def on_mount(self) -> None:
        self.query_one("#log").display = False
        self.query_one("#by-source", DataTable).add_columns("source", "matched", "scored", "applied")
        self.query_one("#follow-ups", DataTable).add_columns("id", "role", "company", "days")
        self.query_one("#models-table", DataTable).add_columns("step", "backend", "model", "status")
        self.refresh_all()

    # -- LLM settings --

    def refresh_models(self, note: str = "") -> None:
        main = self.screen_stack[0]  # a dialog can be open when the background check ends
        table = main.query_one("#models-table", DataTable)
        row = table.cursor_row
        table.clear()
        try:
            rows = [(s, *models.resolve(s)) for s in models.STEPS]
        except SystemExit as e:
            main.query_one("#models-info", Static).update(Text(str(e), style="bold red"))
            return
        for step, backend, model in rows:
            state = models.status(backend, model, self._models.get(backend, ([], False)))
            table.add_row(cell(models.STEPS[step]), cell(backend), cell(model or "(default)"),
                          cell(state, style="bold red" if state == "NOT AVAILABLE" else "dim"), key=step)
        table.move_cursor(row=row)
        main.query_one("#models-info", Static).update(
            Text(note or "Enter = change   c = check which models exist now\n"
                         "Saved in models.yaml. Add other vendors there (see models.example.yaml).", style="dim"))

    def action_check_models(self) -> None:
        self.refresh_models("Checking which models exist...")
        self.load_models()

    @work(thread=True, group="models", exclusive=True)
    def load_models(self) -> None:
        try:
            found = {b: models.available(b) for b in models.load()["backends"]}
        except (SystemExit, Exception) as e:
            self.call_from_thread(self.refresh_models, str(e))
            return
        self._models = found
        self.call_from_thread(self.refresh_models)

    @on(DataTable.RowSelected, "#models-table")
    def _edit_model(self, event: DataTable.RowSelected) -> None:
        step = str(event.row_key.value)
        backend, model = models.resolve(step)
        backends = models.load()["backends"]
        choices = {b: self._models[b][0] if b in self._models else [str(m) for m in c.get("models") or []]
                   for b, c in backends.items()}

        def save(result: tuple | None) -> None:
            if result is None:
                return
            try:
                models.set_step(step, *result)
            except (SystemExit, OSError) as e:
                self.notify(str(e), severity="error")
            self.refresh_models()

        self.push_screen(ModelModal(step, backend, model, choices), save)

    # -- database access --

    @contextmanager
    def db(self):
        conn = connect(self.db_path)
        try:
            yield conn
        finally:
            conn.close()

    def issues_for(self, row) -> list[str]:
        app_dir = row["app_dir"]
        if not app_dir:
            return []
        path = Path(app_dir) / "fact_check.md"
        try:
            key = (str(path), path.stat().st_mtime_ns)
        except OSError:
            return []
        if key not in self._fact_cache:
            self._fact_cache[key] = pipeline.fact_issues(app_dir)
        return self._fact_cache[key]

    # -- tab / selection helpers --

    def tab(self) -> str:
        return self.query_one("#main-tabs", TabbedContent).active

    def table(self, tab: str | None = None) -> JobTable | None:
        tab = tab or self.tab()
        return self.query_one(f"#{tab}-table", JobTable) if tab in JOB_TABS else None

    def current_id(self) -> int | None:
        table = self.table()
        return table.selected_id() if table else None

    def current_row(self):
        job_id = self.current_id()
        if job_id is None:
            return None
        with self.db() as db:
            try:
                return get_job(db, job_id)
            except SystemExit:
                return None

    def check_action(self, action: str, parameters: tuple) -> bool | None:
        if isinstance(self.screen, ModalScreen):
            return False  # modals own the keyboard
        try:
            tab = self.tab()
        except Exception:  # widgets not mounted yet
            return True
        on_jobs = tab in JOB_TABS
        rules = {
            "cursor": on_jobs, "approve": tab == "review", "skip": tab == "review",
            "toggle_scored": tab == "review", "sub_tab": tab == "review",
            "tailor": tab in ("review", "jobs"), "score_one": tab == "jobs",
            "set_status": tab in ("jobs", "tracker"), "edit_notes": tab in ("jobs", "tracker"),
            "open_dir": on_jobs, "open_url": on_jobs, "apply": tab in ("review", "tracker"),
            "force_approve": on_jobs, "search": tab == "jobs", "check_models": tab == "models",
        }
        return rules.get(action, True)

    # -- refreshing --

    def refresh_all(self) -> None:
        with self.db() as db:
            self._refresh_overview(db)
            self._refresh_review(db)
            self._refresh_jobs(db)
            self._refresh_tracker(db)
            counts = dd.kpis(db, self.min_score)
        parts = [f"matched {counts['matched']}", f"scored {counts['scored']}", f"drafted {counts['drafted']}",
                 f"approved {counts['approved']}", f"applied {counts['applied']}"]
        if self._busy:
            parts.append(f"RUNNING: {self._busy}")
        self.sub_title = "  ·  ".join(parts)

    def _refresh_overview(self, db) -> None:
        k = dd.kpis(db, self.min_score)
        for key, value in k.items():
            self.query_one(f"#kpi-{key}", Static).update(Text.assemble((f"{value}\n", "bold"), self._kpi_label(key)))
        src = self.query_one("#by-source", DataTable)
        src.clear()
        for r in dd.by_source(db):
            src.add_row(cell(r["source"]), cell(r["matched"], justify="right"),
                        cell(r["scored"], justify="right"), cell(r["applied"], justify="right"))
        due = self.query_one("#follow-ups", DataTable)
        due.clear()
        for r in dd.follow_ups(db, self.follow_up_days):
            due.add_row(cell(r["id"]), cell(r["title"]), cell(r["company"]),
                        cell(dd.days_since(r["applied_at"]), style="yellow", justify="right"))

    @staticmethod
    def _kpi_label(key: str) -> str:
        return {"matched": "Matched (unscored)", "scored": "Scored", "drafted": "Needs review",
                "approved": "Approved", "applied": "Applied", "interview_offer": "Interviews / offers",
                "companies": "Companies"}[key]

    def _refresh_review(self, db) -> None:
        rows = dd.review_rows(db, self.include_scored, self.min_score)
        out = []
        for r in rows:
            n = len(self.issues_for(r))
            out.append((r["id"], [cell(r["id"]), cell(r["score"], style=score_style(r["score"], self.min_score),
                                                      justify="right"),
                                  cell(r["status"]), cell(r["title"]), cell(r["company"]),
                                  cell(",".join(dd.loads_list(r["regions"]))),
                                  cell(f"! {n}" if n else "", style="bold red")]))
        table = self.query_one("#review-table", JobTable)
        table.fill(["id", "score", "status", "title", "company", "regions", "facts"], out)
        self.show_review_detail(table.selected_id())

    def _refresh_jobs(self, db) -> None:
        def val(sel: str) -> str:
            v = self.query_one(sel, Select).value
            return v if isinstance(v, str) else "all"
        try:
            min_score = int(self.query_one("#f-min", Input).value or 0)
        except ValueError:
            min_score = 0
        rows = dd.browse_rows(db, self.cfg, val("#f-status"), val("#f-region"), val("#f-role"), min_score,
                              self.query_one("#f-search", Input).value)
        out = []
        for r in rows:
            out.append((r["id"], [cell(r["id"]),
                                  cell(r["score"], style=score_style(r["score"], self.min_score), justify="right"),
                                  cell(r["status"]), cell(r["title"]), cell(r["company"]),
                                  cell(",".join(dd.loads_list(r["regions"])))]))
        table = self.query_one("#jobs-table", JobTable)
        table.fill(["id", "score", "status", "title", "company", "regions"], out)
        self.show_jobs_detail(table.selected_id())

    def _refresh_tracker(self, db) -> None:
        out = []
        for r in dd.tracker_rows(db):
            days = dd.days_since(r["applied_at"])
            overdue = r["status"] == "applied" and days is not None and days > self.follow_up_days
            style = "bold yellow" if overdue else ""
            out.append((r["id"], [cell(r["id"], style=style), cell(r["status"], style=style),
                                  cell(r["score"], style=style, justify="right"), cell(r["title"], style=style),
                                  cell(r["company"], style=style),
                                  cell((r["applied_at"] or "")[:10], style=style),
                                  cell(days if days is not None else "", style=style, justify="right"),
                                  cell((r["notes"] or "").replace("\n", " ")[:60], style=style)]))
        table = self.query_one("#tracker-table", JobTable)
        table.fill(["id", "status", "score", "title", "company", "applied", "days", "notes"], out)
        self.show_tracker_detail(table.selected_id())

    # -- detail panes --

    def _row_by_id(self, job_id: int | None):
        if job_id is None:
            return None
        with self.db() as db:
            try:
                return get_job(db, job_id)
            except SystemExit:
                return None

    def show_review_detail(self, job_id: int | None) -> None:
        row = self._row_by_id(job_id)
        banner, meta = self.query_one("#rv-banner", Static), self.query_one("#rv-meta", Static)
        if row is None:
            banner.display = False
            meta.update(Text("Nothing to review. Press T to tailor top scored jobs.", style="dim"))
            for sel in ("#rv-summary-body", "#rv-desc-body"):
                self.query_one(sel, Static).update("")
            for sel in ("#rv-cv-body", "#rv-letter-body", "#rv-answers-body"):
                self.query_one(sel, Markdown).update("")
            return
        issues = self.issues_for(row)
        banner.display = bool(issues)
        if issues:
            t = Text(style="bold white on red")  # one background for the whole banner
            t.append(f"FACT-CHECK: {len(issues)} unsupported claim(s). Approve is blocked.\n")
            for it in issues:
                t.append(f"- {it}\n", style="white on red")
            t.rstrip()
            banner.update(t)
        meta.update(meta_text(row, issues, self.min_score))
        self.query_one("#rv-summary-body", Static).update(score_text(row))
        for sel, name in (("#rv-cv-body", "cv.md"), ("#rv-letter-body", "cover_letter.md"),
                          ("#rv-answers-body", "form_answers.md")):
            doc = dd.read_doc(row["app_dir"], name)
            self.query_one(sel, Markdown).update(doc if doc is not None else "*Not drafted yet. Press `t` to tailor.*")
        self.query_one("#rv-desc-body", Static).update(Text(row["description"] or "(no description)"))

    def show_jobs_detail(self, job_id: int | None) -> None:
        row = self._row_by_id(job_id)
        body = self.query_one("#jobs-detail-body", Static)
        if row is None:
            body.update(Text("No jobs match these filters.", style="dim"))
            return
        t = meta_text(row, self.issues_for(row), self.min_score)
        t.append("\n")
        t.append_text(score_text(row))
        t.append("\n\n--- description ---\n", style="dim")
        t.append(row["description"] or "(no description)")
        body.update(t)

    def show_tracker_detail(self, job_id: int | None) -> None:
        row = self._row_by_id(job_id)
        body = self.query_one("#tracker-detail", Static)
        if row is None:
            body.update(Text("Nothing approved or applied yet.", style="dim"))
            return
        t = meta_text(row, self.issues_for(row), self.min_score)
        folder = row["app_dir"] or ""
        t.append("folder: ", style="dim")
        if folder:
            t.append(folder, style=Style(color="cyan", underline=True, meta={"@click": f"app.open_link({folder!r})"}))
            t.append("\n")
        else:
            t.append("-\n", style="dim")
        body.update(t)

    @on(DataTable.RowHighlighted)
    def _row_highlighted(self, event: DataTable.RowHighlighted) -> None:
        if event.row_key is None or event.row_key.value is None or not isinstance(event.data_table, JobTable):
            return
        job_id = int(event.row_key.value)
        try:
            match event.data_table.id:
                case "review-table":
                    self.show_review_detail(job_id)
                case "jobs-table":
                    self.show_jobs_detail(job_id)
                case "tracker-table":
                    self.show_tracker_detail(job_id)
        except NoMatches:  # event arrived while the screen was shutting down
            pass

    @on(TabbedContent.TabActivated, "#main-tabs", pane="#models")
    def _models_opened(self) -> None:
        self.refresh_models()
        if not self._models:
            self.action_check_models()

    @on(TabbedContent.TabActivated)
    def _tab_activated(self, event: TabbedContent.TabActivated) -> None:
        if event.tabbed_content.id != "main-tabs":
            return
        self.refresh_bindings()
        table = self.table()
        if table:
            table.focus()

    @on(Select.Changed, "#f-status, #f-region, #f-role")
    def _filter_select(self, event: Select.Changed) -> None:
        self._refresh_jobs_only()

    @on(Input.Changed)
    def _filter_input(self, event: Input.Changed) -> None:
        if event.input.id in ("f-min", "f-search"):
            self._refresh_jobs_only()

    def _refresh_jobs_only(self) -> None:
        with self.db() as db:
            self._refresh_jobs(db)

    @on(Button.Pressed)
    def _button(self, event: Button.Pressed) -> None:
        {"btn-fetch": self.action_fetch, "btn-score": self.action_score_batch,
         "btn-tailor": self.action_tailor_top, "btn-refresh": self.action_refresh}.get(event.button.id or "",
                                                                                        lambda: None)()

    # -- navigation actions --

    def action_show_tab(self, tab: str) -> None:
        if isinstance(self.screen, ModalScreen):
            return
        self.query_one("#main-tabs", TabbedContent).active = tab
        if tab == "models":
            self.query_one("#models-table").focus()

    def action_cursor(self, where: str) -> None:
        table = self.table()
        if not table or not table.row_count:
            return
        match where:
            case "down":
                table.action_cursor_down()
            case "up":
                table.action_cursor_up()
            case "top":
                table.move_cursor(row=0)
            case "bottom":
                table.move_cursor(row=table.row_count - 1)

    def action_sub_tab(self, step: int) -> None:
        sub = self.query_one("#rv-sub", TabbedContent)
        i = SUB_TABS.index(sub.active) if sub.active in SUB_TABS else 0
        sub.active = SUB_TABS[(i + step) % len(SUB_TABS)]

    def action_search(self) -> None:
        self.query_one("#f-search", Input).focus()

    def action_focus_table(self) -> None:
        table = self.table()
        if table:
            table.focus()

    def action_refresh(self) -> None:
        self._fact_cache.clear()
        self.refresh_all()

    def action_toggle_scored(self) -> None:
        self.include_scored = not self.include_scored
        self.notify("Showing drafted + scored jobs" if self.include_scored else "Showing drafted jobs only")
        self.refresh_all()

    def action_toggle_log(self) -> None:
        log = self.query_one("#log")
        log.display = not log.display

    def action_help(self) -> None:
        self.push_screen(HelpModal())

    # -- status changes --

    def confirm(self, message: str, then: Callable[[], None]) -> None:
        self.push_screen(ConfirmModal(message), lambda ok: then() if ok else None)

    def set_status(self, job_id: int, status: str, *, force: bool = False) -> bool:
        with self.db() as db:
            try:
                row = get_job(db, job_id)
            except SystemExit:
                self.notify(f"No job #{job_id}", severity="error")
                return False
            if status == "approved" and not force:
                issues = self.issues_for(row)
                if issues:
                    self.notify(f"#{job_id} has {len(issues)} fact-check issue(s). Fix them with `t`, "
                                "or press ctrl+a to force.", severity="warning", title="Approve blocked")
                    return False
            self._undo.append((job_id, row["status"], row["applied_at"]))
            fields = {"applied_at": row["applied_at"] or now()} if status == "applied" else {}
            update_job(db, job_id, status=status, **fields)
        self.refresh_all()
        return True

    def action_approve(self) -> None:
        row = self.current_row()
        if row is None:
            return
        if row["status"] != "drafted":
            self.notify("Only drafted jobs can be approved. Press `t` to tailor first.", severity="warning")
            return
        self.set_status(row["id"], "approved")

    def action_force_approve(self) -> None:
        row = self.current_row()
        if row is None:
            return
        if row["status"] not in ("drafted", "scored", "matched", "approved"):
            self.notify(f"Cannot approve a job with status {row['status']}.", severity="warning")
            return
        n = len(self.issues_for(row))
        msg = f"Approve #{row['id']} despite {n} fact-check issue(s)?" if n else f"Approve #{row['id']}?"
        self.confirm(msg, lambda: self.set_status(row["id"], "approved", force=True))

    def action_skip(self) -> None:
        row = self.current_row()
        if row is None:
            return
        self.confirm(f"Skip #{row['id']} {row['title']} @ {row['company']}?",
                     lambda: self.set_status(row["id"], "skipped"))

    def action_set_status(self) -> None:
        row = self.current_row()
        if row is None:
            return
        choices = STATUSES if self.tab() == "jobs" else ["approved", "applied", "interview", "offer",
                                                         "rejected", "skipped"]
        job_id = row["id"]
        self.push_screen(StatusModal(row["status"], choices),
                         lambda s: self.set_status(job_id, s) if s and s != row["status"] else None)

    def action_undo(self) -> None:
        if not self._undo:
            self.notify("Nothing to undo.")
            return
        job_id, status, applied_at = self._undo.pop()
        with self.db() as db:
            update_job(db, job_id, status=status, applied_at=applied_at)
        self.notify(f"#{job_id} back to {status}")
        self.refresh_all()

    def action_edit_notes(self) -> None:
        row = self.current_row()
        if row is None:
            return
        job_id = row["id"]

        def save(text: str | None) -> None:
            if text is None:
                return
            with self.db() as db:
                update_job(db, job_id, notes=text.strip() or None)
            self.refresh_all()

        self.push_screen(NotesModal(row["notes"] or ""), save)

    # -- open things --

    def open_external(self, target: str) -> None:
        try:
            subprocess.Popen(["xdg-open", target], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             start_new_session=True)
        except OSError as e:
            self.notify(f"xdg-open failed: {e}", severity="error")

    def open_url(self, url: str) -> None:
        """Open a link from a posting or draft. Refuses file:, custom schemes and local paths."""
        if is_web_url(url):
            self.open_external(url)
        else:
            self.notify("Not a web link. Refused to open it.", severity="warning")

    def action_open_dir(self) -> None:
        row = self.current_row()
        if row is None:
            return
        if not row["app_dir"]:
            self.notify("No documents yet. Press `t` to tailor.", severity="warning")
            return
        self.open_external(row["app_dir"])

    def action_open_url(self) -> None:
        row = self.current_row()
        if row is not None and (row["apply_url"] or row["url"]):
            self.open_url(row["url"] or row["apply_url"])

    def action_open_link(self, target: str) -> None:
        row = self.current_row()
        if row is not None and target and target == row["app_dir"]:  # the folder link in the tracker
            self.open_external(target)
        elif target:
            self.open_url(target)

    @on(Markdown.LinkClicked)
    def _markdown_link_clicked(self, event: Markdown.LinkClicked) -> None:
        if event.href:
            self.open_url(event.href)

    # -- assisted apply (suspends the TUI) --

    def action_apply(self) -> None:
        row = self.current_row()
        if row is None:
            return
        if row["status"] != "approved":
            self.notify("Only approved jobs can be applied to. Approve it first.", severity="warning")
            return
        if not row["app_dir"]:
            self.notify("No drafted documents. Press `t` to tailor.", severity="warning")
            return
        job_id = row["id"]
        self.confirm(f"Open Chromium for #{job_id} {row['title']} @ {row['company']}?",
                     lambda: self.run_apply(job_id))

    def run_browser(self, url: str, profile: dict, cv: Path, letter: Path) -> str:
        """Run Playwright in a child process: its sync API cannot run inside Textual's asyncio loop."""
        err: BaseException | None = None
        result = "later"
        with tempfile.TemporaryDirectory(prefix="intern-apply-") as tmp:
            payload, result_path = Path(tmp) / "payload.json", Path(tmp) / "result.txt"
            payload.write_text(json.dumps({"url": url, "profile": profile, "cv": str(cv),
                                           "cover_letter": str(letter), "result_path": str(result_path)}))
            with self.suspend():
                try:
                    proc = subprocess.run([sys.executable, "-m", "intern.submit", str(payload)])
                    if proc.returncode != 0:
                        raise RuntimeError(f"Browser helper exited with code {proc.returncode}")
                    if result_path.exists():
                        result = result_path.read_text().strip() or "later"
                except KeyboardInterrupt:
                    result = "later"
                except BaseException as exc:  # re-raised after suspend() has resumed the TUI
                    err = exc
        if err is not None:
            raise err
        return result

    def run_apply(self, job_id: int) -> None:
        row = self._row_by_id(job_id)
        if row is None:
            return
        d = Path(row["app_dir"])
        cv = find_upload(d, "cv")
        try:
            profile = load_profile()
            result = self.run_browser(row["apply_url"] or row["url"], profile, cv, d / "cover_letter.md")
        except (SystemExit, Exception) as e:
            self.notify(f"Apply failed: {getattr(e, 'code', None) or e}", severity="error", markup=False)
            return
        if result == "applied":
            self.set_status(job_id, "applied")
            self.notify(f"#{job_id} marked applied")
        elif result == "skipped":
            self.set_status(job_id, "skipped")
        else:
            self.notify(f"#{job_id} left approved")
            self.refresh_all()

    # -- background pipeline work --

    def append_log(self, msg: str) -> None:
        self.query_one("#log", RichLog).write(Text(msg))

    def start_task(self, label: str, fn: Callable) -> bool:
        """Run fn(db, log) in a worker thread. Only one pipeline task at a time."""
        if self._busy:
            self.notify(f"Busy: {self._busy}. Wait for it to finish.", severity="warning")
            return False
        self._busy = label
        self.query_one("#log").display = True
        self.append_log(f"> {label}")
        self.refresh_all()
        self._task_worker(label, fn)
        return True

    @work(thread=True, group="pipeline")
    def _task_worker(self, label: str, fn: Callable) -> None:
        def log(msg) -> None:
            self.call_from_thread(self.append_log, str(msg))

        error = None
        try:
            db = connect(self.db_path)
            try:
                result = fn(db, log)
            finally:
                db.close()
            log(f"done: {label}" + (f" ({result})" if result is not None else ""))
        except (SystemExit, Exception) as e:  # missing keys, network errors: show, never crash the TUI
            error = str(getattr(e, "code", None) or e) or e.__class__.__name__
            log(f"FAILED: {label}: {error}")
        self.call_from_thread(self._task_done, label, error)

    def _task_done(self, label: str, error: str | None) -> None:
        self._busy = None
        self._fact_cache.clear()
        if error:
            self.notify(f"{label} failed: {error}", severity="error", timeout=10, markup=False)
        else:
            self.notify(f"{label} finished")
        self.refresh_all()

    def action_fetch(self) -> None:
        self.start_task("fetch all sources", lambda db, log: pipeline.fetch(db, log=log))

    def action_score_batch(self) -> None:
        self.confirm(f"Score the next {BULK_SCORE} matched jobs? This uses LLM quota.",
                     lambda: self.start_task(f"score {BULK_SCORE} jobs",
                                             lambda db, log: pipeline.score(db, limit=BULK_SCORE, log=log)))

    def action_tailor_top(self) -> None:
        self.confirm(f"Tailor the top {BULK_TAILOR} scored jobs? This uses LLM quota.",
                     lambda: self.start_task(f"tailor top {BULK_TAILOR}",
                                             lambda db, log: pipeline.tailor_top(db, BULK_TAILOR, log=log)))

    def action_score_one(self) -> None:
        row = self.current_row()
        if row is None:
            return
        if row["status"] not in ("matched", "scored"):
            self.notify("Only matched or scored jobs can be scored.", severity="warning")
            return
        job_id = row["id"]
        self.start_task(f"score #{job_id}",
                        lambda db, log: pipeline.score(db, job_ids=[job_id], log=log))

    def action_tailor(self) -> None:
        row = self.current_row()
        if row is None:
            return
        if row["status"] not in ("scored", "drafted"):
            self.notify("Score the job first (`s` in Jobs).", severity="warning")
            return
        job_id = row["id"]
        found = pipeline.screen_result(row)
        if found.get("verdict") == "blocked":
            self.confirm(f"Not eligible: {found['reason']}\nThe posting says: \"{found['quote']}\"\nDraft it anyway?",
                         lambda: self.start_task(f"tailor #{job_id}",
                                                 lambda db, log: pipeline.tailor(db, job_id, log=log, force=True)))
            return
        self.start_task(f"tailor #{job_id}", lambda db, log: pipeline.tailor(db, job_id, log=log))


def main() -> None:
    InternDash().run()


if __name__ == "__main__":
    main()

"""Headless Pilot tests for intern-dash. No network, no LLM, no browser."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from textual.widgets import DataTable, Input, Select, TabbedContent

from intern import dash, dash_data, pipeline
from intern.core import connect, get_job
from intern.dash import ConfirmModal, InternDash, JobTable, NotesModal, StatusModal

OK_DOC = "No unsupported claims found.\n"
BAD_DOC = "# Check these claims before sending\n\n- Claimed 5 years experience\n- Led a team of 9\n"


def add(db, tmp_path: Path, jid: int, *, status="matched", score=None, title="Dev Intern", company="Acme",
        source="remotive", regions=("remote-global",), roles=("swe",), fact: str | None = None,
        applied_days_ago: int | None = None, description="Build things", notes=None):
    app_dir = None
    if fact is not None:
        d = tmp_path / f"app{jid}"
        d.mkdir()
        (d / "fact_check.md").write_text(fact)
        (d / "cv.md").write_text(f"# CV {jid}")
        (d / "cover_letter.md").write_text("Dear team")
        (d / "form_answers.md").write_text("**Q**\nA")
        app_dir = str(d)
    applied_at = None
    if applied_days_ago is not None:
        applied_at = (datetime.now(timezone.utc) - timedelta(days=applied_days_ago)).isoformat(timespec="seconds")
    db.execute(
        """INSERT INTO jobs (id, key, source, title, company, location, url, description, roles, regions, status,
           score, score_json, app_dir, notes, applied_at, created_at, updated_at)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?, 'x', 'x')""",
        (jid, f"k{jid}", source, title, company, "Remote", f"https://x.test/{jid}", description,
         json.dumps(list(roles)), json.dumps(list(regions)), status, score,
         json.dumps({"summary": "Good fit", "eligible": True, "eligibility_notes": "",
                     "matched_skills": ["python"], "gaps": ["rust"], "red_flags": []}) if score else None,
         app_dir, notes, applied_at))
    db.commit()


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "test.db"


@pytest.fixture
def populated(tmp_path, db_path):
    db = connect(db_path)
    add(db, tmp_path, 1, status="drafted", score=90, title="Clean Draft", fact=OK_DOC)
    add(db, tmp_path, 2, status="drafted", score=80, title="Flagged Draft", fact=BAD_DOC)
    add(db, tmp_path, 3, status="drafted", score=70, title="Third Draft", fact=OK_DOC)
    add(db, tmp_path, 4, status="matched", title="Unscored [bracket] job", source="jooble", regions=("id",), roles=("gamedev",))
    add(db, tmp_path, 5, status="scored", score=75, title="Scored Not Tailored")
    add(db, tmp_path, 6, status="approved", score=85, title="Approved Job", fact=OK_DOC)
    add(db, tmp_path, 7, status="applied", score=88, title="Old Application", applied_days_ago=30)
    add(db, tmp_path, 8, status="applied", score=60, title="Fresh Application", applied_days_ago=1)
    add(db, tmp_path, 9, status="dropped", title="Dropped Job")
    db.close()
    return db_path


def status_of(db_path, jid):
    db = connect(db_path)
    try:
        return get_job(db, jid)["status"]
    finally:
        db.close()


def ids_in(table: JobTable) -> list[int]:
    return [int(r.key.value) for r in table.ordered_rows]


# ---- startup & navigation ---------------------------------------------------------

async def test_starts_on_empty_db(db_path, monkeypatch):
    monkeypatch.setattr(dash.models, "available", lambda b: ([], False))
    app = InternDash(db_path=db_path)
    async with app.run_test() as pilot:
        await pilot.pause()
        for key, tab in dash.TAB_IDS.items():
            await pilot.press(key)
            assert app.query_one("#main-tabs", TabbedContent).active == tab
        assert app.query_one("#review-table", JobTable).row_count == 0
        await pilot.press("j", "k", "a")  # no rows: must not crash


async def test_starts_on_populated_db_and_shows_counts(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.pause()
        assert "drafted 3" in app.sub_title and "approved 1" in app.sub_title
        assert str(app.query_one("#kpi-drafted").render()).startswith("3")
        follow = app.query_one("#follow-ups", DataTable)
        assert follow.row_count == 1  # only the 30-day-old application
        assert app.query_one("#by-source", DataTable).row_count == 2


async def test_tab_navigation_and_review_order(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2")
        table = app.query_one("#review-table", JobTable)
        assert ids_in(table) == [1, 2, 3]  # score DESC, drafted only
        assert table.selected_id() == 1
        await pilot.press("j")
        assert table.selected_id() == 2
        await pilot.press("G")
        assert table.selected_id() == 3
        await pilot.press("g")
        assert table.selected_id() == 1
        await pilot.press("v")  # include scored >= 65
        assert 5 in ids_in(table)


async def test_review_detail_subtabs(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2")
        sub = app.query_one("#rv-sub", TabbedContent)
        assert sub.active == "rv-summary"
        await pilot.press("right_square_bracket")
        assert sub.active == "rv-cv"
        await pilot.press("left_square_bracket", "left_square_bracket")
        assert sub.active == "rv-desc"  # wraps around
        desc = str(app.query_one("#rv-desc-body").render())
        assert "Build things" in desc


# ---- review actions ------------------------------------------------------------------

async def test_approve_updates_db_and_advances(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2", "a")
        await pilot.pause()
        assert status_of(populated, 1) == "approved"
        table = app.query_one("#review-table", JobTable)
        assert ids_in(table) == [2, 3]
        assert table.selected_id() == 2  # cursor advanced to the next row


async def test_fact_issues_block_approve_and_force_approve(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2", "j")  # job 2 has issues
        assert app.query_one("#rv-banner").display is True
        await pilot.press("a")
        await pilot.pause()
        assert status_of(populated, 2) == "drafted"  # blocked
        await pilot.press("ctrl+a")
        assert isinstance(app.screen, ConfirmModal)
        await pilot.press("n")
        await pilot.pause()
        assert status_of(populated, 2) == "drafted"
        await pilot.press("ctrl+a", "y")
        await pilot.pause()
        assert status_of(populated, 2) == "approved"


async def test_skip_needs_confirm_and_undo_restores(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2", "x")
        assert isinstance(app.screen, ConfirmModal)
        assert status_of(populated, 1) == "drafted"  # nothing happens before the answer
        await pilot.press("y")
        await pilot.pause()
        assert status_of(populated, 1) == "skipped"
        await pilot.press("U")
        await pilot.pause()
        assert status_of(populated, 1) == "drafted"


async def test_single_letter_keys_ignored_while_typing_in_search(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("3", "slash")
        assert isinstance(app.focused, Input)
        await pilot.press("a", "x", "j", "1")
        await pilot.pause()
        assert app.query_one("#f-search", Input).value == "axj1"
        assert app.query_one("#main-tabs", TabbedContent).active == "jobs"
        assert all(status_of(populated, i) == s for i, s in [(1, "drafted"), (2, "drafted")])
        await pilot.press("escape")
        assert isinstance(app.focused, JobTable)


# ---- jobs browser -------------------------------------------------------------------

async def test_jobs_filters(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("3")
        table = app.query_one("#jobs-table", JobTable)
        await pilot.pause()
        assert set(ids_in(table)) == {1, 2, 3, 4, 5, 6}  # actionable
        assert ids_in(table)[0] == 1  # highest score first

        app.query_one("#f-status", Select).value = "all"
        await pilot.pause()
        assert len(ids_in(table)) == 9

        app.query_one("#f-status", Select).value = "actionable"
        app.query_one("#f-role", Select).value = "gamedev"
        await pilot.pause()
        assert ids_in(table) == [4]

        app.query_one("#f-role", Select).value = "all"
        app.query_one("#f-region", Select).value = "id"
        await pilot.pause()
        assert ids_in(table) == [4]

        app.query_one("#f-region", Select).value = "all"
        app.query_one("#f-min", Input).value = "80"
        await pilot.pause()
        assert set(ids_in(table)) == {1, 2, 6}

        app.query_one("#f-min", Input).value = "0"
        app.query_one("#f-search", Input).value = "FLAGGED"  # case-insensitive
        await pilot.pause()
        assert ids_in(table) == [2]
        app.query_one("#f-search", Input).value = "[bracket]"  # brackets render literally, not as markup
        await pilot.pause()
        assert ids_in(table) == [4]


async def test_status_and_notes_modals_persist(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("3")
        await pilot.press("m")
        assert isinstance(app.screen, StatusModal)
        for _ in range(dash.STATUSES.index("interview") - dash.STATUSES.index("drafted")):
            await pilot.press("down")
        await pilot.press("enter")
        await pilot.pause()
        assert status_of(populated, 1) == "interview"

        # job 1 left the 'actionable' filter, so the cursor moved to another row
        target = app.query_one("#jobs-table", JobTable).selected_id()
        assert target != 1
        await pilot.press("n")
        assert isinstance(app.screen, NotesModal)
        await pilot.press(*"call", "space", *"Monday")
        await pilot.press("ctrl+s")
        await pilot.pause()
        db = connect(populated)
        assert get_job(db, target)["notes"] == "call Monday"
        db.close()

        await pilot.press("n", "x", "escape")  # cancel keeps the old note
        await pilot.pause()
        db = connect(populated)
        assert get_job(db, target)["notes"] == "call Monday"
        db.close()


async def test_status_modal_cannot_bypass_fact_check_block(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("3")
        assert app.set_status(2, "approved") is False  # job 2 is flagged
        assert status_of(populated, 2) == "drafted"


# ---- tracker & apply ------------------------------------------------------------------

async def test_tracker_rows_and_overdue(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("4")
        table = app.query_one("#tracker-table", JobTable)
        assert ids_in(table) == [6, 8, 7]  # approved first, then newest application first
        assert "Old Application" in str(table.get_row("7")[3])
        table.move_cursor(row=2)
        await pilot.pause()
        assert "Old Application" in str(app.query_one("#tracker-detail").render())


@pytest.mark.parametrize("result,expected", [("applied", "applied"), ("skipped", "skipped"), ("later", "approved")])
async def test_apply_updates_status(populated, monkeypatch, result, expected):
    calls = []

    class Fake(InternDash):
        def run_browser(self, url, profile, cv, letter):
            calls.append((url, cv.name, letter.name))
            return result

    monkeypatch.setattr(dash, "load_profile", lambda: {"name": "Alex"})
    app = Fake(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("4")
        assert app.query_one("#tracker-table", JobTable).selected_id() == 6
        await pilot.press("A")
        assert isinstance(app.screen, ConfirmModal) and not calls
        await pilot.press("y")
        await pilot.pause()
        assert calls == [("https://x.test/6", "cv.html", "cover_letter.md")]
        assert status_of(populated, 6) == expected
    db = connect(populated)
    assert (get_job(db, 6)["applied_at"] is not None) == (expected == "applied")
    db.close()


async def test_apply_refuses_unapproved(populated):
    class Fake(InternDash):
        def run_browser(self, *a):
            raise AssertionError("must not open a browser")

    app = Fake(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2", "A")
        assert not isinstance(app.screen, ConfirmModal)


# ---- background workers --------------------------------------------------------------------

async def test_worker_systemexit_does_not_crash(populated, monkeypatch):
    def boom(db, only=None, log=print):
        raise SystemExit("JOOBLE_API_KEY missing")

    monkeypatch.setattr(pipeline, "fetch", boom)
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("F")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app._busy is None
        log_lines = [str(line.text) for line in app.query_one("#log").lines]
        assert any("JOOBLE_API_KEY missing" in ln for ln in log_lines)
        await pilot.press("2")  # still responsive
        assert app.query_one("#main-tabs", TabbedContent).active == "review"


async def test_worker_generic_exception_does_not_crash(populated, monkeypatch):
    monkeypatch.setattr(pipeline, "tailor", lambda db, job_id, model=None, log=print: 1 / 0)
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2", "t")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert app._busy is None
        assert app.is_running


async def test_bulk_actions_confirm_then_run_and_log(populated, monkeypatch):
    seen = {}

    def fake_score(db, limit=None, log=print, job_ids=None, **kw):
        seen["limit"] = limit
        log("  #4 scored")
        db.execute("UPDATE jobs SET status='scored', score=66 WHERE id=4")
        db.commit()
        return 1

    monkeypatch.setattr(pipeline, "score", fake_score)
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("S")
        assert isinstance(app.screen, ConfirmModal)
        await pilot.press("n")
        assert not seen
        await pilot.press("S", "y")
        await app.workers.wait_for_complete()
        await pilot.pause()
        assert seen["limit"] == 24
        assert status_of(populated, 4) == "scored"
        assert app.query_one("#log").display is True  # drawer opened automatically


async def test_second_task_refused_while_busy(populated, monkeypatch):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        app._busy = "something"
        started = []
        monkeypatch.setattr(app, "_task_worker", lambda *a: started.append(a))
        assert app.start_task("another", lambda db, log: None) is False
        assert not started


async def test_tailor_and_score_one_use_selected_job(populated, monkeypatch):
    calls = []
    monkeypatch.setattr(pipeline, "tailor", lambda db, job_id, model=None, log=print: calls.append(("tailor", job_id)))
    monkeypatch.setattr(pipeline, "score", lambda db, job_ids=None, log=print, **kw: calls.append(("score", job_ids)) or 1)
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2", "t")
        await app.workers.wait_for_complete()
        await pilot.pause()
        await pilot.press("3")
        table = app.query_one("#jobs-table", JobTable)
        table.move_cursor(row=ids_in(table).index(4))
        await pilot.pause()
        await pilot.press("s")
        await app.workers.wait_for_complete()
        assert calls == [("tailor", 1), ("score", [4])]


async def test_open_actions_use_xdg_open(populated):
    opened = []

    class Fake(InternDash):
        def open_external(self, target):
            opened.append(target)

    app = Fake(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2", "u", "o")
        assert opened[0] == "https://x.test/1"
        assert opened[1].endswith("app1")


async def test_help_modal_opens_and_closes(populated):
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("question_mark")
        assert isinstance(app.screen, dash.HelpModal)
        await pilot.press("a")  # app keys are inert inside a modal
        assert status_of(populated, 1) == "drafted"
        await pilot.press("escape")
        assert not isinstance(app.screen, dash.HelpModal)


# ---- data layer --------------------------------------------------------------------------------

def test_fact_issues_parsing(tmp_path):
    assert pipeline.fact_issues(None) == []
    assert pipeline.fact_issues(tmp_path) == []  # no file
    (tmp_path / "fact_check.md").write_text(OK_DOC)
    assert pipeline.fact_issues(tmp_path) == []
    (tmp_path / "fact_check.md").write_text(BAD_DOC)
    assert pipeline.fact_issues(tmp_path) == ["Claimed 5 years experience", "Led a team of 9"]


def test_browse_search_escapes_like_wildcards(tmp_path, db_path):
    db = connect(db_path)
    add(db, tmp_path, 1, status="matched", title="100% remote intern")
    add(db, tmp_path, 2, status="matched", title="Plain intern")
    from intern.core import load_config
    rows = dash_data.browse_rows(db, load_config(), search="100%")
    assert [r["id"] for r in rows] == [1]
    rows = dash_data.browse_rows(db, load_config(), search="_")
    assert rows == []
    db.close()


def test_connect_uses_wal_and_timeout(db_path):
    db = connect(db_path)
    assert db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    db.close()


def test_score_with_job_ids_scores_only_those(tmp_path, db_path, monkeypatch):
    from intern import llm
    db = connect(db_path)
    add(db, tmp_path, 1, status="matched")
    add(db, tmp_path, 2, status="matched")
    monkeypatch.setattr(pipeline, "load_profile", lambda: {})
    monkeypatch.setattr(llm, "score", lambda job, profile, model=None: llm.Score(
        score=70, eligible=True, eligibility_notes="", remote_open_to_candidate=True,
        matched_skills=[], gaps=[], red_flags=[], summary="ok"))
    assert pipeline.score(db, job_ids=[2], log=lambda *_: None) == 1
    assert get_job(db, 1)["status"] == "matched"
    assert get_job(db, 2)["status"] == "scored"
    db.close()


# ---- run_browser: child process + clean suspend --------------------------------------------

def _suspend_probe(app, events):
    from contextlib import contextmanager

    @contextmanager
    def fake():
        events.append("suspend")
        try:
            yield
        finally:
            events.append("resume")
    app.suspend = fake


@pytest.mark.parametrize("result", ["applied", "skipped", "later"])
async def test_run_browser_invokes_subprocess_and_reads_result(populated, monkeypatch, result):
    import json as _json, sys
    seen, events = {}, []

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        payload = _json.loads(Path(cmd[-1]).read_text())
        seen["payload"] = payload
        Path(payload["result_path"]).write_text(result)
        return type("P", (), {"returncode": 0})()

    monkeypatch.setattr(dash.subprocess, "run", fake_run)
    app = InternDash(db_path=populated)
    async with app.run_test():
        _suspend_probe(app, events)
        out = app.run_browser("https://x.test/1", {"name": "A"}, Path("cv.pdf"), Path("l.md"))
    assert out == result and events == ["suspend", "resume"]
    assert seen["cmd"][:3] == [sys.executable, "-m", "intern.submit"]
    assert seen["payload"]["url"] == "https://x.test/1"


async def test_run_browser_exits_suspend_cleanly_on_error(populated, monkeypatch):
    events = []
    monkeypatch.setattr(dash.subprocess, "run", lambda cmd, **kw: type("P", (), {"returncode": 3})())
    app = InternDash(db_path=populated)
    async with app.run_test():
        _suspend_probe(app, events)
        with pytest.raises(RuntimeError, match="code 3"):
            app.run_browser("u", {}, Path("cv.pdf"), Path("l.md"))
        assert events == ["suspend", "resume"]


async def test_models_tab_changes_a_step(populated, tmp_path, monkeypatch):
    from intern import models
    (tmp_path / "models.example.yaml").write_text((Path(__file__).parents[1] / "models.example.yaml").read_text())
    monkeypatch.setattr(models, "ROOT", tmp_path)
    for key in ("LLM_BACKEND", "AGY_SCORE_MODEL", "AGY_TAILOR_MODEL", "AGY_CHECK_MODEL", "CLAUDE_JUDGE_MODEL"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(models, "available", lambda b: (["new-a", "new-b"], True) if b == "agy" else ([], False))
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("5")
        await app.workers.wait_for_complete()
        await pilot.pause()
        table = app.query_one("#models-table", DataTable)
        assert table.row_count == len(models.STEPS)
        assert str(table.get_row_at(0)[3]) == "NOT AVAILABLE"

        await pilot.press("enter")
        assert isinstance(app.screen, dash.ModelModal)
        app.load_models()  # a check that ends while the dialog is open must not crash
        await app.workers.wait_for_complete()
        await pilot.press("down", "down", "enter")  # (default) -> new-a -> new-b
        assert models.resolve("score") == ("agy", "new-b")
        await pilot.pause()
        assert str(table.get_row_at(0)[3]) == "ok"

        await pilot.press("down", "down", "enter")  # tailor: type a name that is not in the list
        app.screen.query_one("#mm-model", Input).value = "typed"
        await pilot.press("ctrl+s")
        assert models.resolve("tailor") == ("agy", "typed")


async def test_tailor_blocked_job_asks_first(populated, monkeypatch):
    db = connect(populated)
    db.execute("UPDATE jobs SET score_json=? WHERE id=1", (json.dumps(
        {"screen": {"verdict": "blocked", "quote": "PhD only [@click=app.quit]x[/] [/b]", "reason": "Needs a PhD", "old_score": 90}}),))
    db.commit()
    db.close()
    calls = []
    monkeypatch.setattr(pipeline, "tailor", lambda db, job_id, log=print, force=False: calls.append((job_id, force)))
    app = InternDash(db_path=populated)
    async with app.run_test() as pilot:
        await pilot.press("2", "t")
        assert isinstance(app.screen, ConfirmModal) and "PhD only" in app.screen.message
        assert "[@click=app.quit]" in str(app.screen.query_one(".dialog-text").render())  # shown as plain text
        await pilot.press("y")
        await app.workers.wait_for_complete()
        assert calls == [(1, True)]

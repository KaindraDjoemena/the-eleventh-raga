"""Which LLM backend and model each step uses. Vendors rename models, so no model name is in the code.

Order of precedence: models.yaml (yours) > old LLM_BACKEND / *_MODEL settings in .env > models.example.yaml.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile

import yaml

from .core import ROOT, SECRET_KEYS, env

STEPS = {
    "score": "Score postings",
    "screen": "Check eligibility before a draft",
    "tailor": "Write CV and cover letter",
    "check": "Fact-check drafts",
    "extract": "Read job-alert emails",
    "optimize": "Improve the scoring prompt (bench)",
    "judge": "Compare drafts (bench)",
}
TYPES = ("agy", "claude", "gemini", "command")
HEADER = ("# Your LLM settings. Git ignores this file.\n"
          "# The dashboard (tab 5) and `intern models set` rewrite it, so comments here are lost.\n"
          "# See models.example.yaml for all options.\n")


def user_path():
    return ROOT / "models.yaml"


def _read(path) -> dict:
    if not path.exists():
        return {}
    try:
        data = yaml.safe_load(path.read_text()) or {}
    except yaml.YAMLError as e:
        raise SystemExit(f"{path.name} is not valid YAML: {e}")
    if not isinstance(data, dict):
        raise SystemExit(f"{path.name} must contain settings such as `steps:`.")
    return data


def _apply_old_env(cfg: dict) -> None:
    """Settings from .env files made before models.yaml existed."""
    if v := env("GEMINI_MODEL"):
        cfg["backends"]["gemini"]["default_model"] = v
    if v := env("CLAUDE_JUDGE_MODEL"):
        cfg["backends"]["claude"]["default_model"] = v
    backend = env("LLM_BACKEND").lower()
    if backend and backend != "agy":
        for step in ("score", "screen", "tailor", "check", "extract"):
            cfg["steps"][step] = {"backend": backend, "model": ""}
        return
    for step, key in (("score", "AGY_SCORE_MODEL"), ("tailor", "AGY_TAILOR_MODEL"), ("check", "AGY_CHECK_MODEL"),
                      ("screen", "AGY_CHECK_MODEL")):
        if v := env(key):
            cfg["steps"][step] = {"backend": "agy", "model": v}


def load() -> dict:
    """Effective settings: {'steps': ..., 'backends': ..., 'benchmark': ...}."""
    cfg = _read(ROOT / "models.example.yaml")
    if not cfg:
        raise SystemExit("models.example.yaml not found. Restore it with `git checkout models.example.yaml`.")
    _apply_old_env(cfg)
    user = _read(user_path())
    for name, b in (user.get("backends") or {}).items():
        cfg["backends"][name] = {**cfg["backends"].get(name, {}), **(b or {})}
    steps = dict(user.get("steps") or {})
    if "check" in steps and "screen" not in steps:  # files made before the screen step existed
        steps["screen"] = steps["check"]
    for step, s in steps.items():
        if step not in STEPS:
            raise SystemExit(f"models.yaml: unknown step {step!r}. Use one of: {', '.join(STEPS)}.")
        s = s or {}
        old = cfg["steps"][step]
        new_backend = s.get("backend") or old["backend"]
        # A new backend cannot use the old backend's model name.
        keep = old["model"] if new_backend == old["backend"] else ""
        cfg["steps"][step] = {"backend": new_backend, "model": s.get("model", keep) or ""}
    cfg["benchmark"] = {**cfg.get("benchmark", {}), **(user.get("benchmark") or {})}
    return cfg


def backend_config(name: str, cfg: dict | None = None) -> dict:
    backends = (cfg or load())["backends"]
    if name not in backends:
        raise SystemExit(f"Unknown LLM backend {name!r}. Use one of: {', '.join(backends)}. "
                         "Add new ones under `backends:` in models.yaml.")
    b = backends[name]
    if b.get("type") not in TYPES:
        raise SystemExit(f"Backend {name!r} in models.yaml needs a type: {', '.join(TYPES)}.")
    return b


def resolve(step: str, backend: str | None = None, model: str | None = None) -> tuple[str, str]:
    """(backend, model) for a step. Arguments win over the settings."""
    cfg = load()
    s = cfg["steps"][step]
    name = backend or s["backend"]
    default = backend_config(name, cfg).get("default_model") or ""
    return name, model or (s["model"] if name == s["backend"] else "") or default


def parse_spec(spec: str, step: str) -> tuple[str, str]:
    """'backend:model' or just 'model' (then the step's backend). Model names may contain ':'."""
    head, sep, tail = spec.partition(":")
    if sep and head in load()["backends"]:
        return head, tail
    return resolve(step)[0], spec


def set_step(step: str, backend: str, model: str = "") -> None:
    if step not in STEPS:
        raise SystemExit(f"Unknown step {step!r}. Use one of: {', '.join(STEPS)}.")
    backend_config(backend)
    user = _read(user_path())
    user["steps"] = {**(user.get("steps") or {}), step: {"backend": backend, "model": model}}
    tmp = user_path().with_suffix(".yaml.tmp")
    tmp.write_text(HEADER + yaml.safe_dump(user, sort_keys=False, allow_unicode=True))
    tmp.replace(user_path())


def _gemini_models() -> list[str]:
    key = env("GEMINI_API_KEY")
    if not key:
        return []
    from google import genai
    return [m.name.removeprefix("models/") for m in genai.Client(api_key=key).models.list()
            if m.name and "generateContent" in (m.supported_actions or [])]


def parse_model_list(text: str) -> list[str]:
    """Model names from a list command: the first tab-separated field, or a line with one word."""
    names = []
    for line in text.splitlines():
        name = line.split("\t")[0].strip()
        if name and " " not in name and name not in names:
            names.append(name)
    return names


def available(backend: str) -> tuple[list[str], bool]:
    """(models, live). live=True means the vendor listed them now, so a missing name does not exist."""
    b = backend_config(backend)
    static = [str(m) for m in b.get("models") or []]
    try:
        if b["type"] == "gemini":
            names = _gemini_models()
        elif cmd := b.get("list_command"):
            if not shutil.which(cmd[0]):
                return static, False
            with tempfile.TemporaryDirectory(prefix="intern-models-") as cwd:
                p = subprocess.run(cmd, capture_output=True, text=True, timeout=40, stdin=subprocess.DEVNULL,
                                   cwd=cwd, env=child_env())
            names = parse_model_list(p.stdout) if p.returncode == 0 else []
        else:
            names = []
    except Exception:  # offline, signed out, or slow: fall back to the names in the settings
        names = []
    return (names, True) if names else (static, False)


def status(backend: str, model: str, listed: tuple[list[str], bool]) -> str:
    names, live = listed
    if not model:
        return "backend default"
    if model in names:
        return "ok" if live else "in settings"
    return "NOT AVAILABLE" if live else "not checked"


def child_env() -> dict:
    """Environment for LLM CLIs, without the job-source keys."""
    return {k: v for k, v in os.environ.items() if k not in SECRET_KEYS}

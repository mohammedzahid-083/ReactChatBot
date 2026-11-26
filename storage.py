"""Persistent JSON storage for multi-provider chat sessions and generated images."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BASE_DIR = Path(__file__).resolve().parent
SESSIONS_DIR = BASE_DIR / "sessions"
GALLERY_FILE = SESSIONS_DIR / "_gallery.json"


def _ensure_dir() -> Path:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    return SESSIONS_DIR


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _session_path(session_id: str) -> Path:
    safe_id = re.sub(r"[^a-zA-Z0-9_-]", "", session_id)
    return _ensure_dir() / f"{safe_id}.json"


def list_sessions() -> list[dict[str, Any]]:
    _ensure_dir()
    items: list[dict[str, Any]] = []
    for path in SESSIONS_DIR.glob("*.json"):
        if path.name.startswith("_"):
            continue
        try:
            items.append(json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, OSError):
            continue
    items.sort(key=lambda s: s.get("updated_at", ""), reverse=True)
    return items


def new_session(
    title: str = "New Chat",
    provider: str = "auto",
    model: str = "gemini-3.7-flash",
) -> dict[str, Any]:
    now = _now_iso()
    session: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "title": title,
        "provider": provider,
        "model": model,
        "created_at": now,
        "updated_at": now,
        "messages": [],
    }
    save_session(session)
    return session


def load_session(session_id: str) -> dict[str, Any] | None:
    path = _session_path(session_id)
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


def save_session(session: dict[str, Any]) -> None:
    session["updated_at"] = _now_iso()
    path = _session_path(session["id"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(session, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def delete_session(session_id: str) -> None:
    path = _session_path(session_id)
    if path.exists():
        path.unlink()


def list_gallery() -> list[dict[str, Any]]:
    _ensure_dir()
    if not GALLERY_FILE.exists():
        return []
    try:
        return json.loads(GALLERY_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def add_gallery_item(item: dict[str, Any]) -> list[dict[str, Any]]:
    gallery = list_gallery()
    gallery.insert(0, item)
    gallery = gallery[:36]
    _ensure_dir()
    GALLERY_FILE.write_text(json.dumps(gallery, indent=2, ensure_ascii=False), encoding="utf-8")
    return gallery

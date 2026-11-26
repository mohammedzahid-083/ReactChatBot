"""FastAPI backend serving the React SPA and unified multi-provider AI endpoints."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from providers import (
    DEFAULT_GEMINI_MODEL,
    IMAGE_STYLES,
    fetch_provider_models,
    generate_picture_or_avatar,
    get_keys,
    stream_unified_chat,
)
from storage import (
    add_gallery_item,
    delete_session,
    list_gallery,
    list_sessions,
    load_session,
    new_session,
    save_session,
)

BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

app = FastAPI(title="Multi-Provider React Chatbot API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

RUNTIME_KEYS: dict[str, str] = {}


class KeyUpdateRequest(BaseModel):
    gemini: str = ""
    openai: str = ""
    openrouter: str = ""
    huggingface: str = ""


class CreateSessionRequest(BaseModel):
    title: str = "New Chat"
    provider: str = "auto"
    model: str = DEFAULT_GEMINI_MODEL


class ChatRequest(BaseModel):
    session_id: str
    message: str = ""
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    provider: str = "auto"
    model: str = DEFAULT_GEMINI_MODEL
    system_instruction: str = "You are a helpful, clear, and concise AI assistant."
    temperature: float = 0.7
    auto_fallback: bool = True


class ImageRequest(BaseModel):
    prompt: str
    style: str = "Avatar (Minimal Flat)"
    engine: str = "auto"


@app.get("/api/health")
def health() -> dict[str, Any]:
    keys = get_keys(RUNTIME_KEYS)
    return {
        "ok": True,
        "providers": {
            "gemini": bool(keys["gemini"]),
            "openai": bool(keys["openai"]),
            "openrouter": bool(keys["openrouter"]),
            "huggingface": bool(keys["huggingface"]),
        },
        "masked_keys": {
            k: (f"{v[:7]}...{v[-4:]}" if len(v) > 12 else ("Set" if v else ""))
            for k, v in keys.items()
        },
        "image_styles": list(IMAGE_STYLES.keys()),
    }


@app.post("/api/keys")
def update_keys(req: KeyUpdateRequest) -> dict[str, Any]:
    if req.gemini.strip():
        RUNTIME_KEYS["gemini"] = req.gemini.strip()
    if req.openai.strip():
        RUNTIME_KEYS["openai"] = req.openai.strip()
    if req.openrouter.strip():
        RUNTIME_KEYS["openrouter"] = req.openrouter.strip()
    if req.huggingface.strip():
        RUNTIME_KEYS["huggingface"] = req.huggingface.strip()
    return health()


@app.get("/api/models")
def get_models() -> dict[str, Any]:
    keys = get_keys(RUNTIME_KEYS)
    return {"models": fetch_provider_models(keys)}


@app.get("/api/sessions")
def api_list_sessions() -> dict[str, Any]:
    sessions = list_sessions()
    if not sessions:
        sessions = [new_session()]
    return {"sessions": sessions}


@app.post("/api/sessions")
def api_create_session(req: CreateSessionRequest) -> dict[str, Any]:
    return {"session": new_session(title=req.title, provider=req.provider, model=req.model)}


@app.delete("/api/sessions/{session_id}")
def api_delete_session(session_id: str) -> dict[str, Any]:
    delete_session(session_id)
    return {"deleted": session_id}


@app.get("/api/gallery")
def api_gallery() -> dict[str, Any]:
    return {"items": list_gallery()}


@app.post("/api/generate-image")
def api_generate_image(req: ImageRequest) -> dict[str, Any]:
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="Prompt is required.")
    keys = get_keys(RUNTIME_KEYS)
    try:
        res = generate_picture_or_avatar(
            keys=keys,
            prompt=req.prompt,
            style=req.style,
            preferred_engine=req.engine,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    item = {
        "id": uuid.uuid4().hex[:10],
        "prompt": req.prompt.strip(),
        "style": req.style,
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        **res,
    }
    add_gallery_item(item)
    return {"image": item}


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest) -> StreamingResponse:
    session = load_session(req.session_id)
    if session is None:
        session = new_session(provider=req.provider, model=req.model)

    user_text = req.message.strip()
    user_msg = {
        "id": uuid.uuid4().hex[:10],
        "role": "user",
        "content": user_text,
        "attachments": req.attachments,
        "timestamp": datetime.now().strftime("%H:%M"),
    }
    session["messages"].append(user_msg)
    if len(session["messages"]) == 1 and session.get("title") == "New Chat":
        session["title"] = (user_text.splitlines()[0] if user_text else "Attachment Chat")[:40]
    session["provider"] = req.provider
    session["model"] = req.model
    save_session(session)

    keys = get_keys(RUNTIME_KEYS)

    # Detect explicit slash commands OR natural-language image/avatar generation requests
    lower = user_text.lower()
    nl_image_match = re.match(
        r"^(?:please\s+)?(?:can you\s+|could you\s+)?(?:generate|create|make|draw|design|render|paint)\s+(?:me\s+)?(?:an?|the)?\s*(?:image|picture|photo|illustration|artwork|drawing|wallpaper|portrait|avatar|logo|icon)\b(?:\s+(?:of|for|about|showing|depicting))?\s*(.*)$",
        lower,
        flags=re.IGNORECASE,
    )
    if lower.startswith("/imagine ") or lower.startswith("/avatar ") or (nl_image_match and not req.attachments):
        is_avatar = lower.startswith("/avatar ") or any(
            w in lower for w in ("avatar", "portrait", "profile picture", "pfp", "logo", "icon")
        )
        if lower.startswith("/imagine ") or lower.startswith("/avatar "):
            img_prompt = user_text.split(" ", 1)[1].strip()
        else:
            extracted = (nl_image_match.group(1) or "").strip()
            img_prompt = extracted if len(extracted) >= 3 else user_text
        style = "Avatar (Minimal Flat)" if is_avatar else "Picture / Scene"

        def image_sse() -> Any:
            try:
                res = generate_picture_or_avatar(keys=keys, prompt=img_prompt, style=style, preferred_engine="auto")
                add_gallery_item({
                    "id": uuid.uuid4().hex[:10],
                    "prompt": img_prompt,
                    "style": style,
                    "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    **res,
                })
                caption = f"Generated {style.lower()} for: **{img_prompt}**"
                if res.get("note"):
                    caption += f"\n\n> {res['note']}"
                assistant_msg = {
                    "id": uuid.uuid4().hex[:10],
                    "role": "assistant",
                    "content": caption,
                    "generated_image": res,
                    "provider": res["engine"],
                    "model": style,
                    "latency_s": res["latency_s"],
                    "timestamp": datetime.now().strftime("%H:%M"),
                }
                session["messages"].append(assistant_msg)
                save_session(session)
                yield f"data: {json.dumps({'type': 'image', 'image': res, 'content': caption, 'session': session})}\n\n"
            except Exception as exc:
                yield f"data: {json.dumps({'type': 'error', 'message': str(exc)})}\n\n"

        return StreamingResponse(image_sse(), media_type="text/event-stream")

    def event_stream() -> Any:
        acc_text = ""
        acc_thought = ""
        for ev in stream_unified_chat(
            keys=keys,
            provider=req.provider,
            model=req.model,
            messages=session["messages"],
            system_instruction=req.system_instruction,
            temperature=req.temperature,
            auto_fallback=req.auto_fallback,
        ):
            if ev["type"] == "text":
                acc_text += ev["delta"]
            elif ev["type"] == "thought":
                acc_thought += ev["delta"]
            elif ev["type"] == "done":
                assistant_msg = {
                    "id": uuid.uuid4().hex[:10],
                    "role": "assistant",
                    "content": acc_text,
                    "thought": acc_thought,
                    "provider": ev.get("provider", req.provider),
                    "model": ev.get("model", req.model),
                    "latency_s": ev.get("latency_s", 0),
                    "usage": ev.get("usage", {}),
                    "fallback_note": ev.get("fallback_note", ""),
                    "timestamp": datetime.now().strftime("%H:%M"),
                }
                session["messages"].append(assistant_msg)
                save_session(session)
                ev["session"] = session
            yield f"data: {json.dumps(ev)}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_react(full_path: str) -> FileResponse:
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")

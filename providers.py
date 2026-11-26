"""Unified multi-provider AI client for Gemini, OpenAI, and OpenRouter (chat streaming + image/avatar generation)."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.request
from pathlib import Path
from typing import Any, Generator

from dotenv import load_dotenv
from google import genai
from google.genai import types as genai_types
from openai import OpenAI
from pypdf import PdfReader

load_dotenv(Path(__file__).resolve().parent / ".env")

DEFAULT_GEMINI_MODEL = "gemini-3.7-flash"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENROUTER_MODEL = "openrouter/free"

OPENROUTER_FALLBACK_MODELS = [
    "openrouter/free",
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-26b-a4b-it:free",
]

GEMINI_FALLBACK_MODELS = [
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]

OPENAI_FALLBACK_MODELS = [
    "gpt-4o-mini",
    "gpt-4.1-mini",
    "gpt-4.1",
    "gpt-4o",
    "gpt-5",
]

IMAGE_STYLES: dict[str, str] = {
    "Picture / Scene": "High-detail digital illustration with rich composition, balanced lighting, and crisp focal point.",
    "Avatar (Minimal Flat)": "Centered circular-friendly flat geometric avatar portrait, clean vector shapes, bold modern palette, minimal background.",
    "Avatar (3D Cyber)": "Stylized futuristic 3D character avatar portrait, soft studio rim lighting, sleek sci-fi details, centered bust.",
    "Avatar (Anime Portrait)": "Expressive clean anime-style character avatar, sharp linework, vibrant eyes, centered portrait framing.",
    "Logo / Icon": "Minimalist modern tech emblem icon on a clean solid backdrop, symmetrical geometric silhouette.",
}


def get_keys(runtime_overrides: dict[str, str] | None = None) -> dict[str, str]:
    ov = runtime_overrides or {}
    return {
        "gemini": (ov.get("gemini") or os.getenv("GEMINI_API_KEY", "")).strip(),
        "openai": (ov.get("openai") or os.getenv("OPENAI_API_KEY", "")).strip(),
        "openrouter": (ov.get("openrouter") or os.getenv("OPENROUTER_API_KEY", "")).strip(),
        "huggingface": (ov.get("huggingface") or os.getenv("HF_TOKEN", "")).strip(),
    }


def fetch_provider_models(keys: dict[str, str]) -> dict[str, list[str]]:
    """Fetch live model lists for each configured provider with safe fallbacks."""
    result: dict[str, list[str]] = {
        "gemini": list(GEMINI_FALLBACK_MODELS),
        "openrouter": list(OPENROUTER_FALLBACK_MODELS),
        "openai": list(OPENAI_FALLBACK_MODELS),
    }

    if keys.get("gemini"):
        try:
            gc = genai.Client(api_key=keys["gemini"])
            g_models: list[str] = []
            for m in gc.models.list():
                mid = (getattr(m, "name", "") or "").replace("models/", "")
                if not mid.startswith("gemini-"):
                    continue
                if mid.startswith(("gemini-2.5-", "gemini-2.0-", "gemini-embedding-")):
                    continue
                if "image" in mid or "banana" in mid:
                    continue
                actions = getattr(m, "supported_actions", None) or []
                if actions and "generateContent" not in actions:
                    continue
                g_models.append(mid)
            if g_models:
                g_models.sort(key=lambda x: (0 if x == DEFAULT_GEMINI_MODEL else 1, x))
                result["gemini"] = g_models
        except Exception:
            pass

    if keys.get("openrouter"):
        try:
            req = urllib.request.Request("https://openrouter.ai/api/v1/models")
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode()).get("data", [])
            free_ids = [m["id"] for m in data if ":free" in m.get("id", "")]
            if free_ids:
                prioritized = [m for m in OPENROUTER_FALLBACK_MODELS if m in free_ids]
                rest = [m for m in free_ids if m not in prioritized]
                result["openrouter"] = prioritized + rest[:12] + ["openrouter/free"]
        except Exception:
            pass

    if keys.get("openai"):
        try:
            oc = OpenAI(api_key=keys["openai"])
            remote = {m.id for m in oc.models.list().data}
            curated = [m for m in OPENAI_FALLBACK_MODELS if m in remote]
            if curated:
                result["openai"] = curated
        except Exception:
            pass

    return result


def extract_attachment_text(att: dict[str, Any]) -> str:
    """Decode text or PDF attachment content for providers without native PDF bytes."""
    if att.get("extracted_text"):
        return att["extracted_text"]
    raw_b64 = att.get("data_b64", "")
    if not raw_b64:
        return ""
    raw = base64.b64decode(raw_b64)
    mime = att.get("mime_type", "")
    if mime == "application/pdf":
        try:
            reader = PdfReader(io.BytesIO(raw))
            return "\n\n".join((p.extract_text() or "").strip() for p in reader.pages)[:25000]
        except Exception:
            return ""
    if mime.startswith("text/") or mime in ("application/json", "application/xml"):
        return raw.decode("utf-8", errors="replace")[:25000]
    return ""


def _stream_gemini(
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    system_instruction: str,
    temperature: float,
) -> Generator[dict[str, Any], None, None]:
    client = genai.Client(api_key=api_key)
    contents: list[genai_types.Content] = []
    for msg in messages[-30:]:
        role = "user" if msg.get("role") == "user" else "model"
        parts: list[genai_types.Part] = []
        for att in msg.get("attachments", []):
            raw_b64 = att.get("data_b64", "")
            mime = att.get("mime_type", "application/octet-stream")
            if raw_b64 and (mime.startswith("image/") or mime == "application/pdf"):
                parts.append(genai_types.Part.from_bytes(data=base64.b64decode(raw_b64), mime_type=mime))
            else:
                txt = extract_attachment_text(att)
                if txt:
                    parts.append(genai_types.Part.from_text(text=f"[File: {att.get('name', 'file')}]\n{txt}"))
        if msg.get("content"):
            parts.append(genai_types.Part.from_text(text=msg["content"]))
        if parts:
            contents.append(genai_types.Content(role=role, parts=parts))

    cfg = genai_types.GenerateContentConfig(
        system_instruction=system_instruction.strip() or None,
        temperature=temperature,
        thinking_config=genai_types.ThinkingConfig(include_thoughts=True),
    )

    usage: dict[str, int] = {}
    stream = client.models.generate_content_stream(model=model, contents=contents, config=cfg)
    for chunk in stream:
        for cand in getattr(chunk, "candidates", None) or []:
            content = getattr(cand, "content", None)
            for part in getattr(content, "parts", None) or []:
                if getattr(part, "thought", False) and getattr(part, "text", None):
                    yield {"type": "thought", "delta": part.text}
                elif getattr(part, "text", None):
                    yield {"type": "text", "delta": part.text}
        um = getattr(chunk, "usage_metadata", None)
        if um:
            usage = {
                "prompt_tokens": getattr(um, "prompt_token_count", 0) or 0,
                "output_tokens": getattr(um, "candidates_token_count", 0) or 0,
                "total_tokens": getattr(um, "total_token_count", 0) or 0,
            }
    yield {"type": "meta", "usage": usage}


def _stream_openai_compatible(
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    system_instruction: str,
    temperature: float,
    base_url: str | None = None,
) -> Generator[dict[str, Any], None, None]:
    kwargs: dict[str, Any] = {"api_key": api_key}
    if base_url:
        kwargs["base_url"] = base_url
        kwargs["default_headers"] = {
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "Multi-Provider React Chatbot",
        }
    client = OpenAI(**kwargs)

    api_msgs: list[dict[str, Any]] = []
    if system_instruction.strip():
        api_msgs.append({"role": "system", "content": system_instruction.strip()})

    for msg in messages[-30:]:
        role = "user" if msg.get("role") == "user" else "assistant"
        text = msg.get("content", "")
        atts = msg.get("attachments", [])
        if role == "user" and atts:
            parts: list[dict[str, Any]] = []
            text_acc = [text] if text else []
            for att in atts:
                mime = att.get("mime_type", "")
                if mime.startswith("image/") and att.get("data_b64"):
                    parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:{mime};base64,{att['data_b64']}"},
                    })
                else:
                    extracted = extract_attachment_text(att)
                    if extracted:
                        text_acc.append(f"[File: {att.get('name', 'file')}]\n{extracted}")
            combined = "\n\n".join(text_acc).strip()
            if combined:
                parts.insert(0, {"type": "text", "text": combined})
            api_msgs.append({"role": "user", "content": parts or text})
        else:
            api_msgs.append({"role": role, "content": text})

    req_kwargs: dict[str, Any] = {
        "model": model,
        "messages": api_msgs,
        "stream": True,
    }
    if not model.startswith("gpt-5"):
        req_kwargs["temperature"] = temperature
    if not base_url:
        req_kwargs["stream_options"] = {"include_usage": True}

    usage: dict[str, int] = {}
    stream = client.chat.completions.create(**req_kwargs)
    for chunk in stream:
        if chunk.choices:
            delta = chunk.choices[0].delta
            reasoning = getattr(delta, "reasoning", None) or getattr(delta, "reasoning_content", None)
            if reasoning:
                yield {"type": "thought", "delta": reasoning}
            if delta and delta.content:
                yield {"type": "text", "delta": delta.content}
        if getattr(chunk, "usage", None):
            u = chunk.usage
            usage = {
                "prompt_tokens": getattr(u, "prompt_tokens", 0) or 0,
                "output_tokens": getattr(u, "completion_tokens", 0) or 0,
                "total_tokens": getattr(u, "total_tokens", 0) or 0,
            }
    yield {"type": "meta", "usage": usage}


def stream_unified_chat(
    keys: dict[str, str],
    provider: str,
    model: str,
    messages: list[dict[str, Any]],
    system_instruction: str = "",
    temperature: float = 0.7,
    auto_fallback: bool = True,
) -> Generator[dict[str, Any], None, None]:
    """Stream chat across Gemini, OpenRouter, or OpenAI with optional smart fallback."""
    plan: list[tuple[str, str]] = []
    if provider == "auto":
        if keys.get("gemini"):
            primary_g = model if model.startswith("gemini-") else DEFAULT_GEMINI_MODEL
            plan.append(("gemini", primary_g))
            for backup_g in ("gemini-3.5-flash", "gemini-3.6-flash"):
                if backup_g != primary_g:
                    plan.append(("gemini", backup_g))
        if keys.get("openrouter"):
            plan.append(("openrouter", DEFAULT_OPENROUTER_MODEL))
        if keys.get("openai"):
            plan.append(("openai", DEFAULT_OPENAI_MODEL))
    else:
        plan.append((provider, model))
        if auto_fallback:
            if provider == "gemini":
                for backup_g in ("gemini-3.5-flash", "gemini-3.6-flash"):
                    if backup_g != model:
                        plan.append(("gemini", backup_g))
            if provider != "gemini" and keys.get("gemini"):
                plan.append(("gemini", DEFAULT_GEMINI_MODEL))
            if provider != "openrouter" and keys.get("openrouter"):
                plan.append(("openrouter", DEFAULT_OPENROUTER_MODEL))
            if provider != "openai" and keys.get("openai"):
                plan.append(("openai", DEFAULT_OPENAI_MODEL))

    errors: list[str] = []
    start = time.perf_counter()

    for idx, (prov, mod) in enumerate(plan):
        key = keys.get(prov, "")
        if not key:
            errors.append(f"{prov}: API key not configured")
            continue

        emitted_any = False
        try:
            if idx > 0:
                yield {
                    "type": "status",
                    "message": f"Switched to {prov} ({mod}) after previous provider failed.",
                }
            if prov == "gemini":
                gen = _stream_gemini(key, mod, messages, system_instruction, temperature)
            elif prov == "openrouter":
                gen = _stream_openai_compatible(
                    key, mod, messages, system_instruction, temperature,
                    base_url="https://openrouter.ai/api/v1",
                )
            elif prov == "openai":
                gen = _stream_openai_compatible(key, mod, messages, system_instruction, temperature)
            else:
                raise ValueError(f"Unknown provider: {prov}")

            usage: dict[str, int] = {}
            for ev in gen:
                if ev["type"] in ("text", "thought"):
                    emitted_any = True
                    yield ev
                elif ev["type"] == "meta":
                    usage = ev.get("usage", {})

            yield {
                "type": "done",
                "provider": prov,
                "model": mod,
                "latency_s": round(time.perf_counter() - start, 2),
                "usage": usage,
                "fallback_note": " | ".join(errors) if idx > 0 else "",
            }
            return
        except Exception as exc:
            err_str = f"{prov} ({mod}): {str(exc)[:180]}"
            errors.append(err_str)
            if emitted_any or not auto_fallback:
                yield {"type": "error", "message": " | ".join(errors)}
                return

    yield {"type": "error", "message": "All providers failed: " + " | ".join(errors)}


def _extract_svg(raw_text: str) -> str:
    matches = re.findall(r"<svg\b[\s\S]*?</svg>", raw_text, flags=re.IGNORECASE)
    valid = [
        m for m in matches
        if len(m) >= 150 and "..." not in m[:60] and ("<path" in m.lower() or "<circle" in m.lower() or "<rect" in m.lower() or "<polygon" in m.lower())
    ]
    if not valid:
        # Rescue valid <svg ...> block if output was cut off just before </svg>
        open_match = re.search(r"<svg\b[^>]*>[\s\S]{300,}", raw_text, flags=re.IGNORECASE)
        if open_match:
            candidate = open_match.group(0).strip()
            if "..." not in candidate[:60] and ("<path" in candidate.lower() or "<circle" in candidate.lower() or "<rect" in candidate.lower()):
                svg = candidate + "\n</svg>"
                if "xmlns=" not in svg:
                    svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
                return svg
        return ""
    svg = max(valid, key=len)
    if "xmlns=" not in svg:
        svg = svg.replace("<svg", '<svg xmlns="http://www.w3.org/2000/svg"', 1)
    return svg


def _count_svg_primitives(svg: str) -> int:
    return sum(
        svg.lower().count(tag)
        for tag in ("<path", "<circle", "<ellipse", "<polygon", "<rect", "<polyline")
    )


def _generate_text_once(
    keys: dict[str, str],
    prompt: str,
    errors: list[str],
    use_thinking: bool = False,
    skip_gemini: bool = False,
) -> tuple[str, str, bool]:
    """Run a fast, resilient text generation call across Gemini and OpenRouter."""
    gemini_failed = skip_gemini
    if not skip_gemini and keys.get("gemini"):
        gc = genai.Client(
            api_key=keys["gemini"],
            http_options=genai_types.HttpOptions(timeout=15000),
        )
        for g_model in (DEFAULT_GEMINI_MODEL, "gemini-3.5-flash"):
            try:
                cfg_kwargs: dict[str, Any] = {"temperature": 0.4}
                if use_thinking:
                    cfg_kwargs["thinking_config"] = genai_types.ThinkingConfig(thinking_budget=512)
                r = gc.models.generate_content(
                    model=g_model,
                    contents=prompt,
                    config=genai_types.GenerateContentConfig(**cfg_kwargs),
                )
                txt = (r.text or "").strip()
                if txt:
                    return txt, g_model, False
            except Exception as exc:
                gemini_failed = True
                errors.append(f"Gemini ({g_model}): {str(exc)[:90]}")

    if keys.get("openrouter"):
        orc = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=keys["openrouter"], timeout=60.0)
        for or_model in ("nvidia/nemotron-3-ultra-550b-a55b:free", DEFAULT_OPENROUTER_MODEL, "nvidia/nemotron-3.5-super-vl:free"):
            try:
                r = orc.chat.completions.create(
                    model=or_model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0.4,
                    max_tokens=6000,
                    extra_body={"reasoning": {"effort": "low"}},
                )
                msg_obj = r.choices[0].message
                content_txt = (msg_obj.content or "").strip()
                reasoning_txt = (getattr(msg_obj, "reasoning", None) or "").strip()
                txt = content_txt or reasoning_txt
                if txt:
                    return txt, or_model, gemini_failed
            except Exception as exc:
                errors.append(f"OpenRouter ({or_model}): {str(exc)[:90]}")

    return "", "", gemini_failed


def _try_huggingface_flux(hf_token: str, prompt: str, errors: list[str]) -> dict[str, Any] | None:
    """Generate a raster PNG/JPEG using Hugging Face Inference (FLUX.1-schnell) when HF_TOKEN is configured."""
    if not hf_token:
        return None
    url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    payload = json.dumps({"inputs": prompt}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Bearer {hf_token}",
            "Content-Type": "application/json",
            "Accept": "image/png",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
            mime = resp.headers.get("Content-Type", "image/png").split(";")[0].strip()
            if raw and mime.startswith("image/"):
                b64 = base64.b64encode(raw).decode("ascii")
                return {"data_url": f"data:{mime};base64,{b64}", "mime_type": mime}
    except Exception as exc:
        errors.append(f"HuggingFace FLUX: {str(exc)[:120]}")
    return None


def generate_picture_or_avatar(
    keys: dict[str, str],
    prompt: str,
    style: str = "Avatar (Minimal Flat)",
    preferred_engine: str = "auto",
) -> dict[str, Any]:
    """Generate an image or avatar using raster diffusion/image models, with 2-stage AI Vector Studio fallback."""
    style_desc = IMAGE_STYLES.get(style, IMAGE_STYLES["Picture / Scene"])
    full_prompt = f"{prompt.strip()}\n\nArt direction: {style_desc}"
    start = time.perf_counter()
    errors: list[str] = []

    # 0. Try Hugging Face FLUX.1-schnell if HF_TOKEN is provided
    if preferred_engine in ("auto", "huggingface") and keys.get("huggingface"):
        hf_res = _try_huggingface_flux(keys["huggingface"], full_prompt, errors)
        if hf_res:
            return {
                "data_url": hf_res["data_url"],
                "mime_type": hf_res["mime_type"],
                "engine": "HuggingFace (FLUX.1-schnell)",
                "is_svg": False,
                "latency_s": round(time.perf_counter() - start, 2),
                "note": "",
            }

    # 1. Try Gemini raster image models
    if preferred_engine in ("auto", "gemini") and keys.get("gemini"):
        gc = genai.Client(
            api_key=keys["gemini"],
            http_options=genai_types.HttpOptions(timeout=15000),
        )
        for img_model in ("gemini-3.1-flash-image", "gemini-3.1-flash-lite-image", "gemini-nano-banana-2.1"):
            try:
                resp = gc.models.generate_content(
                    model=img_model,
                    contents=full_prompt,
                    config=genai_types.GenerateContentConfig(response_modalities=["TEXT", "IMAGE"]),
                )
                for cand in getattr(resp, "candidates", None) or []:
                    for part in getattr(getattr(cand, "content", None), "parts", None) or []:
                        inline = getattr(part, "inline_data", None)
                        if inline and getattr(inline, "data", None):
                            b64 = base64.b64encode(inline.data).decode("ascii")
                            mime = getattr(inline, "mime_type", "image/png")
                            return {
                                "data_url": f"data:{mime};base64,{b64}",
                                "mime_type": mime,
                                "engine": f"Gemini ({img_model})",
                                "is_svg": False,
                                "latency_s": round(time.perf_counter() - start, 2),
                                "note": "",
                            }
            except Exception as exc:
                errors.append(f"Gemini {img_model}: {str(exc)[:120]}")
                break

    # 2. Try OpenAI raster image models
    if preferred_engine in ("auto", "openai") and keys.get("openai"):
        try:
            oc = OpenAI(api_key=keys["openai"])
            img_resp = oc.images.generate(
                model="gpt-image-1",
                prompt=full_prompt[:1000],
                size="1024x1024",
            )
            b64 = img_resp.data[0].b64_json
            if b64:
                return {
                    "data_url": f"data:image/png;base64,{b64}",
                    "mime_type": "image/png",
                    "engine": "OpenAI (gpt-image-1)",
                    "is_svg": False,
                    "latency_s": round(time.perf_counter() - start, 2),
                    "note": "",
                }
        except Exception as exc:
            errors.append(f"OpenAI image: {str(exc)[:120]}")

    # 3. Try OpenRouter raster image model if explicitly selected or auto
    if preferred_engine in ("auto", "openrouter") and keys.get("openrouter"):
        try:
            orc = OpenAI(base_url="https://openrouter.ai/api/v1", api_key=keys["openrouter"])
            resp = orc.chat.completions.create(
                model="google/gemini-3.1-flash-image",
                messages=[{"role": "user", "content": full_prompt}],
                extra_body={"modalities": ["image", "text"]},
            )
            msg = resp.choices[0].message
            images = getattr(msg, "images", None) or []
            if images:
                url = images[0].get("image_url", {}).get("url") or images[0].get("url", "")
                if url:
                    return {
                        "data_url": url,
                        "mime_type": "image/png",
                        "engine": "OpenRouter (gemini-3.1-flash-image)",
                        "is_svg": False,
                        "latency_s": round(time.perf_counter() - start, 2),
                        "note": "",
                    }
        except Exception as exc:
            errors.append(f"OpenRouter image: {str(exc)[:120]}")

    # 4. High-Precision 2-Stage AI Vector Studio (Blueprint -> Layered SVG -> Complexity Audit)
    blueprint_prompt = (
        "Plan a concise 512x512 vector illustration (under 140 words):\n"
        f"Subject: {prompt.strip()} | Style: {style_desc}\n"
        "List: (1) required prompt details, (2) 5 hex colors, (3) exact 512x512 anchor coordinates for subject, face/focal parts, and backdrop."
    )
    blueprint_text, bp_model, skip_g = _generate_text_once(keys, blueprint_prompt, errors, use_thinking=False)
    if len(blueprint_text) > 1200:
        blueprint_text = blueprint_text[:1200]

    svg_prompt = (
        "Generate a high-precision, visually accurate, self-contained SVG artwork "
        "(viewBox=\"0 0 512 512\" width=\"512\" height=\"512\") that faithfully depicts every element of the request.\n\n"
        f"User Prompt: {prompt.strip()}\n"
        f"Art Style: {style_desc}\n"
        + (f"Visual Blueprint to follow accurately:\n{blueprint_text}\n\n" if blueprint_text else "")
        + "Strict SVG Rules:\n"
        "- Organize into clear <g> layers: <g id=\"backdrop\">, <g id=\"midground\">, <g id=\"subject\">, <g id=\"details\">, <g id=\"highlights\">.\n"
        "- Use <defs> with linearGradient/radialGradient and subtle Gaussian blur glow/shadow filters where appropriate.\n"
        "- Use at least 18 rich vector elements (<path> with smooth C/Q Bezier curves, <circle>, <ellipse>, <polygon>) with accurate anatomy/proportions.\n"
        "- Do NOT draw crude stick figures or add <text> labels/watermarks.\n"
        "- Ensure nothing clips awkwardly outside 0..512 and always close cleanly with </svg>.\n"
        "- Output ONLY raw <svg ...>...</svg> markup with no markdown fences."
    )

    raw_svg_out, svg_model, skip_g = _generate_text_once(keys, svg_prompt, errors, use_thinking=True, skip_gemini=skip_g)
    svg_code = _extract_svg(raw_svg_out)

    # Quality Gate: If sparse (< 10 vector primitives and < 4KB), run one targeted refinement pass
    if svg_code and _count_svg_primitives(svg_code) < 10 and len(svg_code) < 4000:
        refine_prompt = (
            f"The SVG below is too simplistic for: '{prompt.strip()}'.\n"
            "Refine and enrich it into a much more detailed, accurate 512x512 SVG by adding proper shading, "
            "layered facial/object details, crisp gradients, and every missing visual element from the prompt. "
            "Output ONLY the upgraded <svg ...>...</svg> markup.\n\n"
            f"{svg_code}"
        )
        refined_raw, ref_model, _ = _generate_text_once(keys, refine_prompt, errors, use_thinking=False, skip_gemini=skip_g)
        refined_svg = _extract_svg(refined_raw)
        if refined_svg and len(refined_svg) >= len(svg_code):
            svg_code = refined_svg
            svg_model = ref_model or svg_model

    if svg_code:
        b64_svg = base64.b64encode(svg_code.encode("utf-8")).decode("ascii")
        used_model = svg_model or bp_model or "LLM"
        quota_note = (
            "Paid raster image APIs returned quota/balance limits (429/402), so 2-Stage AI Vector Studio "
            f"({used_model}) synthesized structured vector artwork. Add an optional Hugging Face token or raster billing for photorealistic PNGs."
            if errors
            else ""
        )
        return {
            "data_url": f"data:image/svg+xml;base64,{b64_svg}",
            "mime_type": "image/svg+xml",
            "engine": f"2-Stage Vector Studio ({used_model})",
            "is_svg": True,
            "latency_s": round(time.perf_counter() - start, 2),
            "note": quota_note,
        }

    raise RuntimeError("Image generation failed: " + " | ".join(errors))

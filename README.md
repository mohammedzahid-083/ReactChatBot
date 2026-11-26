# Nexus AI — Full-Stack Streamlit + FastAPI + React Chatbot

A full-stack multi-provider AI Chatbot combining a **Python FastAPI + Streamlit backend** with a modern **React + Vite frontend**, integrating **Gemini**, **OpenRouter**, and **OpenAI** API keys plus a **Picture & Avatar Studio**.

## Architecture

- **`backend.py` & `providers.py`**: FastAPI server loading `.env` keys (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`), exposing SSE streaming chat (`/api/chat/stream`), smart auto-fallback across providers, and picture/avatar generation (`/api/generate-image`), while serving the compiled React app (`frontend/dist/`).
- **`streamlit_app.py`**: Streamlit host that automatically boots the FastAPI backend and renders the live React frontend inside Streamlit.
- **`frontend/`**: React + Vite UI featuring Light/Dark mode, multi-session chat history, file/image uploads, inline `/avatar` and `/imagine` commands, and an Image & Avatar Studio with one-click **Use as Avatar** and download.
- **`storage.py`**: Persistent JSON sessions and generated gallery storage in `sessions/`.

## Run the Full-Stack App via Streamlit

```powershell
cd "c:\Users\LENOVO CORE I7\OneDrive\Desktop\Skill Lab\ReactChatBot"
python -m streamlit run streamlit_app.py
```

Or run the FastAPI + React production build directly:

```powershell
python -m uvicorn backend:app --host 127.0.0.1 --port 8000
```

## Deploy on Render

This repository includes a multi-stage [Dockerfile](Dockerfile) and Render Blueprint ([render.yaml](render.yaml)):

1. Push this repository to GitHub (make sure `.env` stays ignored—use `.env.example` as reference).
2. In the Render Dashboard, choose **New + → Blueprint** (or **Web Service**) and connect your GitHub repository.
3. Add the environment variables in Render (`GEMINI_API_KEY`, `OPENROUTER_API_KEY`, `OPENAI_API_KEY`, and optional `HF_TOKEN`).
4. Render builds the React bundle and starts `uvicorn backend:app --host 0.0.0.0 --port $PORT` with health check `/api/health`.


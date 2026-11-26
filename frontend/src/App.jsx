import React, { useEffect, useMemo, useRef, useState } from "react";
import { marked } from "marked";
import {
  Bot,
  Check,
  Download,
  Image as ImageIcon,
  KeyRound,
  MessageSquare,
  Moon,
  Paperclip,
  Plus,
  Send,
  Sparkles,
  Sun,
  Trash2,
  User,
  X,
} from "lucide-react";

marked.setOptions({ breaks: true, gfm: true });

const STARTERS = [
  {
    title: "Generate a futuristic avatar",
    sub: "Creates an avatar right inside chat",
    prompt: "/avatar Minimalist futuristic cyberpunk fox developer with glowing cyan glasses",
  },
  {
    title: "Paint a scenic picture",
    sub: "Generates artwork from a text prompt",
    prompt: "/imagine Tranquil floating solar-powered glass city above emerald mountains at sunrise",
  },
  {
    title: "Compare Gemini, GPT & OpenRouter",
    sub: "Multi-model technical breakdown",
    prompt: "Give a concise 4-point comparison of routing AI workloads across Gemini, OpenAI, and OpenRouter.",
  },
  {
    title: "Write clean React code",
    sub: "Custom hook with debouncing",
    prompt: "Write a clean, reusable React useDebounce hook with TypeScript/JSDoc and a short usage example.",
  },
];

const AVATAR_IDEAS = [
  "Sleek geometric neon owl avatar with obsidian visor",
  "Cozy pastel astronaut cat portrait with starry helmet reflection",
  "Minimalist flat vector AI architect portrait in cobalt and gold",
  "Cybernetic samurai emblem icon on dark slate backdrop",
];

function downloadAsPng(dataUrl, filename) {
  const img = new Image();
  img.crossOrigin = "anonymous";
  img.onload = () => {
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth || 512;
    canvas.height = img.naturalHeight || 512;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    const pngUrl = canvas.toDataURL("image/png");
    const a = document.createElement("a");
    a.href = pngUrl;
    a.download = filename.endsWith(".png") ? filename : `${filename}.png`;
    a.click();
  };
  img.src = dataUrl;
}

function fileToAttachment(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = String(reader.result || "");
      const base64 = result.includes(",") ? result.split(",")[1] : "";
      resolve({
        name: file.name,
        mime_type: file.type || "application/octet-stream",
        size: file.size,
        data_b64: base64,
      });
    };
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export default function App() {
  const [theme, setTheme] = useState("light");
  const [tab, setTab] = useState("chat"); // "chat" | "studio"
  const [health, setHealth] = useState({ providers: {}, masked_keys: {}, image_styles: [] });
  const [modelsByProvider, setModelsByProvider] = useState({ gemini: [], openrouter: [], openai: [] });
  const [sessions, setSessions] = useState([]);
  const [activeId, setActiveId] = useState("");
  const [provider, setProvider] = useState("auto");
  const [model, setModel] = useState("gemini-3.7-flash");
  const [autoFallback, setAutoFallback] = useState(true);
  const [input, setInput] = useState("");
  const [attachments, setAttachments] = useState([]);
  const [streaming, setStreaming] = useState(false);
  const [liveThought, setLiveThought] = useState("");
  const [liveText, setLiveText] = useState("");
  const [liveStatus, setLiveStatus] = useState("");
  const [userAvatar, setUserAvatar] = useState("");

  // Image Studio state
  const [studioPrompt, setStudioPrompt] = useState("");
  const [studioStyle, setStudioStyle] = useState("Avatar (Minimal Flat)");
  const [studioEngine, setStudioEngine] = useState("auto");
  const [generatingImg, setGeneratingImg] = useState(false);
  const [studioError, setStudioError] = useState("");
  const [gallery, setGallery] = useState([]);

  // Keys modal
  const [showKeysModal, setShowKeysModal] = useState(false);
  const [keyDraft, setKeyDraft] = useState({ gemini: "", openai: "", openrouter: "", huggingface: "" });

  const fileInputRef = useRef(null);
  const bottomRef = useRef(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
  }, [theme]);

  useEffect(() => {
    async function boot() {
      const [hRes, mRes, sRes, gRes] = await Promise.all([
        fetch("/api/health").then((r) => r.json()),
        fetch("/api/models").then((r) => r.json()),
        fetch("/api/sessions").then((r) => r.json()),
        fetch("/api/gallery").then((r) => r.json()),
      ]);
      setHealth(hRes);
      setModelsByProvider(mRes.models || {});
      setSessions(sRes.sessions || []);
      if (sRes.sessions?.length) {
        setActiveId(sRes.sessions[0].id);
      }
      setGallery(gRes.items || []);
    }
    boot().catch(console.error);
  }, []);

  const activeSession = useMemo(
    () => sessions.find((s) => s.id === activeId) || sessions[0] || { id: "", title: "New Chat", messages: [] },
    [sessions, activeId]
  );

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [activeSession?.messages?.length, liveText, liveThought]);

  const availableModels = useMemo(() => {
    if (provider === "auto") {
      return [
        ...(modelsByProvider.gemini || []).slice(0, 4),
        ...(modelsByProvider.openrouter || []).slice(0, 4),
        ...(modelsByProvider.openai || []).slice(0, 4),
      ];
    }
    return modelsByProvider[provider] || [];
  }, [provider, modelsByProvider]);

  function handleProviderChange(nextProv) {
    setProvider(nextProv);
    if (nextProv === "gemini") setModel(modelsByProvider.gemini?.[0] || "gemini-3.7-flash");
    else if (nextProv === "openrouter") setModel(modelsByProvider.openrouter?.[0] || "openrouter/free");
    else if (nextProv === "openai") setModel(modelsByProvider.openai?.[0] || "gpt-4o-mini");
    else setModel(modelsByProvider.gemini?.[0] || "gemini-3.7-flash");
  }

  async function handleNewChat() {
    const res = await fetch("/api/sessions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: "New Chat", provider, model }),
    }).then((r) => r.json());
    setSessions((prev) => [res.session, ...prev]);
    setActiveId(res.session.id);
    setTab("chat");
  }

  async function handleDeleteSession(id, e) {
    e.stopPropagation();
    await fetch(`/api/sessions/${id}`, { method: "DELETE" });
    const next = sessions.filter((s) => s.id !== id);
    if (next.length === 0) {
      await handleNewChat();
    } else {
      setSessions(next);
      if (activeId === id) setActiveId(next[0].id);
    }
  }

  async function handleFileSelect(e) {
    const files = Array.from(e.target.files || []);
    const converted = await Promise.all(files.map(fileToAttachment));
    setAttachments((prev) => [...prev, ...converted]);
    e.target.value = "";
  }

  async function sendChat(customText) {
    const text = (customText ?? input).trim();
    if ((!text && attachments.length === 0) || streaming || !activeSession.id) return;

    const currentAtts = customText ? [] : attachments;
    if (!customText) {
      setInput("");
      setAttachments([]);
    }

    // Optimistically show user message
    const optimisticUser = {
      id: `tmp-${Date.now()}`,
      role: "user",
      content: text,
      attachments: currentAtts,
      timestamp: new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }),
    };

    setSessions((prev) =>
      prev.map((s) => (s.id === activeSession.id ? { ...s, messages: [...s.messages, optimisticUser] } : s))
    );

    setStreaming(true);
    setLiveThought("");
    setLiveText("");
    setLiveStatus("");

    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: activeSession.id,
          message: text,
          attachments: currentAtts,
          provider,
          model,
          auto_fallback: autoFallback,
        }),
      });

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n\n");
        buffer = lines.pop() || "";

        for (const chunk of lines) {
          if (!chunk.startsWith("data: ")) continue;
          const payload = JSON.parse(chunk.slice(6));
          if (payload.type === "thought") {
            setLiveThought((prev) => prev + payload.delta);
          } else if (payload.type === "text") {
            setLiveText((prev) => prev + payload.delta);
          } else if (payload.type === "status") {
            setLiveStatus(payload.message);
          } else if (payload.type === "done" || payload.type === "image") {
            if (payload.session) {
              setSessions((prev) => prev.map((s) => (s.id === payload.session.id ? payload.session : s)));
            }
            if (payload.type === "image") {
              const gRes = await fetch("/api/gallery").then((r) => r.json());
              setGallery(gRes.items || []);
            }
          } else if (payload.type === "error") {
            setLiveText((prev) => prev + `\n\n> **Error:** ${payload.message}`);
          }
        }
      }
    } catch (err) {
      setLiveText(`**Network error:** ${err.message}`);
    } finally {
      setStreaming(false);
      setLiveThought("");
      setLiveText("");
      setLiveStatus("");
    }
  }

  async function handleGenerateStudioImage(e) {
    e?.preventDefault();
    if (!studioPrompt.trim() || generatingImg) return;
    setGeneratingImg(true);
    setStudioError("");
    try {
      const res = await fetch("/api/generate-image", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt: studioPrompt,
          style: studioStyle,
          engine: studioEngine,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || "Generation failed");
      setGallery((prev) => [data.image, ...prev]);
    } catch (err) {
      setStudioError(err.message);
    } finally {
      setGeneratingImg(false);
    }
  }

  async function saveRuntimeKeys(e) {
    e.preventDefault();
    const res = await fetch("/api/keys", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(keyDraft),
    }).then((r) => r.json());
    setHealth(res);
    const mRes = await fetch("/api/models").then((r) => r.json());
    setModelsByProvider(mRes.models || {});
    setKeyDraft({ gemini: "", openai: "", openrouter: "", huggingface: "" });
    setShowKeysModal(false);
  }

  return (
    <div className="app-shell">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-left">
            <div className="brand-badge">
              <Sparkles size={16} />
            </div>
            <span>Nexus AI</span>
          </div>
          <div style={{ display: "flex", gap: 6 }}>
            <button
              className="icon-btn"
              title="Manage API Keys"
              onClick={() => setShowKeysModal(true)}
            >
              <KeyRound size={15} />
            </button>
            <button
              className="icon-btn"
              title="Toggle Light / Dark Theme"
              onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
            >
              {theme === "light" ? <Moon size={15} /> : <Sun size={15} />}
            </button>
          </div>
        </div>

        <div className="nav-tabs">
          <button className={`nav-tab ${tab === "chat" ? "active" : ""}`} onClick={() => setTab("chat")}>
            <MessageSquare size={14} /> Chat
          </button>
          <button className={`nav-tab ${tab === "studio" ? "active" : ""}`} onClick={() => setTab("studio")}>
            <ImageIcon size={14} /> Image Studio
          </button>
        </div>

        <button className="primary-btn" onClick={handleNewChat}>
          <Plus size={16} /> New Chat
        </button>

        <div>
          <div className="section-label">Conversations</div>
          <div className="session-list">
            {sessions.map((s) => (
              <div
                key={s.id}
                className={`session-item ${s.id === activeSession.id ? "active" : ""}`}
                onClick={() => {
                  setActiveId(s.id);
                  setTab("chat");
                }}
              >
                <span className="session-title">{s.title || "New Chat"}</span>
                <button className="del-btn" onClick={(e) => handleDeleteSession(s.id, e)} title="Delete chat">
                  <Trash2 size={13} />
                </button>
              </div>
            ))}
          </div>
        </div>

        <div className="control-group">
          <div className="section-label">Provider & Model</div>
          <select className="select-input" value={provider} onChange={(e) => handleProviderChange(e.target.value)}>
            <option value="auto">Auto (Smart Fallback)</option>
            <option value="gemini">Google Gemini</option>
            <option value="openrouter">OpenRouter (Free & Pro)</option>
            <option value="openai">OpenAI</option>
          </select>

          <select className="select-input" value={model} onChange={(e) => setModel(e.target.value)}>
            {availableModels.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>

          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.8rem", color: "var(--muted)" }}>
            <input type="checkbox" checked={autoFallback} onChange={(e) => setAutoFallback(e.target.checked)} />
            Auto-fallback on quota / 503
          </label>
        </div>

        <div style={{ marginTop: "auto" }}>
          <div className="section-label">Integrated API Keys</div>
          <div className="key-pills">
            {["gemini", "openrouter", "openai"].map((p) => (
              <span key={p} className="key-pill">
                <span className={`dot ${health.providers?.[p] ? "ok" : "off"}`} />
                {p}
              </span>
            ))}
          </div>
        </div>
      </aside>

      {/* Main Content */}
      <main className="main-area">
        <header className="topbar">
          <div>
            <div className="topbar-title">
              {tab === "chat" ? activeSession.title || "New Chat" : "AI Picture & Avatar Studio"}
            </div>
            <div className="topbar-sub">
              {tab === "chat"
                ? `Provider: ${provider.toUpperCase()} · Model: ${model} · Type /avatar or /imagine to generate pictures in chat`
                : "Generate custom avatars, portraits, logos, and scenes from prompts"}
            </div>
          </div>
          {userAvatar && (
            <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: "0.78rem", color: "var(--muted)" }}>
              <span>Your Avatar</span>
              <div className="avatar-circle">
                <img src={userAvatar} alt="User avatar" />
              </div>
            </div>
          )}
        </header>

        {tab === "chat" ? (
          <>
            <div className="messages-scroll">
              <div className="container-narrow">
                {activeSession.messages?.length === 0 && !streaming && (
                  <>
                    <div className="welcome-card">
                      <h2>Multi-Provider AI Workspace</h2>
                      <p>
                        Connected to <strong>Gemini</strong>, <strong>OpenRouter</strong>, and <strong>OpenAI</strong>.
                        Ask questions, attach images/PDFs/code, or generate custom pictures and avatars with{" "}
                        <code>/avatar</code> and <code>/imagine</code>.
                      </p>
                    </div>
                    <div className="starter-grid">
                      {STARTERS.map((st, idx) => (
                        <button key={idx} className="starter-btn" onClick={() => sendChat(st.prompt)}>
                          <strong>{st.title}</strong>
                          <span>{st.sub}</span>
                        </button>
                      ))}
                    </div>
                  </>
                )}

                {activeSession.messages?.map((msg) => (
                  <div key={msg.id} className={`msg-row ${msg.role}`}>
                    <div className="avatar-circle">
                      {msg.role === "user" ? (
                        userAvatar ? <img src={userAvatar} alt="You" /> : <User size={16} />
                      ) : (
                        <Bot size={16} />
                      )}
                    </div>
                    <div className="msg-bubble">
                      {msg.attachments?.length > 0 && (
                        <div style={{ display: "flex", flexWrap: "wrap", gap: 8, marginBottom: 8 }}>
                          {msg.attachments.map((att, i) =>
                            att.mime_type?.startsWith("image/") ? (
                              <img
                                key={i}
                                src={`data:${att.mime_type};base64,${att.data_b64}`}
                                alt={att.name}
                                style={{ maxWidth: 200, borderRadius: 8 }}
                              />
                            ) : (
                              <span key={i} className="att-chip">
                                📎 {att.name}
                              </span>
                            )
                          )}
                        </div>
                      )}

                      {msg.thought && (
                        <details className="thought-box">
                          <summary>Thinking Process</summary>
                          <div style={{ marginTop: 6, whiteSpace: "pre-wrap" }}>{msg.thought}</div>
                        </details>
                      )}

                      {msg.content && (
                        <div dangerouslySetInnerHTML={{ __html: marked.parse(msg.content) }} />
                      )}

                      {msg.generated_image?.data_url && (
                        <div className="gen-img-card">
                          <img src={msg.generated_image.data_url} alt="Generated artwork" />
                          <div className="gen-img-actions">
                            <button
                              className="mini-btn"
                              onClick={() => downloadAsPng(msg.generated_image.data_url, `nexus_${msg.id}.png`)}
                            >
                              <Download size={13} /> PNG
                            </button>
                            {msg.generated_image.is_svg && (
                              <a
                                className="mini-btn"
                                href={msg.generated_image.data_url}
                                download={`nexus_${msg.id}.svg`}
                              >
                                <Download size={13} /> SVG
                              </a>
                            )}
                            <button
                              className="mini-btn"
                              onClick={() => setUserAvatar(msg.generated_image.data_url)}
                            >
                              <Check size={13} /> Avatar
                            </button>
                          </div>
                        </div>
                      )}

                      {msg.role === "assistant" && (
                        <div className="msg-footer">
                          {msg.provider && <span>{msg.provider}</span>}
                          {msg.model && <span>· {msg.model}</span>}
                          {msg.latency_s > 0 && <span>· {msg.latency_s}s</span>}
                          {msg.usage?.total_tokens > 0 && <span>· {msg.usage.total_tokens} tok</span>}
                        </div>
                      )}
                    </div>
                  </div>
                ))}

                {streaming && (
                  <div className="msg-row assistant">
                    <div className="avatar-circle">
                      <Bot size={16} />
                    </div>
                    <div className="msg-bubble">
                      {liveStatus && (
                        <div style={{ fontSize: "0.78rem", color: "var(--warn)", marginBottom: 6 }}>
                          ↻ {liveStatus}
                        </div>
                      )}
                      {liveThought && (
                        <details className="thought-box" open>
                          <summary>Thinking...</summary>
                          <div style={{ marginTop: 6, whiteSpace: "pre-wrap" }}>{liveThought}</div>
                        </details>
                      )}
                      <div
                        dangerouslySetInnerHTML={{
                          __html: marked.parse(liveText || "_Generating response..._"),
                        }}
                      />
                    </div>
                  </div>
                )}
                <div ref={bottomRef} />
              </div>
            </div>

            <div className="composer-wrap">
              <div className="composer-box">
                {attachments.length > 0 && (
                  <div className="att-strip">
                    {attachments.map((att, i) => (
                      <span key={i} className="att-chip">
                        📎 {att.name}
                        <button
                          style={{ border: "none", background: "transparent", cursor: "pointer", padding: 0 }}
                          onClick={() => setAttachments((prev) => prev.filter((_, idx) => idx !== i))}
                        >
                          <X size={12} />
                        </button>
                      </span>
                    ))}
                  </div>
                )}

                <div className="composer-row">
                  <input
                    ref={fileInputRef}
                    type="file"
                    multiple
                    accept="image/*,.pdf,.txt,.md,.py,.js,.jsx,.ts,.json,.csv"
                    style={{ display: "none" }}
                    onChange={handleFileSelect}
                  />
                  <button
                    className="icon-btn"
                    title="Attach image, PDF, or code"
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Paperclip size={17} />
                  </button>
                  <textarea
                    className="composer-textarea"
                    rows={1}
                    value={input}
                    onChange={(e) => setInput(e.target.value)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" && !e.shiftKey) {
                        e.preventDefault();
                        sendChat();
                      }
                    }}
                    placeholder="Message Gemini, OpenRouter, or OpenAI... (or type /avatar <prompt>)"
                  />
                  <button
                    className="primary-btn"
                    disabled={streaming || (!input.trim() && attachments.length === 0)}
                    onClick={() => sendChat()}
                  >
                    <Send size={15} />
                  </button>
                </div>

                <div className="quick-tags">
                  <button className="tag-btn" onClick={() => setInput("/avatar ")}>
                    + /avatar
                  </button>
                  <button className="tag-btn" onClick={() => setInput("/imagine ")}>
                    + /imagine
                  </button>
                  <button className="tag-btn" onClick={() => setTab("studio")}>
                    Open Picture & Avatar Studio →
                  </button>
                </div>
              </div>
            </div>
          </>
        ) : (
          /* Dedicated Image & Avatar Studio */
          <div className="messages-scroll">
            <div className="container-narrow">
              <form className="studio-card" onSubmit={handleGenerateStudioImage}>
                <div className="section-label">Generate Custom Avatar or Picture</div>
                <textarea
                  className="text-input"
                  rows={3}
                  value={studioPrompt}
                  onChange={(e) => setStudioPrompt(e.target.value)}
                  placeholder="Describe the avatar or picture you want to create..."
                />
                <div className="studio-controls">
                  <select className="select-input" value={studioStyle} onChange={(e) => setStudioStyle(e.target.value)}>
                    {(health.image_styles?.length
                      ? health.image_styles
                      : ["Avatar (Minimal Flat)", "Avatar (3D Cyber)", "Avatar (Anime Portrait)", "Picture / Scene", "Logo / Icon"]
                    ).map((st) => (
                      <option key={st} value={st}>
                        {st}
                      </option>
                    ))}
                  </select>

                  <select className="select-input" value={studioEngine} onChange={(e) => setStudioEngine(e.target.value)}>
                    <option value="auto">Engine: Auto (Diffusion + 2-Stage Vector)</option>
                    <option value="huggingface">HuggingFace FLUX.1-schnell (Free Token)</option>
                    <option value="gemini">Gemini Image</option>
                    <option value="openai">OpenAI Image</option>
                    <option value="openrouter">OpenRouter Image</option>
                  </select>

                  <button className="primary-btn" type="submit" disabled={generatingImg || !studioPrompt.trim()}>
                    <Sparkles size={15} /> {generatingImg ? "Generating..." : "Generate"}
                  </button>
                </div>

                <div className="quick-tags">
                  {AVATAR_IDEAS.map((idea, idx) => (
                    <button key={idx} type="button" className="tag-btn" onClick={() => setStudioPrompt(idea)}>
                      {idea}
                    </button>
                  ))}
                </div>

                {studioError && (
                  <div style={{ color: "var(--danger)", fontSize: "0.84rem" }}>{studioError}</div>
                )}
              </form>

              <div>
                <div className="section-label">Generated Gallery ({gallery.length})</div>
                {gallery.length === 0 ? (
                  <div className="welcome-card">
                    <p>No pictures generated yet. Pick a style above and click Generate!</p>
                  </div>
                ) : (
                  <div className="gallery-grid">
                    {gallery.map((item) => (
                      <div key={item.id} className="gallery-card">
                        <img src={item.data_url} alt={item.prompt} />
                        <div className="gallery-meta">
                          <div className="gallery-prompt" title={item.prompt}>
                            {item.prompt}
                          </div>
                          <div className="gallery-sub">
                            {item.style} · {item.engine}
                          </div>
                          {item.note && (
                            <div className="gallery-sub" style={{ color: "var(--warn)" }}>
                              {item.note}
                            </div>
                          )}
                        </div>
                        <div className="gen-img-actions">
                          <button
                            className="mini-btn"
                            onClick={() => downloadAsPng(item.data_url, `nexus_${item.id}.png`)}
                          >
                            <Download size={13} /> PNG
                          </button>
                          {item.is_svg && (
                            <a
                              className="mini-btn"
                              href={item.data_url}
                              download={`nexus_${item.id}.svg`}
                            >
                              <Download size={13} /> SVG
                            </a>
                          )}
                          <button className="mini-btn" onClick={() => setUserAvatar(item.data_url)}>
                            <Check size={13} /> Set Avatar
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          </div>
        )}
      </main>

      {/* API Keys Modal */}
      {showKeysModal && (
        <div className="modal-backdrop" onClick={() => setShowKeysModal(false)}>
          <form className="modal-box" onClick={(e) => e.stopPropagation()} onSubmit={saveRuntimeKeys}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <strong>API Key Configuration</strong>
              <button type="button" className="icon-btn" onClick={() => setShowKeysModal(false)}>
                <X size={15} />
              </button>
            </div>
            <p style={{ margin: 0, fontSize: "0.82rem", color: "var(--muted)" }}>
              All three keys are loaded securely from <code>.env</code> on the Python backend. Paste a new key below to
              override at runtime:
            </p>
            <div>
              <div className="section-label">Gemini ({health.masked_keys?.gemini || "Not set"})</div>
              <input
                className="text-input"
                type="password"
                placeholder="Override Gemini API key..."
                value={keyDraft.gemini}
                onChange={(e) => setKeyDraft({ ...keyDraft, gemini: e.target.value })}
              />
            </div>
            <div>
              <div className="section-label">OpenRouter ({health.masked_keys?.openrouter || "Not set"})</div>
              <input
                className="text-input"
                type="password"
                placeholder="Override OpenRouter API key..."
                value={keyDraft.openrouter}
                onChange={(e) => setKeyDraft({ ...keyDraft, openrouter: e.target.value })}
              />
            </div>
            <div>
              <div className="section-label">OpenAI ({health.masked_keys?.openai || "Not set"})</div>
              <input
                className="text-input"
                type="password"
                placeholder="Override OpenAI API key..."
                value={keyDraft.openai}
                onChange={(e) => setKeyDraft({ ...keyDraft, openai: e.target.value })}
              />
            </div>
            <div>
              <div className="section-label">HuggingFace FLUX ({health.masked_keys?.huggingface || "Optional free token"})</div>
              <input
                className="text-input"
                type="password"
                placeholder="Paste hf_... token for photorealistic FLUX images..."
                value={keyDraft.huggingface}
                onChange={(e) => setKeyDraft({ ...keyDraft, huggingface: e.target.value })}
              />
            </div>
            <button className="primary-btn" type="submit">
              Save Runtime Keys
            </button>
          </form>
        </div>
      )}
    </div>
  );
}

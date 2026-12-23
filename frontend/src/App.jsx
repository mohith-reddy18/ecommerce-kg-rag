import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  Check,
  ChevronUp,
  Headphones,
  History,
  MessageSquare,
  Network,
  Package,
  PlusCircle,
  Send,
  Shield,
  ShoppingBag,
  Sparkles,
  Trash2,
  TrendingUp,
  User,
} from "lucide-react";
import {
  createThread,
  deleteThread,
  fetchHealth,
  fetchKnowledgeGraph,
  fetchPersonas,
  fetchThreadMessages,
  fetchThreads,
  getApiBaseUrl,
  sendChatQuestion,
} from "./api.js";
import ChatMessage from "./components/ChatMessage.jsx";
import CitationsView from "./components/CitationsView.jsx";
import ErrorBoundary from "./components/ErrorBoundary.jsx";
import KnowledgeGraphView from "./components/KnowledgeGraphView.jsx";
import RolesView from "./components/RolesView.jsx";

const STARTER_QUESTIONS = [
  "List all active customers with their email and account status.",
  "What products did Priya Sharma order and in what quantities?",
  "Show total revenue by product category sorted highest first.",
  "Which orders used a coupon code and what discount was applied?",
  "What is the weather in Tokyo?",
];

const PERSONA_ICONS = {
  shield: Shield,
  "trending-up": TrendingUp,
  package: Package,
  headphones: Headphones,
  "shopping-bag": ShoppingBag,
  user: User,
};

function PersonaIcon({ iconKey, size = 14 }) {
  const IconComp = PERSONA_ICONS[iconKey] || User;
  return <IconComp size={size} />;
}

function generateClientRequestId() {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `req-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

function mapPersistedMessages(rawMessages) {
  return (rawMessages || []).map((m) => ({
    id: m.message_id,
    role: m.role,
    content: m.content || "",
    data: m.metadata || {},
  }));
}

function formatThreadTime(isoStr) {
  if (!isoStr) return "";
  const date = new Date(isoStr);
  if (Number.isNaN(date.getTime())) return "";
  return date.toLocaleDateString(undefined, { month: "short", day: "numeric" });
}

export default function App() {
  const [activeTab, setActiveTab] = useState("chat");
  const [threads, setThreads] = useState([]);
  const [threadsLoading, setThreadsLoading] = useState(true);
  const [threadsError, setThreadsError] = useState(null);
  const [activeThreadId, setActiveThreadId] = useState(null);
  const [messagesLoading, setMessagesLoading] = useState(false);

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [sendingThreadId, setSendingThreadId] = useState(null);

  const [personas, setPersonas] = useState([]);
  const [selectedPersonaId, setSelectedPersonaId] = useState("");
  const [personaMenuOpen, setPersonaMenuOpen] = useState(false);

  const [health, setHealth] = useState(null);
  const [healthError, setHealthError] = useState(null);

  const [selectedCitationMsgId, setSelectedCitationMsgId] = useState(null);
  const [selectedCitationTargetId, setSelectedCitationTargetId] = useState(null);

  const [graphData, setGraphData] = useState(null);
  const [graphLoading, setGraphLoading] = useState(false);
  const [graphError, setGraphError] = useState(null);
  const [graphMode, setGraphMode] = useState("query");
  const [selectedGraphNodeId, setSelectedGraphNodeId] = useState("table:customers");

  const endRef = useRef(null);
  const personaPickerRef = useRef(null);
  const activeThreadRef = useRef(null);
  const sendInFlightRef = useRef(false);
  const newChatInFlightRef = useRef(false);
  const deletedThreadIdsRef = useRef(new Set());

  useEffect(() => {
    activeThreadRef.current = activeThreadId;
  }, [activeThreadId]);

  const loadThreadMessages = useCallback(async (threadId) => {
    if (!threadId) {
      setMessages([]);
      setSelectedCitationMsgId(null);
      setSelectedCitationTargetId(null);
      return;
    }
    setMessagesLoading(true);
    setThreadsError(null);
    try {
      const payload = await fetchThreadMessages(threadId);
      if (activeThreadRef.current !== threadId) {
        return;
      }
      const mapped = mapPersistedMessages(payload.messages);
      setMessages(mapped);
      const lastAssistant = [...mapped].reverse().find((m) => m.role === "assistant" && !m.error);
      setSelectedCitationMsgId(lastAssistant ? lastAssistant.id : null);
      setSelectedCitationTargetId(null);
    } catch (err) {
      if (activeThreadRef.current !== threadId) {
        return;
      }
      setThreadsError(err.message);
    } finally {
      if (activeThreadRef.current === threadId) {
        setMessagesLoading(false);
      }
    }
  }, []);

  const refreshThreads = useCallback(async () => {
    const res = await fetchThreads();
    const list = Array.isArray(res?.threads) ? res.threads : [];
    setThreads(list);
    return list;
  }, []);

  useEffect(() => {
    fetchHealth()
      .then((res) => {
        setHealth(res);
        setHealthError(null);
      })
      .catch((err) => {
        setHealthError(err.message);
      });

    fetchPersonas()
      .then((res) => {
        const list = Array.isArray(res?.personas) ? res.personas : [];
        setPersonas(list);
        if (list.length > 0) {
          const defId =
            res.default_persona_id ||
            list.find((p) => p.is_default)?.id ||
            list[0].id;
          setSelectedPersonaId((prev) => prev || defId);
        }
      })
      .catch(() => {
        // Non-fatal: backend defaults to its configured default persona.
      });

    let cancelled = false;
    setThreadsLoading(true);
    refreshThreads()
      .then(async (list) => {
        if (cancelled) return;
        setThreadsError(null);
        if (list.length > 0) {
          const initialTid = list[0].thread_id;
          activeThreadRef.current = initialTid;
          setActiveThreadId(initialTid);
          await loadThreadMessages(initialTid);
        }
      })
      .catch((err) => {
        if (!cancelled) {
          setThreadsError(err.message);
        }
      })
      .finally(() => {
        if (!cancelled) {
          setThreadsLoading(false);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [loadThreadMessages, refreshThreads]);

  useEffect(() => {
    if (activeTab === "chat") {
      endRef.current?.scrollIntoView({ behavior: "smooth" });
    }
  }, [messages, loading, activeTab]);

  const loadGraph = useCallback(async () => {
    setGraphLoading(true);
    setGraphError(null);
    try {
      const data = await fetchKnowledgeGraph();
      setGraphData(data);
    } catch (err) {
      setGraphError(err.message);
    } finally {
      setGraphLoading(false);
    }
  }, []);

  useEffect(() => {
    if (
      activeTab === "graph" &&
      graphMode === "full" &&
      !graphData &&
      !graphLoading &&
      !graphError
    ) {
      loadGraph();
    }
  }, [activeTab, graphMode, graphData, graphLoading, graphError, loadGraph]);

  useEffect(() => {
    if (!personaMenuOpen) return;
    function handleOutsideClick(event) {
      if (personaPickerRef.current && !personaPickerRef.current.contains(event.target)) {
        setPersonaMenuOpen(false);
      }
    }
    function handleEscape(event) {
      if (event.key === "Escape") {
        setPersonaMenuOpen(false);
      }
    }
    document.addEventListener("mousedown", handleOutsideClick);
    document.addEventListener("keydown", handleEscape);
    return () => {
      document.removeEventListener("mousedown", handleOutsideClick);
      document.removeEventListener("keydown", handleEscape);
    };
  }, [personaMenuOpen]);

  const activePersona = useMemo(() => {
    if (!personas.length) return null;
    return personas.find((p) => p.id === selectedPersonaId) || personas[0];
  }, [personas, selectedPersonaId]);

  const assistantMessages = useMemo(
    () => messages.filter((m) => m.role === "assistant" && !m.error),
    [messages]
  );

  const selectedCitationMessage = useMemo(() => {
    if (!assistantMessages.length) {
      return null;
    }
    return (
      assistantMessages.find((m) => m.id === selectedCitationMsgId) ||
      assistantMessages[assistantMessages.length - 1]
    );
  }, [assistantMessages, selectedCitationMsgId]);

  async function handleSelectThread(threadId) {
    if (threadId === activeThreadId) {
      return;
    }
    activeThreadRef.current = threadId;
    setActiveThreadId(threadId);
    setMessages([]);
    setSelectedCitationMsgId(null);
    setSelectedCitationTargetId(null);
    setGraphMode("query");
    setActiveTab("chat");
    await loadThreadMessages(threadId);
  }

  async function handleNewChat() {
    if (newChatInFlightRef.current) return;
    newChatInFlightRef.current = true;
    setThreadsError(null);
    try {
      const created = await createThread();
      setThreads((prev) => [created, ...prev]);
      activeThreadRef.current = created.thread_id;
      setActiveThreadId(created.thread_id);
      setMessages([]);
      setInput("");
      setSelectedCitationMsgId(null);
      setSelectedCitationTargetId(null);
      setGraphMode("query");
      setActiveTab("chat");
    } catch (err) {
      setThreadsError(err.message);
    } finally {
      newChatInFlightRef.current = false;
    }
  }

  async function handleDeleteThread(event, threadId) {
    event.stopPropagation();
    setThreadsError(null);
    try {
      await deleteThread(threadId);
      deletedThreadIdsRef.current.add(threadId);
      const remaining = threads.filter((t) => t.thread_id !== threadId);
      setThreads(remaining);

      if (activeThreadRef.current === threadId) {
        if (remaining.length > 0) {
          const nextTid = remaining[0].thread_id;
          activeThreadRef.current = nextTid;
          setActiveThreadId(nextTid);
          setMessages([]);
          await loadThreadMessages(nextTid);
        } else {
          activeThreadRef.current = null;
          setActiveThreadId(null);
          setMessages([]);
          setSelectedCitationMsgId(null);
          setSelectedCitationTargetId(null);
        }
      }
    } catch (err) {
      setThreadsError(err.message);
    }
  }

  async function handleSend(rawQuestion) {
    const question = (rawQuestion ?? input).trim();
    if (!question || loading || sendInFlightRef.current) {
      return;
    }
    sendInFlightRef.current = true;
    setThreadsError(null);

    const targetThreadId = activeThreadId;
    const historyPayload = messages
      .filter((m) => (m.role === "user" || m.role === "assistant") && !m.error)
      .slice(-6)
      .map((m) => ({ role: m.role, content: m.content }));

    const userMsg = {
      id: `${Date.now()}-u`,
      role: "user",
      content: question,
      data: activePersona
        ? { persona: activePersona.id, persona_name: activePersona.name }
        : {},
    };
    setMessages((prev) => [...prev, userMsg]);
    if (rawQuestion === undefined) {
      setInput("");
    }
    setSendingThreadId(targetThreadId);
    setLoading(true);

    const clientRequestId = generateClientRequestId();

    try {
      const response = await sendChatQuestion({
        question,
        threadId: targetThreadId,
        history: historyPayload,
        clientRequestId,
        persona: activePersona?.id || undefined,
      });

      const resolvedThreadId = response.thread_id || targetThreadId;
      const isDeleted = Boolean(resolvedThreadId && deletedThreadIdsRef.current.has(resolvedThreadId));
      const stillOnSubmittingView = activeThreadRef.current === targetThreadId;

      if (!isDeleted && resolvedThreadId && stillOnSubmittingView) {
        activeThreadRef.current = resolvedThreadId;
        setActiveThreadId(resolvedThreadId);
      }

      const assistantMsg = {
        id: `${Date.now()}-a`,
        role: "assistant",
        content: response.answer || "No answer returned.",
        data: response,
      };
      if (
        !isDeleted &&
        (stillOnSubmittingView || (resolvedThreadId && activeThreadRef.current === resolvedThreadId))
      ) {
        setMessages((prev) => [...prev, assistantMsg]);
        setSelectedCitationMsgId(assistantMsg.id);
      }

      refreshThreads().catch(() => {
        // Non-fatal sidebar metadata refresh
      });
    } catch (err) {
      const errMsg = {
        id: `${Date.now()}-e`,
        role: "assistant",
        content: "Unable to complete your request.",
        error: err.message,
        data: {},
      };
      const isDeleted = Boolean(targetThreadId && deletedThreadIdsRef.current.has(targetThreadId));
      if (!isDeleted && activeThreadRef.current === targetThreadId) {
        setMessages((prev) => [...prev, errMsg]);
      }
    } finally {
      setLoading(false);
      setSendingThreadId(null);
      sendInFlightRef.current = false;
    }
  }

  function handleSubmit(event) {
    event.preventDefault();
    handleSend();
  }

  function handleComposerKeyDown(event) {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSend();
    }
  }

  function handleViewCitations(messageId, citationTargetId = null) {
    setSelectedCitationMsgId(messageId);
    setSelectedCitationTargetId(citationTargetId);
    setActiveTab("citations");
  }

  function handleSelectCitationMessage(messageId) {
    setSelectedCitationMsgId(messageId);
    setSelectedCitationTargetId(null);
  }

  function handleInspectGraphNode(nodeId) {
    setSelectedGraphNodeId(nodeId);
    setGraphMode("query");
    setActiveTab("graph");
  }

  function handleChangeGraphMode(nextMode) {
    setGraphMode(nextMode);
    if (nextMode === "full" && !graphData && !graphLoading && !graphError) {
      loadGraph();
    }
  }

  return (
    <div className="dashboard-shell">
      <header className="top-bar">
        <div className="brand-block">
          <div className="brand-icon">
            <Sparkles size={18} />
          </div>
          <div>
            <h1>E-commerce Knowledge Graph RAG</h1>
            <p className="subtitle">Neo4j AuraDB (Graph + Vector Search) + LangGraph + Groq + Read-Only PostgreSQL</p>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary navigation">
          <button
            type="button"
            className={`nav-tab ${activeTab === "chat" ? "nav-tab-active" : ""}`}
            onClick={() => setActiveTab("chat")}
          >
            <MessageSquare size={15} />
            <span>Chat</span>
            {messages.length > 0 && <span className="tab-badge">{messages.length}</span>}
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "citations" ? "nav-tab-active" : ""}`}
            onClick={() => setActiveTab("citations")}
          >
            <BookOpen size={15} />
            <span>Citations</span>
            {assistantMessages.length > 0 && (
              <span className="tab-badge">{assistantMessages.length}</span>
            )}
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "graph" ? "nav-tab-active" : ""}`}
            onClick={() => setActiveTab("graph")}
          >
            <Network size={15} />
            <span>Knowledge Graph</span>
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "roles" ? "nav-tab-active" : ""}`}
            onClick={() => setActiveTab("roles")}
          >
            <Shield size={15} />
            <span>Roles</span>
            {personas.length > 0 && <span className="tab-badge">{personas.length}</span>}
          </button>
        </nav>

        <div className="header-actions">
          {health ? (
            <span
              className={`health-pill ${health.status === "healthy" ? "health-ok" : "health-warn"}`}
              title={`API: ${getApiBaseUrl() || "same-origin"}`}
            >
              API: {health.status}
            </span>
          ) : (
            <span className="health-pill health-warn" title={healthError || "Checking backend..."}>
              {healthError ? "Backend offline" : "Checking..."}
            </span>
          )}
          <button type="button" className="btn-secondary" onClick={handleNewChat}>
            <PlusCircle size={15} />
            <span>New Chat</span>
          </button>
        </div>
      </header>

      <main className="dashboard-main">
        <ErrorBoundary onReset={() => setActiveTab("chat")}>
          {activeTab === "chat" && (
          <div className="chat-workspace">
            <aside className="threads-sidebar" aria-label="Conversation history">
              <div className="threads-sidebar-head">
                <span className="threads-title">
                  <History size={14} />
                  Conversations
                </span>
                <button
                  type="button"
                  className="btn-icon-small"
                  onClick={handleNewChat}
                  title="New conversation"
                >
                  <PlusCircle size={15} />
                </button>
              </div>

              {threadsError && (
                <div className="threads-error-banner" role="alert">
                  <AlertCircle size={13} />
                  <span>{threadsError}</span>
                </div>
              )}

              <div className="threads-list">
                {threadsLoading ? (
                  <p className="muted-small threads-empty">Loading conversations...</p>
                ) : threads.length === 0 ? (
                  <p className="muted-small threads-empty">
                    No saved conversations yet. Start asking a question!
                  </p>
                ) : (
                  threads.map((t) => {
                    const isActive = t.thread_id === activeThreadId;
                    return (
                      <div
                        key={t.thread_id}
                        role="button"
                        tabIndex={0}
                        className={`thread-item ${isActive ? "thread-item-active" : ""}`}
                        onClick={() => handleSelectThread(t.thread_id)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" || e.key === " ") {
                            e.preventDefault();
                            handleSelectThread(t.thread_id);
                          }
                        }}
                      >
                        <div className="thread-item-main">
                          <div className="thread-item-title" title={t.title}>
                            {t.title}
                          </div>
                          <div className="thread-item-meta">
                            <span>{t.message_count || 0} msgs</span>
                            {t.updated_at && <span>{formatThreadTime(t.updated_at)}</span>}
                          </div>
                        </div>
                        <button
                          type="button"
                          className="thread-delete-btn"
                          aria-label={`Delete conversation ${t.title}`}
                          title="Delete conversation"
                          onClick={(e) => handleDeleteThread(e, t.thread_id)}
                        >
                          <Trash2 size={13} />
                        </button>
                      </div>
                    );
                  })
                )}
              </div>
            </aside>

            <div className="chat-view">
              <div className="chat-scroll">
                {messagesLoading ? (
                  <div className="loading-thread-state">
                    <span className="spinner" aria-hidden="true" />
                    <span>Loading conversation history...</span>
                  </div>
                ) : messages.length === 0 ? (
                  <section className="empty-state">
                    <h2>Ask anything about the e-commerce database</h2>
                    <p>
                      Questions run hybrid Neo4j vector + Knowledge Graph schema retrieval, generate safe
                      PostgreSQL queries with LangChain &amp; Groq, and persist conversation history.
                    </p>
                    <div className="starter-grid">
                      {STARTER_QUESTIONS.map((q) => (
                        <button
                          key={q}
                          type="button"
                          className="starter-btn"
                          onClick={() => handleSend(q)}
                          disabled={loading}
                        >
                          {q}
                        </button>
                      ))}
                    </div>
                  </section>
                ) : (
                  <div className="messages-list">
                    {messages.map((msg) => (
                      <ChatMessage
                        key={msg.id}
                        message={msg}
                        isSelected={selectedCitationMessage?.id === msg.id}
                        onViewCitations={handleViewCitations}
                      />
                    ))}
                    {loading && sendingThreadId === activeThreadId && (
                      <div className="msg-row msg-row-assistant">
                        <div className="msg-bubble msg-assistant loading-bubble">
                          <span className="spinner" aria-hidden="true" />
                          <span>Retrieving schema, traversing AuraDB, and querying PostgreSQL...</span>
                        </div>
                      </div>
                    )}
                    <div ref={endRef} />
                  </div>
                )}
              </div>

              <form className="chat-composer" onSubmit={handleSubmit}>
                <textarea
                  rows={2}
                  value={input}
                  onChange={(e) => setInput(e.target.value)}
                  onKeyDown={handleComposerKeyDown}
                  placeholder="Ask about customers, orders, products, categories, coupons, or reviews... (Enter to send, Shift+Enter for new line)"
                  aria-label="Ask a question"
                  disabled={loading}
                />
                <div className="composer-toolbar">
                  <div className="persona-picker" ref={personaPickerRef}>
                    <button
                      type="button"
                      className={`persona-pill-btn ${personaMenuOpen ? "persona-pill-open" : ""}`}
                      onClick={() => setPersonaMenuOpen((prev) => !prev)}
                      disabled={loading || personas.length === 0}
                      aria-haspopup="listbox"
                      aria-expanded={personaMenuOpen}
                      aria-label="Select persona role"
                      title={activePersona?.description || "Select role before sending"}
                    >
                      <PersonaIcon iconKey={activePersona?.icon} size={14} />
                      <span>{activePersona ? activePersona.name : "Role"}</span>
                      <ChevronUp
                        size={13}
                        className={`persona-chevron ${personaMenuOpen ? "persona-chevron-open" : ""}`}
                      />
                    </button>

                    {personaMenuOpen && personas.length > 0 && (
                      <div
                        className="persona-menu"
                        role="listbox"
                        aria-label="Available personas"
                      >
                        <div className="persona-menu-header">Select role for next message</div>
                        {personas.map((p) => {
                          const isCurrent = activePersona?.id === p.id;
                          return (
                            <button
                              key={p.id}
                              type="button"
                              role="option"
                              aria-selected={isCurrent}
                              className={`persona-option ${isCurrent ? "persona-option-active" : ""}`}
                              onClick={() => {
                                setSelectedPersonaId(p.id);
                                setPersonaMenuOpen(false);
                              }}
                            >
                              <span className="persona-option-icon">
                                <PersonaIcon iconKey={p.icon} size={15} />
                              </span>
                              <span className="persona-option-text">
                                <span className="persona-option-name">{p.name}</span>
                                <span className="persona-option-desc">{p.description}</span>
                              </span>
                              {isCurrent && (
                                <Check size={14} className="persona-option-check" />
                              )}
                            </button>
                          );
                        })}
                      </div>
                    )}
                  </div>

                  <button type="submit" className="btn-primary" disabled={loading || !input.trim()}>
                    <Send size={15} />
                    <span>{loading ? "Thinking..." : "Send"}</span>
                  </button>
                </div>
              </form>
            </div>
          </div>
        )}

        {activeTab === "citations" && (
          <CitationsView
            assistantMessages={assistantMessages}
            selectedMessage={selectedCitationMessage}
            onSelectMessage={handleSelectCitationMessage}
            highlightedCitationId={selectedCitationTargetId}
            onInspectGraphNode={handleInspectGraphNode}
            onGoToChat={() => setActiveTab("chat")}
          />
        )}

        {activeTab === "graph" && (
          <KnowledgeGraphView
            assistantMessages={assistantMessages}
            selectedMessage={selectedCitationMessage}
            onSelectMessage={handleSelectCitationMessage}
            graphMode={graphMode}
            onChangeGraphMode={handleChangeGraphMode}
            graphData={graphData}
            loading={graphLoading}
            error={graphError}
            selectedNodeId={selectedGraphNodeId}
            onSelectNode={setSelectedGraphNodeId}
            onReload={loadGraph}
            onGoToChat={() => setActiveTab("chat")}
          />
          )}

        {activeTab === "roles" && (
          <RolesView
            personas={personas}
            activePersonaId={activePersona?.id || selectedPersonaId}
            onUsePersona={(personaId) => {
              setSelectedPersonaId(personaId);
              setActiveTab("chat");
            }}
          />
        )}
        </ErrorBoundary>
      </main>
    </div>
  );
}

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  Box,
  Check,
  ChevronUp,
  Compass,
  FileText,
  Headphones,
  History,
  Megaphone,
  MessageSquare,
  Network,
  Package,
  PlusCircle,
  Send,
  Shield,
  ShoppingBag,
  Sparkles,
  Square,
  Trash2,
  TrendingUp,
  User,
  Users,
} from "lucide-react";
import {
  createThread,
  deleteThread,
  fetchHealth,
  fetchKnowledgeGraph,
  fetchPdfDocuments,
  fetchPersonas,
  fetchThreadMessages,
  fetchThreads,
  getApiBaseUrl,
  resetPersonaSkills,
  sendChatQuestionStream,
  updatePersonaSkills,
} from "./api.js";
import ChatMessage from "./components/ChatMessage.jsx";
import CitationsView from "./components/CitationsView.jsx";
import DocumentsView from "./components/DocumentsView.jsx";
import ErrorBoundary from "./components/ErrorBoundary.jsx";
import ExecutionTimeline from "./components/ExecutionTimeline.jsx";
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
  compass: Compass,
  "trending-up": TrendingUp,
  users: Users,
  package: Package,
  box: Box,
  megaphone: Megaphone,
  shield: Shield,
  headphones: Headphones,
  "shopping-bag": ShoppingBag,
  user: User,
};

function PersonaIcon({ iconKey, size = 14 }) {
  const IconComp = PERSONA_ICONS[iconKey] || Compass;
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

function parseRoute(pathname) {
  let parts = [];
  try {
    parts = String(pathname || "/")
      .split("/")
      .filter(Boolean)
      .map((seg) => decodeURIComponent(seg));
  } catch {
    parts = [];
  }
  const head = (parts[0] || "").toLowerCase();
  if (head === "documents") return { tab: "documents", personaId: null, skillName: null };
  if (head === "citations") return { tab: "citations", personaId: null, skillName: null };
  if (head === "graph") return { tab: "graph", personaId: null, skillName: null };
  if (head === "personas") {
    return {
      tab: "roles",
      personaId: parts[1] || null,
      skillName: parts[1] && parts[2] ? parts[2] : null,
    };
  }
  return { tab: "chat", personaId: null, skillName: null };
}

function buildRoutePath(tab, personaId = null, skillName = null) {
  if (tab === "documents") return "/documents";
  if (tab === "citations") return "/citations";
  if (tab === "graph") return "/graph";
  if (tab === "roles") {
    if (personaId && skillName) {
      return `/personas/${encodeURIComponent(personaId)}/${encodeURIComponent(skillName)}`;
    }
    if (personaId) {
      return `/personas/${encodeURIComponent(personaId)}`;
    }
    return "/personas";
  }
  return "/chat";
}

export default function App() {
  const initialRoute =
    typeof window !== "undefined"
      ? parseRoute(window.location.pathname)
      : { tab: "chat", personaId: null, skillName: null };
  const [activeTab, setActiveTab] = useState(initialRoute.tab);
  const [routePersonaId, setRoutePersonaId] = useState(initialRoute.personaId);
  const [routeSkillName, setRouteSkillName] = useState(initialRoute.skillName);

  const navigateTo = useCallback((tab, personaId = null, skillName = null, replace = false) => {
    setActiveTab(tab);
    setRoutePersonaId(personaId);
    setRouteSkillName(skillName);
    if (typeof window !== "undefined" && window.history) {
      const nextPath = buildRoutePath(tab, personaId, skillName);
      if (window.location.pathname !== nextPath) {
        if (replace) {
          window.history.replaceState(null, "", nextPath);
        } else {
          window.history.pushState(null, "", nextPath);
        }
      }
    }
  }, []);

  useEffect(() => {
    if (typeof window === "undefined") return undefined;
    function handlePopState() {
      const next = parseRoute(window.location.pathname);
      setActiveTab(next.tab);
      setRoutePersonaId(next.personaId);
      setRouteSkillName(next.skillName);
    }
    window.addEventListener("popstate", handlePopState);
    return () => window.removeEventListener("popstate", handlePopState);
  }, []);
  const [threads, setThreads] = useState([]);
  const [threadsLoading, setThreadsLoading] = useState(true);
  const [threadsError, setThreadsError] = useState(null);
  const [activeThreadId, setActiveThreadId] = useState(null);
  const [messagesLoading, setMessagesLoading] = useState(false);

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [sendingThreadId, setSendingThreadId] = useState(null);
  const [liveEvents, setLiveEvents] = useState([]);
  const [liveStreamAnswer, setLiveStreamAnswer] = useState("");
  const [livePersonaName, setLivePersonaName] = useState("");

  const [personas, setPersonas] = useState([]);
  const [availableSkills, setAvailableSkills] = useState([]);
  const [documentsCount, setDocumentsCount] = useState(0);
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
  const streamAbortRef = useRef(null);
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

    fetchPdfDocuments()
      .then((res) => {
        setDocumentsCount(Array.isArray(res?.documents) ? res.documents.length : 0);
      })
      .catch(() => {
        // Non-fatal: count updates when Documents tab loads.
      });

    fetchPersonas()
      .then((res) => {
        const list = Array.isArray(res?.personas) ? res.personas : [];
        setPersonas(list);
        setAvailableSkills(Array.isArray(res?.available_skills) ? res.available_skills : []);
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
    navigateTo("chat");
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
      navigateTo("chat");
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
    const abortController = new AbortController();
    streamAbortRef.current = abortController;
    setLiveEvents([]);
    setLiveStreamAnswer("");
    setLivePersonaName(activePersona?.name || "");
    let streamThreadId = targetThreadId;
    const collectedTimeline = [];

    try {
      const response = await sendChatQuestionStream(
        {
          question,
          threadId: targetThreadId,
          history: historyPayload,
          clientRequestId,
          persona: activePersona?.id || undefined,
        },
        {
          signal: abortController.signal,
          onEvent: (ev) => {
            if (ev.event_type === "request.accepted" && ev.data?.thread_id) {
              const acceptedTid = ev.data.thread_id;
              if (!deletedThreadIdsRef.current.has(acceptedTid) && activeThreadRef.current === streamThreadId) {
                streamThreadId = acceptedTid;
                activeThreadRef.current = acceptedTid;
                setActiveThreadId(acceptedTid);
                setSendingThreadId(acceptedTid);
              }
            }
            const onStreamView =
              activeThreadRef.current === streamThreadId ||
              activeThreadRef.current === targetThreadId;
            if (ev.event_type === "answer.token" && ev.data?.delta) {
              if (onStreamView) {
                setLiveStreamAnswer((prev) => prev + ev.data.delta);
              }
              return;
            }
            if (ev.event_type !== "request.completed") {
              collectedTimeline.push(ev);
              if (onStreamView) {
                setLiveEvents((prev) => [...prev, ev]);
              }
            }
          },
        }
      );

      if (!response) {
        throw new Error("Stream ended before returning a completed response.");
      }

      const resolvedThreadId = response.thread_id || targetThreadId;
      const isDeleted = Boolean(resolvedThreadId && deletedThreadIdsRef.current.has(resolvedThreadId));
      const stillOnSubmittingView =
        activeThreadRef.current === targetThreadId ||
        (resolvedThreadId && activeThreadRef.current === resolvedThreadId);

      if (!isDeleted && resolvedThreadId && stillOnSubmittingView) {
        activeThreadRef.current = resolvedThreadId;
        setActiveThreadId(resolvedThreadId);
      }

      const mergedTimeline =
        Array.isArray(response.execution_timeline) && response.execution_timeline.length > 0
          ? response.execution_timeline
          : collectedTimeline;

      const assistantMsg = {
        id: `${Date.now()}-a`,
        role: "assistant",
        content: response.answer || "No answer returned.",
        data: { ...response, execution_timeline: mergedTimeline },
      };
      if (!isDeleted && stillOnSubmittingView) {
        setMessages((prev) => [...prev, assistantMsg]);
        setSelectedCitationMsgId(assistantMsg.id);
      }

      refreshThreads().catch(() => {
        // Non-fatal sidebar metadata refresh
      });
    } catch (err) {
      if (err?.name === "AbortError") {
        const cancelMsg = {
          id: `${Date.now()}-c`,
          role: "assistant",
          content: "Generation stopped.",
          data: { execution_timeline: collectedTimeline },
        };
        if (activeThreadRef.current === targetThreadId) {
          setMessages((prev) => [...prev, cancelMsg]);
        }
      } else {
        const errMsg = {
          id: `${Date.now()}-e`,
          role: "assistant",
          content: "Unable to complete your request.",
          error: err.message,
          data: { execution_timeline: collectedTimeline },
        };
        const isDeleted = Boolean(targetThreadId && deletedThreadIdsRef.current.has(targetThreadId));
        if (!isDeleted && activeThreadRef.current === targetThreadId) {
          setMessages((prev) => [...prev, errMsg]);
        }
      }
    } finally {
      streamAbortRef.current = null;
      setLoading(false);
      setSendingThreadId(null);
      setLiveEvents([]);
      setLiveStreamAnswer("");
      setLivePersonaName("");
      sendInFlightRef.current = false;
    }
  }

  function handleCancelStream() {
    if (streamAbortRef.current) {
      streamAbortRef.current.abort();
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
    navigateTo("citations");
  }

  function handleSelectCitationMessage(messageId) {
    setSelectedCitationMsgId(messageId);
    setSelectedCitationTargetId(null);
  }

  function handleInspectGraphNode(nodeId) {
    setSelectedGraphNodeId(nodeId);
    setGraphMode("query");
    navigateTo("graph");
  }

  function handleChangeGraphMode(nextMode) {
    setGraphMode(nextMode);
    if (nextMode === "full" && !graphData && !graphLoading && !graphError) {
      loadGraph();
    }
  }

  const VIEW_META = {
    chat: {
      title: "Chat",
      subtitle: "Ask questions across PostgreSQL & Neo4j AuraDB with LangGraph and Groq.",
    },
    citations: {
      title: "Citations",
      subtitle: "Inspect grounded tables, columns, foreign keys, and SQL for each response.",
    },
    graph: {
      title: "Knowledge Graph",
      subtitle: "Explore the live Neo4j AuraDB query subgraph or full database schema.",
    },
    roles: {
      title: "Personas",
      subtitle: "Browse domain personas, drill into skills, and inspect unlocked tools.",
    },
    documents: {
      title: "Documents",
      subtitle: "Upload and manage PDF files indexed in ChromaDB for hybrid BM25 + vector search.",
    },
  };
  const currentViewMeta = VIEW_META[activeTab] || VIEW_META.chat;

  return (
    <div className="dashboard-shell">
      <aside className="app-sidebar" aria-label="Workspace navigation">
        <div className="sidebar-brand">
          <div className="brand-icon">
            <Sparkles size={17} />
          </div>
          <div className="sidebar-brand-text">
            <h1>E-commerce RAG</h1>
            <span>Hybrid Graph + SQL</span>
          </div>
        </div>

        <button type="button" className="sidebar-new-chat" onClick={handleNewChat}>
          <PlusCircle size={15} />
          <span>New Chat</span>
        </button>

        <nav className="nav-tabs" aria-label="Primary navigation">
          <button
            type="button"
            className={`nav-tab ${activeTab === "chat" ? "nav-tab-active" : ""}`}
            onClick={() => navigateTo("chat")}
          >
            <MessageSquare size={15} />
            <span className="nav-tab-label">Chat</span>
            {messages.length > 0 && <span className="tab-badge">{messages.length}</span>}
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "citations" ? "nav-tab-active" : ""}`}
            onClick={() => navigateTo("citations")}
          >
            <BookOpen size={15} />
            <span className="nav-tab-label">Citations</span>
            {assistantMessages.length > 0 && (
              <span className="tab-badge">{assistantMessages.length}</span>
            )}
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "graph" ? "nav-tab-active" : ""}`}
            onClick={() => navigateTo("graph")}
          >
            <Network size={15} />
            <span className="nav-tab-label">Knowledge Graph</span>
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "roles" ? "nav-tab-active" : ""}`}
            onClick={() => navigateTo("roles")}
          >
            <Compass size={15} />
            <span className="nav-tab-label">Personas</span>
            {personas.length > 0 && <span className="tab-badge">{personas.length}</span>}
          </button>
          <button
            type="button"
            className={`nav-tab ${activeTab === "documents" ? "nav-tab-active" : ""}`}
            onClick={() => navigateTo("documents")}
          >
            <FileText size={15} />
            <span className="nav-tab-label">Documents</span>
            {documentsCount > 0 && <span className="tab-badge">{documentsCount}</span>}
          </button>
        </nav>

        <div className="sidebar-divider" />

        <div className="threads-section" aria-label="Conversation history">
          <div className="threads-sidebar-head">
            <span className="threads-title">
              <History size={13} />
              Conversations
            </span>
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
                const isActive = t.thread_id === activeThreadId && activeTab === "chat";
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
        </div>

        <div className="sidebar-footer">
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
        </div>
      </aside>

      <div className="content-pane">
        <header className="top-bar">
          <div>
            <h2>{currentViewMeta.title}</h2>
            <p className="subtitle">{currentViewMeta.subtitle}</p>
          </div>
        </header>

        <main className="dashboard-main">
          <ErrorBoundary onReset={() => navigateTo("chat")}>
            {activeTab === "chat" && (
            <div className="chat-workspace">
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
                        <div className="msg-bubble msg-assistant live-streaming-bubble">
                          <div className="msg-header">
                            <div className="msg-role-group">
                              <span className="msg-role">Assistant</span>
                              {livePersonaName && (
                                <span className="persona-badge">{livePersonaName}</span>
                              )}
                            </div>
                          </div>
                          <ExecutionTimeline events={liveEvents} isStreaming={true} />
                          {liveStreamAnswer ? (
                            <p className="msg-text">{liveStreamAnswer}</p>
                          ) : (
                            <div className="live-waiting-hint">
                              <span className="spinner" aria-hidden="true" />
                              <span>Working through authorized tools...</span>
                            </div>
                          )}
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
                      aria-label="Select intelligence persona"
                      title={activePersona?.description || "Select persona before sending"}
                    >
                      <PersonaIcon iconKey={activePersona?.icon} size={14} />
                      <span>{activePersona ? activePersona.name : "Persona"}</span>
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
                        <div className="persona-menu-header">Select domain intelligence persona</div>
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

                  {loading ? (
                    <button type="button" className="btn-secondary" onClick={handleCancelStream}>
                      <Square size={14} />
                      <span>Stop</span>
                    </button>
                  ) : (
                    <button type="submit" className="btn-primary" disabled={!input.trim()}>
                      <Send size={15} />
                      <span>Send</span>
                    </button>
                  )}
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
            onGoToChat={() => navigateTo("chat")}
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
            onGoToChat={() => navigateTo("chat")}
          />
          )}

        {activeTab === "documents" && (
          <DocumentsView
            onDocumentsCountChange={setDocumentsCount}
            onAskAboutDocument={(doc) => {
              const overall = personas.find((p) => p.id === "overall_bi");
              if (overall) setSelectedPersonaId(overall.id);
              setInput(`Summarize key facts from the uploaded PDF "${doc.filename}" with page citations.`);
              navigateTo("chat");
            }}
          />
        )}

        {activeTab === "roles" && (
          <RolesView
            personas={personas}
            availableSkills={availableSkills}
            activePersonaId={activePersona?.id || selectedPersonaId}
            selectedPersonaId={routePersonaId}
            selectedSkillName={routeSkillName}
            onSelectPersona={(personaId) => navigateTo("roles", personaId, null)}
            onSelectSkill={(personaId, skillName) => navigateTo("roles", personaId, skillName)}
            onBackToPersonas={() => navigateTo("roles")}
            onBackToSkills={(personaId) => navigateTo("roles", personaId, null)}
            onUpdatePersonaSkills={async (personaId, skillNames) => {
              const updated = await updatePersonaSkills(personaId, skillNames);
              setPersonas((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
              return updated;
            }}
            onResetPersonaSkills={async (personaId) => {
              const updated = await resetPersonaSkills(personaId);
              setPersonas((prev) => prev.map((p) => (p.id === updated.id ? updated : p)));
              return updated;
            }}
            onUsePersona={(personaId) => {
              setSelectedPersonaId(personaId);
              navigateTo("chat");
            }}
          />
        )}
        </ErrorBoundary>
      </main>
      </div>
    </div>
  );
}

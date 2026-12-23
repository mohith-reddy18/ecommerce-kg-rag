const DEV_FALLBACK_API_BASE_URL = "http://127.0.0.1:8000";

export function getApiBaseUrl() {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (configured && configured.trim()) {
    return configured.trim().replace(/\/+$/, "");
  }
  if (import.meta.env.DEV) {
    return DEV_FALLBACK_API_BASE_URL;
  }
  // In production, require VITE_API_BASE_URL or use same-origin relative /api routes.
  return "";
}

async function requestJson(path, options = {}, contextLabel = "request") {
  const baseUrl = getApiBaseUrl();
  const url = `${baseUrl}${path}`;
  let response;
  try {
    response = await fetch(url, {
      ...options,
      credentials: "include",
      headers: {
        ...(options.body ? { "Content-Type": "application/json" } : {}),
        ...(options.headers || {}),
      },
    });
  } catch {
    throw new Error(
      `Cannot reach backend${baseUrl ? ` at ${baseUrl}` : ""}. Make sure the FastAPI server is running.`
    );
  }

  const text = await response.text();
  if (!text) {
    if (!response.ok) {
      throw new Error(`${contextLabel} failed (HTTP ${response.status}).`);
    }
    return {};
  }

  let data;
  try {
    data = JSON.parse(text);
  } catch {
    throw new Error(`Backend returned invalid JSON for ${contextLabel} (HTTP ${response.status}).`);
  }

  if (!response.ok) {
    const detail = data?.detail || `${contextLabel} failed (HTTP ${response.status}).`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }

  return data;
}

export async function fetchHealth() {
  return requestJson("/api/health", { method: "GET" }, "Health check");
}

export async function fetchPersonas() {
  return requestJson("/api/personas", { method: "GET" }, "Load personas");
}

export async function fetchKnowledgeGraph() {
  return requestJson("/api/graph", { method: "GET" }, "Knowledge Graph load");
}

export async function fetchThreads() {
  return requestJson("/api/threads", { method: "GET" }, "Load conversations");
}

export async function createThread(title = null) {
  return requestJson(
    "/api/threads",
    {
      method: "POST",
      body: JSON.stringify(title ? { title } : {}),
    },
    "Create conversation"
  );
}

export async function fetchThreadMessages(threadId) {
  if (!threadId) {
    throw new Error("Missing conversation thread ID.");
  }
  return requestJson(
    `/api/threads/${encodeURIComponent(threadId)}/messages`,
    { method: "GET" },
    "Load messages"
  );
}

export async function deleteThread(threadId) {
  if (!threadId) {
    throw new Error("Missing conversation thread ID.");
  }
  return requestJson(
    `/api/threads/${encodeURIComponent(threadId)}`,
    { method: "DELETE" },
    "Delete conversation"
  );
}

export async function sendChatQuestion(questionOrPayload, history = []) {
  const payload =
    typeof questionOrPayload === "object" && questionOrPayload !== null
      ? questionOrPayload
      : { question: questionOrPayload, history };

  const trimmed = (payload.question || "").trim();
  if (!trimmed) {
    throw new Error("Please enter a question.");
  }

  const body = {
    question: trimmed,
    history: Array.isArray(payload.history) ? payload.history : [],
  };
  if (payload.threadId) {
    body.thread_id = payload.threadId;
  }
  if (payload.clientRequestId) {
    body.client_request_id = payload.clientRequestId;
  }
  if (payload.persona) {
    body.persona = payload.persona;
  }

  return requestJson(
    "/api/chat",
    {
      method: "POST",
      body: JSON.stringify(body),
    },
    "Chat request"
  );
}

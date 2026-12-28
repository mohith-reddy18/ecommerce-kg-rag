const DEV_FALLBACK_API_BASE_URL = "http://127.0.0.1:8000";
const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1"]);

function alignDevLoopbackHost(rawUrl) {
  if (!import.meta.env.DEV || typeof window === "undefined") {
    return rawUrl;
  }
  try {
    const parsed = new URL(rawUrl);
    const pageHost = window.location.hostname;
    if (
      LOOPBACK_HOSTS.has(parsed.hostname) &&
      LOOPBACK_HOSTS.has(pageHost) &&
      parsed.hostname !== pageHost
    ) {
      // Chrome treats localhost and 127.0.0.1 as different sites and drops SameSite=Lax cookies.
      parsed.hostname = pageHost;
      return parsed.toString().replace(/\/+$/, "");
    }
  } catch {
    return rawUrl;
  }
  return rawUrl;
}

export function getApiBaseUrl() {
  const configured = import.meta.env.VITE_API_BASE_URL;
  if (configured && configured.trim()) {
    return alignDevLoopbackHost(configured.trim().replace(/\/+$/, ""));
  }
  if (import.meta.env.DEV) {
    return alignDevLoopbackHost(DEV_FALLBACK_API_BASE_URL);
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

export async function updatePersonaSkills(personaId, skillNames) {
  if (!personaId) {
    throw new Error("Missing persona ID.");
  }
  return requestJson(
    `/api/personas/${encodeURIComponent(personaId)}/skills`,
    {
      method: "PUT",
      body: JSON.stringify({ skill_names: Array.isArray(skillNames) ? skillNames : [] }),
    },
    "Update persona skills"
  );
}

export async function resetPersonaSkills(personaId) {
  if (!personaId) {
    throw new Error("Missing persona ID.");
  }
  return requestJson(
    `/api/personas/${encodeURIComponent(personaId)}/skills`,
    { method: "DELETE" },
    "Reset persona skills"
  );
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

export async function sendChatQuestionStream(payload, { onEvent, signal } = {}) {
  const trimmed = (payload?.question || "").trim();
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

  const baseUrl = getApiBaseUrl();
  const url = `${baseUrl}/api/chat/stream`;
  let response;
  try {
    response = await fetch(url, {
      method: "POST",
      credentials: "include",
      headers: {
        "Content-Type": "application/json",
        Accept: "text/event-stream",
      },
      body: JSON.stringify(body),
      signal,
    });
  } catch (err) {
    if (err?.name === "AbortError") {
      throw err;
    }
    throw new Error(
      `Cannot reach backend${baseUrl ? ` at ${baseUrl}` : ""}. Make sure the FastAPI server is running.`
    );
  }

  if (!response.ok) {
    let detail = `Chat stream failed (HTTP ${response.status}).`;
    try {
      const txt = await response.text();
      if (txt) {
        const parsed = JSON.parse(txt);
        detail = parsed?.detail || detail;
      }
    } catch {
      // keep default error detail
    }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }

  if (!response.body) {
    throw new Error("Streaming is not supported by this browser response.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResponse = null;
  let streamError = null;
  const seenEventIds = new Set();

  function processSseBlock(rawBlock) {
    const dataLines = rawBlock
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart());
    if (dataLines.length === 0) return;

    let eventObj;
    try {
      eventObj = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }

    if (eventObj.event_id && seenEventIds.has(eventObj.event_id)) {
      return;
    }
    if (eventObj.event_id) {
      seenEventIds.add(eventObj.event_id);
    }

    if (typeof onEvent === "function") {
      onEvent(eventObj);
    }

    if (eventObj.event_type === "request.completed" && eventObj.data?.response) {
      finalResponse = eventObj.data.response;
    } else if (eventObj.event_type === "request.failed") {
      streamError = eventObj.data?.error || "Request failed during execution.";
    }
  }

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    // Normalize CRLF/CR to LF while preserving a trailing '\r' across chunk boundaries.
    const endsWithCR = buffer.endsWith("\r");
    if (endsWithCR) {
      buffer = buffer.slice(0, -1).replace(/\r\n/g, "\n").replace(/\r/g, "\n") + "\r";
    } else {
      buffer = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    }

    let sepIndex = buffer.indexOf("\n\n");
    while (sepIndex !== -1) {
      const rawBlock = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);
      sepIndex = buffer.indexOf("\n\n");
      processSseBlock(rawBlock);
    }
  }

  // Flush trailing UTF-8 multibyte bytes and any final SSE block missing trailing blank line.
  buffer = (buffer + decoder.decode()).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  let sepIndex = buffer.indexOf("\n\n");
  while (sepIndex !== -1) {
    const rawBlock = buffer.slice(0, sepIndex);
    buffer = buffer.slice(sepIndex + 2);
    sepIndex = buffer.indexOf("\n\n");
    processSseBlock(rawBlock);
  }
  if (buffer.trim()) {
    processSseBlock(buffer);
  }

  if (streamError) {
    throw new Error(streamError);
  }
  return finalResponse;
}

async function apiFetch(path, options = {}) {
  const baseUrl = getApiBaseUrl();
  try {
    return await fetch(`${baseUrl}${path}`, {
      ...options,
      credentials: "include",
    });
  } catch {
    throw new Error(
      `Cannot reach backend${baseUrl ? ` at ${baseUrl}` : ""}. Make sure the FastAPI server is running.`
    );
  }
}

export async function fetchPdfDocuments() {
  const response = await apiFetch("/api/pdfs");
  if (!response.ok) {
    let detail = `Failed to fetch PDF documents (HTTP ${response.status}).`;
    try {
      const parsed = await response.json();
      detail = parsed?.detail || detail;
    } catch {
      // keep default
    }
    throw new Error(detail);
  }
  return response.json();
}

export async function deletePdfDocument(documentId) {
  const response = await apiFetch(`/api/pdfs/${encodeURIComponent(documentId)}`, {
    method: "DELETE",
  });
  if (!response.ok) {
    let detail = `Failed to delete PDF (HTTP ${response.status}).`;
    try {
      const parsed = await response.json();
      detail = parsed?.detail || detail;
    } catch {
      // keep default
    }
    throw new Error(detail);
  }
  return response.json();
}

export async function uploadPdfDocumentsStream(files, { onEvent } = {}) {
  const formData = new FormData();
  for (const file of files) {
    formData.append("files", file);
  }
  const response = await apiFetch("/api/pdfs/upload/stream", {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    let detail = `PDF upload failed (HTTP ${response.status}).`;
    try {
      const parsed = await response.json();
      detail = parsed?.detail || detail;
    } catch {
      // keep default
    }
    throw new Error(detail);
  }
  if (!response.body) {
    throw new Error("Streaming is not supported by this browser response.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let finalResults = [];
  let streamError = null;
  const seenEventIds = new Set();

  function processBlock(rawBlock) {
    const dataLines = rawBlock
      .split("\n")
      .filter((line) => line.startsWith("data:"))
      .map((line) => line.slice(5).trimStart());
    if (dataLines.length === 0) return;
    let eventObj;
    try {
      eventObj = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }
    if (eventObj.event_id && seenEventIds.has(eventObj.event_id)) {
      return;
    }
    if (eventObj.event_id) {
      seenEventIds.add(eventObj.event_id);
    }
    if (typeof onEvent === "function") {
      onEvent(eventObj);
    }
    if (eventObj.event_type === "request.completed" && Array.isArray(eventObj.data?.results)) {
      finalResults = eventObj.data.results;
    } else if (eventObj.event_type === "request.failed") {
      streamError = eventObj.data?.error || "PDF ingestion failed.";
    }
  }

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const endsWithCR = buffer.endsWith("\r");
    if (endsWithCR) {
      buffer = buffer.slice(0, -1).replace(/\r\n/g, "\n").replace(/\r/g, "\n") + "\r";
    } else {
      buffer = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
    }
    let sepIndex = buffer.indexOf("\n\n");
    while (sepIndex !== -1) {
      const rawBlock = buffer.slice(0, sepIndex);
      buffer = buffer.slice(sepIndex + 2);
      sepIndex = buffer.indexOf("\n\n");
      processBlock(rawBlock);
    }
  }
  buffer = (buffer + decoder.decode()).replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  let sepIndex = buffer.indexOf("\n\n");
  while (sepIndex !== -1) {
    const rawBlock = buffer.slice(0, sepIndex);
    buffer = buffer.slice(sepIndex + 2);
    sepIndex = buffer.indexOf("\n\n");
    processBlock(rawBlock);
  }
  if (buffer.trim()) processBlock(buffer);
  if (streamError) {
    throw new Error(streamError);
  }
  return finalResults;
}

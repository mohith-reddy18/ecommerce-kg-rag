import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  CheckCircle2,
  Database,
  FileText,
  HardDrive,
  Layers,
  Loader2,
  MessageSquare,
  RefreshCw,
  ScanText,
  Search,
  ShieldCheck,
  Sparkles,
  Trash2,
  Upload,
  X,
} from "lucide-react";
import { deletePdfDocument, fetchPdfDocuments, uploadPdfDocumentsStream } from "../api.js";

function formatBytes(bytes) {
  const num = Number(bytes) || 0;
  if (num < 1024) return `${num} B`;
  if (num < 1024 * 1024) return `${(num / 1024).toFixed(1)} KB`;
  return `${(num / (1024 * 1024)).toFixed(2)} MB`;
}

function formatUploadedAt(isoStr) {
  if (!isoStr) return "";
  const dt = new Date(isoStr);
  if (Number.isNaN(dt.getTime())) return "";
  return dt.toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

const PDF_STAGE_LABELS = {
  "pdf.upload_accepted": "Upload accepted",
  "pdf.extraction_started": "Extracting PDF pages",
  "pdf.ocr_started": "Running OCR on scanned/image pages",
  "pdf.ocr_completed": "OCR finished",
  "pdf.extraction_completed": "Text extraction complete",
  "pdf.chunking_completed": "Chunked with overlap",
  "pdf.embedding_started": "Generating embeddings",
  "pdf.embedding_completed": "Embeddings ready",
  "pdf.indexing_started": "Indexing in ChromaDB",
  "pdf.indexing_completed": "Stored in ChromaDB",
  "pdf.upload_completed": "Completed",
  "pdf.upload_failed": "Failed",
};

const DOC_BAR_PALETTES = [
  "doc-tone-sky",
  "doc-tone-indigo",
  "doc-tone-mint",
  "doc-tone-amber",
  "doc-tone-rose",
];

function methodLabel(method) {
  if (method === "ocr") return "OCR";
  if (method === "digital+ocr") return "Digital + OCR";
  if (method === "gemini_vision") return "Vision OCR";
  if (method === "digital+gemini_vision") return "Digital + Vision";
  return "Digital";
}

export default function DocumentsView({ onDocumentsCountChange, onAskAboutDocument }) {
  const [documents, setDocuments] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [ephemeralWarning, setEphemeralWarning] = useState(false);

  const [uploading, setUploading] = useState(false);
  const [uploadTotalFiles, setUploadTotalFiles] = useState(0);
  const [uploadDoneFiles, setUploadDoneFiles] = useState(0);
  const [progressEvents, setProgressEvents] = useState([]);
  const [uploadResults, setUploadResults] = useState([]);
  const [dragActive, setDragActive] = useState(false);
  const [deletingId, setDeletingId] = useState(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState(null);
  const [searchQuery, setSearchQuery] = useState("");

  const fileInputRef = useRef(null);

  const loadDocuments = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const data = await fetchPdfDocuments();
      const list = Array.isArray(data?.documents) ? data.documents : [];
      setDocuments(list);
      setEphemeralWarning(Boolean(data?.ephemeral_storage_warning));
      if (typeof onDocumentsCountChange === "function") {
        onDocumentsCountChange(list.length);
      }
    } catch (err) {
      setError(err?.message || "Failed to load indexed PDF documents.");
    } finally {
      setLoading(false);
    }
  }, [onDocumentsCountChange]);

  useEffect(() => {
    loadDocuments();
  }, [loadDocuments]);

  const stats = useMemo(() => {
    let totalPages = 0;
    let totalChunks = 0;
    let totalBytes = 0;
    for (const d of documents) {
      totalPages += Number(d.page_count) || 0;
      totalChunks += Number(d.chunk_count) || 0;
      totalBytes += Number(d.size_bytes) || 0;
    }
    return { totalDocs: documents.length, totalPages, totalChunks, totalBytes };
  }, [documents]);

  const filteredDocuments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return documents;
    return documents.filter(
      (d) =>
        String(d.filename || "").toLowerCase().includes(q) ||
        String(d.document_id || "").toLowerCase().includes(q) ||
        (d.extraction_methods || []).some((m) => String(m).toLowerCase().includes(q))
    );
  }, [documents, searchQuery]);

  const handleFiles = useCallback(
    async (fileList) => {
      const files = Array.from(fileList || []).filter((f) => f && f.name);
      if (files.length === 0) return;
      const nonPdf = files.find((f) => !f.name.toLowerCase().endsWith(".pdf"));
      if (nonPdf) {
        setError(`Only PDF files are supported (got '${nonPdf.name}').`);
        return;
      }

      setUploading(true);
      setUploadTotalFiles(files.length);
      setUploadDoneFiles(0);
      setError(null);
      setProgressEvents([]);
      setUploadResults([]);

      try {
        const results = await uploadPdfDocumentsStream(files, {
          onEvent: (ev) => {
            if (!ev || !ev.event_type || !ev.event_type.startsWith("pdf.")) return;
            setProgressEvents((prev) => [...prev.slice(-49), ev]);
            if (ev.event_type === "pdf.upload_completed" || ev.event_type === "pdf.upload_failed") {
              setUploadDoneFiles((c) => c + 1);
            }
          },
        });
        setUploadResults(Array.isArray(results) ? results : []);
        await loadDocuments();
      } catch (err) {
        setError(err?.message || "PDF upload failed.");
      } finally {
        setUploading(false);
        if (fileInputRef.current) {
          fileInputRef.current.value = "";
        }
      }
    },
    [loadDocuments]
  );

  const handleDelete = async (doc) => {
    if (!doc?.document_id) return;
    setDeletingId(doc.document_id);
    setError(null);
    try {
      await deletePdfDocument(doc.document_id);
      setConfirmDeleteId(null);
      setDocuments((prev) => {
        const next = prev.filter((d) => d.document_id !== doc.document_id);
        if (typeof onDocumentsCountChange === "function") {
          onDocumentsCountChange(next.length);
        }
        return next;
      });
    } catch (err) {
      setError(err?.message || `Failed to delete '${doc.filename}'.`);
    } finally {
      setDeletingId(null);
    }
  };

  const progressPct =
    uploadTotalFiles > 0 ? Math.min(100, Math.round((uploadDoneFiles / uploadTotalFiles) * 100)) : 0;

  return (
    <div className="pdf-page" aria-label="PDF document knowledge base">
      {/* Top KPI Summary Strip */}
      <div className="pdf-kpi-grid">
        <div className="pdf-kpi-card">
          <div className="pdf-kpi-icon pdf-kpi-blue">
            <FileText size={17} />
          </div>
          <div className="pdf-kpi-copy">
            <span className="pdf-kpi-label">Documents</span>
            <strong className="pdf-kpi-value">{stats.totalDocs}</strong>
          </div>
        </div>
        <div className="pdf-kpi-card">
          <div className="pdf-kpi-icon pdf-kpi-indigo">
            <BookOpen size={17} />
          </div>
          <div className="pdf-kpi-copy">
            <span className="pdf-kpi-label">Total Pages</span>
            <strong className="pdf-kpi-value">{stats.totalPages}</strong>
          </div>
        </div>
        <div className="pdf-kpi-card">
          <div className="pdf-kpi-icon pdf-kpi-mint">
            <Database size={17} />
          </div>
          <div className="pdf-kpi-copy">
            <span className="pdf-kpi-label">ChromaDB Chunks</span>
            <strong className="pdf-kpi-value">{stats.totalChunks}</strong>
          </div>
        </div>
        <div className="pdf-kpi-card">
          <div className="pdf-kpi-icon pdf-kpi-amber">
            <HardDrive size={17} />
          </div>
          <div className="pdf-kpi-copy">
            <span className="pdf-kpi-label">Storage Used</span>
            <strong className="pdf-kpi-value">{formatBytes(stats.totalBytes)}</strong>
          </div>
        </div>
      </div>

      {ephemeralWarning && (
        <div className="pdf-alert pdf-alert-warn" role="alert">
          <AlertCircle size={16} />
          <div>
            <strong>Ephemeral filesystem detected:</strong> <code>PDF_STORAGE_DIR</code> is not mounted on a persistent disk, so uploaded PDFs and ChromaDB vectors reset on Render restarts.
          </div>
        </div>
      )}

      {error && (
        <div className="pdf-alert pdf-alert-error" role="alert">
          <AlertCircle size={16} />
          <span className="pdf-alert-text">{error}</span>
          <button
            type="button"
            className="pdf-alert-close"
            onClick={() => setError(null)}
            aria-label="Dismiss error"
          >
            <X size={14} />
          </button>
        </div>
      )}

      {/* Upload Dropzone Card */}
      <section
        className={`pdf-upload-card ${dragActive ? "pdf-upload-card-active" : ""} ${uploading ? "pdf-upload-card-busy" : ""}`}
        onDragOver={(e) => {
          e.preventDefault();
          if (!uploading) setDragActive(true);
        }}
        onDragLeave={() => setDragActive(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragActive(false);
          if (!uploading) handleFiles(e.dataTransfer?.files);
        }}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf,application/pdf"
          multiple
          hidden
          onChange={(e) => handleFiles(e.target.files)}
        />
        <div className="pdf-upload-icon-ring">
          {uploading ? <Loader2 size={24} className="exec-spin" /> : <Upload size={24} />}
        </div>
        <h3 className="pdf-upload-title">
          {uploading
            ? `Indexing ${uploadDoneFiles}/${uploadTotalFiles} PDF${uploadTotalFiles === 1 ? "" : "s"}...`
            : "Upload PDF documents to your knowledge base"}
        </h3>
        <p className="pdf-upload-desc">
          Drag and drop one or multiple PDFs here, or click below to browse. Files are extracted, chunked with overlap, embedded via the shared model, and stored in persistent ChromaDB.
        </p>
        <div className="pdf-feature-pills">
          <span className="pdf-feature-pill">
            <FileText size={12} /> Digital PDFs
          </span>
          <span className="pdf-feature-pill">
            <ScanText size={12} /> Scanned &amp; OCR Fallback
          </span>
          <span className="pdf-feature-pill">
            <Layers size={12} /> Image-Heavy Pages
          </span>
          <span className="pdf-feature-pill">
            <ShieldCheck size={12} /> SHA-256 Deduplication
          </span>
        </div>
        <div className="pdf-upload-actions">
          <button
            type="button"
            className="btn-primary pdf-upload-btn"
            disabled={uploading}
            onClick={() => fileInputRef.current?.click()}
          >
            {uploading ? <Loader2 size={15} className="exec-spin" /> : <Upload size={15} />}
            {uploading ? "Processing..." : "Select PDF Files"}
          </button>
          <button
            type="button"
            className="pdf-refresh-btn"
            onClick={loadDocuments}
            disabled={loading || uploading}
          >
            <RefreshCw size={14} className={loading ? "exec-spin" : ""} />
            Refresh
          </button>
        </div>
        {uploading && (
          <div className="pdf-progress-track" aria-label="Upload progress">
            <div
              className={`pdf-progress-fill ${progressPct === 0 ? "pdf-progress-indeterminate" : ""}`}
              style={progressPct > 0 ? { width: `${progressPct}%` } : undefined}
            />
          </div>
        )}
      </section>

      {/* Live SSE Ingestion Progress */}
      {progressEvents.length > 0 && (
        <section className="pdf-panel-card">
          <div className="pdf-panel-head">
            <div className="pdf-panel-title-wrap">
              <Sparkles size={15} className="pdf-panel-accent" />
              <h3>Live Ingestion Activity</h3>
              <span className="pdf-count-chip">{progressEvents.length} events</span>
            </div>
            {!uploading && (
              <button
                type="button"
                className="pdf-link-btn"
                onClick={() => {
                  setProgressEvents([]);
                  setUploadResults([]);
                }}
              >
                Clear log
              </button>
            )}
          </div>
          <ul className="pdf-event-list">
            {progressEvents.map((ev, idx) => {
              const d = ev.data || {};
              const label = PDF_STAGE_LABELS[ev.event_type] || ev.event_type;
              return (
                <li key={`${ev.event_id || idx}`} className={`pdf-event-row pdf-ev-${ev.status}`}>
                  <span className="pdf-event-icon">
                    {ev.status === "failed" ? (
                      <AlertCircle size={13} />
                    ) : ev.status === "running" ? (
                      <Loader2 size={13} className="exec-spin" />
                    ) : (
                      <CheckCircle2 size={13} />
                    )}
                  </span>
                  <span className="pdf-event-label">{label}</span>
                  {d.filename && <span className="pdf-event-file">{d.filename}</span>}
                  {typeof d.total_pages === "number" && (
                    <span className="pdf-event-meta">{d.total_pages} page{d.total_pages === 1 ? "" : "s"}</span>
                  )}
                  {typeof d.chunk_count === "number" && (
                    <span className="pdf-event-meta">{d.chunk_count} chunk{d.chunk_count === 1 ? "" : "s"}</span>
                  )}
                  {typeof d.ocr_pages === "number" && (
                    <span className="pdf-event-meta">{d.ocr_pages} OCR page{d.ocr_pages === 1 ? "" : "s"}</span>
                  )}
                </li>
              );
            })}
          </ul>
        </section>
      )}

      {/* Upload Results Summary */}
      {uploadResults.length > 0 && (
        <div className="pdf-results-stack">
          {uploadResults.map((res, idx) => (
            <div
              key={`${res.document_id || res.filename}-${idx}`}
              className={`pdf-result-banner pdf-result-${res.status}`}
            >
              {res.status === "error" ? (
                <AlertCircle size={15} />
              ) : (
                <CheckCircle2 size={15} />
              )}
              <span>
                <strong>{res.filename}</strong>{" "}
                {res.status === "indexed"
                  ? `indexed — ${res.page_count} page${res.page_count === 1 ? "" : "s"}, ${res.chunk_count} chunk${res.chunk_count === 1 ? "" : "s"} stored in ChromaDB.`
                  : res.status === "duplicate"
                    ? "already indexed (identical SHA-256 content skipped)."
                    : `failed: ${res.message || "Unable to process PDF."}`}
              </span>
            </div>
          ))}
        </div>
      )}

      {/* Indexed Documents Library */}
      <section className="pdf-panel-card">
        <div className="pdf-panel-head">
          <div className="pdf-panel-title-wrap">
            <FileText size={16} className="pdf-panel-accent" />
            <h3>Indexed Documents</h3>
            <span className="pdf-count-chip">{documents.length}</span>
          </div>
          {documents.length > 0 && (
            <div className="pdf-search-box">
              <Search size={14} />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Filter by filename, ID, or OCR..."
                aria-label="Filter indexed PDFs"
              />
              {searchQuery && (
                <button
                  type="button"
                  className="pdf-search-clear"
                  onClick={() => setSearchQuery("")}
                  aria-label="Clear filter"
                >
                  <X size={13} />
                </button>
              )}
            </div>
          )}
        </div>

        {loading ? (
          <div className="pdf-empty-state">
            <Loader2 size={24} className="exec-spin pdf-empty-icon" />
            <p>Loading indexed PDF documents from ChromaDB...</p>
          </div>
        ) : documents.length === 0 ? (
          <div className="pdf-empty-state">
            <div className="pdf-empty-icon-box">
              <FileText size={24} />
            </div>
            <h4>No PDF documents indexed yet</h4>
            <p>
              Upload policies, supplier SLAs, manuals, or reports above. Once indexed, ask{" "}
              <strong>Overall Business Intelligence</strong> in Chat to search them alone or alongside PostgreSQL and Neo4j.
            </p>
          </div>
        ) : filteredDocuments.length === 0 ? (
          <div className="pdf-empty-state">
            <Search size={22} className="pdf-empty-icon" />
            <h4>No matching documents</h4>
            <p>No indexed PDFs match &ldquo;{searchQuery}&rdquo;.</p>
          </div>
        ) : (
          <div className="pdf-doc-list">
            {filteredDocuments.map((doc, idx) => {
              const toneClass = DOC_BAR_PALETTES[idx % DOC_BAR_PALETTES.length];
              const isConfirming = confirmDeleteId === doc.document_id;
              const isDeleting = deletingId === doc.document_id;
              return (
                <article key={doc.document_id} className={`pdf-doc-bar ${toneClass}`}>
                  <div className="pdf-doc-main">
                    <div className="pdf-doc-icon-box">
                      <FileText size={18} />
                    </div>
                    <div className="pdf-doc-info">
                      <div className="pdf-doc-title-row">
                        <span className="pdf-doc-name" title={doc.filename}>
                          {doc.filename}
                        </span>
                        {(doc.extraction_methods || ["digital"]).map((m) => (
                          <span key={m} className="pdf-method-pill">
                            {methodLabel(m)}
                          </span>
                        ))}
                      </div>
                      <div className="pdf-doc-meta">
                        <code className="pdf-id-pill">{doc.document_id}</code>
                        <span>
                          {doc.page_count} page{doc.page_count === 1 ? "" : "s"}
                        </span>
                        <span>
                          {doc.chunk_count} chunk{doc.chunk_count === 1 ? "" : "s"}
                        </span>
                        {doc.size_bytes > 0 && <span>{formatBytes(doc.size_bytes)}</span>}
                        {doc.uploaded_at && <span>Added {formatUploadedAt(doc.uploaded_at)}</span>}
                      </div>
                    </div>
                  </div>
                  <div className="pdf-doc-actions">
                    {isConfirming ? (
                      <div className="pdf-confirm-group">
                        <button
                          type="button"
                          className="pdf-btn-confirm-del"
                          disabled={isDeleting}
                          onClick={() => handleDelete(doc)}
                        >
                          {isDeleting ? <Loader2 size={13} className="exec-spin" /> : <Trash2 size={13} />}
                          {isDeleting ? "Deleting..." : "Confirm"}
                        </button>
                        <button
                          type="button"
                          className="pdf-btn-cancel"
                          disabled={isDeleting}
                          onClick={() => setConfirmDeleteId(null)}
                        >
                          Cancel
                        </button>
                      </div>
                    ) : (
                      <>
                        {typeof onAskAboutDocument === "function" && (
                          <button
                            type="button"
                            className="pdf-btn-ask"
                            onClick={() => onAskAboutDocument(doc)}
                            title={`Ask about ${doc.filename} in Chat`}
                          >
                            <MessageSquare size={13} />
                            Ask in Chat
                          </button>
                        )}
                        <button
                          type="button"
                          className="pdf-btn-delete"
                          onClick={() => setConfirmDeleteId(doc.document_id)}
                          title="Delete PDF file and ChromaDB vectors"
                        >
                          <Trash2 size={13} />
                          Delete
                        </button>
                      </>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </section>
    </div>
  );
}

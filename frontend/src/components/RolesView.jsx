import React, { useState } from "react";
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Box,
  Check,
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  ChevronUp,
  Compass,
  Headphones,
  Layers,
  Lock,
  Megaphone,
  MessageSquare,
  Package,
  Plus,
  RotateCcw,
  Shield,
  ShoppingBag,
  Sparkles,
  Table2,
  Trash2,
  TrendingUp,
  User,
  Users,
  Wrench,
  X,
} from "lucide-react";

const ROLE_ICONS = {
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

const TOOL_DESCRIPTIONS = {
  // Existing RAG / validation / citation tools
  retrieve_schema_context:
    "Runs hybrid Neo4j vector + foreign-key graph traversal to retrieve authorized schema tables and join paths.",
  search_similar_tables:
    "Searches the Neo4j Table vector index for the most relevant authorized database tables.",
  search_similar_columns:
    "Searches the Neo4j Column vector index for relevant authorized database columns.",
  validate_sql_read_only:
    "Dry-run validates a read-only PostgreSQL SELECT query against SQLGlot AST and RBAC rules without executing.",
  run_validated_sql_query:
    "Validates (SQLGlot AST + RBAC) and executes a single read-only PostgreSQL SELECT query.",
  build_sql_citations:
    "Generates grounded table and Neo4j foreign-key citations for the executed SQL query.",
  search_pdf_documents:
    "Searches uploaded PDF documents using hybrid ChromaDB vector + BM25 search and optional Cross-Encoder reranking, returning filenames and page numbers.",
  // 15 dedicated skill-specific business tools
  analyze_revenue:
    "Computes line-level, order-level, and collected payment revenue grouped by category, payment status, or order status.",
  reconcile_payments:
    "Reconciles orders against payments via LEFT JOIN, keeping unpaid/pending orders visible and verifying paid amounts.",
  get_customer_insights:
    "Computes customer lifetime spend, order frequency, coupon discounts, cart units, and average review rating using separate CTEs.",
  lookup_customer_profile:
    "Looks up a customer's profile, default shipping/billing addresses (is_default = 1), and recent order history.",
  track_order_fulfillment:
    "Tracks order status, carrier, tracking number, shipment status, delivery dates, and shipping vs billing city.",
  triage_verified_reviews:
    "Lists verified-purchase reviews (is_verified_purchase = 1) sorted lowest rating first for support triage.",
  check_inventory_risk:
    "Calculates true available stock (on-hand minus reserved) vs reorder level with warehouse and supplier details.",
  evaluate_supplier_health:
    "Evaluates suppliers across country, rating, product count, units sold, revenue, and available stock without double-counting.",
  rollup_category_hierarchy:
    "Rolls up subcategories into top-level parent categories using the self-referencing parent_category_id hierarchy.",
  browse_active_catalog:
    "Browses active public catalog products (is_active = 1), categories, prices, and descriptions.",
  analyze_product_performance:
    "Ranks products by units sold, revenue, review count, and average rating using separate pre-aggregated CTEs.",
  summarize_product_reviews:
    "Summarizes public product ratings, review counts, and shopper feedback highlights without customer PII.",
  list_active_offers:
    "Lists active public coupon codes (is_active = 1), discount terms, minimum order requirements, and validity dates.",
  analyze_cart_demand:
    "Aggregates product-level open demand in shopping carts by cart status without exposing customer PII.",
  audit_promotions:
    "Audits coupon usage count, total discount applied, and discount share of order totals.",
};

function RoleIcon({ iconKey, size = 18 }) {
  const IconComp = ROLE_ICONS[iconKey] || Compass;
  return <IconComp size={size} />;
}

function accentKey(idOrDomain) {
  const key = String(idOrDomain || "").toLowerCase();
  if (key === "overall_bi") return "teal";
  if (key === "sales") return "blue";
  if (key === "customers") return "violet";
  if (key === "inventory") return "amber";
  if (key === "products") return "cyan";
  if (key === "marketing") return "pink";
  return "blue";
}

export default function RolesView({
  personas,
  availableSkills = [],
  activePersonaId,
  onUsePersona,
  onUpdatePersonaSkills,
  onResetPersonaSkills,
  selectedPersonaId: controlledPersonaId,
  selectedSkillName: controlledSkillName,
  onSelectPersona,
  onSelectSkill,
  onBackToPersonas,
  onBackToSkills,
}) {
  const [localPersonaId, setLocalPersonaId] = useState(null);
  const [localSkillName, setLocalSkillName] = useState(null);
  const [showAccessDetails, setShowAccessDetails] = useState(false);
  const [skillToAdd, setSkillToAdd] = useState("");
  const [savingSkills, setSavingSkills] = useState(false);
  const [skillActionError, setSkillActionError] = useState(null);

  const selectedPersonaId =
    controlledPersonaId !== undefined ? controlledPersonaId : localPersonaId;
  const selectedSkillName =
    controlledSkillName !== undefined ? controlledSkillName : localSkillName;

  if (!personas || personas.length === 0) {
    return (
      <section className="roles-empty-card">
        <Compass size={28} />
        <h2>No personas loaded</h2>
        <p className="muted-text">Make sure the backend server is running to load `/api/personas`.</p>
      </section>
    );
  }

  const maxTableCount = Math.max(
    ...personas.map((p) => (p.allowed_tables ? p.allowed_tables.length : 0)),
    1
  );

  const selectedPersona =
    selectedPersonaId ? personas.find((p) => p.id === selectedPersonaId) || null : null;
  const personaSkills =
    selectedPersona && Array.isArray(selectedPersona.skills) ? selectedPersona.skills : [];
  const selectedSkill =
    selectedSkillName ? personaSkills.find((sk) => sk.name === selectedSkillName) || null : null;

  function openPersona(personaId) {
    setShowAccessDetails(false);
    if (typeof onSelectPersona === "function") {
      onSelectPersona(personaId);
    } else {
      setLocalPersonaId(personaId);
      setLocalSkillName(null);
    }
  }

  function openSkill(skillName) {
    if (!selectedPersona) return;
    if (typeof onSelectSkill === "function") {
      onSelectSkill(selectedPersona.id, skillName);
    } else {
      setLocalSkillName(skillName);
    }
  }

  function backToPersonas() {
    setShowAccessDetails(false);
    if (typeof onBackToPersonas === "function") {
      onBackToPersonas();
    } else {
      setLocalPersonaId(null);
      setLocalSkillName(null);
    }
  }

  function backToSkills() {
    if (typeof onBackToSkills === "function" && selectedPersona) {
      onBackToSkills(selectedPersona.id);
    } else {
      setLocalSkillName(null);
    }
  }

  async function applySkillUpdate(personaId, nextSkillNames) {
    if (typeof onUpdatePersonaSkills !== "function" || savingSkills) return;
    setSavingSkills(true);
    setSkillActionError(null);
    try {
      await onUpdatePersonaSkills(personaId, nextSkillNames);
      setSkillToAdd("");
    } catch (err) {
      setSkillActionError(err?.message || "Failed to update skills.");
    } finally {
      setSavingSkills(false);
    }
  }

  async function handleResetSkills(personaId) {
    if (typeof onResetPersonaSkills !== "function" || savingSkills) return;
    setSavingSkills(true);
    setSkillActionError(null);
    try {
      await onResetPersonaSkills(personaId);
      setSkillToAdd("");
    } catch (err) {
      setSkillActionError(err?.message || "Failed to reset skills.");
    } finally {
      setSavingSkills(false);
    }
  }

  // Level 3: Skill sub-tab showing playbook + unlocked tool cards
  if (selectedPersona && selectedSkill) {
    const tools = Array.isArray(selectedSkill.tools) ? selectedSkill.tools : [];
    const skAccent = accentKey(selectedSkill.domain);
    const instructionLines = selectedSkill.instructions
      ? selectedSkill.instructions
        .split(/\r?\n/)
        .map((line) => line.trim())
        .filter(Boolean)
      : [];

    return (
      <div className="roles-view">
        <div className="pc-topbar">
          <div className="pc-breadcrumb-row">
            <button type="button" className="pc-back-btn" onClick={backToSkills}>
              <ArrowLeft size={14} />
              <span>Skills</span>
            </button>
            <div className="pc-breadcrumbs">
              <button type="button" className="pc-crumb-btn" onClick={backToPersonas}>
                Personas
              </button>
              <ChevronRight size={13} className="pc-crumb-sep" />
              <button type="button" className="pc-crumb-btn" onClick={backToSkills}>
                {selectedPersona.name}
              </button>
              <ChevronRight size={13} className="pc-crumb-sep" />
              <span className="pc-crumb-current">{selectedSkill.name}</span>
            </div>
            <span className="pc-stat-pill">
              <Wrench size={12} />
              {tools.length} tool{tools.length === 1 ? "" : "s"}
            </span>
          </div>

          <div className="pc-hero-row">
            <div className={`pc-icon-tile pc-accent-${skAccent}`}>
              <Sparkles size={20} />
            </div>
            <div className="pc-hero-text">
              <div className="pc-title-line">
                <h2 className="pc-mono">{selectedSkill.name}</h2>
                {selectedSkill.domain && (
                  <span className={`pc-domain-pill pc-pill-${skAccent}`}>
                    {selectedSkill.domain}
                  </span>
                )}
              </div>
              <p className="pc-subtitle">{selectedSkill.description}</p>
            </div>
          </div>
        </div>

        {instructionLines.length > 0 && (
          <section className="pc-playbook-card">
            <div className="pc-section-label">
              <Sparkles size={13} />
              <span>Playbook Instructions</span>
            </div>
            <ul className="role-skill-lines">
              {instructionLines.map((line, idx) => (
                <li key={idx}>{line}</li>
              ))}
            </ul>
          </section>
        )}

        <section className="pc-grid-section">
          <div className="pc-section-head">
            <h3>Unlocked Tools</h3>
            <span className="pc-count-badge">{tools.length}</span>
          </div>
          {tools.length > 0 ? (
            <div className="pc-bar-list" role="list" aria-label="Unlocked tools">
              {tools.map((toolName) => (
                <article key={toolName} className="pc-bar pc-bar-green pc-bar-static" role="listitem">
                  <div className="pc-icon-tile pc-accent-green">
                    <Wrench size={17} />
                  </div>
                  <div className="pc-bar-main">
                    <div className="pc-title-line">
                      <h3 className="pc-bar-title pc-mono">{toolName}</h3>
                      <span className="pc-mini-tag pc-tag-green">Tool</span>
                    </div>
                    <p className="pc-bar-desc">
                      {TOOL_DESCRIPTIONS[toolName] || "Authorized backend tool callable by the LLM."}
                    </p>
                  </div>
                </article>
              ))}
            </div>
          ) : (
            <div className="pc-empty-inline">No tools declared for this skill.</div>
          )}
        </section>
      </div>
    );
  }

  // Level 2: Persona sub-tab showing its skills as cards
  if (selectedPersona) {
    const isActive = selectedPersona.id === activePersonaId;
    const pAccent = accentKey(selectedPersona.id);
    const domains = Array.isArray(selectedPersona.domains) ? selectedPersona.domains : [];
    const priorities = Array.isArray(selectedPersona.reasoning_priorities)
      ? selectedPersona.reasoning_priorities
      : [];
    const allowed = Array.isArray(selectedPersona.allowed_tables)
      ? selectedPersona.allowed_tables
      : [];
    const blocked = Array.isArray(selectedPersona.blocked_columns)
      ? selectedPersona.blocked_columns
      : [];

    return (
      <div className="roles-view">
        <div className="pc-topbar">
          <div className="pc-breadcrumb-row">
            <button type="button" className="pc-back-btn" onClick={backToPersonas}>
              <ArrowLeft size={14} />
              <span>Personas</span>
            </button>
            <div className="pc-breadcrumbs">
              <button type="button" className="pc-crumb-btn" onClick={backToPersonas}>
                Personas
              </button>
              <ChevronRight size={13} className="pc-crumb-sep" />
              <span className="pc-crumb-current">{selectedPersona.name}</span>
            </div>
            <button
              type="button"
              className={isActive ? "btn-secondary" : "btn-primary"}
              onClick={() => onUsePersona(selectedPersona.id)}
            >
              {isActive ? <Check size={14} /> : <MessageSquare size={14} />}
              <span>{isActive ? "Active in Chat" : "Use in Chat"}</span>
            </button>
          </div>

          <div className="pc-hero-row">
            <div className={`pc-icon-tile pc-icon-lg pc-accent-${pAccent}`}>
              <RoleIcon iconKey={selectedPersona.icon} size={22} />
            </div>
            <div className="pc-hero-text">
              <div className="pc-title-line">
                <h2>{selectedPersona.name}</h2>
                {selectedPersona.is_default && (
                  <span className="pc-mini-tag pc-tag-teal">Default</span>
                )}
                {isActive && <span className="pc-mini-tag pc-tag-blue">Selected</span>}
              </div>
              <p className="pc-subtitle">{selectedPersona.description}</p>
            </div>
            <div className="pc-hero-stats">
              <span className="pc-stat-pill">
                <Layers size={12} />
                {domains.length} domain{domains.length === 1 ? "" : "s"}
              </span>
              <span className="pc-stat-pill">
                <Sparkles size={12} />
                {personaSkills.length} skill{personaSkills.length === 1 ? "" : "s"}
              </span>
              <span className="pc-stat-pill">
                <Table2 size={12} />
                {allowed.length}/{maxTableCount} tables
              </span>
            </div>
          </div>

          <button
            type="button"
            className="pc-drawer-toggle"
            onClick={() => setShowAccessDetails((prev) => !prev)}
            aria-expanded={showAccessDetails}
          >
            {showAccessDetails ? <ChevronUp size={13} /> : <ChevronDown size={13} />}
            <span>
              {showAccessDetails
                ? "Hide data access & analytical focus"
                : "Show data access & analytical focus"}
            </span>
          </button>

          {showAccessDetails && (
            <div className="pc-drawer">
              {domains.length > 0 && (
                <div className="role-section">
                  <div className="role-section-label">
                    <Layers size={12} />
                    <span>Domains ({domains.length})</span>
                  </div>
                  <div className="role-chip-row">
                    {domains.map((dom) => (
                      <span key={dom} className="role-chip role-chip-domain">
                        {dom}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {priorities.length > 0 && (
                <div className="role-section">
                  <div className="role-section-label">
                    <Compass size={12} />
                    <span>Analytical Focus</span>
                  </div>
                  <ul className="role-priorities-list">
                    {priorities.map((item, idx) => (
                      <li key={idx}>{item}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div className="role-section">
                <div className="role-section-label">
                  <Table2 size={12} />
                  <span>
                    Authorized Tables ({allowed.length}/{maxTableCount})
                  </span>
                </div>
                <div className="role-chip-row">
                  {allowed.map((tbl) => (
                    <span key={tbl} className="role-chip role-chip-table">
                      {tbl}
                    </span>
                  ))}
                </div>
              </div>

              <div className="role-section">
                <div className="role-section-label">
                  {blocked.length > 0 ? <Lock size={12} /> : <CheckCircle2 size={12} />}
                  <span>Blocked Columns</span>
                </div>
                <div className="role-chip-row">
                  {blocked.length > 0 ? (
                    blocked.map((col) => (
                      <span key={col} className="role-chip role-chip-blocked">
                        {col}
                      </span>
                    ))
                  ) : (
                    <span className="role-chip role-chip-open">No column blocks</span>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>

        <section className="pc-grid-section">
          {personaSkills.length === 0 && (
            <div className="pc-warning-banner" role="alert">
              <AlertTriangle size={16} />
              <span>
                <strong>No skills assigned.</strong> This persona cannot answer skill-based questions until you add the required skill below.
              </span>
            </div>
          )}

          <div className="pc-section-head pc-skills-toolbar">
            <div className="pc-skills-heading-group">
              <h3>Skills</h3>
              <span className="pc-count-badge">{personaSkills.length}</span>
              {selectedPersona.is_customized && (
                <span className="pc-mini-tag pc-tag-amber">Session override</span>
              )}
            </div>

            {typeof onUpdatePersonaSkills === "function" && (() => {
              const assignedSet = new Set(personaSkills.map((sk) => sk.name));
              const unassigned = availableSkills.filter((sk) => !assignedSet.has(sk.name));
              const currentNames = personaSkills.map((sk) => sk.name);
              return (
                <div className="pc-skill-controls">
                  {unassigned.length > 0 && (
                    <div className="pc-add-skill-group">
                      <select
                        className="pc-skill-select"
                        aria-label="Choose a skill to add"
                        value={skillToAdd}
                        onChange={(e) => setSkillToAdd(e.target.value)}
                        disabled={savingSkills}
                      >
                        <option value="">Add a skill...</option>
                        {unassigned.map((sk) => (
                          <option key={sk.name} value={sk.name}>
                            {sk.name} ({sk.domain})
                          </option>
                        ))}
                      </select>
                      <button
                        type="button"
                        className="pc-ctrl-btn pc-ctrl-add"
                        disabled={!skillToAdd || savingSkills}
                        onClick={() =>
                          applySkillUpdate(selectedPersona.id, [...currentNames, skillToAdd])
                        }
                      >
                        <Plus size={13} />
                        Add
                      </button>
                    </div>
                  )}

                  {personaSkills.length > 0 && (
                    <button
                      type="button"
                      className="pc-ctrl-btn pc-ctrl-danger"
                      disabled={savingSkills}
                      onClick={() => applySkillUpdate(selectedPersona.id, [])}
                      title="Remove all skills from this persona for this session"
                    >
                      <Trash2 size={13} />
                      Remove All
                    </button>
                  )}

                  {selectedPersona.is_customized && typeof onResetPersonaSkills === "function" && (
                    <button
                      type="button"
                      className="pc-ctrl-btn"
                      disabled={savingSkills}
                      onClick={() => handleResetSkills(selectedPersona.id)}
                      title="Restore default YAML skills for this session"
                    >
                      <RotateCcw size={13} />
                      Reset Defaults
                    </button>
                  )}
                </div>
              );
            })()}
          </div>

          {skillActionError && (
            <div className="pc-error-banner" role="alert">
              <span>{skillActionError}</span>
            </div>
          )}

          {personaSkills.length > 0 ? (
            <div className="pc-bar-list" role="list" aria-label="Persona skills">
              {personaSkills.map((sk) => {
                const toolCount = Array.isArray(sk.tools) ? sk.tools.length : 0;
                const skAccent = accentKey(sk.domain);
                const remainingNames = personaSkills
                  .filter((item) => item.name !== sk.name)
                  .map((item) => item.name);
                return (
                  <div
                    key={sk.name}
                    className={`pc-bar pc-bar-${skAccent}`}
                    role="listitem"
                    onClick={() => openSkill(sk.name)}
                  >
                    <div className={`pc-icon-tile pc-accent-${skAccent}`}>
                      <Sparkles size={17} />
                    </div>
                    <div className="pc-bar-main">
                      <div className="pc-title-line">
                        <h3 className="pc-bar-title pc-mono">{sk.name}</h3>
                        <span className={`pc-domain-pill pc-pill-${skAccent}`}>
                          {sk.domain || "skill"}
                        </span>
                      </div>
                      <p className="pc-bar-desc">{sk.description}</p>
                    </div>
                    <div className="pc-bar-stats">
                      <span className="pc-stat-item">
                        <Wrench size={12} />
                        {toolCount} tool{toolCount === 1 ? "" : "s"}
                      </span>
                    </div>
                    <div className="pc-bar-actions">
                      {typeof onUpdatePersonaSkills === "function" && (
                        <button
                          type="button"
                          className="pc-remove-skill-btn"
                          disabled={savingSkills}
                          aria-label={`Remove skill ${sk.name}`}
                          title={`Remove ${sk.name} from ${selectedPersona.name} (session only)`}
                          onClick={(e) => {
                            e.stopPropagation();
                            applySkillUpdate(selectedPersona.id, remainingNames);
                          }}
                        >
                          <X size={13} />
                          Remove
                        </button>
                      )}
                      <span className="pc-foot-action">
                        View tools
                        <ArrowRight size={13} />
                      </span>
                    </div>
                  </div>
                );
              })}
            </div>
          ) : (
            <div className="pc-empty-inline">
              No skills assigned to this persona in your current session.
            </div>
          )}
        </section>
      </div>
    );
  }

  // Level 1: Horizontal straight-line persona bars with solid light colors
  const customizedPersonas = personas.filter((p) => p.is_customized);
  return (
    <div className="roles-view">
      {customizedPersonas.length > 0 && typeof onResetPersonaSkills === "function" && (
        <div className="pc-skills-toolbar">
          <div className="pc-skills-heading-group">
            <span className="pc-mini-tag pc-tag-amber">
              {customizedPersonas.length} customized in this session
            </span>
            <span className="muted-small">
              Click Reset All to restore default YAML skills for every persona.
            </span>
          </div>
          <button
            type="button"
            className="pc-ctrl-btn"
            disabled={savingSkills}
            onClick={async () => {
              setSavingSkills(true);
              setSkillActionError(null);
              try {
                for (const p of customizedPersonas) {
                  await onResetPersonaSkills(p.id);
                }
              } catch (err) {
                setSkillActionError(err?.message || "Failed to reset personas.");
              } finally {
                setSavingSkills(false);
              }
            }}
          >
            <RotateCcw size={13} />
            Reset All Defaults
          </button>
        </div>
      )}
      <div className="pc-bar-list" role="list" aria-label="Domain personas">
        {personas.map((role) => {
          const isActive = role.id === activePersonaId;
          const pAccent = accentKey(role.id);
          const domains = Array.isArray(role.domains) ? role.domains : [];
          const skills = Array.isArray(role.skills) ? role.skills : [];
          const allowed = Array.isArray(role.allowed_tables) ? role.allowed_tables : [];

          return (
            <article
              key={role.id}
              className={`pc-bar pc-bar-${pAccent} ${isActive ? "pc-bar-selected" : ""}`}
              role="listitem"
              onClick={() => openPersona(role.id)}
            >
              <div className={`pc-icon-tile pc-icon-lg pc-accent-${pAccent}`}>
                <RoleIcon iconKey={role.icon} size={20} />
              </div>

              <div className="pc-bar-main">
                <div className="pc-title-line">
                  <h3 className="pc-bar-title">{role.name}</h3>
                  {role.is_default && <span className="pc-mini-tag pc-tag-teal">Default</span>}
                  {isActive && <span className="pc-mini-tag pc-tag-blue">Selected</span>}
                  {role.is_customized && (
                    <span className="pc-mini-tag pc-tag-amber">Customized</span>
                  )}
                  {skills.length === 0 && (
                    <span className="pc-mini-tag pc-tag-red">0 skills · Blocked</span>
                  )}
                </div>
                <p className="pc-bar-desc">{role.description}</p>
              </div>

              <div className="pc-bar-stats">
                <span className="pc-stat-item">
                  <Layers size={12} />
                  {domains.length} domain{domains.length === 1 ? "" : "s"}
                </span>
                <span className="pc-stat-item">
                  <Sparkles size={12} />
                  {skills.length} skill{skills.length === 1 ? "" : "s"}
                </span>
                <span className="pc-stat-item">
                  <Table2 size={12} />
                  {allowed.length}/{maxTableCount} tables
                </span>
              </div>

              <div className="pc-bar-actions">
                <button
                  type="button"
                  className={isActive ? "pc-use-pill pc-use-pill-active" : "pc-use-pill"}
                  onClick={(e) => {
                    e.stopPropagation();
                    onUsePersona(role.id);
                  }}
                >
                  {isActive ? (
                    <>
                      <Check size={12} />
                      Active
                    </>
                  ) : (
                    "Use in Chat"
                  )}
                </button>
                <span className="pc-foot-action">
                  View skills
                  <ArrowRight size={13} />
                </span>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}

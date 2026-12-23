import React from "react";
import {
  CheckCircle2,
  Headphones,
  Lock,
  MessageSquare,
  Package,
  Shield,
  ShoppingBag,
  Sparkles,
  Table2,
  TrendingUp,
  User,
} from "lucide-react";

const ROLE_ICONS = {
  shield: Shield,
  "trending-up": TrendingUp,
  package: Package,
  headphones: Headphones,
  "shopping-bag": ShoppingBag,
  user: User,
};

function RoleIcon({ iconKey, size = 18 }) {
  const IconComp = ROLE_ICONS[iconKey] || User;
  return <IconComp size={size} />;
}

export default function RolesView({
  personas,
  activePersonaId,
  onUsePersona,
}) {
  if (!personas || personas.length === 0) {
    return (
      <section className="roles-empty-card">
        <Shield size={28} />
        <h2>No roles loaded</h2>
        <p className="muted-text">Make sure the backend server is running to load `/api/personas`.</p>
      </section>
    );
  }

  const maxTableCount = Math.max(
    ...personas.map((p) => (p.allowed_tables ? p.allowed_tables.length : 0)),
    1
  );

  return (
    <div className="roles-view">
      <div className="roles-header">
        <div>
          <h2>Roles, Skills &amp; Permissions</h2>
          <p className="muted-small">
            Skills load on demand via tool calls (`list_role_skills` → `load_skill`). Table &amp; column rules are enforced by the SQL Guard.
          </p>
        </div>
      </div>

      <div className="roles-grid">
        {personas.map((role) => {
          const isActive = role.id === activePersonaId;
          const skills = Array.isArray(role.skills) ? role.skills : [];
          const allowed = Array.isArray(role.allowed_tables) ? role.allowed_tables : [];
          const blocked = Array.isArray(role.blocked_columns) ? role.blocked_columns : [];

          return (
            <article
              key={role.id}
              className={`role-card ${isActive ? "role-card-active" : ""}`}
            >
              <div className="role-card-top">
                <div className="role-title-wrap">
                  <span className="role-icon-box">
                    <RoleIcon iconKey={role.icon} size={18} />
                  </span>
                  <div>
                    <div className="role-name-row">
                      <h3>{role.name}</h3>
                      {role.is_default && <span className="role-tag role-tag-default">Default</span>}
                      {isActive && <span className="role-tag role-tag-active">Selected</span>}
                    </div>
                    <p className="role-desc">{role.description}</p>
                  </div>
                </div>
              </div>

              <div className="role-section">
                <div className="role-section-label">
                  <Sparkles size={12} />
                  <span>Skills ({skills.length})</span>
                </div>
                <div className="role-chip-row">
                  {skills.length > 0 ? (
                    skills.map((sk) => (
                      <span
                        key={sk.name}
                        className="role-chip role-chip-skill"
                        title={sk.description}
                      >
                        {sk.name}
                      </span>
                    ))
                  ) : (
                    <span className="muted-small">None</span>
                  )}
                </div>
              </div>

              <div className="role-section">
                <div className="role-section-label">
                  <Table2 size={12} />
                  <span>
                    Allowed Tables ({allowed.length}/{maxTableCount})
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

              <div className="role-card-footer">
                <button
                  type="button"
                  className={isActive ? "btn-secondary role-use-btn" : "btn-primary role-use-btn"}
                  onClick={() => onUsePersona(role.id)}
                >
                  <MessageSquare size={14} />
                  <span>{isActive ? "Chat as " + role.name : "Use " + role.name}</span>
                </button>
              </div>
            </article>
          );
        })}
      </div>
    </div>
  );
}


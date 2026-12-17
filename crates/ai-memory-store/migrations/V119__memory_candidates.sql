-- Candidate memory proposals: an agent proposes a page write, an operator
-- reviews it (approve or reject).
--
-- A candidate names one existing project and one target wiki path inside it.
-- It does not write memory by itself: approving runs the normal wiki write
-- path (with the page preconditions), and this row records who proposed, who
-- reviewed, when, and which page the approval produced. A decision is a
-- one-way `pending -> approved|rejected` transition enforced in
-- `candidates::review_candidate` (`WHERE status = 'pending'`).
--
-- Additive and inert on upgrade: the table starts empty.

CREATE TABLE memory_candidates (
    id               TEXT    PRIMARY KEY,
    workspace_id     BLOB    NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    project_id       BLOB    NOT NULL REFERENCES projects(id)   ON DELETE CASCADE,
    target_path      TEXT    NOT NULL,
    title            TEXT,
    kind             TEXT,
    abstract         TEXT,
    tags_json        TEXT    NOT NULL DEFAULT '[]',
    body             TEXT    NOT NULL,
    evidence_json    TEXT    NOT NULL DEFAULT '[]',
    rationale        TEXT,
    proposed_by      TEXT    NOT NULL DEFAULT '',
    expected_page_id TEXT,
    status           TEXT    NOT NULL DEFAULT 'pending'
                       CHECK (status IN ('pending','approved','rejected')),
    reviewer         TEXT,
    review_note      TEXT,
    result_page_id   TEXT,
    created_at       INTEGER NOT NULL,
    reviewed_at      INTEGER
);

CREATE INDEX idx_memory_candidates_scope_status
    ON memory_candidates (workspace_id, project_id, status, created_at);

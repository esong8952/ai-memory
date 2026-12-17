//! Candidate memory proposals (V119): an agent proposes a page write, an
//! operator reviews it.
//!
//! A candidate names one target wiki path in one project plus the page body,
//! optional metadata and the evidence behind it. The row records the proposal
//! and the review decision; approving a candidate is what writes the page —
//! the HTTP handler runs the normal wiki write path with a `create_only` /
//! `expected_page_id` precondition and then records the resulting page id
//! here. A decision is a one-way `pending -> approved|rejected` transition
//! enforced in [`review_candidate`] (`WHERE status = 'pending'`).

use ai_memory_core::{ProjectId, WorkspaceId};
use rusqlite::{Connection, OptionalExtension, Row, params};
use serde::{Deserialize, Serialize};

use crate::error::{StoreError, StoreResult};
use crate::reader::ReaderPool;

/// Review decision recorded on a candidate row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CandidateDecision {
    /// The reviewer approved the proposal and the page was written.
    Approved,
    /// The reviewer rejected the proposal; no page was written.
    Rejected,
}

impl CandidateDecision {
    /// The value stored in `memory_candidates.status`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Approved => "approved",
            Self::Rejected => "rejected",
        }
    }
}

/// Input for creating one pending candidate.
#[derive(Debug, Clone)]
pub struct NewCandidate {
    /// Owning workspace.
    pub workspace_id: WorkspaceId,
    /// Owning project.
    pub project_id: ProjectId,
    /// Relative wiki path the candidate would write.
    pub target_path: String,
    /// Optional explicit title; derived from the body H1 when absent.
    pub title: Option<String>,
    /// Semantic kind stored in the page frontmatter (`fact`, `rule`, ...).
    pub kind: Option<String>,
    /// Optional one-line summary stored as the page `abstract`.
    pub abstract_text: Option<String>,
    /// Tags to attach to the page when approved.
    pub tags: Vec<String>,
    /// Markdown body of the proposed page.
    pub body: String,
    /// Evidence references backing the proposal (JSON array).
    pub evidence: serde_json::Value,
    /// Why the proposer thinks this belongs in memory.
    pub rationale: Option<String>,
    /// Agent or operator that proposed it.
    pub proposed_by: String,
    /// When set, approval only writes while this page id is still the latest
    /// version at `target_path`; when absent, approval requires the path to
    /// be absent (`create_only` semantics).
    pub expected_page_id: Option<String>,
}

/// Materialised candidate row.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidateRecord {
    /// Stable candidate id (UUIDv7 string).
    pub id: String,
    /// Target wiki path.
    pub path: String,
    /// Optional explicit title.
    pub title: Option<String>,
    /// Semantic kind.
    pub kind: Option<String>,
    /// One-line summary.
    #[serde(rename = "abstract")]
    pub abstract_text: Option<String>,
    /// Tags.
    pub tags: Vec<String>,
    /// Proposed markdown body.
    pub body: String,
    /// Evidence references (JSON array).
    pub evidence: serde_json::Value,
    /// Proposer's rationale.
    pub rationale: Option<String>,
    /// Proposer identity.
    pub proposed_by: String,
    /// Expected page id precondition for approval, when any.
    pub expected_page_id: Option<String>,
    /// `pending`, `approved` or `rejected`.
    pub status: String,
    /// Reviewer identity, once reviewed.
    pub reviewer: Option<String>,
    /// Reviewer note, when any.
    pub review_note: Option<String>,
    /// Page id the approval produced.
    pub result_page_id: Option<String>,
    /// Creation time.
    pub created_at: jiff::Timestamp,
    /// Review time, once reviewed.
    pub reviewed_at: Option<jiff::Timestamp>,
}

const COLUMNS: &str = "id, target_path, title, kind, abstract, tags_json, body, \
     evidence_json, rationale, proposed_by, expected_page_id, status, reviewer, \
     review_note, result_page_id, created_at, reviewed_at";

struct RawCandidate {
    id: String,
    path: String,
    title: Option<String>,
    kind: Option<String>,
    abstract_text: Option<String>,
    tags_json: String,
    body: String,
    evidence_json: String,
    rationale: Option<String>,
    proposed_by: String,
    expected_page_id: Option<String>,
    status: String,
    reviewer: Option<String>,
    review_note: Option<String>,
    result_page_id: Option<String>,
    created_us: i64,
    reviewed_us: Option<i64>,
}

fn raw_from_row(row: &Row<'_>) -> rusqlite::Result<RawCandidate> {
    Ok(RawCandidate {
        id: row.get(0)?,
        path: row.get(1)?,
        title: row.get(2)?,
        kind: row.get(3)?,
        abstract_text: row.get(4)?,
        tags_json: row.get(5)?,
        body: row.get(6)?,
        evidence_json: row.get(7)?,
        rationale: row.get(8)?,
        proposed_by: row.get(9)?,
        expected_page_id: row.get(10)?,
        status: row.get(11)?,
        reviewer: row.get(12)?,
        review_note: row.get(13)?,
        result_page_id: row.get(14)?,
        created_us: row.get(15)?,
        reviewed_us: row.get(16)?,
    })
}

fn timestamp(us: i64, column: &str) -> StoreResult<jiff::Timestamp> {
    jiff::Timestamp::from_microsecond(us).map_err(|e| {
        StoreError::Memory(ai_memory_core::MemoryError::MalformedRecord(format!(
            "bad {column}: {e}"
        )))
    })
}

impl RawCandidate {
    fn into_record(self) -> StoreResult<CandidateRecord> {
        Ok(CandidateRecord {
            id: self.id,
            path: self.path,
            title: self.title,
            kind: self.kind,
            abstract_text: self.abstract_text,
            tags: serde_json::from_str(&self.tags_json).unwrap_or_default(),
            body: self.body,
            evidence: serde_json::from_str(&self.evidence_json)
                .unwrap_or(serde_json::Value::Null),
            rationale: self.rationale,
            proposed_by: self.proposed_by,
            expected_page_id: self.expected_page_id,
            status: self.status,
            reviewer: self.reviewer,
            review_note: self.review_note,
            result_page_id: self.result_page_id,
            created_at: timestamp(self.created_us, "created_at")?,
            reviewed_at: self
                .reviewed_us
                .map(|us| timestamp(us, "reviewed_at"))
                .transpose()?,
        })
    }
}

/// Insert a new pending candidate and return the stored row.
///
/// # Errors
/// Propagates SQL errors or a malformed timestamp.
pub fn insert_candidate(conn: &mut Connection, new: &NewCandidate) -> StoreResult<CandidateRecord> {
    let id = uuid::Uuid::now_v7().to_string();
    let now_us = jiff::Timestamp::now().as_microsecond();
    let tags_json = serde_json::to_string(&new.tags).unwrap_or_else(|_| "[]".into());
    let evidence_json = serde_json::to_string(&new.evidence).unwrap_or_else(|_| "[]".into());
    conn.execute(
        "INSERT INTO memory_candidates ( \
             id, workspace_id, project_id, target_path, title, kind, abstract, \
             tags_json, body, evidence_json, rationale, proposed_by, \
             expected_page_id, status, created_at \
         ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, 'pending', ?14)",
        params![
            id,
            new.workspace_id.as_bytes(),
            new.project_id.as_bytes(),
            new.target_path,
            new.title,
            new.kind,
            new.abstract_text,
            tags_json,
            new.body,
            evidence_json,
            new.rationale,
            new.proposed_by,
            new.expected_page_id,
            now_us,
        ],
    )?;
    get_candidate(conn, new.workspace_id, new.project_id, &id)?
        .ok_or_else(|| StoreError::InvalidState("candidate vanished after insert".into()))
}

/// List candidates for one project, newest first.
///
/// `status` narrows to `pending`, `approved` or `rejected`; `None` lists all.
///
/// # Errors
/// Propagates SQL errors or a malformed row.
pub fn list_candidates(
    conn: &Connection,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    status: Option<&str>,
    limit: usize,
) -> StoreResult<Vec<CandidateRecord>> {
    let limit = i64::try_from(limit.clamp(1, 200)).unwrap_or(200);
    let mut raw = Vec::new();
    if let Some(status) = status {
        let mut stmt = conn.prepare(&format!(
            "SELECT {COLUMNS} FROM memory_candidates \
             WHERE workspace_id = ?1 AND project_id = ?2 AND status = ?3 \
             ORDER BY created_at DESC, id DESC LIMIT ?4"
        ))?;
        let rows = stmt.query_map(
            params![workspace_id.as_bytes(), project_id.as_bytes(), status, limit],
            raw_from_row,
        )?;
        for row in rows {
            raw.push(row?);
        }
    } else {
        let mut stmt = conn.prepare(&format!(
            "SELECT {COLUMNS} FROM memory_candidates \
             WHERE workspace_id = ?1 AND project_id = ?2 \
             ORDER BY created_at DESC, id DESC LIMIT ?3"
        ))?;
        let rows = stmt.query_map(
            params![workspace_id.as_bytes(), project_id.as_bytes(), limit],
            raw_from_row,
        )?;
        for row in rows {
            raw.push(row?);
        }
    }
    raw.into_iter().map(RawCandidate::into_record).collect()
}

/// Read one candidate by id inside a project.
///
/// # Errors
/// Propagates SQL errors or a malformed row.
pub fn get_candidate(
    conn: &Connection,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    id: &str,
) -> StoreResult<Option<CandidateRecord>> {
    let raw = conn
        .query_row(
            &format!(
                "SELECT {COLUMNS} FROM memory_candidates \
                 WHERE id = ?1 AND workspace_id = ?2 AND project_id = ?3"
            ),
            params![id, workspace_id.as_bytes(), project_id.as_bytes()],
            raw_from_row,
        )
        .optional()?;
    raw.map(RawCandidate::into_record).transpose()
}

/// Record a review decision on a pending candidate.
///
/// Returns the updated row, or `None` when the candidate does not exist in
/// this project or is no longer pending (the `WHERE status = 'pending'` guard
/// makes the transition one-way even under concurrent reviews).
///
/// # Errors
/// Propagates SQL errors or a malformed row.
pub fn review_candidate(
    conn: &mut Connection,
    workspace_id: WorkspaceId,
    project_id: ProjectId,
    id: &str,
    decision: CandidateDecision,
    reviewer: &str,
    note: Option<&str>,
    result_page_id: Option<&str>,
) -> StoreResult<Option<CandidateRecord>> {
    let tx = conn.transaction()?;
    let now_us = jiff::Timestamp::now().as_microsecond();
    let changed = tx.execute(
        "UPDATE memory_candidates \
         SET status = ?1, reviewer = ?2, review_note = ?3, result_page_id = ?4, \
             reviewed_at = ?5 \
         WHERE id = ?6 AND workspace_id = ?7 AND project_id = ?8 AND status = 'pending'",
        params![
            decision.as_str(),
            reviewer,
            note,
            result_page_id,
            now_us,
            id,
            workspace_id.as_bytes(),
            project_id.as_bytes(),
        ],
    )?;
    if changed == 0 {
        tx.commit()?;
        return Ok(None);
    }
    let record = get_candidate(&tx, workspace_id, project_id, id)?;
    tx.commit()?;
    Ok(record)
}

impl ReaderPool {
    /// List candidates for one project, newest first.
    ///
    /// # Errors
    /// Propagates pool or SQL errors.
    pub async fn list_candidates(
        &self,
        workspace_id: WorkspaceId,
        project_id: ProjectId,
        status: Option<&str>,
        limit: usize,
    ) -> StoreResult<Vec<CandidateRecord>> {
        let status = status.map(str::to_owned);
        self.with_conn(move |conn| {
            list_candidates(conn, workspace_id, project_id, status.as_deref(), limit)
        })
        .await
    }

    /// Read one candidate by id inside a project.
    ///
    /// # Errors
    /// Propagates pool or SQL errors.
    pub async fn get_candidate(
        &self,
        workspace_id: WorkspaceId,
        project_id: ProjectId,
        id: String,
    ) -> StoreResult<Option<CandidateRecord>> {
        self.with_conn(move |conn| get_candidate(conn, workspace_id, project_id, &id))
            .await
    }
}

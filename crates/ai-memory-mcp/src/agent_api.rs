//! HTTP write + candidate-review routes under `/api/v1`.
//!
//! Upstream `/api/v1` is read-only; these routes add the write half:
//!
//! - `POST /api/v1/workspaces/{workspace}/projects/{project}/pages`
//!   Conditional page write (`create_only: true` or `expected_page_id`).
//! - `POST /api/v1/workspaces/{workspace}/projects/{project}/candidates`
//!   Submit a candidate (a proposed page write) for review.
//! - `GET  /api/v1/workspaces/{workspace}/projects/{project}/candidates`
//!   List candidates, newest first (`?status=pending|approved|rejected`).
//! - `GET  /api/v1/workspaces/{workspace}/projects/{project}/candidates/{id}`
//! - `POST /api/v1/workspaces/{workspace}/projects/{project}/candidates/{id}/review`
//!   `{"decision": "approve"|"reject", "note": "..."}`. Approving writes the
//!   page through the normal wiki write path; rejecting only records the
//!   decision.
//!
//! The routes sit behind the same machine bearer middleware as `/mcp`,
//! `/hook` and `/messages` (the caller must apply `require_bearer`). Every
//! handler resolves the scope with the no-create lookup and runs the `#708`
//! authorization choke point: reads need `ProjectAccess::Read`, writes and
//! candidate creation/review need `ProjectAccess::Write`.

use std::sync::Arc;

use ai_memory_core::page::PageWriteMetadata;
use ai_memory_core::{ActorContext, AuthLevel, AuthorizedViewer, PageId, PagePath, Tier, TrustClass};
use ai_memory_store::candidates::{CandidateDecision, CandidateRecord, NewCandidate};
use ai_memory_store::{
    PagePrecondition, ProjectAccess, ReaderPool, ScopeCaller, WriterHandle,
    authorize_scope_for_caller, lookup_existing_scope,
};
use ai_memory_wiki::{ConditionalWrite, Wiki, WritePageRequest};
use axum::{
    Extension, Json, Router,
    extract::{Path, Query, State},
    http::StatusCode,
    routing::{get, post},
};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::admin::{checkpoint_or_warn, internal_err, scope_err};

/// Upper bound for one proposed page body, matching the batch write cap.
pub const MAX_CANDIDATE_BODY_BYTES: usize = 1024 * 1024;
/// Upper bound for the serialized evidence array.
pub const MAX_CANDIDATE_EVIDENCE_BYTES: usize = 64 * 1024;
/// Default page size for candidate listings.
const DEFAULT_CANDIDATE_LIMIT: usize = 50;

/// Dependencies of the write/candidate handlers.
#[derive(Clone)]
pub struct AgentApiState {
    /// Read pool for scope lookups, authorization grants and candidate reads.
    pub reader: ReaderPool,
    /// Writer actor for candidate rows.
    pub writer: WriterHandle,
    /// Wiki handle: page writes and post-write checkpoints.
    pub wiki: Wiki,
}

type Reply = (StatusCode, Json<Value>);
type Viewer = Option<Extension<AuthorizedViewer>>;
type Actor = Option<Extension<ActorContext>>;
type Level = Option<Extension<AuthLevel>>;

/// Build the `/api/v1` write + candidate router.
/// The caller must apply `require_bearer`, as for `/mcp` and `/messages`.
pub fn router(state: AgentApiState) -> Router {
    Router::new()
        .route(
            "/api/v1/workspaces/{workspace}/projects/{project}/pages",
            post(write_page),
        )
        .route(
            "/api/v1/workspaces/{workspace}/projects/{project}/candidates",
            get(list_candidates).post(create_candidate),
        )
        .route(
            "/api/v1/workspaces/{workspace}/projects/{project}/candidates/{candidate_id}",
            get(get_candidate),
        )
        .route(
            "/api/v1/workspaces/{workspace}/projects/{project}/candidates/{candidate_id}/review",
            post(review_candidate),
        )
        .with_state(Arc::new(state))
}

fn caller_from_auth(level: Level, viewer: Viewer) -> ScopeCaller {
    ScopeCaller::from_auth(
        level.map(|Extension(level)| level),
        viewer.map(|Extension(viewer)| viewer),
    )
}

/// Resolve an existing scope and check the caller's grant on it. Unknown
/// projects fail closed (no creation from this surface).
async fn authorized_scope(
    state: &AgentApiState,
    workspace: &str,
    project: &str,
    caller: ScopeCaller,
    need: ProjectAccess,
) -> Result<(ai_memory_core::WorkspaceId, ai_memory_core::ProjectId), Reply> {
    let scope = lookup_existing_scope(&state.reader, workspace, project)
        .await
        .map_err(scope_err)?;
    authorize_scope_for_caller(&state.reader, Some(&state.writer), scope, caller, need)
        .await
        .map(|scope| scope.as_tuple())
        .map_err(scope_err)
}

fn bad_request(message: impl Into<String>) -> Reply {
    (
        StatusCode::BAD_REQUEST,
        Json(json!({ "error": message.into() })),
    )
}

fn unprocessable(message: impl Into<String>) -> Reply {
    (
        StatusCode::UNPROCESSABLE_ENTITY,
        Json(json!({ "error": message.into() })),
    )
}

fn not_found(message: impl Into<String>) -> Reply {
    (StatusCode::NOT_FOUND, Json(json!({ "error": message.into() })))
}

fn validated_path(raw: &str) -> Result<PagePath, Reply> {
    let path = PagePath::new(raw.to_owned())
        .map_err(|e| unprocessable(format!("invalid path: {e}")))?;
    path.ensure_portable()
        .map_err(|e| unprocessable(format!("invalid path: {e}")))?;
    Ok(path)
}

fn parse_expected_page_id(raw: Option<&str>) -> Result<Option<PageId>, Reply> {
    let Some(id) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    id.parse::<PageId>()
        .map(Some)
        .map_err(|e| bad_request(format!("invalid expected_page_id: {e}")))
}

fn parse_precondition(
    create_only: bool,
    expected_page_id: Option<PageId>,
) -> Result<PagePrecondition, Reply> {
    match (create_only, expected_page_id) {
        (true, Some(_)) => Err(bad_request(
            "create_only and expected_page_id are mutually exclusive",
        )),
        (true, None) => Ok(PagePrecondition::Absent),
        (false, Some(id)) => Ok(PagePrecondition::Latest(id)),
        (false, None) => Err(bad_request(
            "one of create_only or expected_page_id is required",
        )),
    }
}

fn precondition_failed(path: &PagePath, current: Option<PageId>) -> Reply {
    (
        StatusCode::CONFLICT,
        Json(json!({
            "error": "precondition_failed",
            "path": path.to_string(),
            "current_page_id": current.map(|id| id.to_string()),
        })),
    )
}

// ---------------------------------------------------------------------
// POST /api/v1/workspaces/{workspace}/projects/{project}/pages
// ---------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct WritePageHttpBody {
    /// Relative wiki path, for example `notes/retry-policy.md`.
    path: String,
    /// Markdown body.
    body: String,
    /// Optional explicit title; derived from the body's first H1 when absent.
    #[serde(default)]
    title: Option<String>,
    /// Tier (`working`, `episodic`, `semantic`, `procedural`). Default semantic.
    #[serde(default)]
    tier: Option<String>,
    /// Tags to attach to the page.
    #[serde(default)]
    tags: Vec<String>,
    /// Pin the page so the decay sweep skips it.
    #[serde(default)]
    pinned: bool,
    /// Write only if no page exists at `path` yet.
    #[serde(default)]
    create_only: bool,
    /// Write only if this is still the page's latest version id.
    #[serde(default)]
    expected_page_id: Option<String>,
    /// Kind, abstract, entities, relations and source_files.
    #[serde(flatten)]
    metadata: PageWriteMetadata,
}

async fn write_page(
    State(state): State<Arc<AgentApiState>>,
    level: Level,
    viewer: Viewer,
    actor: Actor,
    Path((workspace, project)): Path<(String, String)>,
    Json(req): Json<WritePageHttpBody>,
) -> Result<Reply, Reply> {
    let caller = caller_from_auth(level, viewer);
    let (ws, proj) = authorized_scope(&state, &workspace, &project, caller, ProjectAccess::Write).await?;

    let expected = parse_expected_page_id(req.expected_page_id.as_deref())?;
    let precondition = parse_precondition(req.create_only, expected)?;
    let path = validated_path(&req.path)?;
    let metadata = req
        .metadata
        .into_frontmatter()
        .map_err(|e| unprocessable(e.to_string()))?;
    let tier_name = req.tier.as_deref().unwrap_or("semantic");
    let tier: Tier = tier_name
        .parse()
        .map_err(|_| unprocessable(format!("unknown tier '{tier_name}'")))?;

    let mut fm = metadata;
    if let Some(title) = req.title.as_deref().map(str::trim).filter(|t| !t.is_empty()) {
        fm.insert("title".into(), Value::String(title.to_string()));
    }
    if !req.tags.is_empty() {
        fm.insert("tags".into(), json!(req.tags));
    }
    if req.pinned {
        fm.insert("pinned".into(), Value::Bool(true));
    }
    let frontmatter = if fm.is_empty() {
        Value::Null
    } else {
        Value::Object(fm)
    };

    let author_id = viewer.map(|Extension(viewer)| viewer.user());
    let actor_ctx = actor
        .map(|Extension(actor)| actor)
        .unwrap_or_else(ActorContext::anonymous);
    let request = WritePageRequest {
        workspace_id: ws,
        project_id: proj,
        path: path.clone(),
        frontmatter,
        body: req.body,
        tier,
        pinned: req.pinned,
        title: req.title,
        admission_ctx: None,
        author_id,
        evidence: Vec::new(),
        actor: actor_ctx,
        trust_class: Some(TrustClass::OperatorAuthored),
    };
    match state
        .wiki
        .write_page_if_non_escalating(request, precondition)
        .await
    {
        Ok(ConditionalWrite::Written(page_id)) => {
            let checkpoint = checkpoint_or_warn(
                &state.wiki,
                format!("api write-page {workspace}/{project}: {}", path.as_str()),
            )
            .await;
            Ok((
                StatusCode::CREATED,
                Json(json!({
                    "page_id": page_id.to_string(),
                    "path": path.to_string(),
                    "checkpoint": checkpoint,
                })),
            ))
        }
        Ok(ConditionalWrite::Mismatch { current }) => Err(precondition_failed(&path, current)),
        Err(error) => Err(internal_err(error.to_string())),
    }
}

// ---------------------------------------------------------------------
// Candidates
// ---------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct CreateCandidateBody {
    /// Target wiki path the candidate would write.
    path: String,
    /// Proposed markdown body.
    body: String,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default, rename = "abstract")]
    abstract_text: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    /// Evidence references (JSON array).
    #[serde(default)]
    evidence: Option<Value>,
    #[serde(default)]
    rationale: Option<String>,
    /// Agent or operator proposing the candidate. Defaults to the caller.
    #[serde(default)]
    proposed_by: Option<String>,
    /// When set, approval only writes while this is still the latest page id.
    #[serde(default)]
    expected_page_id: Option<String>,
}

async fn create_candidate(
    State(state): State<Arc<AgentApiState>>,
    level: Level,
    viewer: Viewer,
    actor: Actor,
    Path((workspace, project)): Path<(String, String)>,
    Json(req): Json<CreateCandidateBody>,
) -> Result<Reply, Reply> {
    let caller = caller_from_auth(level, viewer);
    let (ws, proj) = authorized_scope(&state, &workspace, &project, caller, ProjectAccess::Write).await?;

    let path = validated_path(&req.path)?;
    if req.body.trim().is_empty() {
        return Err(unprocessable("body must not be empty"));
    }
    if req.body.len() > MAX_CANDIDATE_BODY_BYTES {
        return Err(unprocessable(format!(
            "body exceeds {MAX_CANDIDATE_BODY_BYTES} bytes"
        )));
    }
    let evidence = match req.evidence {
        None | Some(Value::Null) => json!([]),
        Some(value @ Value::Array(_)) => value,
        Some(_) => return Err(unprocessable("evidence must be a JSON array")),
    };
    let evidence_len = serde_json::to_string(&evidence).map_or(usize::MAX, |s| s.len());
    if evidence_len > MAX_CANDIDATE_EVIDENCE_BYTES {
        return Err(unprocessable(format!(
            "evidence exceeds {MAX_CANDIDATE_EVIDENCE_BYTES} serialized bytes"
        )));
    }
    let expected = parse_expected_page_id(req.expected_page_id.as_deref())?;
    let actor_ctx = actor.map(|Extension(actor)| actor);
    let proposed_by = req
        .proposed_by
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            actor_ctx
                .as_ref()
                .and_then(|actor| actor.user.clone())
        })
        .unwrap_or_else(|| "anonymous".to_string());
    let candidate = NewCandidate {
        workspace_id: ws,
        project_id: proj,
        target_path: path.to_string(),
        title: req.title.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        kind: req.kind.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        abstract_text: req
            .abstract_text
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        tags: req.tags,
        body: req.body,
        evidence,
        rationale: req.rationale.map(|s| s.trim().to_string()).filter(|s| !s.is_empty()),
        proposed_by,
        expected_page_id: expected.map(|id| id.to_string()),
    };
    let record = state
        .writer
        .create_candidate(candidate)
        .await
        .map_err(|error| internal_err(error.to_string()))?;
    Ok((StatusCode::CREATED, Json(json!({ "candidate": record }))))
}

#[derive(Debug, Deserialize)]
struct ListCandidatesQuery {
    #[serde(default)]
    status: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

async fn list_candidates(
    State(state): State<Arc<AgentApiState>>,
    level: Level,
    viewer: Viewer,
    Path((workspace, project)): Path<(String, String)>,
    Query(query): Query<ListCandidatesQuery>,
) -> Result<Reply, Reply> {
    let caller = caller_from_auth(level, viewer);
    let (ws, proj) = authorized_scope(&state, &workspace, &project, caller, ProjectAccess::Read).await?;
    if let Some(status) = query.status.as_deref()
        && !matches!(status, "pending" | "approved" | "rejected")
    {
        return Err(bad_request(format!(
            "status must be pending, approved or rejected, got {status:?}"
        )));
    }
    let records = state
        .reader
        .list_candidates(ws, proj, query.status.as_deref(), query.limit.unwrap_or(DEFAULT_CANDIDATE_LIMIT))
        .await
        .map_err(|error| internal_err(error.to_string()))?;
    Ok((
        StatusCode::OK,
        Json(json!({ "candidates": records })),
    ))
}

async fn get_candidate(
    State(state): State<Arc<AgentApiState>>,
    level: Level,
    viewer: Viewer,
    Path((workspace, project, candidate_id)): Path<(String, String, String)>,
) -> Result<Reply, Reply> {
    let caller = caller_from_auth(level, viewer);
    let (ws, proj) = authorized_scope(&state, &workspace, &project, caller, ProjectAccess::Read).await?;
    match state
        .reader
        .get_candidate(ws, proj, candidate_id)
        .await
        .map_err(|error| internal_err(error.to_string()))?
    {
        Some(record) => Ok((StatusCode::OK, Json(json!({ "candidate": record })))),
        None => Err(not_found("candidate not found")),
    }
}

#[derive(Debug, Deserialize)]
struct ReviewCandidateBody {
    /// `approve` or `reject`.
    decision: String,
    #[serde(default)]
    note: Option<String>,
}

async fn review_candidate(
    State(state): State<Arc<AgentApiState>>,
    level: Level,
    viewer: Viewer,
    actor: Actor,
    Path((workspace, project, candidate_id)): Path<(String, String, String)>,
    Json(req): Json<ReviewCandidateBody>,
) -> Result<Reply, Reply> {
    let caller = caller_from_auth(level, viewer);
    let (ws, proj) = authorized_scope(&state, &workspace, &project, caller, ProjectAccess::Write).await?;
    let decision = match req.decision.as_str() {
        "approve" => CandidateDecision::Approved,
        "reject" => CandidateDecision::Rejected,
        other => {
            return Err(bad_request(format!(
                "decision must be \"approve\" or \"reject\", got {other:?}"
            )));
        }
    };

    let Some(record) = state
        .reader
        .get_candidate(ws, proj, candidate_id.clone())
        .await
        .map_err(|error| internal_err(error.to_string()))?
    else {
        return Err(not_found("candidate not found"));
    };
    if record.status != "pending" {
        return Err((
            StatusCode::CONFLICT,
            Json(json!({ "error": "not_pending", "status": record.status })),
        ));
    }

    let actor_ctx = actor.map(|Extension(actor)| actor);
    let reviewer = actor_ctx
        .as_ref()
        .and_then(|actor| actor.user.clone())
        .unwrap_or_else(|| "operator".to_string());
    let note = req
        .note
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    if decision == CandidateDecision::Rejected {
        let updated = state
            .writer
            .review_candidate(ws, proj, candidate_id, decision, reviewer, note, None)
            .await
            .map_err(|error| internal_err(error.to_string()))?;
        return match updated {
            Some(updated) => Ok((StatusCode::OK, Json(json!({ "candidate": updated })))),
            None => Err((
                StatusCode::CONFLICT,
                Json(json!({ "error": "not_pending" })),
            )),
        };
    }

    let path = validated_path(&record.path)?;
    let frontmatter = candidate_frontmatter(&record);
    let precondition = match parse_expected_page_id(record.expected_page_id.as_deref())? {
        Some(page_id) => PagePrecondition::Latest(page_id),
        None => PagePrecondition::Absent,
    };
    let author_id = viewer.map(|Extension(viewer)| viewer.user());
    let actor_ctx = actor_ctx.unwrap_or_else(ActorContext::anonymous);
    let request = WritePageRequest {
        workspace_id: ws,
        project_id: proj,
        path: path.clone(),
        frontmatter,
        body: record.body.clone(),
        tier: Tier::Semantic,
        pinned: false,
        title: record.title.clone(),
        admission_ctx: None,
        author_id,
        evidence: Vec::new(),
        actor: actor_ctx,
        trust_class: Some(TrustClass::OperatorAuthored),
    };
    match state
        .wiki
        .write_page_if_non_escalating(request, precondition)
        .await
    {
        Ok(ConditionalWrite::Written(page_id)) => {
            let checkpoint = checkpoint_or_warn(
                &state.wiki,
                format!(
                    "approve candidate {} for {workspace}/{project}: {}",
                    record.id,
                    path.as_str()
                ),
            )
            .await;
            let updated = state
                .writer
                .review_candidate(
                    ws,
                    proj,
                    candidate_id,
                    decision,
                    reviewer,
                    note,
                    Some(page_id.to_string()),
                )
                .await
                .map_err(|error| internal_err(error.to_string()))?;
            match updated {
                Some(updated) => Ok((
                    StatusCode::OK,
                    Json(json!({
                        "candidate": updated,
                        "page_id": page_id.to_string(),
                        "checkpoint": checkpoint,
                    })),
                )),
                None => Err((
                    StatusCode::CONFLICT,
                    Json(json!({ "error": "not_pending" })),
                )),
            }
        }
        Ok(ConditionalWrite::Mismatch { current }) => Err(precondition_failed(&path, current)),
        Err(error) => Err(internal_err(error.to_string())),
    }
}

/// Page frontmatter for an approved candidate: its kind, abstract, title and
/// tags (plus a `proposal:<id>` tag linking the page back to the proposal).
fn candidate_frontmatter(record: &CandidateRecord) -> Value {
    let mut fm = serde_json::Map::new();
    if let Some(kind) = record.kind.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        fm.insert("kind".into(), Value::String(kind.to_string()));
    }
    if let Some(abstract_text) = record
        .abstract_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        fm.insert("abstract".into(), Value::String(abstract_text.to_string()));
    }
    if let Some(title) = record.title.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        fm.insert("title".into(), Value::String(title.to_string()));
    }
    let mut tags = record.tags.clone();
    tags.push(format!("proposal:{}", record.id));
    fm.insert("tags".into(), json!(tags));
    Value::Object(fm)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ai_memory_store::Store;
    use axum::body::Body;
    use axum::body::to_bytes;
    use axum::http::Request;
    use tempfile::TempDir;
    use tower::ServiceExt;

    fn test_router() -> (TempDir, Router, Store) {
        let tmp = TempDir::new().unwrap();
        let store = Store::open(tmp.path()).unwrap();
        let wiki = Wiki::new(tmp.path(), store.writer.clone())
            .unwrap()
            .with_store_reader(store.reader.clone());
        let router = router(AgentApiState {
            reader: store.reader.clone(),
            writer: store.writer.clone(),
            wiki,
        });
        (tmp, router, store)
    }

    async fn ensure_scope(store: &Store, workspace: &str, project: &str) {
        let ws = store.writer.get_or_create_workspace(workspace).await.unwrap();
        store
            .writer
            .get_or_create_project(ws, project, None)
            .await
            .unwrap();
    }

    async fn post_json(router: &Router, uri: &str, body: Value) -> (StatusCode, Value) {
        let resp = router
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("content-type", "application/json")
                    .body(Body::from(serde_json::to_vec(&body).unwrap()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    async fn get_json(router: &Router, uri: &str) -> (StatusCode, Value) {
        let resp = router
            .clone()
            .oneshot(Request::builder().uri(uri).body(Body::empty()).unwrap())
            .await
            .unwrap();
        let status = resp.status();
        let bytes = to_bytes(resp.into_body(), usize::MAX).await.unwrap();
        (status, serde_json::from_slice(&bytes).unwrap_or(Value::Null))
    }

    fn candidate_uri(project: &str, id: &str) -> String {
        format!("/api/v1/workspaces/default/projects/{project}/candidates/{id}/review")
    }

    #[tokio::test]
    async fn candidate_approve_writes_the_page_and_records_the_review() {
        let (_tmp, router, store) = test_router();
        ensure_scope(&store, "default", "audit").await;
        let (status, body) = post_json(
            &router,
            "/api/v1/workspaces/default/projects/audit/candidates",
            json!({
                "path": "notes/candidate.md",
                "body": "# Candidate page\n\nproposed body",
                "title": "Candidate page",
                "kind": "note",
                "abstract": "a candidate",
                "tags": ["demo"],
                "evidence": [{"path": "decisions/x.md"}],
                "rationale": "because",
                "proposed_by": "test-agent"
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        let candidate = &body["candidate"];
        assert_eq!(candidate["status"], "pending");
        assert_eq!(candidate["proposed_by"], "test-agent");
        assert_eq!(candidate["abstract"], "a candidate");
        let id = candidate["id"].as_str().unwrap().to_string();

        let (status, body) = get_json(
            &router,
            "/api/v1/workspaces/default/projects/audit/candidates?status=pending",
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        assert_eq!(body["candidates"].as_array().unwrap().len(), 1);

        let (status, body) = post_json(
            &router,
            &candidate_uri("audit", &id),
            json!({"decision": "approve", "note": "ok"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["candidate"]["status"], "approved");
        assert_eq!(body["candidate"]["reviewer"], "operator");
        assert!(body["page_id"].as_str().is_some());

        let pages = store
            .reader
            .list_unexpired_pages("default", "audit")
            .await
            .unwrap();
        assert!(
            pages.iter().any(|p| p.path == "notes/candidate.md"),
            "{pages:?}"
        );

        let (status, body) = post_json(
            &router,
            &candidate_uri("audit", &id),
            json!({"decision": "reject"}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);
        assert_eq!(body["error"], "not_pending");
    }

    #[tokio::test]
    async fn candidate_reject_records_the_decision_and_writes_nothing() {
        let (_tmp, router, store) = test_router();
        ensure_scope(&store, "default", "audit").await;
        let (_, body) = post_json(
            &router,
            "/api/v1/workspaces/default/projects/audit/candidates",
            json!({"path": "notes/nope.md", "body": "# Nope"}),
        )
        .await;
        let id = body["candidate"]["id"].as_str().unwrap().to_string();
        let (status, body) = post_json(
            &router,
            &candidate_uri("audit", &id),
            json!({"decision": "reject", "note": "not needed"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_eq!(body["candidate"]["status"], "rejected");
        assert_eq!(body["candidate"]["review_note"], "not needed");
        let pages = store
            .reader
            .list_unexpired_pages("default", "audit")
            .await
            .unwrap();
        assert!(pages.is_empty(), "{pages:?}");
    }

    #[tokio::test]
    async fn candidate_approve_respects_the_precondition() {
        let (_tmp, router, store) = test_router();
        ensure_scope(&store, "default", "audit").await;
        let (_, first) = post_json(
            &router,
            "/api/v1/workspaces/default/projects/audit/candidates",
            json!({"path": "notes/dup.md", "body": "# First"}),
        )
        .await;
        let first_id = first["candidate"]["id"].as_str().unwrap().to_string();
        let (status, _) = post_json(
            &router,
            &candidate_uri("audit", &first_id),
            json!({"decision": "approve"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK);

        let (_, second) = post_json(
            &router,
            "/api/v1/workspaces/default/projects/audit/candidates",
            json!({"path": "notes/dup.md", "body": "# Second"}),
        )
        .await;
        let second_id = second["candidate"]["id"].as_str().unwrap().to_string();
        let (status, body) = post_json(
            &router,
            &candidate_uri("audit", &second_id),
            json!({"decision": "approve"}),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert_eq!(body["error"], "precondition_failed");
        assert!(body["current_page_id"].as_str().is_some());

        let (_, current) = get_json(
            &router,
            &format!("/api/v1/workspaces/default/projects/audit/candidates/{second_id}"),
        )
        .await;
        assert_eq!(current["candidate"]["status"], "pending");
    }

    #[tokio::test]
    async fn candidate_approve_with_expected_page_id_updates_the_page() {
        let (_tmp, router, store) = test_router();
        ensure_scope(&store, "default", "audit").await;
        let (status, body) = post_json(
            &router,
            "/api/v1/workspaces/default/projects/audit/pages",
            json!({"path": "notes/page.md", "body": "# v1", "create_only": true}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        let page_id = body["page_id"].as_str().unwrap().to_string();

        let (status, body) = post_json(
            &router,
            "/api/v1/workspaces/default/projects/audit/candidates",
            json!({"path": "notes/page.md", "body": "# v2", "expected_page_id": page_id}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        let cand_id = body["candidate"]["id"].as_str().unwrap().to_string();
        let (status, body) = post_json(
            &router,
            &candidate_uri("audit", &cand_id),
            json!({"decision": "approve"}),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        assert_ne!(body["page_id"].as_str().unwrap(), page_id);
    }

    #[tokio::test]
    async fn http_write_requires_and_checks_precondition() {
        let (_tmp, router, store) = test_router();
        ensure_scope(&store, "default", "audit").await;
        let uri = "/api/v1/workspaces/default/projects/audit/pages";

        let (status, _) = post_json(&router, uri, json!({"path": "notes/w.md", "body": "# W"})).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);

        let (status, body) =
            post_json(&router, uri, json!({"path": "notes/w.md", "body": "# W", "create_only": true}))
                .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        let page_id = body["page_id"].as_str().unwrap().to_string();

        let (status, body) =
            post_json(&router, uri, json!({"path": "notes/w.md", "body": "# W2", "create_only": true}))
                .await;
        assert_eq!(status, StatusCode::CONFLICT, "{body}");
        assert_eq!(body["error"], "precondition_failed");
        assert_eq!(body["current_page_id"].as_str(), Some(page_id.as_str()));

        let (status, _) = post_json(
            &router,
            uri,
            json!({
                "path": "notes/w.md",
                "body": "# W3",
                "expected_page_id": PageId::new().to_string()
            }),
        )
        .await;
        assert_eq!(status, StatusCode::CONFLICT);

        let (status, body) = post_json(
            &router,
            uri,
            json!({"path": "notes/w.md", "body": "# W4", "expected_page_id": page_id}),
        )
        .await;
        assert_eq!(status, StatusCode::CREATED, "{body}");
        assert_ne!(body["page_id"].as_str().unwrap(), page_id);
    }

    #[tokio::test]
    async fn unknown_project_fails_closed() {
        let (_tmp, router, _store) = test_router();
        let (status, _) = post_json(
            &router,
            "/api/v1/workspaces/default/projects/missing/candidates",
            json!({"path": "notes/x.md", "body": "# X"}),
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
        let (status, _) = get_json(
            &router,
            "/api/v1/workspaces/default/projects/missing/candidates",
        )
        .await;
        assert_eq!(status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn invalid_candidate_inputs_are_refused() {
        let (_tmp, router, store) = test_router();
        ensure_scope(&store, "default", "audit").await;
        let uri = "/api/v1/workspaces/default/projects/audit/candidates";
        let (status, _) = post_json(&router, uri, json!({"path": "notes/x.md", "body": "  "})).await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let (status, _) =
            post_json(&router, uri, json!({"path": "notes/x.md", "body": "# X", "evidence": "nope"}))
                .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
        let (status, _) = post_json(
            &router,
            uri,
            json!({"path": "../escape.md", "body": "# X"}),
        )
        .await;
        assert_eq!(status, StatusCode::UNPROCESSABLE_ENTITY);
    }
}

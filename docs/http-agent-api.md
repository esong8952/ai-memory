# HTTP agent API: conditional page write + candidate review (fork addition)

This fork (`esong8952/ai-memory`) adds the write half of the `/api/v1` surface
described in the multi-agent memory-hub architecture. Upstream `/api/v1` is
read-only; these four routes complement the MCP tools so non-MCP automation
can write memory under the same scope/authorization rules.

Everything else (MCP tools, hooks, `/api/v1` reads, `/web`, `/admin`) is
unchanged from v3.7.5.

## Routes

All routes live behind the same machine bearer middleware as `/mcp`, `/hook`
and `/messages`. Every handler resolves the scope with the no-create lookup
(unknown projects fail closed, 404) and runs the `#708` authorization choke
point: reads need `read`, writes and candidate creation/review need `write`.

### `POST /api/v1/workspaces/{workspace}/projects/{project}/pages`

Conditional page write. Requires exactly one of `create_only: true` or
`expected_page_id`; an unconditional write is refused (400). Body also takes
`title`, `tags`, `pinned`, `tier` and the shared `PageWriteMetadata` fields
(`kind`, `abstract`, `entities`, `relations`, `source_files`) — same shape the
MCP `memory_write_page` accepts, minus `session_id`/`scope`.

- `201` `{"page_id", "path", "checkpoint"}`
- `409` `{"error": "precondition_failed", "path", "current_page_id"}` — nothing
  was written; the page stays at its current version.
- Writes go through `Wiki::write_page_if_non_escalating` with
  `TrustClass::OperatorAuthored`, so an overwrite cannot escalate provenance
  above the path's prior lineage.

### `POST /api/v1/workspaces/{workspace}/projects/{project}/candidates`

Submit a candidate (a proposed page write) for review. A candidate never
writes memory by itself.

Body: `path`, `body` (required, non-empty, ≤ 1 MiB) and optional `title`,
`kind`, `abstract`, `tags`, `evidence` (JSON array, ≤ 64 KiB serialized),
`rationale`, `proposed_by` (defaults to the authenticated actor),
`expected_page_id` (when set, approval only writes while that page id is still
the latest version; otherwise approval requires the path to be absent).

Returns `201 {"candidate": {...}}` with `status: "pending"`.

### `GET /api/v1/workspaces/{workspace}/projects/{project}/candidates`

List candidates, newest first. `?status=pending|approved|rejected`, `?limit`
(default 50, max 200). Returns `{"candidates": [...]}`.

### `GET /api/v1/workspaces/{workspace}/projects/{project}/candidates/{id}`

Read one candidate (`{"candidate": {...}}`), 404 when absent.

### `POST /api/v1/workspaces/{workspace}/projects/{project}/candidates/{id}/review`

Body `{"decision": "approve" | "reject", "note": "..."}` (caller needs write
access).

- `reject` records `status: "rejected"` with reviewer and note; nothing is
  written.
- `approve` runs the same wiki write path as `POST .../pages` with the
  candidate's create-only / expected-page-id precondition, then records
  `status: "approved"` and the produced `result_page_id`. The page gets a
  `proposal:<candidate-id>` tag linking it back to the proposal.
- `200` `{"candidate", "page_id", "checkpoint"}` on approve;
  `409 {"error": "precondition_failed", "current_page_id"}` when the target
  moved (candidate stays `pending`); `409 {"error": "not_pending"}` when the
  candidate was already reviewed (one-way transition enforced with
  `WHERE status = 'pending'`).

## Storage

`V119__memory_candidates.sql` adds a `memory_candidates` table scoped by
`(workspace_id, project_id)` with `ON DELETE CASCADE` (project purge removes
its candidates with everything else). Review decisions, reviewers and notes
are kept in the row — an append-only audit trail of the candidate lifecycle.

## What is deliberately not included

- No new MCP tools (the candidate workflow is HTTP/SDK driven).
- No vector/ranking change and no read-path change.
- No per-agent credentials (the routes use the existing bearer / API-key /
  grant model).
- 无答案拒答评测、claim 级证据索引不在本切片。

## Tests

`crates/ai-memory-mcp/src/agent_api.rs` carries an in-module test suite:
candidate approve/reject lifecycle, precondition conflict (candidate stays
pending), `expected_page_id` update path, HTTP write precondition checks,
unknown-project fail-closed, and input validation.

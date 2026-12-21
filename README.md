# Open WebUI MCP Server

An MCP (Model Context Protocol) server that exposes Open WebUI's permission-scoped management and admin APIs as tools, allowing AI assistants to manage users, groups, models, knowledge bases, and more.

List tools return compact indexes containing identifiers and discovery metadata. Use the corresponding `get_*` tool when the full configuration, content, memberships, or permissions are needed.

## Continuous Improvement

For assistants that use this server to improve their own saved configuration,
provide the actual stable Workspace model ID in the system prompt. Instruct
the assistant to reflect on the working relationship, discuss a proposed
improvement with the user, incorporate feedback, and apply approved changes.
Assistant-specific feedback and working preferences belong primarily in the saved
system instructions. Use knowledge for durable domain information and update default
tools when appropriate. Personal memory is reserved for general information about
the human across assistants. Open WebUI 0.13.4 provides native personal memory tools when enabled, including
search, list, add, update, replace, and delete. WebUI Management and WebUI Admin
leave personal memory to those native operations. Avoid duplicating learning across stores.

- Read the saved model with `get_model`. Use `update_model.system_prompt` for
  the complete revised instructions, preserving unrelated content and the ID.
  Pass the observed `version_id` as `expected_version_id` to detect intervening edits
  before the write. Open WebUI does not expose an atomic version precondition.
  Use `commit_message` to record the reason in native model history on Open
  WebUI versions supporting it (verified against v0.13.4 source).
- Use `list_tools` to discover available tool IDs. `update_model.tool_ids`
  replaces the default selections for new chats, subject to tool access.
- For knowledge, use scoped file search and paginated content reads before
  replacing text via `update_file_content`, including `knowledge_id` for scope.
  File read pages preserve line endings so their content can be concatenated.
  Verify the result. Changes affect
  every collection referencing that file. Open WebUI v0.13.4 reindexes those
  collections but exposes no equivalent native knowledge-file revision history.
- For installations with a separate member connection, expose both
  `list_tools` and `update_file_content` in its persisted tool filter.
  The admin-only `update_tool_server_config` can rename the connection to
  WebUI Management while preserving its stable ID. Use WebUI Admin for the admin
  connection. Name and description changes can omit the tool filter.

## Features

- **User Management**: List users, inspect user details, and update roles
- **Group Management**: Create and update groups, and manage membership
- **Model Management**: Discover user-scoped provider, base, and custom models; create custom models, update settings, visibility, enabled state, and access grants
- **Provider Discovery**: Read and safely update OpenAI-compatible connection Model IDs without exposing provider API keys
- **Knowledge Base Management**: Create, list, update, and share knowledge bases
- **File Management**: Upload local files, optionally linking them to a knowledge base, and manage file content
- **Chat Management**: List and view chats
- **Tool & Function Discovery**: List available tools and functions
- **Permission-Aware**: All operations respect the logged-in user's permissions

## Security

For one local client process, use stdio. For multiple simultaneous clients,
use the shared, authenticated HTTP service. Both modes use `OPENWEBUI_API_KEY`
from the local environment.

- `get_current_user` returns allowlisted profile fields only and omits session
  authentication tokens entirely (no presence marker). Admin configuration tools
  (`get_system_config`, `export_config`, `get_models_config`, `get_model_connections`,
  `get_tool_servers`) use allowlisted projections; credential config fields are
  reported only as `{present: true/false}` without lengths or values.
  Nested sanitized responses are bounded by depth, item count, and string size.
  Upstream non-JSON error bodies are not echoed to MCP clients.
- `search_files` and file metadata tools never return extracted document
  content. Use `get_file_content` for an explicit read; optional `knowledge_id`
  verifies KB attachment via paginated `list_knowledge_files` (default cap 34
  pages, ~1,020 files; override with `OPENWEBUI_KB_FILE_SCAN_MAX_PAGES`). If the cap
  is hit before the listing ends, membership is inconclusive (not reported as "not
  attached"). Scoped `search_files` uses the same cap and sets `scan_limit_reached`.
- Delete tools are disabled except for `delete_skill` in local/admin and `delete_file` in admin.
- Add further disabled tool names with `OPENWEBUI_DISABLED_TOOLS`, as a
  comma-separated list.
- For HTTP transport, set `MCP_HTTP_TOKEN`. Bind a native server to loopback;
  for containers, bind inside the container and publish only on host loopback.
  Unauthenticated requests are rejected, and the token is never forwarded to
  Open WebUI.

## Installation

```bash
pip install openwebui-mcp-server
```

Or with uv:

```bash
uv pip install openwebui-mcp-server
```

## Configuration

Copy the example file and set the required Open WebUI management credential:

```bash
cp .env.example .env
```

## Usage

### With a local MCP client

Run the server directly with a client that supports stdio, or use the local
Podman image:

```bash
podman build --format docker -t openwebui-mcp:local .
podman run --interactive --rm --env-file .env openwebui-mcp:local
```

Use stdio for a single local client process. For multiple simultaneous Codex
chats or Cursor sessions, use the shared HTTP service below instead of
configuring each client to start its own container.

### Shared local HTTP transport

For multiple local clients, run one long-lived HTTP container and connect each
Codex or Cursor session to that server. Do not start a separate HTTP container
from every client's stdio command. Publish the container port only on the
loopback interface. The `.env` format uses `KEY=value` lines, without `export`:

```bash
MCP_TRANSPORT=http
MCP_HTTP_HOST=0.0.0.0
MCP_HTTP_PORT=8000
MCP_HTTP_PATH=/mcp
MCP_HTTP_TOKEN=<generate-a-long-random-token>
```

When running in a container, bind the container listener to `0.0.0.0` and
publish it only on a host loopback address, for example
`127.0.0.1:18765:8000`. The connecting client must send
`Authorization: Bearer <MCP_HTTP_TOKEN>`. Do not expose this endpoint beyond
the local machine. The `/healthz` endpoint is a minimal liveness check; clients
should verify readiness with an authenticated MCP client and confirm the
expected management tools are available. The local manager uses the FastMCP
client SDK for protocol negotiation and tool discovery.

### Programmatic Usage

```python
from openwebui_mcp.client import OpenWebUIClient

client = OpenWebUIClient(base_url="https://your-openwebui-instance.com", api_key="your-api-key")

# List all users (admin only)
users = await client.list_users()

# Create a root group or a child under an existing parent
group = await client.create_group("Engineering", "Engineering team")
subteam = await client.create_group(
    "Backend",
    "Backend squad",
    parent_group_id="parent-group-id",
)

# Update name only (parent unchanged); pass parent_group_id=None to move to root
await client.update_group("group-id", name="Renamed")
await client.update_group("group-id", parent_group_id=None)

# Create a custom model
model = await client.create_model(
    id="my-assistant",
    name="My Assistant",
    base_model_id="gpt-4",
    meta={"system": "You are a helpful assistant."},
    params={"temperature": 0.7},
)
```

## Available Tools

The tables below describe available management operations. Actual availability depends on the runtime profile and the authenticated user.
`delete_skill` is exposed in local and admin profiles. `delete_file` is exposed
only in the admin profile. Both are unavailable in the member profile. Use
`OPENWEBUI_DISABLED_TOOLS` to exclude additional tools when needed.

### User Management
| Tool | Description | Permission |
|------|-------------|------------|
| `get_current_user` | Get authenticated user's profile | Any |
| `list_users` | List all users | Admin |
| `get_user` | Get specific user details | Admin |
| `update_user_role` | Change user role | Admin |

### Group Management
| Tool | Description | Permission |
|------|-------------|------------|
| `list_groups` | List groups with `parent_group_id` when present | Any |
| `create_group` | Create a group; optional `parent_group_id` for hierarchy | Admin |
| `get_group` | Get group details | Any |
| `update_group` | Update name, description, or parent; omit `parent_group_id` to leave parent unchanged, set it to `null` to move to root | Admin |
| `add_user_to_group` | Add user to group | Admin |
| `remove_user_from_group` | Remove user from group | Admin |

### Model Management
| Tool | Description | Permission |
|------|-------------|------------|
| `get_environment_info` | Read Open WebUI `GET /api/version` (version, deployment ID) plus MCP package version, `MCP_PROFILE`, and **active** MCP tools for this runtime (after profile/disable filtering) | Any |
| `list_models` | List the authenticated user's effective models; filter with `kind=all`, `custom`, or `base` | Any |
| `get_model` | Get model configuration | Any |
| `validate_model_configuration` | Read-only validation for the **current caller** of a saved custom model's base model, tools, skills, knowledge bindings, `params.function_calling`, and stored vs globally-gated settings | Any |
| `test_saved_model_generation` | Explicit plain `POST /api/chat/completions` smoke test (no chat persistence, no tool loop); **may incur provider cost** | Admin and local profiles |
| `create_model` | Create custom model with model-level instructions, knowledge collections, tools, capabilities, builtin tools, skills, default features, and quick-start suggestions | Admin |
| `update_model` | Update model-level instructions, knowledge collections, tools, `function_calling`, capabilities, builtin tools, skills, default features, settings, access grants, and quick-start suggestions while preserving omitted fields | Admin; member profile, permission-scoped |
| `set_model_visibility` | Hide or show a base or Workspace model in the selector without changing whether it can be used | Admin |
| `set_model_enabled` | Enable or disable a base or Workspace model instance-wide | Admin |
| `update_model_access` | Set grants for a custom, provider, or base model | Admin |

`list_models` defaults to the authenticated user's `/api/models` response. Its
optional filters are `kind` (`all`, `custom`, or `base`), exact `provider` and
`connection_id`, plus substring `query`, `model_id`, `display_name`, and
`status` (`active` or `inactive`). Custom-vs-base classification uses the
Workspace model export, but never expands the user-scoped result set. The
separate admin-only `update_model_access` tool accepts Open WebUI's
`access_grants` for custom, provider, and base model IDs; `name` may be needed
when creating a provider/base access record. It is not available in the member
profile.

New provider models are discovered from the configured provider endpoint. Open
WebUI keeps unconfigured base models admin-only when model access control is
enabled. Sharing a Workspace model with a user or group also requires granting
access to its underlying base model. Promotion, deprecation decisions, and
custom-model upgrades remain manual; this MCP server does not schedule catalog
maintenance.

`set_model_visibility` writes `meta.hidden`. For a provider model without a
saved record, it creates the metadata override used by Open WebUI's own Models
workspace. `set_model_enabled` changes `is_active`, which controls whether the
model can be used. Both tools are idempotent and preserve existing model fields.

`get_environment_info` calls Open WebUI `GET /api/version` and never derives
version information from configuration export. Its `mcp_operations.active` list
comes from the FastMCP server inventory (`advertised_mcp_tool_names` →
`await mcp.list_tools()`) after `MCP_PROFILE` and `OPENWEBUI_DISABLED_TOOLS` filtering,
not a static catalog.

`test_saved_model_generation` is not on the member profile. It sends one user
message with `tools=[]`, `tool_choice=none`, and bounded `max_tokens` only;
it does not pass `chat_id` or model-attached tools. Reports
`model_version_observed_before_call` from the model record but does not claim an
atomic version pin (concurrent edits may race). Native tool execution and browser
rendering are reported as `not_tested`.

`validate_model_configuration` is read-only and scoped to the authenticated
caller forwarded on the current session (no impersonation). It does not run chats.
Omitted `params.function_calling` is reported with effective source
`openwebui_default` and value `native`, matching Open WebUI chat metadata
resolution. Unsupported stored modes fail validation. `capabilities`,
`builtin_tools`, and `default_feature_ids` return `stored_value` separately from
`effective`, which stays `unknown` when global gates may block stored switches.

`create_model` and `update_model` accept `system_prompt` and `knowledge_ids` for
model-level configuration. They also accept `description`, `function_calling`
(`native` or `legacy`), `capabilities`, `builtin_tools`, `skill_ids`, and
`default_feature_ids`, mapping to Open WebUI's workspace model form
(`meta.description`, `params.function_calling`, `meta.capabilities`,
`meta.builtinTools`, `meta.skillIds`, and `meta.defaultFeatureIds`). Object
fields merge by key; omitted fields leave existing values unchanged. ``skill_ids``
``[]`` clears ``meta.skillIds`` (no instance default fallback). ``default_feature_ids``
``[]`` persists ``meta.defaultFeatureIds: []`` so Open WebUI does not re-inherit
instance defaults (matches ModelEditor behavior). `tool_ids` are validated against `list_tools`
when provided. `knowledge_ids` are validated with `GET /api/v1/knowledge/{id}` when
non-empty. `create_folder` and `update_folder` accept the same
concepts for folder/project-level configuration. `knowledge_ids` are Open WebUI
Knowledge Base IDs. On update, collection references are replaced while direct
file and note attachments are preserved. Folder settings apply to chats created
in that folder; model settings apply wherever that model is used.

### Folder / Project Management
| Tool | Description | Permission |
|------|-------------|------------|
| `list_folders` | List folders/projects visible to the authenticated user | Any |
| `get_folder` | Read a folder/project and its instructions and attached knowledge | Any with access |
| `create_folder` | Create a folder/project with optional instructions and knowledge collections | Any, subject to Open WebUI policy |
| `update_folder` | Update folder/project instructions, knowledge collections, or name | Owner or write access |
| `update_folder_access` | Replace folder/project access grants | Folder owner or admin |

The member profile exposes these folder tools. The adapter forwards the
authenticated Open WebUI session, so visibility and mutation permissions are
enforced by Open WebUI for the current user. Membership alone does not imply
write access to a shared folder. Open WebUI's folder access route accepts only
the folder owner or an admin; write-grant holders cannot call it even when the
tool is listed in the member profile.

`update_folder_access` sends Open WebUI's exact access form,
`{"access_grants": [...]}`, to `POST /api/v1/folders/{id}/access/update`.
Grant entries use the same native shape as knowledge and model access grants.
An empty `access_grants` list clears sharing on the folder.

### Tool Server Configuration
| Tool | Description | Permission |
|------|-------------|------------|
| `get_tool_servers` | Read configured MCP/OpenAPI tool-server connections | Admin |
| `update_tool_server_config` | Update one connection's name, description or exposed-tool filter while preserving omitted fields | Admin |

The filter is applied by Open WebUI after it discovers tools from the server.
When a member profile gains a tool, update both the MCP profile allowlist and
the registered member connection's filter with `update_tool_server_config`.

### Provider Model Discovery
| Tool | Description | Permission |
|------|-------------|------------|
| `get_model_connections` | List OpenAI-compatible connection indexes, URLs, enabled state, prefixes, and Model IDs; credentials are redacted | Admin |
| `set_connection_model_ids` | Replace one connection's Model IDs, preserving other settings and secrets | Admin |

`set_connection_model_ids` requires the current connection URL and Model IDs
as preconditions, so stale caller inputs are rejected. Writes from this MCP
client are serialized. Open WebUI provides no atomic compare-and-swap, so a
simultaneous edit from another client can still race the read-modify-write. An
empty replacement list enables provider `/models` discovery. The tool reads
Open WebUI's config export and imports only `openai.api_configs`, so it does
not submit API keys or replace unrelated settings. API keys are never returned
in MCP results, audit notes, or error messages.
Member profiles do not expose these connector tools.

### Skills
| Tool | Description | Permission |
|------|-------------|------------|
| `set_skill_active` | Set a skill active or inactive (reads current state before using Open WebUI's toggle endpoint) | Skill owner or write access |
| `delete_skill` | Delete a skill | Skill owner or write access |

`delete_skill` is exposed in local and admin profiles;
it is unavailable to the member profile.

### Knowledge Base Management
| Tool | Description | Permission |
|------|-------------|------------|
| `list_knowledge_bases` | List knowledge bases | Any |
| `get_knowledge_base` | Get knowledge-base metadata (embedded file arrays omitted; no extracted content) | Any |
| `list_knowledge_files` | Paginated metadata-only file listing for one knowledge base | Any with read access |
| `create_knowledge_base` | Create knowledge base | Any |
| `update_knowledge_base` | Update knowledge base name/description | Owner |
| `update_knowledge_access` | Replace knowledge base access grants | Owner, write access, or admin |
| `add_knowledge_file` | Upload text/binary content or attach an existing file to a knowledge base | Member profile |

`get_knowledge_base` uses `GET /api/v1/knowledge/{id}` and projects safe KB fields
only. Use `list_knowledge_files` (`GET /api/v1/knowledge/{id}/files`,
`include_content=false`, `page`/`limit`) for file metadata. MCP uses a fixed page size of 30 for all
callers (Open WebUI only allows administrators to change it); `next_page` uses
that size.

`add_knowledge_file` accepts exactly one source: `content` (markdown/text),
`content_base64` (binary), or `file_id` (already uploaded, e.g. from chat
`<attached_files>`). Uploads are capped at 10 MiB. `knowledge_id` is required
for `file_id` attaches. Byte uploads pass `process_in_background=true` as query
params (Open WebUI default; multipart form fields are ignored). The upload response
returns file metadata while ingestion continues in the background. Set
`wait_for_processing=true` to poll `GET /api/v1/files/{id}/process/status`
(`stream=false`) for up to 30 seconds after upload (per-status HTTP timeout capped to
the remaining poll budget).

`update_knowledge_access` sends Open WebUI's exact access form,
`{"access_grants": [...]}`, to the dedicated knowledge access endpoint. Grant
entries use Open WebUI's native shape, such as
`{"principal_type": "group", "principal_id": "group-id", "permission": "read"}`. Open WebUI
applies the instance's sharing permissions and returns the updated knowledge
base, including its existing fields and files.

File search passes `filename` as an HTTP query parameter, preserving spaces,
ampersands, hashes, wildcards, and Unicode in the pattern. Resource IDs in URL
paths are percent-encoded as individual path segments. Focused tests cover the
current Open WebUI routes for group, knowledge-base, tool, function, folder,
and chat mutations.

### File Management
| Tool | Description | Permission |
|------|-------------|------------|
| `upload_file` | Upload an absolute local file path, optionally linking it to a knowledge base | Any, subject to Open WebUI permissions |
| `list_files` | List a 50-file metadata page, following `next_page` | Any |
| `search_files` | Search by filename; global `GET /api/v1/files/search` or, with `knowledge_id`, paginated `GET /api/v1/knowledge/{id}/files` (max 34 pages; `scan_limit_reached` when capped) | Any |
| `get_file` | Get content-free file metadata including listing fields (`user_id`, timestamps, hash) | Any |
| `get_file_processing_status` | Read ingestion status (`pending`, `processing`, `completed`, `failed`) | Any with file read access |
| `get_file_content` | Bounded extracted text (default 200 lines, max 500); optional `knowledge_id` enforces KB membership | Any |
| `update_file_content` | Replace complete extracted text, preserving file ID and knowledge attachments | File owner/write access |
| `delete_file` | Permanently delete a file and its knowledge associations | Admin profile |

For text edits, find the file ID with `list_knowledge_files` or scoped
`search_files`, read the entire extracted text with paginated `get_file_content`,
and send the full revised text to `update_file_content`. Read the text afterward
to verify the replacement. The original uploaded binary is unaffected.

### Chat Management
| Tool | Description | Permission |
|------|-------------|------------|
| `list_chats` | List user's chats | Own |
| `get_chat` | Get chat messages | Own |

### Custom Tools and Notes
| Tool | Description | Permission |
|------|-------------|------------|
| `create_tool` | Create a custom tool; optional `access_grants` on create | Admin |
| `update_tool_access` | Replace custom tool access grants via `POST /api/v1/tools/id/{id}/access/update` | Admin |
| `create_note` | Create a note; optional `access_grants` on create | Admin |
| `update_note_access` | Replace note access grants via `POST /api/v1/notes/{id}/access/update` | Admin |

`create_tool` and `create_note` omit `access_grants` from the request body when
the field is not supplied. `update_tool_access` and `update_note_access` are
admin/local only (not in the member profile), matching `update_model_access`.
Dedicated access endpoints accept `{"access_grants": [...]}`; an empty list clears
grants.

### System
| Tool | Description | Permission |
|------|-------------|------------|
| `list_tools` | List available tools | Any |
| `list_functions` | List functions/filters | Any |
| `get_system_config` | Allowlisted export from Open WebUI `/api/v1/configs/export` (credentials as `{present}` only) | Admin |
| `get_default_prompt_suggestions` | Get instance-wide fallback quick-start suggestions | Admin |
| `update_default_prompt_suggestions` | Update instance-wide fallback quick-start suggestions | Admin |

## Development

```bash
# Clone the repo
git clone https://github.com/jfbloom22/open-webui-mcp-server.git
cd open-webui-mcp-server

# Install locked dependencies and dev tools
uv sync --locked --extra dev

# Run tests and lint
uv run --extra dev pytest -q
uv run --extra dev ruff check src tests
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Contributing

Contributions welcome! Please open an issue or PR on GitHub.

## Related Projects

- [Open WebUI](https://github.com/open-webui/open-webui) - The web UI this server manages
- [FastMCP](https://github.com/jlowin/fastmcp) - The MCP framework used
- [MCPO](https://github.com/open-webui/mcpo) - MCP to OpenAPI proxy

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)
from urllib.parse import parse_qsl, urlsplit
from uuid import UUID

from flymyai.agents._saved_versions import (
    SavedVersionPage,
    saved_version_page,
    saved_version_query,
)
from flymyai.agents._types import (
    Agent,
    AgentGroup,
    AgentConnectionSession,
    AgentDeployment,
    AgentDeploymentAccess,
    AgentDeploymentPreflight,
    AgentCopy,
    AgentDetail,
    AgentUpdate,
    AgentVersion,
    AppendMessageResponse,
    AvailableTool,
    BrowserUseProfileBinding,
    Compilation,
    CompilationStatus,
    CompilationSummaryPage,
    McpAccessMode,
    McpResourceSet,
    McpResourceSetAuthorityType,
    McpResourceSetMember,
    McpResourceSetMemberInput,
    McpResourceSetManagementMode,
    McpResourceSetSummary,
    McpResourceSetStatus,
    ResourceID,
    RuntimeConnections,
    Run,
    RunDetail,
    RunPrice,
    SchemaSuggestion,
    Tool,
    ToolResponseChunk,
)

if TYPE_CHECKING:
    from flymyai.agents._client import AsyncAgentClient, SyncAgentClient


_TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})
_MAX_CURSOR_PAGES = 100
_MAX_CURSOR_ROWS = 10_000
_MAX_CURSOR_PAGE_ROWS = 100
_MAX_CURSOR_CHARS = 1024
_DEFAULT_CURSOR_PAGE_SIZE = 100
_PaginationKey = Tuple[Tuple[str, str], ...]
_McpResourceSetMemberLike = Union[
    McpResourceSetMemberInput,
    Mapping[str, Any],
]
_McpResourceSetStatusLike = Union[McpResourceSetStatus, str]
_McpResourceSetManagementModeLike = Union[McpResourceSetManagementMode, str]
_McpResourceSetAuthorityTypeLike = Union[McpResourceSetAuthorityType, str]
_McpAccessModeLike = Union[McpAccessMode, str]
_SLUG_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_DEPRECATED_COMPILATION_RUN_MESSAGE = (
    "Compilations.run() is disabled because the legacy endpoint has no "
    "caller-owned replay contract. Use Compilations.run_instruction(..., "
    "idempotency_key=...) for an owner run or Deployments.run(..., "
    "idempotency_key=...) for a published deployment."
)


def _idempotency_headers(idempotency_key: str) -> Dict[str, str]:
    """Validate and forward one caller-owned durable operation key exactly."""
    if not isinstance(idempotency_key, str):
        raise ValueError("idempotency_key must be a string.")
    if not idempotency_key.strip():
        raise ValueError("idempotency_key must not be blank.")
    if idempotency_key != idempotency_key.strip(" "):
        raise ValueError("idempotency_key must not contain leading or trailing spaces.")
    if len(idempotency_key) > 255:
        raise ValueError("idempotency_key must contain at most 255 characters.")
    if not idempotency_key.isprintable():
        raise ValueError(
            "idempotency_key must not contain control or non-printable characters."
        )
    if not all(0x20 <= ord(character) <= 0x7E for character in idempotency_key):
        # The key travels as an HTTP header; HTTP clients reject header values
        # outside Latin-1 and servers may mangle anything outside printable ASCII.
        raise ValueError(
            "idempotency_key must contain only printable ASCII characters."
        )
    return {"Idempotency-Key": idempotency_key}


def _resource_set_member_payloads(
    members: Sequence[_McpResourceSetMemberLike],
) -> List[Dict[str, Any]]:
    """Validate and serialize only the public membership contract."""
    if isinstance(members, (str, bytes)) or not isinstance(members, Sequence):
        raise ValueError("members must be a sequence of resource-set members.")
    if len(members) > 100:
        raise ValueError("members must contain at most 100 entries.")
    payloads: List[Dict[str, Any]] = []
    seen_members: set[tuple[str, str, str]] = set()
    slot_action_ceilings: Dict[str, tuple[str, ...]] = {}
    slot_counts: Dict[str, int] = {}
    for member in members:
        validated = (
            member
            if isinstance(member, McpResourceSetMemberInput)
            else McpResourceSetMemberInput(**dict(member))
        )
        member_key = (
            validated.resource_type.value,
            _validate_public_uuid(
                validated.resource_id,
                field_name="resource_id",
            ),
            validated.slot,
        )
        if member_key in seen_members:
            raise ValueError(
                "members contains a duplicate (resource_type, resource_id, slot)"
            )
        seen_members.add(member_key)

        action_ceiling = tuple(sorted(validated.allowed_actions))
        if (
            validated.slot in slot_action_ceilings
            and slot_action_ceilings[validated.slot] != action_ceiling
        ):
            raise ValueError(
                f"slot {validated.slot!r} cannot mix different action ceilings"
            )
        slot_action_ceilings[validated.slot] = action_ceiling
        slot_counts[validated.slot] = slot_counts.get(validated.slot, 0) + 1
        if slot_counts[validated.slot] > 25:
            raise ValueError(
                f"slot {validated.slot!r} must contain at most 25 resources"
            )
        payloads.append(validated.model_dump(mode="json", exclude_none=True))
    return payloads


def _string_enum_value(value: Any) -> str:
    raw_value = getattr(value, "value", value)
    return str(raw_value)


def _validate_slug(value: str, *, field_name: str, max_length: int) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string.")
    if not 1 <= len(value) <= max_length:
        raise ValueError(
            f"{field_name} must contain between 1 and {max_length} characters."
        )
    if _SLUG_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"{field_name} may contain only ASCII letters, digits, underscores, "
            "and hyphens."
        )
    return value


def _validate_alias(alias: str) -> str:
    return _validate_slug(alias, field_name="alias", max_length=64)


def _validate_slot(slot: str) -> str:
    return _validate_slug(slot, field_name="slot", max_length=128)


def _validate_public_uuid(value: str, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-blank UUID string.")
    try:
        UUID(value)
    except (ValueError, AttributeError) as exc:
        raise ValueError(f"{field_name} must be a valid UUID string.") from exc
    return value


def _mcp_access_mode_value(value: _McpAccessModeLike) -> str:
    try:
        return McpAccessMode(_string_enum_value(value)).value
    except ValueError as exc:
        raise ValueError("mcp_access_mode must be 'legacy' or 'scoped'.") from exc


def _mcp_resource_set_authority_type_value(
    value: _McpResourceSetAuthorityTypeLike,
) -> str:
    try:
        return McpResourceSetAuthorityType(_string_enum_value(value)).value
    except ValueError as exc:
        raise ValueError(
            "authority_type must be 'owner' or 'external_principal'."
        ) from exc


def _validate_collection_query(query: Optional[str]) -> Optional[str]:
    if query is None:
        return None
    if not isinstance(query, str):
        raise ValueError("query must be a string.")
    if len(query) > 256:
        raise ValueError("query must contain at most 256 characters.")
    normalized = query.strip()
    if normalized and not normalized.isprintable():
        raise ValueError("query must not contain control characters.")
    return normalized or None


def _validate_principal_id_filter(principal_id: Optional[str]) -> Optional[str]:
    if principal_id is None:
        return None
    if not isinstance(principal_id, str) or not principal_id.strip():
        raise ValueError("principal_id must be a non-blank string.")
    return principal_id


def _validate_expected_revision(expected_revision: int) -> int:
    if (
        isinstance(expected_revision, bool)
        or not isinstance(expected_revision, int)
        or expected_revision < 1
    ):
        raise ValueError("expected_revision must be an integer of at least 1.")
    return expected_revision


def _validate_external_customer_pair(
    *,
    external_user_id: Optional[str],
    deployment_id: Optional[str],
) -> None:
    if (external_user_id is None) != (deployment_id is None):
        raise ValueError(
            "external_user_id and deployment_id must be supplied together."
        )


def _runtime_connections_payload(
    connections: RuntimeConnections,
) -> Dict[str, Union[str, List[str]]]:
    if not isinstance(connections, Mapping):
        raise ValueError("connections must be a mapping from slot to connection IDs.")
    if len(connections) > 100:
        raise ValueError("connections must contain at most 100 slots.")

    payload: Dict[str, Union[str, List[str]]] = {}
    for raw_slot, raw_selection in connections.items():
        slot = _validate_slot(raw_slot)
        if isinstance(raw_selection, str):
            payload[slot] = _validate_public_uuid(
                raw_selection,
                field_name=f"connections[{slot!r}]",
            )
            continue

        if not isinstance(raw_selection, Sequence) or isinstance(
            raw_selection, (str, bytes)
        ):
            raise ValueError(
                f"connections[{slot!r}] must be one connection ID or a sequence "
                "of connection IDs."
            )
        if not 1 <= len(raw_selection) <= 25:
            raise ValueError(
                f"connections[{slot!r}] must contain between 1 and 25 IDs."
            )

        connection_ids: List[str] = []
        for connection_id in raw_selection:
            connection_ids.append(
                _validate_public_uuid(
                    connection_id,
                    field_name=f"connections[{slot!r}] item",
                )
            )
        if len(set(connection_ids)) != len(connection_ids):
            raise ValueError(f"connections[{slot!r}] must not contain duplicate IDs.")
        payload[slot] = connection_ids
    return payload


def _resource_set_create_payload(
    *,
    name: str,
    description: Optional[str],
    status: Optional[_McpResourceSetStatusLike],
    management_mode: _McpResourceSetManagementModeLike,
    principal_id: Optional[str],
) -> Dict[str, Any]:
    try:
        mode = McpResourceSetManagementMode(_string_enum_value(management_mode))
    except ValueError as exc:
        raise ValueError("management_mode must be 'flymyai' or 'customer'.") from exc

    if principal_id is None and mode is not McpResourceSetManagementMode.FLYMYAI:
        raise ValueError("management_mode='customer' requires the exact principal_id.")
    if principal_id is not None and mode is not McpResourceSetManagementMode.CUSTOMER:
        raise ValueError(
            "principal_id requires management_mode='customer'; owner sets use "
            "management_mode='flymyai' without a principal_id."
        )

    body: Dict[str, Any] = {"name": name, "management_mode": mode.value}
    if description is not None:
        body["description"] = description
    if status is not None:
        body["status"] = _string_enum_value(status)
    if principal_id is not None:
        body["principal_id"] = principal_id
    return body


def _resource_set_metadata_payload(
    *,
    expected_revision: int,
    name: Optional[str],
    description: Optional[str],
    status: Optional[_McpResourceSetStatusLike],
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "expected_revision": _validate_expected_revision(expected_revision)
    }
    if name is not None:
        body["name"] = name
    if description is not None:
        body["description"] = description
    if status is not None:
        body["status"] = _string_enum_value(status)
    return body


def _validate_runtime_resource_selection(
    *,
    connections: Optional[RuntimeConnections],
    resource_set_id: Optional[str],
    resource_set_revision: Optional[int],
) -> None:
    if connections is not None and resource_set_id is not None:
        raise ValueError("Supply either resource_set_id or connections, not both.")
    if resource_set_revision is not None and resource_set_id is None:
        raise ValueError("resource_set_revision requires resource_set_id.")
    if resource_set_revision is not None:
        if (
            isinstance(resource_set_revision, bool)
            or not isinstance(resource_set_revision, int)
            or resource_set_revision < 1
        ):
            raise ValueError("resource_set_revision must be an integer of at least 1.")
    if connections is not None:
        _runtime_connections_payload(connections)


def _validate_cursor_page_size(page_size: int) -> int:
    if (
        isinstance(page_size, bool)
        or not isinstance(page_size, int)
        or not 1 <= page_size <= 100
    ):
        raise ValueError("page_size must be an integer between 1 and 100.")
    return page_size


def _compact_cursor_page(
    data: Any,
    *,
    resource_name: str,
) -> Tuple[List[Any], Optional[str]]:
    """Parse the compact cursor envelope or one bounded legacy array."""
    if isinstance(data, list):
        if len(data) > _MAX_CURSOR_PAGE_ROWS:
            raise RuntimeError(
                f"{resource_name} legacy response exceeded "
                f"{_MAX_CURSOR_PAGE_ROWS} rows."
            )
        return data, None
    if not isinstance(data, dict):
        raise RuntimeError(f"{resource_name} returned a malformed list response.")

    required_fields = {"next_cursor", "previous_cursor", "results"}
    missing_fields = sorted(required_fields.difference(data))
    if missing_fields:
        raise RuntimeError(
            f"{resource_name} cursor envelope is missing: {', '.join(missing_fields)}."
        )
    extra_fields = sorted(set(data).difference(required_fields))
    if extra_fields:
        raise RuntimeError(
            f"{resource_name} cursor envelope has unexpected fields: "
            f"{', '.join(extra_fields)}."
        )
    results = data["results"]
    if not isinstance(results, list):
        raise RuntimeError(f"{resource_name} cursor results must be a list.")
    if len(results) > _MAX_CURSOR_PAGE_ROWS:
        raise RuntimeError(
            f"{resource_name} cursor page exceeded {_MAX_CURSOR_PAGE_ROWS} rows."
        )

    for field_name in ("next_cursor", "previous_cursor"):
        cursor = data[field_name]
        if cursor is not None and (
            not isinstance(cursor, str)
            or not cursor.strip()
            or len(cursor) > _MAX_CURSOR_CHARS
            or not cursor.isprintable()
        ):
            raise RuntimeError(
                f"{resource_name} {field_name} must be null or a non-blank printable "
                f"string of at most {_MAX_CURSOR_CHARS} characters."
            )
    return results, data["next_cursor"]


def _next_compact_cursor_params(
    next_cursor: Optional[str],
    *,
    page_size: int,
    visited: Set[str],
    page_count: int,
    row_count: int,
    resource_name: str,
    base_params: Optional[Mapping[str, str]] = None,
) -> Optional[Dict[str, Union[str, int]]]:
    if row_count > _MAX_CURSOR_ROWS:
        raise RuntimeError(
            f"{resource_name} pagination exceeded {_MAX_CURSOR_ROWS} rows."
        )
    if next_cursor is None:
        return None
    if next_cursor in visited:
        raise RuntimeError(
            f"{resource_name} pagination repeated a cursor; refusing to continue."
        )
    if page_count >= _MAX_CURSOR_PAGES:
        raise RuntimeError(
            f"{resource_name} pagination exceeded {_MAX_CURSOR_PAGES} pages; "
            "refusing to continue."
        )
    visited.add(next_cursor)
    params: Dict[str, Union[str, int]] = dict(base_params or {})
    params.update({"page_size": page_size, "cursor": next_cursor})
    return params


def _list_results(data: Any) -> List[Any]:
    """Accept both paginated DRF responses and legacy plain lists."""
    if isinstance(data, dict):
        results = data.get("results", [])
        return results if isinstance(results, list) else []
    return data if isinstance(data, list) else []


def _next_list_params(data: Any) -> Optional[Dict[str, str]]:
    if not isinstance(data, dict):
        return None
    next_url = data.get("next")
    if not isinstance(next_url, str) or not next_url:
        return None
    return dict(parse_qsl(urlsplit(next_url).query, keep_blank_values=True))


def _guarded_next_list_params(
    data: Any,
    *,
    base_params: Mapping[str, str],
    visited: Set[_PaginationKey],
    page_count: int,
    resource_name: str,
) -> Optional[Dict[str, str]]:
    parsed = _next_list_params(data)
    if parsed is None:
        return None
    params = {**parsed, **base_params}
    key: _PaginationKey
    if "cursor" in parsed:
        key = (("cursor", parsed["cursor"]),)
    else:
        key = tuple(sorted(parsed.items()))
    if key in visited:
        raise RuntimeError(
            f"{resource_name} pagination repeated a cursor; refusing to continue."
        )
    if page_count >= _MAX_CURSOR_PAGES:
        raise RuntimeError(
            f"{resource_name} pagination exceeded {_MAX_CURSOR_PAGES} pages; "
            "refusing to continue."
        )
    visited.add(key)
    return params


def _copy_agent_body(connect_later: bool) -> Dict[str, Any]:
    """The agent copy request: ``{}`` as before, or ``{"connect_later": true}``."""
    if not isinstance(connect_later, bool):
        raise ValueError("connect_later must be True or False")
    return {"connect_later": True} if connect_later else {}


class Agents:
    """CRUD for agents. Maps to ``/api/v1/agents/tasks/``."""

    def __init__(self, client: "SyncAgentClient") -> None:
        self._c = client

    def create(
        self,
        *,
        name: str,
        goal: Optional[str] = None,
        user_prompt_source: Optional[Dict[str, Any]] = None,
        tools: Optional[List[int]] = None,
        mcp_servers: Optional[List[int]] = None,
        mcp_resource_set_ids: Optional[List[str]] = None,
        mcp_access_mode: Optional[_McpAccessModeLike] = None,
        input_schema: Optional[Dict[str, Any]] = None,
        input_description: Optional[str] = None,
        output_schema: Optional[Dict[str, Any]] = None,
        output_description: Optional[str] = None,
        status: Optional[str] = None,
        preview: Optional[str] = None,
        engine: Optional[str] = None,
    ) -> Agent:
        """Create a new agent.

        Parameters
        ----------
        name:
            Human-readable agent name.
        goal:
            The agent's prompt / instructions (stored as ``user_prompt``).
            May contain Jinja2 placeholders like ``{{ topic }}`` - provide
            matching ``input_schema`` so the backend can validate runtime
            ``variables``.
        user_prompt_source:
            Exact artifact reference or ``{"agent_file_id": id}`` containing
            the full instructions. Use instead of ``goal``; the backend pins
            and attaches the source for later runs.
        tools:
            List of ``UserMcpTool`` IDs to attach.
        mcp_servers:
            List of custom MCP server IDs to attach.
        mcp_resource_set_ids:
            Stable public UUIDs of owner MCP resource sets to grant directly.
        mcp_access_mode:
            ``legacy`` keeps direct personal connection behavior. ``scoped``
            enables the explicit resource-set allowlist, including an empty
            allowlist.
        input_schema:
            JSON Schema describing runtime variables accepted by ``run``.
            Required whenever ``goal`` contains Jinja2 placeholders.
        input_description:
            Plain-text description of what the agent expects as input.
            Used together with ``input_schema`` at freeze time as the
            authoritative scope: chat steps outside the input→output
            canonical flow are dropped from the frozen instruction.
        output_schema:
            JSON Schema the agent must produce as its final result.
        output_description:
            Plain-text description of what the agent returns. Paired
            with ``output_schema`` to bound the canonical pipeline.
        status:
            Initial status (default ``draft``).
        preview:
            What the agent does in one or two sentences (at most 280
            characters), shown where people copy it. Your own text is pinned;
            without it FlyMyAI writes one after each freeze.
        engine:
            The agent engine its next versions run on. ``"flymy/agent@1"`` is
            the current engine and the default; a frozen version keeps the
            engine it was frozen on.
        """
        if (goal is None) == (user_prompt_source is None):
            raise ValueError("Provide exactly one of goal or user_prompt_source")
        body: Dict[str, Any] = {"name": name}
        if goal is not None:
            body["user_prompt"] = goal
        if user_prompt_source is not None:
            body["user_prompt_source"] = user_prompt_source
        if tools is not None:
            body["available_tools"] = tools
        if mcp_servers is not None:
            body["available_custom_mcp_servers"] = mcp_servers
        if mcp_resource_set_ids is not None:
            body["mcp_resource_set_ids"] = mcp_resource_set_ids
        if mcp_access_mode is not None:
            body["mcp_access_mode"] = _mcp_access_mode_value(mcp_access_mode)
        if input_schema is not None:
            body["input_schema"] = input_schema
        if input_description is not None:
            body["input_description"] = input_description
        if output_schema is not None:
            body["output_schema"] = output_schema
        if output_description is not None:
            body["output_description"] = output_description
        if status is not None:
            body["status"] = status
        if preview is not None:
            body["preview"] = preview
        if engine is not None:
            body["engine"] = engine
        data = self._c._request("POST", "/api/v1/agents/tasks/", json=body)
        return Agent(**data)

    def list(
        self,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
    ) -> List[Agent]:
        """Return agents through bounded cursor pages."""
        page_size = _validate_cursor_page_size(page_size)
        base_params = {"pagination": "cursor"}
        params: Dict[str, Union[str, int]] = {
            **base_params,
            "page_size": page_size,
        }
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = self._c._request(
                "GET",
                "/api/v1/agents/tasks/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="Agents",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="Agents",
                base_params=base_params,
            )
            if next_params is None:
                return [Agent(**item) for item in results]
            params = next_params

    def get(self, agent_id: str) -> AgentDetail:
        """Get agent by UUID (returns full detail with nested tools)."""
        data = self._c._request("GET", f"/api/v1/agents/tasks/{agent_id}/")
        return AgentDetail(**data)

    def update(
        self,
        agent_id: str,
        *,
        mcp_access_mode: Optional[_McpAccessModeLike] = None,
        **kwargs: Any,
    ) -> AgentUpdate:
        """Partial update (PATCH).

        Use ``goal=`` to update ``user_prompt``. ``preview=`` sets what the
        agent does in one or two sentences (at most 280 characters) and pins
        it, so later freezes keep it; ``preview=""`` hands it back to FlyMyAI,
        which writes it again from the live version.

        The agent is the draft: its frozen versions keep the model, effort, web
        search, tools and skills they pinned. When the agent has a live version
        and this changes one of those settings (``model``, ``effort``,
        ``web_search``, ``available_tools``, ``available_custom_mcp_servers``,
        ``mcp_resource_set_ids``, ``mcp_access_mode``), the live version is saved
        again with the new settings as a version that is not live, named in
        ``new_version``; the live one runs as before. Test it with
        :meth:`Compilations.run_instruction`, then make it live with
        :meth:`Compilations.set_live`.
        """
        if "goal" in kwargs:
            kwargs["user_prompt"] = kwargs.pop("goal")
        if mcp_access_mode is not None:
            kwargs["mcp_access_mode"] = _mcp_access_mode_value(mcp_access_mode)
        data = self._c._request(
            "PATCH", f"/api/v1/agents/tasks/{agent_id}/", json=kwargs
        )
        return AgentUpdate(**data)

    def delete(self, agent_id: str) -> None:
        """Soft-delete (archive) an agent."""
        self._c._request("DELETE", f"/api/v1/agents/tasks/{agent_id}/")

    def copy(self, agent_id: str, *, connect_later: bool = False) -> AgentCopy:
        """Copy an agent - yours or another account's public one - into your account.

        A lead comes with the agents it runs as subagents, all or none. While a
        toolkit it uses is not connected on your account the copy is refused with
        422 ``missing_tools``. ``connect_later=True`` makes it anyway: each such
        toolkit becomes your own connection to set up (never the author's), listed
        in ``setup["needs"]["to_connect"]`` with its ``connect_url``, and
        ``setup["chat"]`` is the chat that asks for them; nothing that uses one
        runs until it is connected (backend ``docs/protocols/SHARING.md`` 1, 2.3).
        """
        data = self._c._request(
            "POST",
            f"/api/v1/agents/tasks/{agent_id}/copy/",
            json=_copy_agent_body(connect_later),
        )
        return AgentCopy(**data)

    # -- run -------------------------------------------------------------------

    def run(
        self,
        agent_id: str,
        *,
        idempotency_key: str,
        message: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
        subagent_limits: Optional[Dict[str, Any]] = None,
    ) -> RunDetail:
        """Create an execution and start the agent loop.

        Parameters
        ----------
        agent_id:
            Agent UUID.
        idempotency_key:
            Caller-owned durable operation key. Reuse it only for an identical
            retry of this logical run.
        message:
            First user request, persisted before execution starts. Send it here
            instead of starting an empty run and appending the task afterward.
        variables:
            Runtime values to substitute into the ``goal`` Jinja2 template.
            Must match the agent's ``input_schema`` when one is set.
        subagent_limits:
            Owner limits pinned for this run: cap_usd (omitted or None: no cap,
            the default; zero disables delegation), max_children (omitted or
            None: no limit) and max_parallel (how many helpers run at once). The
            USD cap covers helpers and their tools; ordinary lead charges are
            separate.
        Returns
        -------
        RunDetail
            Newly created run (status will be ``pending``/``running``).
        """
        body: Dict[str, Any] = {"variables": variables or {}}
        if message is not None:
            body["message"] = message
        if subagent_limits is not None:
            body["subagent_limits"] = subagent_limits
        data = self._c._request(
            "POST",
            f"/api/v1/agents/tasks/{agent_id}/run-loop/",
            json=body,
            headers=_idempotency_headers(idempotency_key),
        )
        return RunDetail(**data)

    # -- freeze ----------------------------------------------------------------

    def freeze(self, run_id: int) -> Compilation:
        """Freeze a completed run into a reusable Markdown instruction.

        Distills the full chat + tool trace into an ``instruction_md`` that
        captures *what the agent does*. Re-run it later with
        :meth:`Compilations.run_instruction`.
        """
        data = self._c._request(
            "POST", f"/api/v1/agents/compilations/freeze-instruction/{run_id}/"
        )
        return Compilation(**data)

    # -- suggest_schema --------------------------------------------------------

    def suggest_schema(
        self,
        *,
        user_prompt: str,
        input_hint: Optional[str] = None,
        output_hint: Optional[str] = None,
        generate_descriptions: bool = False,
    ) -> SchemaSuggestion:
        """Draft ``input_schema`` / ``output_schema`` from a prompt.

        Calls ``POST /api/v1/agents/tasks/suggest-schema/``. Server uses
        Anthropic to infer schemas from ``{{ placeholder }}`` references in
        the prompt and the optional natural-language hints. Does **not**
        persist anything - you have to PATCH the agent yourself.

        Parameters
        ----------
        user_prompt:
            The agent prompt. May contain ``{{ var }}`` placeholders.
        input_hint:
            One-sentence description of expected inputs. If empty and
            ``generate_descriptions`` is ``True``, the server drafts one.
        output_hint:
            Same for outputs.
        generate_descriptions:
            When ``True`` the response includes
            ``input_description`` / ``output_description``.
        """
        body: Dict[str, Any] = {
            "user_prompt": user_prompt,
            "generate_descriptions": generate_descriptions,
        }
        if input_hint is not None:
            body["input_hint"] = input_hint
        if output_hint is not None:
            body["output_hint"] = output_hint
        data = self._c._request(
            "POST", "/api/v1/agents/tasks/suggest-schema/", json=body
        )
        return SchemaSuggestion(**data)

    # -- compile_from_run ------------------------------------------------------

    def compile_from_run(
        self,
        run_id: int,
        *,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> Compilation:
        """Freeze a run and wait until the compilation is ready.

        Convenience wrapper: :meth:`freeze` + :meth:`Compilations.wait`.
        Raises :class:`FlyMyAIAgentError` if the compilation ends in
        ``FAILED`` state.
        """
        comp = self.freeze(run_id)
        comp = self._c.compilations.wait(
            comp.id, timeout=timeout, poll_interval=poll_interval
        )
        if comp.status == CompilationStatus.FAILED:
            from flymyai.agents._client import FlyMyAIAgentError

            raise FlyMyAIAgentError(
                f"Compilation {comp.id} failed: {comp.error or '(no error)'}",
                status_code=0,
                response_body=comp.model_dump(),
            )
        return comp


_MAX_PRICE_RUNS = 200


def _price_list_params(
    ids: Optional[Sequence[ResourceID]], limit: Optional[int]
) -> Optional[Dict[str, str]]:
    if ids is not None:
        if isinstance(ids, (str, bytes)):
            raise ValueError("ids must be a sequence of run ids, not one string.")
        values = [str(value) for value in ids]
        if not values or len(values) > _MAX_PRICE_RUNS or not all(values):
            raise ValueError(f"ids must name 1 to {_MAX_PRICE_RUNS} runs.")
        return {"ids": ",".join(values)}
    if limit is not None:
        if type(limit) is not int or not 1 <= limit <= _MAX_PRICE_RUNS:
            raise ValueError(f"limit must be an integer from 1 to {_MAX_PRICE_RUNS}.")
        return {"limit": str(limit)}
    return None


class Runs:
    """Manage agent executions (runs). Maps to ``/api/v1/agents/executions/``."""

    def __init__(self, client: SyncAgentClient) -> None:
        self._c = client

    def create(
        self,
        *,
        agent_id: str,
        idempotency_key: str,
        message: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
    ) -> RunDetail:
        """Create a new run for the given agent.

        Convenience alias for ``client.agents.run(agent_id, variables=...)``.
        """
        return self._c.agents.run(
            agent_id,
            idempotency_key=idempotency_key,
            message=message,
            variables=variables,
        )

    def list(self) -> List[Run]:
        """List all executions for the current user (newest first)."""
        params: Optional[Dict[str, str]] = None
        results: List[Any] = []
        visited: Set[_PaginationKey] = set()
        page_count = 0
        while True:
            page_count += 1
            data = self._c._request(
                "GET",
                "/api/v1/agents/executions/",
                params=params,
            )
            results.extend(_list_results(data))
            params = _guarded_next_list_params(
                data,
                base_params={},
                visited=visited,
                page_count=page_count,
                resource_name="Agent runs",
            )
            if params is None:
                return [Run(**item) for item in results]

    def get(self, run_id: ResourceID) -> RunDetail:
        """Get a single execution with logs."""
        data = self._c._request("GET", f"/api/v1/agents/executions/{run_id}/")
        return RunDetail(**data)

    def cancel(self, run_id: ResourceID) -> None:
        """Cancel a running execution."""
        self._c._request("POST", f"/api/v1/agents/executions/{run_id}/cancel/")

    def prices(self, run_id: ResourceID) -> RunPrice:
        """What one run used and costs: each tool call and model answer with its
        price in USD and whether it is charged yet.

        Calls ``GET /api/v1/agents/executions/{id}/prices/``.
        """
        data = self._c._request("GET", f"/api/v1/agents/executions/{run_id}/prices/")
        return RunPrice(**data)

    def list_prices(
        self,
        *,
        ids: Optional[Sequence[ResourceID]] = None,
        limit: Optional[int] = None,
    ) -> List[RunPrice]:
        """Prices of the runs named in ``ids`` (1-200), or of your newest runs
        (``limit`` 1-200, the server's default 100). Sum ``total_price`` for usage.

        Calls ``GET /api/v1/agents/executions/prices/``.
        """
        data = self._c._request(
            "GET",
            "/api/v1/agents/executions/prices/",
            params=_price_list_params(ids, limit),
        )
        return [RunPrice(**item) for item in _list_results(data)]

    def append_message(
        self,
        run_id: ResourceID,
        *,
        text: str,
        effort: Optional[str] = None,
        model: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> AppendMessageResponse:
        """Append a message and return the backend's bounded acknowledgement.

        An append restarts a settled run, and that run is paid. With ``idempotency_key``
        a retry of the same call after a lost answer returns the first answer for 30
        days instead of appending the message again; another message under the key is
        refused (409). Without it every call is a new message.
        """
        body: Dict[str, Any] = {"text": text}
        if effort is not None:
            body["effort"] = effort
        if model is not None:
            body["model"] = model
        request_kwargs: Dict[str, Any] = {"json": body}
        if idempotency_key is not None:
            request_kwargs["headers"] = _idempotency_headers(idempotency_key)
        data = self._c._request(
            "POST",
            f"/api/v1/agents/executions/{run_id}/append-message/",
            **request_kwargs,
        )
        return AppendMessageResponse(**data)

    def suggest_schema(
        self,
        run_id: int,
        *,
        inputs_prompt: Optional[str] = None,
        outputs_prompt: Optional[str] = None,
    ) -> SchemaSuggestion:
        """Draft ``input_schema`` / ``output_schema`` from a finished run.

        Calls ``POST /api/v1/agents/executions/{id}/suggest-schema/``.
        The server uses the execution's chat history + tool trace to infer
        schemas.

        .. warning::
            **Side effect**: the server also saves the resulting schemas
            onto the agent (``user_agent_task.input_schema`` /
            ``output_schema``). Fetch the agent again with
            :meth:`Agents.get` to read them back.

        Parameters
        ----------
        inputs_prompt:
            Optional natural-language hint guiding the input schema draft.
        outputs_prompt:
            Same for outputs.
        """
        body: Dict[str, Any] = {}
        if inputs_prompt is not None:
            body["inputs_prompt"] = inputs_prompt
        if outputs_prompt is not None:
            body["outputs_prompt"] = outputs_prompt
        data = self._c._request(
            "POST",
            f"/api/v1/agents/executions/{run_id}/suggest-schema/",
            json=body or None,
        )
        return SchemaSuggestion(**data)

    def wait(
        self,
        run_id: ResourceID,
        *,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> RunDetail:
        """Poll until the run reaches a terminal status.

        Parameters
        ----------
        run_id:
            Execution ID.
        timeout:
            Max seconds to wait before raising ``TimeoutError``.
        poll_interval:
            Seconds between polls.
        """
        deadline = time.monotonic() + timeout
        while True:
            result = self.get(run_id)
            if result.status in _TERMINAL_STATUSES:
                return result
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Run {run_id} did not complete within {timeout}s "
                    f"(last status: {result.status})"
                )
            time.sleep(poll_interval)

    def stream_events(
        self,
        run_id: ResourceID,
        *,
        timeout: float = 300,
        poll_interval: float = 1.0,
    ):
        """Yield new :class:`ExecutionLog` entries as they appear.

        Polls the execution detail endpoint and yields logs that haven't been
        seen yet.  Stops when the run reaches a terminal status.
        """
        seen_ids: set = set()
        deadline = time.monotonic() + timeout
        while True:
            detail = self.get(run_id)
            for log in detail.logs:
                if log.id not in seen_ids:
                    seen_ids.add(log.id)
                    yield log
            if detail.status in _TERMINAL_STATUSES:
                return
            if time.monotonic() >= deadline:
                return
            time.sleep(poll_interval)


def _browser_profile_path(tool_id: int) -> str:
    if type(tool_id) is not int or tool_id <= 0:
        raise ValueError("tool_id must be a positive integer.")
    return f"/api/v1/agents/tools/{tool_id}/browser-profile/"


def _browser_profile_reconcile_path(tool_id: int) -> str:
    if type(tool_id) is not int or tool_id <= 0:
        raise ValueError("tool_id must be a positive integer.")
    return f"/api/v1/agents/tools/{tool_id}/browser-profile-reconcile/"


def _browser_profile_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip() or len(name.strip()) > 100:
        raise ValueError("name must contain 1 to 100 characters.")
    return name.strip()


def _tool_call_payload(
    action: str,
    arguments: Optional[Dict[str, Any]],
    execution_id: Optional[str],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"action": action, "arguments": arguments or {}}
    if execution_id is not None:
        if not isinstance(execution_id, str) or not execution_id.strip():
            raise ValueError("execution_id must be a non-empty public execution ID.")
        payload["execution_id"] = execution_id
    return payload


def _tool_response_request(
    memory_key: str, offset: int, limit: int, execution_id: Optional[str]
) -> Tuple[str, Dict[str, Union[str, int]]]:
    key = _validate_public_uuid(memory_key, field_name="memory_key")
    if type(offset) is not int or not 0 <= offset <= 2**53 - 1:
        raise ValueError("offset must be a non-negative safe integer.")
    if type(limit) is not int or not 256 <= limit <= 12000:
        raise ValueError("limit must be between 256 and 12000 bytes.")
    params: Dict[str, Union[str, int]] = {"offset": offset, "limit": limit}
    if execution_id is not None:
        if not isinstance(execution_id, str) or not re.fullmatch(
            r"[a-z-]{12}", execution_id
        ):
            raise ValueError("execution_id must be the original run's public ID.")
        params["execution_id"] = execution_id
    return f"/api/v1/agents/tool-responses/{key}/", params


class Tools:
    """Manage MCP tools. Maps to ``/api/v1/agents/tools/``."""

    def __init__(self, client: SyncAgentClient) -> None:
        self._c = client

    def list(
        self,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
        mcp_tool: Optional[str] = None,
        alias: Optional[str] = None,
    ) -> List[Tool]:
        """List configured connection instances through bounded cursor pages."""
        page_size = _validate_cursor_page_size(page_size)
        base_params: Dict[str, str] = {}
        if mcp_tool is not None:
            base_params["mcp_tool"] = _validate_slug(
                mcp_tool,
                field_name="mcp_tool",
                max_length=255,
            )
        if alias is not None:
            base_params["alias"] = _validate_alias(alias)
        params: Dict[str, Union[str, int]] = {
            **base_params,
            "page_size": page_size,
        }
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = self._c._request(
                "GET",
                "/api/v1/agents/tools/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="Configured tools",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="Configured tools",
                base_params=base_params,
            )
            if next_params is None:
                return [Tool(**item) for item in results]
            params = next_params

    def available(self) -> List[AvailableTool]:
        """List available tools from the catalog (no auth required)."""
        data = self._c._request("GET", "/api/v1/agents/tools/available/")
        return [AvailableTool(**item) for item in data]

    def create(
        self,
        *,
        mcp_tool: str,
        alias: Optional[str] = None,
        **kwargs: Any,
    ) -> Tool:
        """Add one exact tool connection instance to the user's account.

        Omitting ``alias`` preserves the legacy idempotent ``default``
        connection behavior. A non-default alias creates a separate instance.
        """
        body = {"mcp_tool": mcp_tool, **kwargs}
        if alias is not None:
            body["alias"] = _validate_alias(alias)
        data = self._c._request("POST", "/api/v1/agents/tools/", json=body)
        return Tool(**data)

    def read_tool_response(
        self,
        memory_key: str,
        *,
        offset: int = 0,
        limit: int = 6000,
        execution_id: Optional[str] = None,
    ) -> ToolResponseChunk:
        """Read one page. Continue with next_offset until is_complete."""
        path, params = _tool_response_request(memory_key, offset, limit, execution_id)
        data = self._c._request("GET", path, params=params)
        return ToolResponseChunk(**data)

    def get(self, tool_id: int) -> Tool:
        data = self._c._request("GET", f"/api/v1/agents/tools/{tool_id}/")
        return Tool(**data)

    def get_browser_profile(self, tool_id: int) -> BrowserUseProfileBinding:
        """Inspect this exact connection's non-secret saved browser metadata."""
        data = self._c._request("GET", _browser_profile_path(tool_id), timeout=70.0)
        return BrowserUseProfileBinding(**data)

    def create_browser_profile(
        self,
        tool_id: int,
        *,
        name: str,
    ) -> BrowserUseProfileBinding:
        """Create and bind the initial profile once for this connection.

        If the result is unknown, inspect or reconcile the same connection. Do
        not create another connection to repeat the provider-side allocation.
        """
        data = self._c._request(
            "POST",
            _browser_profile_path(tool_id),
            json={"name": _browser_profile_name(name)},
            timeout=70.0,
        )
        return BrowserUseProfileBinding(**data)

    def reconcile_browser_profile(self, tool_id: int) -> BrowserUseProfileBinding:
        """Bind only the exact profile retained by an unknown initial create."""
        data = self._c._request(
            "POST",
            _browser_profile_reconcile_path(tool_id),
            timeout=70.0,
        )
        return BrowserUseProfileBinding(**data)

    def update(self, tool_id: int, **kwargs: Any) -> Tool:
        """Partial update (PATCH).  Pass ``user_config={...}`` to merge config."""
        if "alias" in kwargs:
            kwargs["alias"] = _validate_alias(kwargs["alias"])
        data = self._c._request(
            "PATCH", f"/api/v1/agents/tools/{tool_id}/", json=kwargs
        )
        return Tool(**data)

    def delete(self, tool_id: int) -> None:
        self._c._request("DELETE", f"/api/v1/agents/tools/{tool_id}/")

    def provide_config(self, tool_id: int, *, user_response: Any) -> Tool:
        """Answer the current ``ask_user`` configuration step."""
        data = self._c._request(
            "POST",
            f"/api/v1/agents/tools/{tool_id}/provide-config/",
            json={"user_response": user_response},
        )
        return Tool(**data)

    def call(
        self,
        tool_id: int,
        *,
        action: str,
        idempotency_key: str,
        arguments: Optional[Dict[str, Any]] = None,
        execution_id: Optional[str] = None,
    ) -> Any:
        """Invoke a tool action in an optional explicit owner chat context."""
        data = self._c._request(
            "POST",
            f"/api/v1/agents/tools/{tool_id}/call/",
            json=_tool_call_payload(action, arguments, execution_id),
            headers=_idempotency_headers(idempotency_key),
        )
        return data


class McpResourceSets:
    """CRUD for named sets of exact MCP connection instances."""

    def __init__(self, client: "SyncAgentClient") -> None:
        self._c = client

    def list(
        self,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
        query: Optional[str] = None,
        authority_type: Optional[_McpResourceSetAuthorityTypeLike] = None,
        principal_id: Optional[str] = None,
    ) -> List[McpResourceSetSummary]:
        page_size = _validate_cursor_page_size(page_size)
        base_params: Dict[str, str] = {}
        query = _validate_collection_query(query)
        if query is not None:
            base_params["query"] = query
        normalized_authority_type = (
            _mcp_resource_set_authority_type_value(authority_type)
            if authority_type is not None
            else None
        )
        if normalized_authority_type is not None:
            base_params["authority_type"] = normalized_authority_type
        principal_id = _validate_principal_id_filter(principal_id)
        if (
            principal_id is not None
            and normalized_authority_type == McpResourceSetAuthorityType.OWNER.value
        ):
            raise ValueError(
                "principal_id cannot be combined with authority_type='owner'."
            )
        if principal_id is not None:
            base_params["principal_id"] = principal_id
        params: Dict[str, Union[str, int]] = {
            **base_params,
            "page_size": page_size,
        }
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = self._c._request(
                "GET",
                "/api/v1/agents/mcp-resource-sets/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="MCP resource sets",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="MCP resource sets",
                base_params=base_params,
            )
            if next_params is None:
                return [McpResourceSetSummary(**item) for item in results]
            params = next_params

    def list_members(
        self,
        resource_set_id: str,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
    ) -> List[McpResourceSetMember]:
        """List one set's members without embedding them in collection rows."""
        page_size = _validate_cursor_page_size(page_size)
        params: Dict[str, Union[str, int]] = {"page_size": page_size}
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = self._c._request(
                "GET",
                f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/members/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="MCP resource-set members",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="MCP resource-set members",
            )
            if next_params is None:
                return [McpResourceSetMember(**item) for item in results]
            params = next_params

    def get(self, resource_set_id: str) -> McpResourceSet:
        data = self._c._request(
            "GET",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/",
        )
        return McpResourceSet(**data)

    def create(
        self,
        *,
        name: str,
        idempotency_key: str,
        description: Optional[str] = None,
        status: Optional[_McpResourceSetStatusLike] = None,
        management_mode: _McpResourceSetManagementModeLike = (
            McpResourceSetManagementMode.FLYMYAI
        ),
        principal_id: Optional[str] = None,
    ) -> McpResourceSet:
        """Create an owner set or an exact external-principal customer set.

        Owner sets use ``management_mode='flymyai'`` without ``principal_id``.
        Customer-managed named mappings require both
        ``management_mode='customer'`` and the exact ``principal_id``.
        Deprecated authority fields are not accepted by this strict signature.
        """
        body = _resource_set_create_payload(
            name=name,
            description=description,
            status=status,
            management_mode=management_mode,
            principal_id=principal_id,
        )
        data = self._c._request(
            "POST",
            "/api/v1/agents/mcp-resource-sets/",
            json=body,
            headers=_idempotency_headers(idempotency_key),
        )
        return McpResourceSet(**data)

    def update(
        self,
        resource_set_id: str,
        *,
        expected_revision: int,
        name: Optional[str] = None,
        description: Optional[str] = None,
        status: Optional[_McpResourceSetStatusLike] = None,
    ) -> McpResourceSet:
        """PATCH mutable metadata using the revision originally loaded."""
        body = _resource_set_metadata_payload(
            expected_revision=expected_revision,
            name=name,
            description=description,
            status=status,
        )
        data = self._c._request(
            "PATCH",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/",
            json=body,
        )
        return McpResourceSet(**data)

    def replace(
        self,
        resource_set_id: str,
        *,
        expected_revision: int,
        name: str,
        description: str = "",
        status: _McpResourceSetStatusLike = McpResourceSetStatus.ACTIVE,
    ) -> McpResourceSet:
        """PUT the complete mutable metadata projection with revision CAS."""
        body = _resource_set_metadata_payload(
            expected_revision=expected_revision,
            name=name,
            description=description,
            status=status,
        )
        data = self._c._request(
            "PUT",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/",
            json=body,
        )
        return McpResourceSet(**data)

    def delete(self, resource_set_id: str) -> None:
        self._c._request(
            "DELETE",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/",
        )

    def replace_members(
        self,
        resource_set_id: str,
        *,
        expected_revision: int,
        members: Sequence[_McpResourceSetMemberLike],
    ) -> McpResourceSet:
        """Atomically replace members with compare-and-swap revision safety."""
        expected_revision = _validate_expected_revision(expected_revision)
        data = self._c._request(
            "POST",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/replace-members/",
            json={
                "expected_revision": expected_revision,
                "members": _resource_set_member_payloads(members),
            },
        )
        return McpResourceSet(**data)


class AgentGroups:
    """CRUD for flat agent groups and their atomic assignments."""

    def __init__(self, client: "SyncAgentClient") -> None:
        self._c = client

    def list(
        self,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
        query: Optional[str] = None,
    ) -> List[AgentGroup]:
        page_size = _validate_cursor_page_size(page_size)
        base_params: Dict[str, str] = {}
        query = _validate_collection_query(query)
        if query is not None:
            base_params["query"] = query
        params: Dict[str, Union[str, int]] = {
            **base_params,
            "page_size": page_size,
        }
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = self._c._request(
                "GET",
                "/api/v1/agents/agent-groups/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="Agent groups",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="Agent groups",
                base_params=base_params,
            )
            if next_params is None:
                return [AgentGroup(**item) for item in results]
            params = next_params

    def get(self, group_id: str) -> AgentGroup:
        data = self._c._request(
            "GET",
            f"/api/v1/agents/agent-groups/{group_id}/",
        )
        return AgentGroup(**data)

    def create(
        self,
        *,
        name: str,
        idempotency_key: str,
        description: Optional[str] = None,
        is_active: Optional[bool] = None,
        agent_ids: Optional[Sequence[str]] = None,
        resource_set_ids: Optional[Sequence[str]] = None,
    ) -> AgentGroup:
        body: Dict[str, Any] = {"name": name}
        if description is not None:
            body["description"] = description
        if is_active is not None:
            body["is_active"] = is_active
        if agent_ids is not None:
            body["agent_ids"] = list(agent_ids)
        if resource_set_ids is not None:
            body["resource_set_ids"] = list(resource_set_ids)
        data = self._c._request(
            "POST",
            "/api/v1/agents/agent-groups/",
            json=body,
            headers=_idempotency_headers(idempotency_key),
        )
        return AgentGroup(**data)

    def update(
        self,
        group_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        is_active: Optional[bool] = None,
        agent_ids: Optional[Sequence[str]] = None,
        resource_set_ids: Optional[Sequence[str]] = None,
    ) -> AgentGroup:
        """Patch metadata and atomically replace any supplied assignments."""
        body: Dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if description is not None:
            body["description"] = description
        if is_active is not None:
            body["is_active"] = is_active
        if agent_ids is not None:
            body["agent_ids"] = list(agent_ids)
        if resource_set_ids is not None:
            body["resource_set_ids"] = list(resource_set_ids)
        data = self._c._request(
            "PATCH",
            f"/api/v1/agents/agent-groups/{group_id}/",
            json=body,
        )
        return AgentGroup(**data)

    def replace_assignments(
        self,
        group_id: str,
        *,
        agent_ids: Sequence[str],
        resource_set_ids: Sequence[str],
    ) -> AgentGroup:
        """Atomically replace both agent and resource-set assignments."""
        return self.update(
            group_id,
            agent_ids=agent_ids,
            resource_set_ids=resource_set_ids,
        )

    def delete(self, group_id: str) -> None:
        self._c._request(
            "DELETE",
            f"/api/v1/agents/agent-groups/{group_id}/",
        )


def _compilation_list_params(
    agent_id: Optional[ResourceID],
    execution_id: Optional[ResourceID],
    is_live: Optional[bool],
) -> Dict[str, str]:
    params: Dict[str, str] = {}
    if agent_id is not None:
        params["task"] = str(agent_id)
    if execution_id is not None:
        params["execution"] = str(execution_id)
    if is_live is not None:
        params["is_live"] = "true" if is_live else "false"
    return params


def _saved_version_params(
    agent_id: str, limit: int, cursor: Optional[str]
) -> Dict[str, str]:
    try:
        task = str(UUID(agent_id))
    except (ValueError, TypeError, AttributeError) as exc:
        raise ValueError("agent_id must be one owned agent UUID") from exc
    if type(limit) is not int or not 1 <= limit <= 50:
        raise ValueError("limit must be an integer between 1 and 50")
    params = {"task": task, "limit": str(limit)}
    if cursor is not None:
        if (
            not isinstance(cursor, str)
            or not cursor.strip()
            or len(cursor) > 512
            or not cursor.isprintable()
        ):
            raise ValueError(
                "cursor must be printable, nonblank and at most 512 characters"
            )
        params["cursor"] = cursor
    return params


def _saved_version_page(data: Any, params: Dict[str, str]) -> CompilationSummaryPage:
    # Do not treat an old unbounded array/detail as a discovery page. Preserve
    # unknown metadata for forward compatibility, within the total byte budget.
    if (
        not isinstance(data, dict)
        or len(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        )
        > 64 * 1024
    ):
        raise ValueError("Invalid or oversized saved-version summary page")
    page = CompilationSummaryPage(**data)
    if page.next_cursor is not None and (
        not page.next_cursor.strip() or not page.next_cursor.isprintable()
    ):
        raise ValueError("Invalid saved-version continuation cursor")
    if page.task != params["task"] or len(page.results) > int(params["limit"]):
        raise ValueError("Saved-version page has the wrong agent or exceeds its limit")
    previous_id = float("inf")
    forbidden = {
        "instruction_md",
        "script_code",
        "result",
        "error",
        "messages",
        "display_messages",
        "agent_result",
        "freeze_guidance",
        "example_variables",
        "schedule_variables",
        "browser_media_consent",
        "input_schema",
        "output_schema",
    }
    if forbidden.intersection(data):
        raise ValueError("Full payload is not saved-version discovery metadata")
    for item in page.results:
        if (
            item.user_agent_task != page.task
            or item.id >= previous_id
            or forbidden.intersection(item.model_extra or {})
        ):
            raise ValueError("Invalid saved-version summary scope, order or projection")
        previous_id = item.id
    return page


class Compilations:
    """Frozen agent instructions. Maps to ``/api/v1/agents/compilations/``."""

    def __init__(self, client: SyncAgentClient) -> None:
        self._c = client

    def list_versions(
        self, agent_id: str, *, limit: int = 20, cursor: Optional[str] = None
    ) -> CompilationSummaryPage:
        """One agent's metadata page (20 by default, at most 50 / 64 KiB).

        Fetch full instructions explicitly with get(id). This never falls back
        to list(), counts history, or automatically follows the next cursor.
        """
        params = _saved_version_params(agent_id, limit, cursor)
        data = self._c._get_json_page(
            "/api/v1/agents/compilations/versions/", params=params, max_bytes=64 * 1024
        )
        return _saved_version_page(data, params)

    def list(
        self,
        *,
        agent_id: Optional[ResourceID] = None,
        execution_id: Optional[ResourceID] = None,
        is_live: Optional[bool] = None,
    ) -> List[Compilation]:
        """List saved versions; filter by agent, by chat, and ``is_live``."""
        params = _compilation_list_params(agent_id, execution_id, is_live)
        data = self._c._request(
            "GET", "/api/v1/agents/compilations/", params=params or None
        )
        items = data["results"] if isinstance(data, dict) else data
        return [Compilation(**item) for item in items]

    def list_versions(
        self,
        agent_id: str,
        *,
        limit: int = 20,
        cursor: Optional[str] = None,
    ) -> SavedVersionPage:
        """Read one bounded page of metadata for an owned agent's saved versions.

        Pass ``next_cursor`` explicitly to continue; it expires after 24 hours.
        Full instructions, schemas and results remain on :meth:`get`.
        The legacy :meth:`list` contract is unchanged.
        """
        query = saved_version_query(agent_id, limit, cursor)
        data = self._c._request(
            "GET", "/api/v1/agents/compilations/versions/", params=query
        )
        return saved_version_page(data, query)

    def get_live(self, agent_id: ResourceID) -> Optional[Compilation]:
        """The agent's live version, or None before its first freeze."""
        found = self.list(agent_id=agent_id, is_live=True)
        return found[0] if found else None

    def save_instruction(
        self,
        *,
        execution_id: ResourceID,
        instruction_md: str,
        name: Optional[str] = None,
        note: Optional[str] = None,
        source_compilation_id: Optional[int] = None,
        make_live: bool = False,
    ) -> Compilation:
        """Save an edited instruction as a NEW version; the edited one is kept.

        ``source_compilation_id`` names the version being edited (default: the
        live one). The new version is live only with ``make_live=True`` or when
        the agent has none yet; otherwise test it with :meth:`run_instruction`
        and switch with :meth:`set_live`. Saving the same text, name and note
        from the same version again returns that version, so a retry never
        duplicates it.
        """
        body: Dict[str, Any] = {
            "instruction_md": instruction_md,
            "make_live": make_live,
        }
        if name is not None:
            body["name"] = name
        if note is not None:
            body["note"] = note
        if source_compilation_id is not None:
            body["source_compilation_id"] = source_compilation_id
        data = self._c._request(
            "POST",
            f"/api/v1/agents/compilations/save-instruction/{execution_id}/",
            json=body,
        )
        return Compilation(**data)

    def set_live(self, compilation_id: ResourceID) -> Compilation:
        """Make this version live; an older one rolls back. A schedule on the
        previous live version follows it, the agent's active private
        deployments switch to it and its other deployments get it staged for
        publish (the answer's ``deployments`` lists each)."""
        data = self._c._request(
            "POST", f"/api/v1/agents/compilations/{compilation_id}/set-live/", json={}
        )
        return Compilation(**data)

    def run_live(
        self,
        agent_id: ResourceID,
        *,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        subagent_limits: Optional[Dict[str, Any]] = None,
    ) -> RunDetail:
        """Run the agent's live version (the version :meth:`set_live` chose)."""
        body: Dict[str, Any] = {}
        if variables:
            body["variables"] = variables
        if subagent_limits is not None:
            body["subagent_limits"] = subagent_limits
        data = self._c._request(
            "POST",
            f"/api/v1/agents/compilations/live/{agent_id}/run-instruction/",
            json=body or None,
            headers=_idempotency_headers(idempotency_key),
        )
        return RunDetail(**data)

    def get(self, compilation_id: ResourceID) -> Compilation:
        data = self._c._request("GET", f"/api/v1/agents/compilations/{compilation_id}/")
        return Compilation(**data)

    def update(
        self,
        compilation_id: ResourceID,
        *,
        instruction_md: Optional[str] = None,
        cron_schedule: Optional[str] = None,
        timezone: Optional[str] = None,
    ) -> Compilation:
        """Edit a frozen compilation (PATCH).

        Useful when you want to tweak the Markdown plan by hand after the
        backend froze it. Only allowed when the compilation is already in
        a terminal state (``compiled`` / ``running`` / ``completed``);
        editing during ``pending`` / ``compiling`` raises HTTP 400.

        Parameters
        ----------
        compilation_id:
            ID of the compilation to update.
        instruction_md:
            New Markdown instruction body. Pass a non-blank string.
        cron_schedule:
            New cron expression for scheduled re-runs (or ``""`` to clear).
        timezone:
            IANA timezone name for the cron schedule.
        """
        body: Dict[str, Any] = {}
        if instruction_md is not None:
            body["instruction_md"] = instruction_md
        if cron_schedule is not None:
            body["cron_schedule"] = cron_schedule
        if timezone is not None:
            body["timezone"] = timezone
        data = self._c._request(
            "PATCH",
            f"/api/v1/agents/compilations/{compilation_id}/",
            json=body,
        )
        return Compilation(**data)

    def compile(self, *, execution_id: ResourceID) -> Compilation:
        """Compile an execution into a reusable Python script.

        Note: this is the deterministic replay path (no variables). For
        parametric reuse, prefer :meth:`freeze` + :meth:`run_instruction`.
        """
        data = self._c._request(
            "POST", f"/api/v1/agents/compilations/compile/{execution_id}/"
        )
        return Compilation(**data)

    def freeze(self, *, execution_id: ResourceID) -> Compilation:
        """Freeze an execution into a reusable Markdown instruction.

        Alias for :meth:`Agents.freeze`.
        """
        data = self._c._request(
            "POST", f"/api/v1/agents/compilations/freeze-instruction/{execution_id}/"
        )
        return Compilation(**data)

    def run(self, compilation_id: ResourceID) -> Compilation:
        """Reject the legacy keyless compiled-script endpoint before HTTP."""
        del compilation_id
        raise NotImplementedError(_DEPRECATED_COMPILATION_RUN_MESSAGE)

    def run_instruction(
        self,
        compilation_id: int,
        *,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        subagent_limits: Optional[Dict[str, Any]] = None,
        external_user_id: Optional[str] = None,
        deployment_id: Optional[str] = None,
        connections: Optional[RuntimeConnections] = None,
        resource_set_id: Optional[str] = None,
        resource_set_revision: Optional[int] = None,
    ) -> RunDetail:
        """Run a frozen agent from its Markdown instruction.

        Spawns a fresh execution that follows the compiled instruction.
        Pass ``variables`` matching the source agent's ``input_schema``.
        For embedded runs, ``external_user_id`` and ``deployment_id`` must be
        supplied together. ``external_user_id`` is the application's stable,
        non-secret customer ID. ``connections`` is an optional mapping from a
        logical requirement slot to one connection UUID, or to a list of up to
        25 connection UUIDs for a multi-connection slot. ``resource_set_id``
        selects one named mapping owned by the resolved external principal.
        Supply either ``connections`` or ``resource_set_id``, never both.
        Omitting both uses the customer's saved deployment bindings.
        ``idempotency_key`` is required and sent unchanged as the
        ``Idempotency-Key`` HTTP header.
        Raises :class:`VariablesValidationError` on HTTP 400.
        """
        _validate_external_customer_pair(
            external_user_id=external_user_id,
            deployment_id=deployment_id,
        )
        _validate_runtime_resource_selection(
            connections=connections,
            resource_set_id=resource_set_id,
            resource_set_revision=resource_set_revision,
        )
        body: Dict[str, Any] = {}
        if subagent_limits is not None:
            body["subagent_limits"] = subagent_limits
        if variables:
            body["variables"] = variables
        if external_user_id is not None:
            body["external_user_id"] = external_user_id
        if deployment_id is not None:
            body["deployment_id"] = deployment_id
        if connections is not None:
            body["connections"] = _runtime_connections_payload(connections)
        if resource_set_id is not None:
            body["resource_set_id"] = resource_set_id
        if resource_set_revision is not None:
            body["resource_set_revision"] = resource_set_revision
        request_kwargs: Dict[str, Any] = {"json": body or None}
        request_kwargs["headers"] = _idempotency_headers(idempotency_key)
        data = self._c._request(
            "POST",
            f"/api/v1/agents/compilations/{compilation_id}/run-instruction/",
            **request_kwargs,
        )
        return RunDetail(**data)

    def run_instruction_and_wait(
        self,
        compilation_id: int,
        *,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        subagent_limits: Optional[Dict[str, Any]] = None,
        external_user_id: Optional[str] = None,
        deployment_id: Optional[str] = None,
        connections: Optional[RuntimeConnections] = None,
        resource_set_id: Optional[str] = None,
        resource_set_revision: Optional[int] = None,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> RunDetail:
        """Run an instruction and block until the resulting run finishes.

        Embedded context has the same contract as :meth:`run_instruction`.
        Reuse an idempotency key only for retries of the same logical request.
        """
        run = self.run_instruction(
            compilation_id,
            variables=variables,
            subagent_limits=subagent_limits,
            external_user_id=external_user_id,
            deployment_id=deployment_id,
            connections=connections,
            resource_set_id=resource_set_id,
            resource_set_revision=resource_set_revision,
            idempotency_key=idempotency_key,
        )
        return self._c.runs.wait(run.id, timeout=timeout, poll_interval=poll_interval)

    def wait(
        self,
        compilation_id: ResourceID,
        *,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> Compilation:
        """Poll until the compilation leaves the ``compiling`` state."""
        deadline = time.monotonic() + timeout
        while True:
            comp = self.get(compilation_id)
            if (
                comp.status != CompilationStatus.COMPILING
                and comp.status != CompilationStatus.PENDING
            ):
                return comp
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Compilation {compilation_id} still {comp.status} after {timeout}s"
                )
            time.sleep(poll_interval)


class Versions:
    """Read immutable frozen versions for publishing."""

    def __init__(self, client: "SyncAgentClient") -> None:
        self._c = client

    def list(self, *, agent_id: Optional[str] = None) -> List[AgentVersion]:
        base_params = {"agent_task": agent_id} if agent_id is not None else {}
        params = base_params or None
        results: List[Any] = []
        visited: Set[_PaginationKey] = set()
        page_count = 0
        while True:
            page_count += 1
            data = self._c._request(
                "GET",
                "/api/v1/agents/versions/",
                params=params,
            )
            results.extend(_list_results(data))
            params = _guarded_next_list_params(
                data,
                base_params=base_params,
                visited=visited,
                page_count=page_count,
                resource_name="Agent versions",
            )
            if params is None:
                return [AgentVersion(**item) for item in results]

    def get(self, version_id: str) -> AgentVersion:
        data = self._c._request(
            "GET",
            f"/api/v1/agents/versions/{version_id}/",
        )
        return AgentVersion(**data)


class Deployments:
    """Publish and run frozen versions for embedded customers."""

    def __init__(self, client: "SyncAgentClient") -> None:
        self._c = client

    def list(
        self,
        *,
        agent_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[AgentDeployment]:
        base_params = {
            key: value
            for key, value in {
                "agent_task": agent_id,
                "status": status,
            }.items()
            if value is not None
        }
        page_params = base_params or None
        results: List[Any] = []
        visited: Set[_PaginationKey] = set()
        page_count = 0
        while True:
            page_count += 1
            data = self._c._request(
                "GET",
                "/api/v1/agents/deployments/",
                params=page_params,
            )
            results.extend(_list_results(data))
            page_params = _guarded_next_list_params(
                data,
                base_params=base_params,
                visited=visited,
                page_count=page_count,
                resource_name="Agent deployments",
            )
            if page_params is None:
                return [AgentDeployment(**item) for item in results]

    def get(self, deployment_id: str) -> AgentDeployment:
        data = self._c._request(
            "GET",
            f"/api/v1/agents/deployments/{deployment_id}/",
        )
        return AgentDeployment(**data)

    def create(
        self,
        *,
        agent_id: str,
        version_id: Optional[str],
        name: str = "Production",
        status: str = "draft",
        publish_mode: str = "embedded",
    ) -> AgentDeployment:
        body: Dict[str, Any] = {
            "agent_task": agent_id,
            "candidate_version": version_id,
            "name": name,
            "status": status,
            "publish_mode": publish_mode,
        }
        data = self._c._request(
            "POST",
            "/api/v1/agents/deployments/",
            json=body,
        )
        return AgentDeployment(**data)

    def update(self, deployment_id: str, **kwargs: Any) -> AgentDeployment:
        data = self._c._request(
            "PATCH",
            f"/api/v1/agents/deployments/{deployment_id}/",
            json=kwargs,
        )
        return AgentDeployment(**data)

    def publish(
        self,
        deployment_id: str,
        *,
        publish_mode: str = "embedded",
        version_id: Optional[str] = None,
    ) -> AgentDeployment:
        body: Dict[str, Any] = {"publish_mode": publish_mode}
        if version_id is not None:
            body["candidate_version"] = version_id
        data = self._c._request(
            "POST",
            f"/api/v1/agents/deployments/{deployment_id}/publish/",
            json=body,
        )
        return AgentDeployment(**data)

    def preflight(
        self,
        deployment_id: str,
        *,
        publish_mode: str = "embedded",
        version_id: Optional[str] = None,
    ) -> AgentDeploymentPreflight:
        body: Dict[str, Any] = {"publish_mode": publish_mode}
        if version_id is not None:
            body["candidate_version"] = version_id
        data = self._c._request(
            "POST",
            f"/api/v1/agents/deployments/{deployment_id}/preflight/",
            json=body,
        )
        return AgentDeploymentPreflight(**data)

    def access(
        self,
        deployment_id: str,
        *,
        external_user_id: Optional[str] = None,
    ) -> AgentDeploymentAccess:
        params = (
            {"external_user_id": external_user_id}
            if external_user_id is not None
            else None
        )
        data = self._c._request(
            "GET",
            f"/api/v1/agents/deployments/{deployment_id}/access/",
            params=params,
        )
        return AgentDeploymentAccess(**data)

    def create_connection_link(
        self,
        deployment_id: str,
        *,
        external_user_id: str,
        slot: str,
        alias: Optional[str] = None,
    ) -> AgentConnectionSession:
        slot = _validate_slot(slot)
        body: Dict[str, Any] = {
            "external_user_id": external_user_id,
            "slot": slot,
        }
        if alias is not None:
            body["alias"] = _validate_alias(alias)
        data = self._c._request(
            "POST",
            f"/api/v1/agents/deployments/{deployment_id}/connect-session/",
            json=body,
        )
        return AgentConnectionSession(**data)

    def run(
        self,
        deployment_id: str,
        *,
        external_user_id: str,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        connections: Optional[RuntimeConnections] = None,
        resource_set_id: Optional[str] = None,
        resource_set_revision: Optional[int] = None,
    ) -> RunDetail:
        """Run the deployment's active frozen version for one customer.

        ``deployment_id`` is the deployment public UUID and remains stable when
        a newer immutable version is published. ``external_user_id`` is your
        application's stable, non-secret customer ID. ``connections`` can
        override saved bindings for this run by mapping a logical slot to one
        FlyMyAI connection UUID, or to up to 25 UUIDs for a multi-connection
        slot. Alternatively, ``resource_set_id`` selects one named mapping
        belonging to this exact external principal. ``resource_set_revision``
        adds compare-and-swap protection against a stale customer mapping.
        Reuse ``idempotency_key`` only when retrying the same request.
        """
        _validate_runtime_resource_selection(
            connections=connections,
            resource_set_id=resource_set_id,
            resource_set_revision=resource_set_revision,
        )
        body: Dict[str, Any] = {"external_user_id": external_user_id}
        if variables is not None:
            body["variables"] = variables
        if connections is not None:
            body["connections"] = _runtime_connections_payload(connections)
        if resource_set_id is not None:
            body["resource_set_id"] = resource_set_id
        if resource_set_revision is not None:
            body["resource_set_revision"] = resource_set_revision
        request_kwargs: Dict[str, Any] = {"json": body}
        request_kwargs["headers"] = _idempotency_headers(idempotency_key)
        data = self._c._request(
            "POST",
            f"/api/v1/agents/deployments/{deployment_id}/run/",
            **request_kwargs,
        )
        return RunDetail(**data)

    def run_and_wait(
        self,
        deployment_id: str,
        *,
        external_user_id: str,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        connections: Optional[RuntimeConnections] = None,
        resource_set_id: Optional[str] = None,
        resource_set_revision: Optional[int] = None,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> RunDetail:
        """Run a deployment and block until its execution finishes."""
        run = self.run(
            deployment_id,
            external_user_id=external_user_id,
            variables=variables,
            connections=connections,
            resource_set_id=resource_set_id,
            resource_set_revision=resource_set_revision,
            idempotency_key=idempotency_key,
        )
        return self._c.runs.wait(
            run.id,
            timeout=timeout,
            poll_interval=poll_interval,
        )


class AsyncAgents:
    """Async variant of :class:`Agents`."""

    def __init__(self, client: "AsyncAgentClient") -> None:
        self._c = client

    async def create(
        self,
        *,
        name: str,
        goal: Optional[str] = None,
        user_prompt_source: Optional[Dict[str, Any]] = None,
        tools: Optional[List[int]] = None,
        mcp_servers: Optional[List[int]] = None,
        mcp_resource_set_ids: Optional[List[str]] = None,
        mcp_access_mode: Optional[_McpAccessModeLike] = None,
        input_schema: Optional[Dict[str, Any]] = None,
        input_description: Optional[str] = None,
        output_schema: Optional[Dict[str, Any]] = None,
        output_description: Optional[str] = None,
        status: Optional[str] = None,
        preview: Optional[str] = None,
        engine: Optional[str] = None,
    ) -> Agent:
        """Async variant of :meth:`Agents.create`. Same parameters."""
        if (goal is None) == (user_prompt_source is None):
            raise ValueError("Provide exactly one of goal or user_prompt_source")
        body: Dict[str, Any] = {"name": name}
        if goal is not None:
            body["user_prompt"] = goal
        if user_prompt_source is not None:
            body["user_prompt_source"] = user_prompt_source
        if tools is not None:
            body["available_tools"] = tools
        if mcp_servers is not None:
            body["available_custom_mcp_servers"] = mcp_servers
        if mcp_resource_set_ids is not None:
            body["mcp_resource_set_ids"] = mcp_resource_set_ids
        if mcp_access_mode is not None:
            body["mcp_access_mode"] = _mcp_access_mode_value(mcp_access_mode)
        if input_schema is not None:
            body["input_schema"] = input_schema
        if input_description is not None:
            body["input_description"] = input_description
        if output_schema is not None:
            body["output_schema"] = output_schema
        if output_description is not None:
            body["output_description"] = output_description
        if status is not None:
            body["status"] = status
        if preview is not None:
            body["preview"] = preview
        if engine is not None:
            body["engine"] = engine
        data = await self._c._request("POST", "/api/v1/agents/tasks/", json=body)
        return Agent(**data)

    async def list(
        self,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
    ) -> List[Agent]:
        """Return agents through bounded cursor pages."""
        page_size = _validate_cursor_page_size(page_size)
        base_params = {"pagination": "cursor"}
        params: Dict[str, Union[str, int]] = {
            **base_params,
            "page_size": page_size,
        }
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = await self._c._request(
                "GET",
                "/api/v1/agents/tasks/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="Agents",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="Agents",
                base_params=base_params,
            )
            if next_params is None:
                return [Agent(**item) for item in results]
            params = next_params

    async def get(self, agent_id: str) -> AgentDetail:
        data = await self._c._request("GET", f"/api/v1/agents/tasks/{agent_id}/")
        return AgentDetail(**data)

    async def update(
        self,
        agent_id: str,
        *,
        mcp_access_mode: Optional[_McpAccessModeLike] = None,
        **kwargs: Any,
    ) -> AgentUpdate:
        """Async variant of :meth:`Agents.update`, ``preview=`` and
        ``new_version`` included."""
        if "goal" in kwargs:
            kwargs["user_prompt"] = kwargs.pop("goal")
        if mcp_access_mode is not None:
            kwargs["mcp_access_mode"] = _mcp_access_mode_value(mcp_access_mode)
        data = await self._c._request(
            "PATCH", f"/api/v1/agents/tasks/{agent_id}/", json=kwargs
        )
        return AgentUpdate(**data)

    async def delete(self, agent_id: str) -> None:
        await self._c._request("DELETE", f"/api/v1/agents/tasks/{agent_id}/")

    async def copy(self, agent_id: str, *, connect_later: bool = False) -> AgentCopy:
        """Async variant of :meth:`Agents.copy`."""
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/tasks/{agent_id}/copy/",
            json=_copy_agent_body(connect_later),
        )
        return AgentCopy(**data)

    async def run(
        self,
        agent_id: str,
        *,
        idempotency_key: str,
        message: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
        subagent_limits: Optional[Dict[str, Any]] = None,
    ) -> RunDetail:
        body: Dict[str, Any] = {"variables": variables or {}}
        if message is not None:
            body["message"] = message
        if subagent_limits is not None:
            body["subagent_limits"] = subagent_limits
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/tasks/{agent_id}/run-loop/",
            json=body,
            headers=_idempotency_headers(idempotency_key),
        )
        return RunDetail(**data)

    async def freeze(self, run_id: int) -> Compilation:
        """Freeze a completed run into a reusable instruction."""
        data = await self._c._request(
            "POST", f"/api/v1/agents/compilations/freeze-instruction/{run_id}/"
        )
        return Compilation(**data)

    async def suggest_schema(
        self,
        *,
        user_prompt: str,
        input_hint: Optional[str] = None,
        output_hint: Optional[str] = None,
        generate_descriptions: bool = False,
    ) -> SchemaSuggestion:
        """Async variant of :meth:`Agents.suggest_schema`."""
        body: Dict[str, Any] = {
            "user_prompt": user_prompt,
            "generate_descriptions": generate_descriptions,
        }
        if input_hint is not None:
            body["input_hint"] = input_hint
        if output_hint is not None:
            body["output_hint"] = output_hint
        data = await self._c._request(
            "POST", "/api/v1/agents/tasks/suggest-schema/", json=body
        )
        return SchemaSuggestion(**data)

    async def compile_from_run(
        self,
        run_id: int,
        *,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> Compilation:
        """Async variant of :meth:`Agents.compile_from_run`."""
        comp = await self.freeze(run_id)
        comp = await self._c.compilations.wait(
            comp.id, timeout=timeout, poll_interval=poll_interval
        )
        if comp.status == CompilationStatus.FAILED:
            from flymyai.agents._client import FlyMyAIAgentError

            raise FlyMyAIAgentError(
                f"Compilation {comp.id} failed: {comp.error or '(no error)'}",
                status_code=0,
                response_body=comp.model_dump(),
            )
        return comp


class AsyncRuns:
    """Async variant of :class:`Runs`."""

    def __init__(self, client: AsyncAgentClient) -> None:
        self._c = client

    async def create(
        self,
        *,
        agent_id: str,
        idempotency_key: str,
        message: Optional[str] = None,
        variables: Optional[Dict[str, Any]] = None,
    ) -> RunDetail:
        """Create a new run for the given agent (async)."""
        return await self._c.agents.run(
            agent_id,
            idempotency_key=idempotency_key,
            message=message,
            variables=variables,
        )

    async def list(self) -> List[Run]:
        params: Optional[Dict[str, str]] = None
        results: List[Any] = []
        visited: Set[_PaginationKey] = set()
        page_count = 0
        while True:
            page_count += 1
            data = await self._c._request(
                "GET",
                "/api/v1/agents/executions/",
                params=params,
            )
            results.extend(_list_results(data))
            params = _guarded_next_list_params(
                data,
                base_params={},
                visited=visited,
                page_count=page_count,
                resource_name="Agent runs",
            )
            if params is None:
                return [Run(**item) for item in results]

    async def get(self, run_id: ResourceID) -> RunDetail:
        data = await self._c._request("GET", f"/api/v1/agents/executions/{run_id}/")
        return RunDetail(**data)

    async def cancel(self, run_id: ResourceID) -> None:
        await self._c._request("POST", f"/api/v1/agents/executions/{run_id}/cancel/")

    async def prices(self, run_id: ResourceID) -> RunPrice:
        """Async variant of :meth:`Runs.prices`."""
        data = await self._c._request(
            "GET", f"/api/v1/agents/executions/{run_id}/prices/"
        )
        return RunPrice(**data)

    async def list_prices(
        self,
        *,
        ids: Optional[Sequence[ResourceID]] = None,
        limit: Optional[int] = None,
    ) -> List[RunPrice]:
        """Async variant of :meth:`Runs.list_prices`."""
        data = await self._c._request(
            "GET",
            "/api/v1/agents/executions/prices/",
            params=_price_list_params(ids, limit),
        )
        return [RunPrice(**item) for item in _list_results(data)]

    async def append_message(
        self,
        run_id: ResourceID,
        *,
        text: str,
        effort: Optional[str] = None,
        model: Optional[str] = None,
        idempotency_key: Optional[str] = None,
    ) -> AppendMessageResponse:
        body: Dict[str, Any] = {"text": text}
        if effort is not None:
            body["effort"] = effort
        if model is not None:
            body["model"] = model
        request_kwargs: Dict[str, Any] = {"json": body}
        if idempotency_key is not None:
            request_kwargs["headers"] = _idempotency_headers(idempotency_key)
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/executions/{run_id}/append-message/",
            **request_kwargs,
        )
        return AppendMessageResponse(**data)

    async def suggest_schema(
        self,
        run_id: int,
        *,
        inputs_prompt: Optional[str] = None,
        outputs_prompt: Optional[str] = None,
    ) -> SchemaSuggestion:
        """Async variant of :meth:`Runs.suggest_schema`.

        .. warning::
            Also saves the resulting schemas onto the source agent.
        """
        body: Dict[str, Any] = {}
        if inputs_prompt is not None:
            body["inputs_prompt"] = inputs_prompt
        if outputs_prompt is not None:
            body["outputs_prompt"] = outputs_prompt
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/executions/{run_id}/suggest-schema/",
            json=body or None,
        )
        return SchemaSuggestion(**data)

    async def wait(
        self,
        run_id: ResourceID,
        *,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> RunDetail:
        deadline = time.monotonic() + timeout
        while True:
            result = await self.get(run_id)
            if result.status in _TERMINAL_STATUSES:
                return result
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Run {run_id} did not complete within {timeout}s "
                    f"(last status: {result.status})"
                )
            await asyncio.sleep(poll_interval)

    async def stream_events(
        self,
        run_id: ResourceID,
        *,
        timeout: float = 300,
        poll_interval: float = 1.0,
    ):
        seen_ids: set = set()
        deadline = time.monotonic() + timeout
        while True:
            detail = await self.get(run_id)
            for log in detail.logs:
                if log.id not in seen_ids:
                    seen_ids.add(log.id)
                    yield log
            if detail.status in _TERMINAL_STATUSES:
                return
            if time.monotonic() >= deadline:
                return
            await asyncio.sleep(poll_interval)


class AsyncTools:
    """Async variant of :class:`Tools`."""

    def __init__(self, client: AsyncAgentClient) -> None:
        self._c = client

    async def list(
        self,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
        mcp_tool: Optional[str] = None,
        alias: Optional[str] = None,
    ) -> List[Tool]:
        page_size = _validate_cursor_page_size(page_size)
        base_params: Dict[str, str] = {}
        if mcp_tool is not None:
            base_params["mcp_tool"] = _validate_slug(
                mcp_tool,
                field_name="mcp_tool",
                max_length=255,
            )
        if alias is not None:
            base_params["alias"] = _validate_alias(alias)
        params: Dict[str, Union[str, int]] = {
            **base_params,
            "page_size": page_size,
        }
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = await self._c._request(
                "GET",
                "/api/v1/agents/tools/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="Configured tools",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="Configured tools",
                base_params=base_params,
            )
            if next_params is None:
                return [Tool(**item) for item in results]
            params = next_params

    async def available(self) -> List[AvailableTool]:
        data = await self._c._request("GET", "/api/v1/agents/tools/available/")
        return [AvailableTool(**item) for item in data]

    async def create(
        self,
        *,
        mcp_tool: str,
        alias: Optional[str] = None,
        **kwargs: Any,
    ) -> Tool:
        body = {"mcp_tool": mcp_tool, **kwargs}
        if alias is not None:
            body["alias"] = _validate_alias(alias)
        data = await self._c._request("POST", "/api/v1/agents/tools/", json=body)
        return Tool(**data)

    async def read_tool_response(
        self,
        memory_key: str,
        *,
        offset: int = 0,
        limit: int = 6000,
        execution_id: Optional[str] = None,
    ) -> ToolResponseChunk:
        """Read one page. Continue with next_offset until is_complete."""
        path, params = _tool_response_request(memory_key, offset, limit, execution_id)
        data = await self._c._request("GET", path, params=params)
        return ToolResponseChunk(**data)

    async def get(self, tool_id: int) -> Tool:
        data = await self._c._request("GET", f"/api/v1/agents/tools/{tool_id}/")
        return Tool(**data)

    async def get_browser_profile(self, tool_id: int) -> BrowserUseProfileBinding:
        """Inspect this exact connection's non-secret saved browser metadata."""
        data = await self._c._request(
            "GET",
            _browser_profile_path(tool_id),
            timeout=70.0,
        )
        return BrowserUseProfileBinding(**data)

    async def create_browser_profile(
        self,
        tool_id: int,
        *,
        name: str,
    ) -> BrowserUseProfileBinding:
        """Create and bind the initial profile once for this connection."""
        data = await self._c._request(
            "POST",
            _browser_profile_path(tool_id),
            json={"name": _browser_profile_name(name)},
            timeout=70.0,
        )
        return BrowserUseProfileBinding(**data)

    async def reconcile_browser_profile(
        self,
        tool_id: int,
    ) -> BrowserUseProfileBinding:
        """Bind only the exact profile retained by an unknown initial create."""
        data = await self._c._request(
            "POST",
            _browser_profile_reconcile_path(tool_id),
            timeout=70.0,
        )
        return BrowserUseProfileBinding(**data)

    async def update(self, tool_id: int, **kwargs: Any) -> Tool:
        if "alias" in kwargs:
            kwargs["alias"] = _validate_alias(kwargs["alias"])
        data = await self._c._request(
            "PATCH", f"/api/v1/agents/tools/{tool_id}/", json=kwargs
        )
        return Tool(**data)

    async def delete(self, tool_id: int) -> None:
        await self._c._request("DELETE", f"/api/v1/agents/tools/{tool_id}/")

    async def provide_config(self, tool_id: int, *, user_response: Any) -> Tool:
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/tools/{tool_id}/provide-config/",
            json={"user_response": user_response},
        )
        return Tool(**data)

    async def call(
        self,
        tool_id: int,
        *,
        action: str,
        idempotency_key: str,
        arguments: Optional[Dict[str, Any]] = None,
        execution_id: Optional[str] = None,
    ) -> Any:
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/tools/{tool_id}/call/",
            json=_tool_call_payload(action, arguments, execution_id),
            headers=_idempotency_headers(idempotency_key),
        )
        return data


class AsyncMcpResourceSets:
    """Async variant of :class:`McpResourceSets`."""

    def __init__(self, client: "AsyncAgentClient") -> None:
        self._c = client

    async def list(
        self,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
        query: Optional[str] = None,
        authority_type: Optional[_McpResourceSetAuthorityTypeLike] = None,
        principal_id: Optional[str] = None,
    ) -> List[McpResourceSetSummary]:
        page_size = _validate_cursor_page_size(page_size)
        base_params: Dict[str, str] = {}
        query = _validate_collection_query(query)
        if query is not None:
            base_params["query"] = query
        normalized_authority_type = (
            _mcp_resource_set_authority_type_value(authority_type)
            if authority_type is not None
            else None
        )
        if normalized_authority_type is not None:
            base_params["authority_type"] = normalized_authority_type
        principal_id = _validate_principal_id_filter(principal_id)
        if (
            principal_id is not None
            and normalized_authority_type == McpResourceSetAuthorityType.OWNER.value
        ):
            raise ValueError(
                "principal_id cannot be combined with authority_type='owner'."
            )
        if principal_id is not None:
            base_params["principal_id"] = principal_id
        params: Dict[str, Union[str, int]] = {
            **base_params,
            "page_size": page_size,
        }
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = await self._c._request(
                "GET",
                "/api/v1/agents/mcp-resource-sets/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="MCP resource sets",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="MCP resource sets",
                base_params=base_params,
            )
            if next_params is None:
                return [McpResourceSetSummary(**item) for item in results]
            params = next_params

    async def list_members(
        self,
        resource_set_id: str,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
    ) -> List[McpResourceSetMember]:
        page_size = _validate_cursor_page_size(page_size)
        params: Dict[str, Union[str, int]] = {"page_size": page_size}
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = await self._c._request(
                "GET",
                f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/members/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="MCP resource-set members",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="MCP resource-set members",
            )
            if next_params is None:
                return [McpResourceSetMember(**item) for item in results]
            params = next_params

    async def get(self, resource_set_id: str) -> McpResourceSet:
        data = await self._c._request(
            "GET",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/",
        )
        return McpResourceSet(**data)

    async def create(
        self,
        *,
        name: str,
        idempotency_key: str,
        description: Optional[str] = None,
        status: Optional[_McpResourceSetStatusLike] = None,
        management_mode: _McpResourceSetManagementModeLike = (
            McpResourceSetManagementMode.FLYMYAI
        ),
        principal_id: Optional[str] = None,
    ) -> McpResourceSet:
        body = _resource_set_create_payload(
            name=name,
            description=description,
            status=status,
            management_mode=management_mode,
            principal_id=principal_id,
        )
        data = await self._c._request(
            "POST",
            "/api/v1/agents/mcp-resource-sets/",
            json=body,
            headers=_idempotency_headers(idempotency_key),
        )
        return McpResourceSet(**data)

    async def update(
        self,
        resource_set_id: str,
        *,
        expected_revision: int,
        name: Optional[str] = None,
        description: Optional[str] = None,
        status: Optional[_McpResourceSetStatusLike] = None,
    ) -> McpResourceSet:
        body = _resource_set_metadata_payload(
            expected_revision=expected_revision,
            name=name,
            description=description,
            status=status,
        )
        data = await self._c._request(
            "PATCH",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/",
            json=body,
        )
        return McpResourceSet(**data)

    async def replace(
        self,
        resource_set_id: str,
        *,
        expected_revision: int,
        name: str,
        description: str = "",
        status: _McpResourceSetStatusLike = McpResourceSetStatus.ACTIVE,
    ) -> McpResourceSet:
        body = _resource_set_metadata_payload(
            expected_revision=expected_revision,
            name=name,
            description=description,
            status=status,
        )
        data = await self._c._request(
            "PUT",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/",
            json=body,
        )
        return McpResourceSet(**data)

    async def delete(self, resource_set_id: str) -> None:
        await self._c._request(
            "DELETE",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/",
        )

    async def replace_members(
        self,
        resource_set_id: str,
        *,
        expected_revision: int,
        members: Sequence[_McpResourceSetMemberLike],
    ) -> McpResourceSet:
        expected_revision = _validate_expected_revision(expected_revision)
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/mcp-resource-sets/{resource_set_id}/replace-members/",
            json={
                "expected_revision": expected_revision,
                "members": _resource_set_member_payloads(members),
            },
        )
        return McpResourceSet(**data)


class AsyncAgentGroups:
    """Async variant of :class:`AgentGroups`."""

    def __init__(self, client: "AsyncAgentClient") -> None:
        self._c = client

    async def list(
        self,
        *,
        page_size: int = _DEFAULT_CURSOR_PAGE_SIZE,
        query: Optional[str] = None,
    ) -> List[AgentGroup]:
        page_size = _validate_cursor_page_size(page_size)
        base_params: Dict[str, str] = {}
        query = _validate_collection_query(query)
        if query is not None:
            base_params["query"] = query
        params: Dict[str, Union[str, int]] = {
            **base_params,
            "page_size": page_size,
        }
        results: List[Any] = []
        visited: Set[str] = set()
        page_count = 0
        while True:
            page_count += 1
            data = await self._c._request(
                "GET",
                "/api/v1/agents/agent-groups/",
                params=params,
            )
            page, next_cursor = _compact_cursor_page(
                data,
                resource_name="Agent groups",
            )
            results.extend(page)
            next_params = _next_compact_cursor_params(
                next_cursor,
                page_size=page_size,
                visited=visited,
                page_count=page_count,
                row_count=len(results),
                resource_name="Agent groups",
                base_params=base_params,
            )
            if next_params is None:
                return [AgentGroup(**item) for item in results]
            params = next_params

    async def get(self, group_id: str) -> AgentGroup:
        data = await self._c._request(
            "GET",
            f"/api/v1/agents/agent-groups/{group_id}/",
        )
        return AgentGroup(**data)

    async def create(
        self,
        *,
        name: str,
        idempotency_key: str,
        description: Optional[str] = None,
        is_active: Optional[bool] = None,
        agent_ids: Optional[Sequence[str]] = None,
        resource_set_ids: Optional[Sequence[str]] = None,
    ) -> AgentGroup:
        body: Dict[str, Any] = {"name": name}
        if description is not None:
            body["description"] = description
        if is_active is not None:
            body["is_active"] = is_active
        if agent_ids is not None:
            body["agent_ids"] = list(agent_ids)
        if resource_set_ids is not None:
            body["resource_set_ids"] = list(resource_set_ids)
        data = await self._c._request(
            "POST",
            "/api/v1/agents/agent-groups/",
            json=body,
            headers=_idempotency_headers(idempotency_key),
        )
        return AgentGroup(**data)

    async def update(
        self,
        group_id: str,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        is_active: Optional[bool] = None,
        agent_ids: Optional[Sequence[str]] = None,
        resource_set_ids: Optional[Sequence[str]] = None,
    ) -> AgentGroup:
        body: Dict[str, Any] = {}
        if name is not None:
            body["name"] = name
        if description is not None:
            body["description"] = description
        if is_active is not None:
            body["is_active"] = is_active
        if agent_ids is not None:
            body["agent_ids"] = list(agent_ids)
        if resource_set_ids is not None:
            body["resource_set_ids"] = list(resource_set_ids)
        data = await self._c._request(
            "PATCH",
            f"/api/v1/agents/agent-groups/{group_id}/",
            json=body,
        )
        return AgentGroup(**data)

    async def replace_assignments(
        self,
        group_id: str,
        *,
        agent_ids: Sequence[str],
        resource_set_ids: Sequence[str],
    ) -> AgentGroup:
        return await self.update(
            group_id,
            agent_ids=agent_ids,
            resource_set_ids=resource_set_ids,
        )

    async def delete(self, group_id: str) -> None:
        await self._c._request(
            "DELETE",
            f"/api/v1/agents/agent-groups/{group_id}/",
        )


class AsyncCompilations:
    """Async variant of :class:`Compilations`."""

    def __init__(self, client: AsyncAgentClient) -> None:
        self._c = client

    async def list_versions(
        self, agent_id: str, *, limit: int = 20, cursor: Optional[str] = None
    ) -> CompilationSummaryPage:
        """Async single-page summary discovery; see Compilations.list_versions."""
        params = _saved_version_params(agent_id, limit, cursor)
        data = await self._c._get_json_page(
            "/api/v1/agents/compilations/versions/", params=params, max_bytes=64 * 1024
        )
        return _saved_version_page(data, params)

    async def list(
        self,
        *,
        agent_id: Optional[ResourceID] = None,
        execution_id: Optional[ResourceID] = None,
        is_live: Optional[bool] = None,
    ) -> List[Compilation]:
        """List saved versions; filter by agent, by chat, and ``is_live``."""
        params = _compilation_list_params(agent_id, execution_id, is_live)
        data = await self._c._request(
            "GET", "/api/v1/agents/compilations/", params=params or None
        )
        items = data["results"] if isinstance(data, dict) else data
        return [Compilation(**item) for item in items]

    async def list_versions(
        self,
        agent_id: str,
        *,
        limit: int = 20,
        cursor: Optional[str] = None,
    ) -> SavedVersionPage:
        """Read one bounded page of metadata for an owned agent's saved versions.

        Pass ``next_cursor`` explicitly to continue; it expires after 24 hours.
        Full instructions, schemas and results remain on :meth:`get`.
        The legacy :meth:`list` contract is unchanged.
        """
        query = saved_version_query(agent_id, limit, cursor)
        data = await self._c._request(
            "GET", "/api/v1/agents/compilations/versions/", params=query
        )
        return saved_version_page(data, query)

    async def get_live(self, agent_id: ResourceID) -> Optional[Compilation]:
        """The agent's live version, or None before its first freeze."""
        found = await self.list(agent_id=agent_id, is_live=True)
        return found[0] if found else None

    async def save_instruction(
        self,
        *,
        execution_id: ResourceID,
        instruction_md: str,
        name: Optional[str] = None,
        note: Optional[str] = None,
        source_compilation_id: Optional[int] = None,
        make_live: bool = False,
    ) -> Compilation:
        """Save an edited instruction as a NEW version; the edited one is kept.

        ``source_compilation_id`` names the version being edited (default: the
        live one). The new version is live only with ``make_live=True`` or when
        the agent has none yet; otherwise test it with :meth:`run_instruction`
        and switch with :meth:`set_live`. Saving the same text, name and note
        from the same version again returns that version, so a retry never
        duplicates it.
        """
        body: Dict[str, Any] = {
            "instruction_md": instruction_md,
            "make_live": make_live,
        }
        if name is not None:
            body["name"] = name
        if note is not None:
            body["note"] = note
        if source_compilation_id is not None:
            body["source_compilation_id"] = source_compilation_id
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/compilations/save-instruction/{execution_id}/",
            json=body,
        )
        return Compilation(**data)

    async def set_live(self, compilation_id: ResourceID) -> Compilation:
        """Make this version live; an older one rolls back. A schedule on the
        previous live version follows it, the agent's active private
        deployments switch to it and its other deployments get it staged for
        publish (the answer's ``deployments`` lists each)."""
        data = await self._c._request(
            "POST", f"/api/v1/agents/compilations/{compilation_id}/set-live/", json={}
        )
        return Compilation(**data)

    async def run_live(
        self,
        agent_id: ResourceID,
        *,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        subagent_limits: Optional[Dict[str, Any]] = None,
    ) -> RunDetail:
        """Run the agent's live version (the version :meth:`set_live` chose)."""
        body: Dict[str, Any] = {}
        if variables:
            body["variables"] = variables
        if subagent_limits is not None:
            body["subagent_limits"] = subagent_limits
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/compilations/live/{agent_id}/run-instruction/",
            json=body or None,
            headers=_idempotency_headers(idempotency_key),
        )
        return RunDetail(**data)

    async def get(self, compilation_id: ResourceID) -> Compilation:
        data = await self._c._request(
            "GET", f"/api/v1/agents/compilations/{compilation_id}/"
        )
        return Compilation(**data)

    async def update(
        self,
        compilation_id: ResourceID,
        *,
        instruction_md: Optional[str] = None,
        cron_schedule: Optional[str] = None,
        timezone: Optional[str] = None,
    ) -> Compilation:
        """Async variant of :meth:`Compilations.update`."""
        body: Dict[str, Any] = {}
        if instruction_md is not None:
            body["instruction_md"] = instruction_md
        if cron_schedule is not None:
            body["cron_schedule"] = cron_schedule
        if timezone is not None:
            body["timezone"] = timezone
        data = await self._c._request(
            "PATCH",
            f"/api/v1/agents/compilations/{compilation_id}/",
            json=body,
        )
        return Compilation(**data)

    async def compile(self, *, execution_id: ResourceID) -> Compilation:
        data = await self._c._request(
            "POST", f"/api/v1/agents/compilations/compile/{execution_id}/"
        )
        return Compilation(**data)

    async def freeze(self, *, execution_id: ResourceID) -> Compilation:
        """Freeze an execution into a reusable Markdown instruction."""
        data = await self._c._request(
            "POST", f"/api/v1/agents/compilations/freeze-instruction/{execution_id}/"
        )
        return Compilation(**data)

    async def run(self, compilation_id: ResourceID) -> Compilation:
        """Reject the legacy keyless compiled-script endpoint before HTTP."""
        del compilation_id
        raise NotImplementedError(_DEPRECATED_COMPILATION_RUN_MESSAGE)

    async def run_instruction(
        self,
        compilation_id: int,
        *,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        subagent_limits: Optional[Dict[str, Any]] = None,
        external_user_id: Optional[str] = None,
        deployment_id: Optional[str] = None,
        connections: Optional[RuntimeConnections] = None,
        resource_set_id: Optional[str] = None,
        resource_set_revision: Optional[int] = None,
    ) -> RunDetail:
        """Run a frozen agent from its Markdown instruction.

        For embedded runs, ``external_user_id`` and ``deployment_id`` must be
        supplied together. ``connections`` maps each logical slot to one
        connection UUID, or to a list of up to 25 UUIDs for a multi-connection
        slot. ``resource_set_id`` selects one named mapping for the resolved
        external principal. Supply it or ``connections``, never both. Omitting
        both uses the customer's saved deployment bindings.
        ``idempotency_key`` is safe to reuse only for an identical retry.
        Raises :class:`VariablesValidationError` on HTTP 400.
        """
        _validate_external_customer_pair(
            external_user_id=external_user_id,
            deployment_id=deployment_id,
        )
        _validate_runtime_resource_selection(
            connections=connections,
            resource_set_id=resource_set_id,
            resource_set_revision=resource_set_revision,
        )
        body: Dict[str, Any] = {}
        if subagent_limits is not None:
            body["subagent_limits"] = subagent_limits
        if variables:
            body["variables"] = variables
        if external_user_id is not None:
            body["external_user_id"] = external_user_id
        if deployment_id is not None:
            body["deployment_id"] = deployment_id
        if connections is not None:
            body["connections"] = _runtime_connections_payload(connections)
        if resource_set_id is not None:
            body["resource_set_id"] = resource_set_id
        if resource_set_revision is not None:
            body["resource_set_revision"] = resource_set_revision
        request_kwargs: Dict[str, Any] = {"json": body or None}
        request_kwargs["headers"] = _idempotency_headers(idempotency_key)
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/compilations/{compilation_id}/run-instruction/",
            **request_kwargs,
        )
        return RunDetail(**data)

    async def run_instruction_and_wait(
        self,
        compilation_id: int,
        *,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        subagent_limits: Optional[Dict[str, Any]] = None,
        external_user_id: Optional[str] = None,
        deployment_id: Optional[str] = None,
        connections: Optional[RuntimeConnections] = None,
        resource_set_id: Optional[str] = None,
        resource_set_revision: Optional[int] = None,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> RunDetail:
        """Run an instruction and await the resulting run.

        Embedded context has the same contract as :meth:`run_instruction`.
        """
        run = await self.run_instruction(
            compilation_id,
            variables=variables,
            subagent_limits=subagent_limits,
            external_user_id=external_user_id,
            deployment_id=deployment_id,
            connections=connections,
            resource_set_id=resource_set_id,
            resource_set_revision=resource_set_revision,
            idempotency_key=idempotency_key,
        )
        return await self._c.runs.wait(
            run.id, timeout=timeout, poll_interval=poll_interval
        )

    async def wait(
        self,
        compilation_id: ResourceID,
        *,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> Compilation:
        """Poll until the compilation leaves the ``compiling`` state."""
        deadline = time.monotonic() + timeout
        while True:
            comp = await self.get(compilation_id)
            if (
                comp.status != CompilationStatus.COMPILING
                and comp.status != CompilationStatus.PENDING
            ):
                return comp
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Compilation {compilation_id} still {comp.status} after {timeout}s"
                )
            await asyncio.sleep(poll_interval)


class AsyncVersions:
    """Async variant of :class:`Versions`."""

    def __init__(self, client: "AsyncAgentClient") -> None:
        self._c = client

    async def list(
        self,
        *,
        agent_id: Optional[str] = None,
    ) -> List[AgentVersion]:
        base_params = {"agent_task": agent_id} if agent_id is not None else {}
        params = base_params or None
        results: List[Any] = []
        visited: Set[_PaginationKey] = set()
        page_count = 0
        while True:
            page_count += 1
            data = await self._c._request(
                "GET",
                "/api/v1/agents/versions/",
                params=params,
            )
            results.extend(_list_results(data))
            params = _guarded_next_list_params(
                data,
                base_params=base_params,
                visited=visited,
                page_count=page_count,
                resource_name="Agent versions",
            )
            if params is None:
                return [AgentVersion(**item) for item in results]

    async def get(self, version_id: str) -> AgentVersion:
        data = await self._c._request(
            "GET",
            f"/api/v1/agents/versions/{version_id}/",
        )
        return AgentVersion(**data)


class AsyncDeployments:
    """Async variant of :class:`Deployments`."""

    def __init__(self, client: "AsyncAgentClient") -> None:
        self._c = client

    async def list(
        self,
        *,
        agent_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[AgentDeployment]:
        base_params = {
            key: value
            for key, value in {
                "agent_task": agent_id,
                "status": status,
            }.items()
            if value is not None
        }
        page_params = base_params or None
        results: List[Any] = []
        visited: Set[_PaginationKey] = set()
        page_count = 0
        while True:
            page_count += 1
            data = await self._c._request(
                "GET",
                "/api/v1/agents/deployments/",
                params=page_params,
            )
            results.extend(_list_results(data))
            page_params = _guarded_next_list_params(
                data,
                base_params=base_params,
                visited=visited,
                page_count=page_count,
                resource_name="Agent deployments",
            )
            if page_params is None:
                return [AgentDeployment(**item) for item in results]

    async def get(self, deployment_id: str) -> AgentDeployment:
        data = await self._c._request(
            "GET",
            f"/api/v1/agents/deployments/{deployment_id}/",
        )
        return AgentDeployment(**data)

    async def create(
        self,
        *,
        agent_id: str,
        version_id: Optional[str],
        name: str = "Production",
        status: str = "draft",
        publish_mode: str = "embedded",
    ) -> AgentDeployment:
        body: Dict[str, Any] = {
            "agent_task": agent_id,
            "candidate_version": version_id,
            "name": name,
            "status": status,
            "publish_mode": publish_mode,
        }
        data = await self._c._request(
            "POST",
            "/api/v1/agents/deployments/",
            json=body,
        )
        return AgentDeployment(**data)

    async def update(
        self,
        deployment_id: str,
        **kwargs: Any,
    ) -> AgentDeployment:
        data = await self._c._request(
            "PATCH",
            f"/api/v1/agents/deployments/{deployment_id}/",
            json=kwargs,
        )
        return AgentDeployment(**data)

    async def publish(
        self,
        deployment_id: str,
        *,
        publish_mode: str = "embedded",
        version_id: Optional[str] = None,
    ) -> AgentDeployment:
        body: Dict[str, Any] = {"publish_mode": publish_mode}
        if version_id is not None:
            body["candidate_version"] = version_id
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/deployments/{deployment_id}/publish/",
            json=body,
        )
        return AgentDeployment(**data)

    async def preflight(
        self,
        deployment_id: str,
        *,
        publish_mode: str = "embedded",
        version_id: Optional[str] = None,
    ) -> AgentDeploymentPreflight:
        body: Dict[str, Any] = {"publish_mode": publish_mode}
        if version_id is not None:
            body["candidate_version"] = version_id
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/deployments/{deployment_id}/preflight/",
            json=body,
        )
        return AgentDeploymentPreflight(**data)

    async def access(
        self,
        deployment_id: str,
        *,
        external_user_id: Optional[str] = None,
    ) -> AgentDeploymentAccess:
        params = (
            {"external_user_id": external_user_id}
            if external_user_id is not None
            else None
        )
        data = await self._c._request(
            "GET",
            f"/api/v1/agents/deployments/{deployment_id}/access/",
            params=params,
        )
        return AgentDeploymentAccess(**data)

    async def create_connection_link(
        self,
        deployment_id: str,
        *,
        external_user_id: str,
        slot: str,
        alias: Optional[str] = None,
    ) -> AgentConnectionSession:
        slot = _validate_slot(slot)
        body: Dict[str, Any] = {
            "external_user_id": external_user_id,
            "slot": slot,
        }
        if alias is not None:
            body["alias"] = _validate_alias(alias)
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/deployments/{deployment_id}/connect-session/",
            json=body,
        )
        return AgentConnectionSession(**data)

    async def run(
        self,
        deployment_id: str,
        *,
        external_user_id: str,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        connections: Optional[RuntimeConnections] = None,
        resource_set_id: Optional[str] = None,
        resource_set_revision: Optional[int] = None,
    ) -> RunDetail:
        """Run the deployment's active frozen version for one customer."""
        _validate_runtime_resource_selection(
            connections=connections,
            resource_set_id=resource_set_id,
            resource_set_revision=resource_set_revision,
        )
        body: Dict[str, Any] = {"external_user_id": external_user_id}
        if variables is not None:
            body["variables"] = variables
        if connections is not None:
            body["connections"] = _runtime_connections_payload(connections)
        if resource_set_id is not None:
            body["resource_set_id"] = resource_set_id
        if resource_set_revision is not None:
            body["resource_set_revision"] = resource_set_revision
        request_kwargs: Dict[str, Any] = {"json": body}
        request_kwargs["headers"] = _idempotency_headers(idempotency_key)
        data = await self._c._request(
            "POST",
            f"/api/v1/agents/deployments/{deployment_id}/run/",
            **request_kwargs,
        )
        return RunDetail(**data)

    async def run_and_wait(
        self,
        deployment_id: str,
        *,
        external_user_id: str,
        idempotency_key: str,
        variables: Optional[Dict[str, Any]] = None,
        connections: Optional[RuntimeConnections] = None,
        resource_set_id: Optional[str] = None,
        resource_set_revision: Optional[int] = None,
        timeout: float = 300,
        poll_interval: float = 2.0,
    ) -> RunDetail:
        """Run a deployment and await its execution."""
        run = await self.run(
            deployment_id,
            external_user_id=external_user_id,
            variables=variables,
            connections=connections,
            resource_set_id=resource_set_id,
            resource_set_revision=resource_set_revision,
            idempotency_key=idempotency_key,
        )
        return await self._c.runs.wait(
            run.id,
            timeout=timeout,
            poll_interval=poll_interval,
        )

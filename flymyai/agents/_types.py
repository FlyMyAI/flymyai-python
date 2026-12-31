from __future__ import annotations

import re
from datetime import datetime
from decimal import Decimal
from enum import Enum
from typing import Any, Dict, List, Literal, Mapping, Optional, Sequence, Union, cast

from pydantic import BaseModel, ConfigDict, Field, model_validator

ResourceID = Union[str, int]
RuntimeConnections = Mapping[str, Union[str, Sequence[str]]]


class AgentStatus(str, Enum):
    DRAFT = "draft"
    INITIALIZATION_REQUIRED = "initialization_required"
    ACTIVE = "active"
    ARCHIVED = "archived"


class McpAccessMode(str, Enum):
    """How an agent resolves connector authority at runtime."""

    LEGACY = "legacy"
    SCOPED = "scoped"


class ExecutionStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    #: The run was asked to stop and is finishing its current step.
    CANCELLING = "cancelling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

    @classmethod
    def _missing_(cls, value: object):
        # A status this version does not know yet is read as it is.
        if not isinstance(value, str):
            return None
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj._name_ = value.upper()
        return obj


class CompilationStatus(str, Enum):
    PENDING = "pending"
    COMPILING = "compiling"
    COMPILED = "compiled"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class McpResourceType(str, Enum):
    """Exact resource kinds accepted by an MCP resource set."""

    USER_MCP_TOOL = "user_mcp_tool"
    CUSTOM_MCP_SERVER = "custom_mcp_server"
    INTEGRATION_CONNECTION = "integration_connection"


class McpResourceSetStatus(str, Enum):
    ACTIVE = "active"
    DISABLED = "disabled"


class McpResourceSetManagementMode(str, Enum):
    FLYMYAI = "flymyai"
    CUSTOMER = "customer"


class McpResourceSetAuthorityType(str, Enum):
    OWNER = "owner"
    EXTERNAL_PRINCIPAL = "external_principal"


class ExternalPrincipalStatus(str, Enum):
    ACTIVE = "active"
    DISABLED = "disabled"


class IntegrationConnectionStatus(str, Enum):
    PENDING = "pending"
    ACTIVE = "active"
    EXPIRED = "expired"
    REVOKED = "revoked"
    ERROR = "error"
    DISABLED = "disabled"


class ExecutionLogType(str, Enum):
    DECLARED_FUNCTIONS = "declared_functions"
    TOOL_CALLED = "tool_called"
    TOOL_CALL_EXCEPTION = "tool_call_exception"
    TASK_CANCELLED = "task_cancelled"
    USER_ADDED_MESSAGE = "user_added_message"

    @classmethod
    def _missing_(cls, value: object):
        obj = str.__new__(cls, value)
        obj._value_ = cast(str, value)
        obj._name_ = str(value).upper()
        return obj


class Agent(BaseModel):
    """An agent task - the top-level configuration for an autonomous agent."""

    uuid: str
    name: str
    # The bounded list contract (AgentTaskList) deliberately omits user_prompt
    # (it dominates list bytes); only the detail row carries it. A default keeps
    # one Agent model valid for both row shapes.
    user_prompt: str = ""
    user_prompt_source: Optional[Dict[str, Any]] = None
    available_tools: Any = Field(default_factory=list)
    available_custom_mcp_servers: List[int] = Field(default_factory=list)
    mcp_resource_set_ids: List[str] = Field(default_factory=list)
    mcp_access_mode: McpAccessMode = McpAccessMode.LEGACY
    input_schema: Optional[Dict[str, Any]] = None
    input_description: str = ""
    output_schema: Optional[Dict[str, Any]] = None
    output_description: str = ""
    all_tools_configured: bool = False
    tools_need_to_configure: List[int] = Field(default_factory=list)
    generated_pipeline: Dict[str, Any] = Field(default_factory=dict)
    status: AgentStatus = AgentStatus.DRAFT
    cron_schedule: str = ""
    webhook_url: Optional[str] = None
    # What the agent does in one or two sentences, shown where people copy it.
    # FlyMyAI writes it after each freeze; an owner's own text is pinned.
    preview: str = ""
    preview_pinned: bool = False
    # The agent engine (runtime line) its next versions run on; flymy/agent@1 is
    # the current engine. Older servers do not send it.
    engine: str = "flymy/agent@1"
    created_at: datetime
    updated_at: datetime

    @property
    def id(self) -> str:
        return self.uuid

    @property
    def goal(self) -> str:
        return self.user_prompt


class AgentDetail(Agent):
    """Agent with nested tool objects instead of IDs."""

    available_tools: List[Dict[str, Any]] = Field(default_factory=list)


class NewVersion(BaseModel):
    """The version :meth:`Agents.update` saved next to the agent's live one.

    An agent with a live version is the draft: a change of a setting its versions
    pin (model, effort, web search, tools, MCP servers, resource sets, access mode)
    saves the live version again with the new settings, not live. The live version,
    its schedule and deployments run as before until you make this one live: test
    it with ``compilations.run_instruction(id, ...)``, then
    ``compilations.set_live(id)``. ``next`` says the same in words."""

    model_config = ConfigDict(extra="allow")

    id: int
    live: bool = False
    #: The live version this one was saved from.
    source_version_id: Optional[int] = None
    next: str = ""


class AgentUpdate(Agent):
    """The agent after :meth:`Agents.update`. ``new_version`` is set only when the
    change saved a new version next to the live one (see :class:`NewVersion`)."""

    new_version: Optional[NewVersion] = None


class AgentCopy(AgentDetail):
    """An agent copied into your account: the copy's detail, ``execution_id`` - the
    chat it opens with (an official template's welcome chat, else its latest copied
    chat) - the official ``template`` it came from, and, for a copy made with
    ``connect_later``, ``setup``: ``needs["to_connect"]`` (each service still to
    connect, with the ``connect_url`` that connects exactly that connection) and
    ``chat``, the chat that asks for them (null when nothing is left to connect)."""

    model_config = ConfigDict(extra="allow")

    execution_id: Optional[str] = None
    template: Optional[Dict[str, Any]] = None
    setup: Optional[Dict[str, Any]] = None


class ExecutionLog(BaseModel):
    id: int
    created_at: datetime
    updated_at: datetime
    type: ExecutionLogType
    message: str
    # The step in a few plain words ("Tavily search", "Thinking"), as the web app
    # shows it; older servers do not send it.
    label: str = ""
    data: Any = Field(default_factory=dict)


class Run(BaseModel):
    """A single agent execution (run)."""

    id: ResourceID
    user_agent_task: int
    previous_execution: Optional[ResourceID] = None
    original_prompt: str
    variables: Dict[str, Any] = Field(default_factory=dict)
    subagent_limits: Optional[Dict[str, Any]] = None
    created_at: datetime
    updated_at: datetime
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    status: ExecutionStatus = ExecutionStatus.PENDING
    run_seq: int = 0
    error: Optional[str] = None
    agent_result: Optional[Dict[str, Any]] = None
    # The agent engine this run runs on and keeps; older servers do not send it.
    engine: str = "flymy/agent@1"

    @property
    def output(self) -> Optional[Dict[str, Any]]:
        return self.agent_result

    @property
    def is_terminal(self) -> bool:
        return self.status in (
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        )


class RunDetail(Run):
    """Run with execution logs attached."""

    logs: List[ExecutionLog] = Field(default_factory=list)
    user_agent_task_uuid: Optional[str] = None
    #: The agent's closing message. An agent without an ``output_schema`` may answer
    #: in words only: then ``output`` is empty and the answer is here.
    reply: Optional[str] = None
    # Only in the answer that started an owner run (run_instruction, run_live,
    # agents.run): the page of the agent's project in the web app, where its owner
    # watches the run. None on later reads (runs.get, runs.wait) and on deployment
    # runs.
    app_url: Optional[str] = None


class RunToolCallPrice(BaseModel):
    """One tool call of a run: its price in USD and whether it is charged."""

    model_config = ConfigDict(extra="allow")

    action_name: str
    price: Decimal
    settled: bool = False


class RunLLMUsagePrice(BaseModel):
    """One model answer of a run. ``purpose`` is None for the run's own model;
    ``reasoning_tokens`` are inside ``output_tokens`` and billed there."""

    model_config = ConfigDict(extra="allow")

    provider: str
    model: str
    purpose: Optional[str] = None
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    total_input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    price: Decimal
    settled: bool = False


class RunInferencePrice(BaseModel):
    """A generation the run started through ``run_model``, charged on its own."""

    model_config = ConfigDict(extra="allow")

    prediction_id: str
    model: Optional[str] = None
    price: Optional[Decimal] = None
    settled: bool = False


class RunPrice(BaseModel):
    """What one run used and what it costs, in USD.

    A row's ``price`` is what the ledger debited once ``settled`` is true, and the
    estimate the charge will use before that. ``billing_settled`` is true when the
    run has ended and every row is charged: ``total_price`` is then final.
    ``total_with_inference`` adds the run's settled ``run_model`` generations.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    run_seq: int = 0
    billing_settled: bool = False
    tool_calls: List[RunToolCallPrice] = Field(default_factory=list)
    llm_usage: List[RunLLMUsagePrice] = Field(default_factory=list)
    total_price: Decimal
    model_inference: List[RunInferencePrice] = Field(default_factory=list)
    total_with_inference: Optional[Decimal] = None


class AppendMessageResponse(BaseModel):
    """Bounded acknowledgement returned after appending to a run."""

    id: ResourceID
    status: ExecutionStatus = ExecutionStatus.PENDING
    effort: str = ""
    model: str = ""
    run_seq: int = 0
    error: Optional[str] = None
    agent_result: Optional[Dict[str, Any]] = None
    chat_files: List[Dict[str, Any]] = Field(default_factory=list)

    @property
    def output(self) -> Optional[Dict[str, Any]]:
        return self.agent_result

    @property
    def is_terminal(self) -> bool:
        return self.status in (
            ExecutionStatus.COMPLETED,
            ExecutionStatus.FAILED,
            ExecutionStatus.CANCELLED,
        )


class ConfigurationStep(BaseModel):
    description: str
    step_type: str
    vars_from_user_schema: Optional[Any] = None
    configuration_schema: Optional[Any] = None
    config: Optional[Any] = None
    execution_command: Optional[str] = None


class BrowserUseProfileStatus(str, Enum):
    UNBOUND = "unbound"
    BOUND = "bound"
    UNKNOWN = "unknown"


class BrowserUseProfile(BaseModel):
    """Non-secret saved browser metadata; cookie presence is not login proof."""

    profile_id: str
    name: str
    cookie_domains: List[str] = Field(default_factory=list)
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    last_used_at: Optional[datetime] = None
    note: str = ""


class BrowserUseProfileBinding(BaseModel):
    connection_id: str
    status: BrowserUseProfileStatus
    profile: Optional[BrowserUseProfile] = None
    code: Optional[str] = None
    detail: Optional[str] = None
    recovery_intent_id: Optional[str] = None


class ToolResponseChunk(BaseModel):
    """A single UTF-8 range of a saved tool response."""

    memory_key: str
    scope_type: Literal["task", "execution"]
    chunk: str
    offset: int
    next_offset: Optional[int]
    total_bytes: int
    sha256: str
    is_complete: bool


class Tool(BaseModel):
    """A configured MCP tool belonging to the user."""

    id: int
    public_id: Optional[str] = None
    mcp_tool: str
    alias: str = "default"
    user_config: Dict[str, Any] = Field(default_factory=dict)
    is_configured: bool = False
    is_active: bool = True
    unsafe_methods: List[str] = Field(default_factory=list)
    required_configuration_steps: List[ConfigurationStep] = Field(default_factory=list)
    finished_configuration_steps: List[Dict[str, Any]] = Field(default_factory=list)
    next_configuration_step: Optional[Dict[str, Any]] = None
    redirect_url: str = ""
    response: str = ""
    created_at: datetime
    updated_at: datetime

    @property
    def name(self) -> str:
        return self.mcp_tool


class McpResourceSetMemberInput(BaseModel):
    """One exact resource in one logical slot for an atomic membership update."""

    model_config = ConfigDict(extra="forbid")

    resource_type: McpResourceType
    resource_id: str
    slot: str = Field(
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
    )
    allowed_actions: List[str] = Field(default_factory=list)
    position: Optional[int] = Field(default=None, ge=0)


class McpResourceSetMember(BaseModel):
    """Secret-free projection of one exact MCP resource-set member."""

    model_config = ConfigDict(extra="ignore")

    public_id: str
    resource_type: McpResourceType
    resource_id: str
    toolkit_slug: str
    alias: str
    display_name: str
    slot: str
    allowed_actions: List[str] = Field(default_factory=list)
    position: int
    created_at: datetime
    updated_at: datetime


class McpResourceSetSummary(BaseModel):
    """Bounded collection projection without nested membership payloads."""

    model_config = ConfigDict(extra="ignore")

    public_id: str
    name: str
    description: str = ""
    status: McpResourceSetStatus = McpResourceSetStatus.ACTIVE
    management_mode: McpResourceSetManagementMode
    authority_type: McpResourceSetAuthorityType
    principal_id: Optional[str] = None
    revision: int = Field(ge=1, strict=True)
    member_count: int = Field(ge=0, strict=True)
    created_at: datetime
    updated_at: datetime

    @property
    def id(self) -> str:
        return self.public_id


class McpResourceSet(McpResourceSetSummary):
    """Full resource-set detail with all bounded members included."""

    members: List[McpResourceSetMember]


class AgentGroup(BaseModel):
    """Flat owner-scoped group with atomic agent and resource-set assignments."""

    model_config = ConfigDict(extra="ignore")

    public_id: str
    name: str
    description: str = ""
    is_active: bool = True
    agent_ids: List[str] = Field(default_factory=list)
    resource_set_ids: List[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime

    @property
    def id(self) -> str:
        return self.public_id


class AvailableTool(BaseModel):
    """An MCP tool from the catalog that can be added to a user's account."""

    name: str
    type: str
    title: str = ""
    description: str = ""
    detail: str = ""
    href: str = ""
    categories: List[str] = Field(default_factory=list)
    instruction: Optional[str] = None
    custom_class: Optional[str] = None
    github_link: Optional[str] = None
    configuration_steps: List[Dict[str, Any]] = Field(default_factory=list)


class PinnedSkill(BaseModel):
    """A skill a version runs with, at the skill version its code blocks run."""

    model_config = ConfigDict(extra="allow")

    id: int
    slug: str = ""
    version: Optional[int] = None


class PinnedTool(BaseModel):
    """A connection (:class:`Tool`) a version runs with."""

    model_config = ConfigDict(extra="allow")

    id: int
    #: The toolkit and the alias of the connection; None in the oldest versions,
    #: which recorded only its id.
    toolkit: Optional[str] = None
    alias: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _from_bare_id(cls, value: Any) -> Any:
        return {"id": value} if isinstance(value, int) else value


class VersionPins(BaseModel):
    """What a frozen version runs with besides its instruction, recorded when the
    version is made. Its runs read these, never the agent's later settings."""

    model_config = ConfigDict(extra="allow")

    #: The model its runs use; None is the platform's default model.
    llm_model: Optional[str] = None
    effort: str = ""
    #: The web search engine; None is auto, ``"off"`` leaves web search out.
    web_search: Optional[str] = None
    mcp_access_mode: McpAccessMode = McpAccessMode.LEGACY
    #: The attached connections.
    tools: List[PinnedTool] = Field(default_factory=list)
    #: Ids of the attached custom MCP servers.
    custom_mcp_servers: List[int] = Field(default_factory=list)
    #: Public ids of the MCP resource sets granted to the agent directly.
    mcp_resource_sets: List[str] = Field(default_factory=list)
    skills: List[PinnedSkill] = Field(default_factory=list)


class Compilation(BaseModel):
    """A compiled/frozen script or instruction derived from an agent execution."""

    id: ResourceID
    execution: ResourceID
    status: CompilationStatus = CompilationStatus.PENDING
    # The engine this version was frozen on and keeps.
    engine: str = "flymy/agent@1"
    #: What this version runs with: model, effort, web search, tools, MCP servers,
    #: resource sets and skills. None for a version made before pins were recorded
    #: (and on older servers): it runs on its agent's current settings.
    pins: Optional[VersionPins] = None
    script_code: str = ""
    instruction_md: str = ""
    cron_schedule: str = ""
    timezone: str = "UTC"
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    created_at: datetime
    updated_at: datetime
    #: True for the agent's live version: what runs when no version is named.
    is_live: bool = False
    name: str = ""
    note: str = ""
    #: The version this one was edited from (None for a freeze).
    source_compilation: Optional[int] = None
    user_agent_task: Optional[str] = None
    #: Only on set_live (and save_instruction with make_live): each deployment of
    #: the agent and what happened to it - switched, staged or unchanged.
    deployments: Optional[List[Dict[str, Any]]] = None

    @property
    def is_ready(self) -> bool:
        """Match the backend's runnable compilation and instruction states."""
        if self.status in (
            CompilationStatus.COMPILED,
            CompilationStatus.COMPLETED,
        ):
            return True
        return bool(self.instruction_md) and self.status in (
            CompilationStatus.RUNNING,
            CompilationStatus.FAILED,
        )


class AgentVersion(BaseModel):
    """Immutable frozen runtime version of an agent."""

    public_id: str
    agent_task: str
    source_compilation: Optional[int] = None
    version_number: int
    instruction_md: str = ""
    runtime_manifest: Dict[str, Any] = Field(default_factory=dict)
    input_schema: Optional[Dict[str, Any]] = None
    output_schema: Optional[Dict[str, Any]] = None
    llm_model: str = ""
    effort: str = ""
    created_at: datetime

    @property
    def id(self) -> str:
        return self.public_id


class AgentAccessRequirement(BaseModel):
    """One logical MCP access slot declared by an immutable version."""

    public_id: str
    agent_version: str
    slot: str
    toolkit_slug: str
    adapter_provider: Optional[str] = None
    connection_required: bool = True
    hosted_setup_supported: bool = False
    cardinality: str
    exact_actions: List[str] = Field(default_factory=list)
    inferred_actions: List[str] = Field(default_factory=list)
    risk_class: str = "read"
    policy: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime


class AgentDeployment(BaseModel):
    """Stable endpoint that publishes one immutable agent version."""

    public_id: str
    agent_task: str
    active_version: Optional[str] = None
    candidate_version: Optional[str] = None
    name: str
    status: str
    publish_mode: str
    created_at: datetime
    updated_at: datetime

    @property
    def id(self) -> str:
        return self.public_id


class ExternalPrincipal(BaseModel):
    """Typed, secret-free identity for one product customer and deployment."""

    model_config = ConfigDict(extra="ignore")

    public_id: str
    deployment: str
    external_user_id: str
    display_name: str = ""
    metadata: Dict[str, Any] = Field(default_factory=dict)
    status: ExternalPrincipalStatus = ExternalPrincipalStatus.ACTIVE
    created_at: datetime
    updated_at: datetime

    @property
    def id(self) -> str:
        return self.public_id


class IntegrationConnection(BaseModel):
    """Secret-free projection of one exact external connector account."""

    model_config = ConfigDict(extra="ignore")

    public_id: str
    principal: str
    toolkit_slug: str
    alias: str = ""
    status: IntegrationConnectionStatus = IntegrationConnectionStatus.PENDING
    provider: str = ""
    provider_connection_id: str = ""
    provider_account_id: str = ""
    granted_scopes: List[str] = Field(default_factory=list)
    legacy_user_mcp_tool: Optional[int] = None
    credentials_configured: bool = False
    credential_revision: int = Field(default=1, ge=1, strict=True)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    last_error: str = ""
    expires_at: Optional[datetime] = None
    revoked_at: Optional[datetime] = None
    created_at: datetime
    updated_at: datetime

    @property
    def id(self) -> str:
        return self.public_id


class ConnectionBinding(BaseModel):
    """Exact logical slot to connection UUID assignment for one principal."""

    model_config = ConfigDict(extra="ignore")

    public_id: str
    principal: str
    slot: str
    connections: List[str] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime

    @property
    def id(self) -> str:
        return self.public_id


class AgentDeploymentAccess(BaseModel):
    """Publish manifest plus optional exact-customer connection metadata."""

    deployment: AgentDeployment
    active_version: Optional[AgentVersion] = None
    candidate_version: Optional[AgentVersion] = None
    requirements: List[AgentAccessRequirement] = Field(default_factory=list)
    principals: List[ExternalPrincipal] = Field(default_factory=list)
    connections: List[IntegrationConnection] = Field(default_factory=list)
    bindings: List[ConnectionBinding] = Field(default_factory=list)

    def principal_for_external_user(
        self,
        external_user_id: str,
    ) -> ExternalPrincipal:
        """Return one exact principal or fail closed on missing/ambiguous data."""
        if not isinstance(external_user_id, str) or not external_user_id.strip():
            raise ValueError("external_user_id must be a non-blank string.")
        matches = [
            principal
            for principal in self.principals
            if principal.external_user_id == external_user_id
        ]
        if len(matches) != 1:
            raise ValueError(
                "Expected exactly one external principal for external_user_id "
                f"{external_user_id!r}; found {len(matches)}."
            )
        return matches[0]

    def ready_connection_ids_for_slot(
        self,
        *,
        principal_id: str,
        slot: str,
    ) -> List[str]:
        """Return exact active connection UUIDs or fail closed until ready."""
        if not isinstance(principal_id, str) or not principal_id.strip():
            raise ValueError("principal_id must be a non-blank string.")
        if not isinstance(slot, str) or not slot.strip():
            raise ValueError("slot must be a non-blank string.")
        bindings = [
            binding
            for binding in self.bindings
            if binding.principal == principal_id and binding.slot == slot
        ]
        if len(bindings) != 1:
            raise ValueError(
                "Expected exactly one connection binding for principal_id "
                f"{principal_id!r} and slot {slot!r}; found {len(bindings)}."
            )
        connection_ids = bindings[0].connections
        if not connection_ids:
            raise ValueError(f"Connection slot {slot!r} is not ready.")
        connections_by_id = {
            connection.id: connection for connection in self.connections
        }
        if len(connections_by_id) != len(self.connections):
            raise ValueError("Deployment access contains duplicate connection UUIDs.")
        for connection_id in connection_ids:
            connection = connections_by_id.get(connection_id)
            if connection is None or connection.principal != principal_id:
                raise ValueError(
                    f"Connection slot {slot!r} contains an invalid connection UUID."
                )
            if (
                connection.status is not IntegrationConnectionStatus.ACTIVE
                or not connection.credentials_configured
            ):
                raise ValueError(f"Connection slot {slot!r} is not ready.")
        return list(connection_ids)


class AgentConnectionSession(BaseModel):
    """Short-lived hosted authorization link for one customer access slot."""

    redirect_url: str
    expires_at: datetime
    provider: str


class AgentDeploymentPreflight(BaseModel):
    """Authoritative server-side validation for a staged deployment release."""

    ready: bool


# ── Schema suggestion ───────────────────────────────────────────────────────


class SchemaSuggestion(BaseModel):
    """Result of a ``suggest_schema`` call.

    ``input_description`` / ``output_description`` are only populated when
    the request asked the server to draft them.
    """

    reasoning: str = ""
    input_schema: Dict[str, Any]
    output_schema: Dict[str, Any]
    input_description: Optional[str] = None
    output_description: Optional[str] = None


# Waiting and no-result codes of the native wire contract. An operation with no
# capacity keeps its place in the queue: it is the model starting, not a failure.
_WAITING_MODELS = {
    "h3": ("MiniMax-H3", "about 15 minutes"),
    "ds": ("DeepSeek", "up to 50 minutes"),
}
_CAPACITY_CODE = re.compile(r"(h3|ds)_(capacity_not_ready|model_busy)\Z")
_MODEL_HTTP_CODE = re.compile(r"model_http_([0-9]{3})\Z")
_KEEP_READING = (
    "Keep calling get() or wait() with this same operation_id; never call create()"
    " for it again."
)


def _operation_reason(status: str, code: Optional[str]) -> Optional[str]:
    capacity = _CAPACITY_CODE.match(code or "")
    if capacity is not None and status == "queued":
        name, cold_start = _WAITING_MODELS[capacity.group(1)]
        state = (
            f"{name} is busy with another job and this operation keeps its place. If"
            f" the model has to start again, a cold start takes {cold_start}."
            if capacity.group(2) == "model_busy"
            else (
                f"{name} is starting: no capacity is ready yet. A cold start takes"
                f" {cold_start}."
            )
        )
        return (
            f"{state} This is waiting, not a failure: nothing has been sent and"
            f" nothing is charged yet. {_KEEP_READING}"
        )
    if status == "rejected" and (capacity is not None or code == "proxy_deadline"):
        ran_out = (
            "The model did not start in time: the wait ran out"
            if capacity is None
            else f"The wait for {_WAITING_MODELS[capacity.group(1)][0]} ran out"
        )
        return (
            f"{ran_out} before capacity was ready. Nothing was sent and nothing was"
            " charged. The operation is finished; a new attempt needs a new create()"
            " with a new idempotency key."
        )
    if status == "failed" and code == "model_lease_deleted":
        return (
            "The model's capacity was lost during this job. There is no result and no"
            " charge."
        )
    model_http = _MODEL_HTTP_CODE.match(code or "") if status == "failed" else None
    if model_http is not None:
        return (
            f"The model answered HTTP {model_http.group(1)}. There is no result and"
            " no charge."
        )
    if status == "unknown":
        return "Outcome unknown; no automatic resubmission or cancellation."
    if status in {"queued", "claimed", "running", "file_pending"}:
        return f"Not finished yet. {_KEEP_READING}"
    return None


class _ModelProxyMetadata(BaseModel):
    # Unknown envelope metadata is not authority. Native artifact/output JSON is
    # retained separately, without coercing integers, tool calls or usage.
    model_config = ConfigDict(strict=True, frozen=True, hide_input_in_errors=True)


class ModelProxySummary(_ModelProxyMetadata):
    contract_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    route_key: str = Field(min_length=1, max_length=200)
    model_version: str = Field(min_length=1, max_length=200)
    operation: str = Field(min_length=1, max_length=48)
    profile: str = Field(min_length=1, max_length=200)


class ModelProxyCatalogPage(_ModelProxyMetadata):
    """One page of the current catalog, not a model availability guarantee."""

    release: Optional[str]
    items: List[ModelProxySummary]
    next_cursor: Optional[str] = Field(max_length=2048)


class ModelProxyContract(_ModelProxyMetadata):
    contract_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    artifact: Dict[str, Any] = Field(repr=False)
    execution_constraints: Dict[str, Any] = Field(repr=False)


class ModelProxyOperation(_ModelProxyMetadata):
    """Durable identity plus unprojected native JSON; UNKNOWN is not success."""

    operation_id: str
    prediction_id: str
    status: str
    stage: str
    contract_revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    cancel_requested: bool
    output: Any = Field(default=None, repr=False)
    error: Optional[Dict[str, Any]] = Field(default=None, repr=False)

    @property
    def error_code(self) -> Optional[str]:
        """The backend's fixed code for this state, such as h3_capacity_not_ready."""
        code = (self.error or {}).get("code")
        return code if isinstance(code, str) else None

    @property
    def waiting_for_capacity(self) -> bool:
        """The model is starting or busy. Keep reading it; never submit it again."""
        return (
            self.status == "queued"
            and _CAPACITY_CODE.match(self.error_code or "") is not None
        )

    @property
    def reason(self) -> Optional[str]:
        """This state in plain words, or None when there is nothing to explain."""
        return _operation_reason(self.status, self.error_code)


class ModelProxyCreated(_ModelProxyMetadata):
    operation: ModelProxyOperation
    created: bool


class ModelProxyFile(_ModelProxyMetadata):
    """A stored file. ``artifact`` is its exact reference, for a model that takes
    references such as MiniMax-H3: pass it unchanged. It is None when no reference
    can be built, and then a model cannot use the file."""

    id: str
    name: str
    version: int
    created: bool
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    artifact: Optional[Dict[str, Any]] = None

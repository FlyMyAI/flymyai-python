import httpx

from flymyai.core.client import FlyMyAI, AsyncFlyMyAI, FlyMyAIM1, AsyncFlymyAIM1
from flymyai.core.exceptions import (
    FlyMyAIPredictException,
    FlyMyAIExceptionGroup,
    FlyMyAIStreamError,
    FlyMyAIStreamInterrupted,
)
from flymyai.agents import (
    AgentGroup,
    AgentClient,
    AsyncAgentClient,
    CompilationSummary,
    CompilationSummaryPage,
    ConnectionBinding,
    ExternalPrincipal,
    ExternalPrincipalStatus,
    FlyMyAIAgentError,
    IntegrationConnection,
    IntegrationConnectionStatus,
    McpAccessMode,
    McpResourceSet,
    McpResourceSetAuthorityType,
    McpResourceSetManagementMode,
    McpResourceSetMember,
    McpResourceSetMemberInput,
    McpResourceSetStatus,
    McpResourceSetSummary,
    McpResourceSetStaleRevisionError,
    McpResourceType,
    ArtifactStaleBaseVersionError,
    FeedbackRateLimitedError,
    InsufficientBalanceError,
    InvalidWebhookError,
    WebhookLimitError,
    WebhookSignatureError,
    verify_webhook,
    InvalidAmountError,
    RateLimitedError,
    RuntimeConnections,
    SchemaSuggestion,
    SuggestSchemaError,
    VariablesValidationError,
)

__all__ = [
    # Prediction clients
    "run",
    "httpx",
    "async_run",
    "FlyMyAI",
    "AsyncFlyMyAI",
    "FlyMyAIExceptionGroup",
    "FlyMyAIPredictException",
    "FlyMyAIStreamError",
    "FlyMyAIStreamInterrupted",
    # Agent clients
    "AgentClient",
    "AsyncAgentClient",
    "CompilationSummary",
    "CompilationSummaryPage",
    "ConnectionBinding",
    "ExternalPrincipal",
    "ExternalPrincipalStatus",
    "FlyMyAIAgentError",
    "IntegrationConnection",
    "IntegrationConnectionStatus",
    "McpAccessMode",
    "McpResourceSetManagementMode",
    "McpResourceSetAuthorityType",
    "McpResourceSetStaleRevisionError",
    "ArtifactStaleBaseVersionError",
    "FeedbackRateLimitedError",
    "InvalidWebhookError",
    "WebhookLimitError",
    "WebhookSignatureError",
    "verify_webhook",
    "InsufficientBalanceError",
    "InvalidAmountError",
    "RateLimitedError",
    "VariablesValidationError",
    "SuggestSchemaError",
    "SchemaSuggestion",
    "AgentGroup",
    "McpResourceSet",
    "McpResourceSetMember",
    "McpResourceSetMemberInput",
    "McpResourceSetStatus",
    "McpResourceSetSummary",
    "McpResourceType",
    "RuntimeConnections",
]


client = FlyMyAI
async_client = AsyncFlyMyAI
run = client.run_predict
async_run = async_client.arun_predict

m1_client = FlyMyAIM1
async_m1_client = AsyncFlymyAIM1

"""Semantic conventions for TraceMind spans.

Every analysis in TraceMind (cost, root cause, drift, evals) reads attributes
through these constants instead of hard-coded strings. Instrumentations are
free to add their own attributes; only the keys below are load-bearing.

The naming follows the OpenTelemetry GenAI semantic conventions where they
exist (``gen_ai.*``) and adds a ``tracemind.*`` namespace for the analysis
features OTel does not model.
"""

from __future__ import annotations

# --- Resource / routing -----------------------------------------------------
SERVICE_NAME = "service.name"
DEPLOYMENT_ENV = "deployment.environment"
SERVICE_VERSION = "service.version"

# --- GenAI request ----------------------------------------------------------
LLM_PROVIDER = "gen_ai.system"
# OTel spells the provider "gen_ai.system"; both names are exported so
# instrumentation written against either vocabulary keeps working.
LLM_SYSTEM = LLM_PROVIDER
LLM_MODEL = "gen_ai.request.model"
LLM_RESPONSE_MODEL = "gen_ai.response.model"
LLM_TEMPERATURE = "gen_ai.request.temperature"
LLM_TOP_P = "gen_ai.request.top_p"
LLM_MAX_TOKENS = "gen_ai.request.max_tokens"
LLM_STREAM = "gen_ai.request.stream"
LLM_FINISH_REASON = "gen_ai.response.finish_reason"

# --- GenAI usage ------------------------------------------------------------
LLM_INPUT_TOKENS = "gen_ai.usage.input_tokens"
LLM_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
LLM_CACHED_INPUT_TOKENS = "gen_ai.usage.cached_input_tokens"
LLM_REASONING_TOKENS = "gen_ai.usage.reasoning_tokens"

# --- Payloads (redacted / truncated before export) --------------------------
LLM_PROMPT = "gen_ai.prompt"
LLM_COMPLETION = "gen_ai.completion"
LLM_SYSTEM_PROMPT = "gen_ai.system_instructions"
TOOL_NAME = "gen_ai.tool.name"
TOOL_INPUT = "gen_ai.tool.input"
TOOL_OUTPUT = "gen_ai.tool.output"

# --- Retrieval --------------------------------------------------------------
RETRIEVAL_QUERY = "retrieval.query"
RETRIEVAL_TOP_K = "retrieval.top_k"
RETRIEVAL_DOC_COUNT = "retrieval.document_count"
RETRIEVAL_MAX_SCORE = "retrieval.max_score"
RETRIEVAL_MEAN_SCORE = "retrieval.mean_score"
RETRIEVAL_INDEX = "retrieval.index"

# --- TraceMind analysis namespace ------------------------------------------
PROMPT_ID = "tracemind.prompt.id"
PROMPT_VERSION = "tracemind.prompt.version"
PROMPT_HASH = "tracemind.prompt.hash"
AGENT_STEP = "tracemind.agent.step"
AGENT_MAX_STEPS = "tracemind.agent.max_steps"
RETRY_COUNT = "tracemind.retry.count"
COST_USD = "tracemind.cost.usd"
COST_SOURCE = "tracemind.cost.source"
ERROR_TYPE = "tracemind.error.type"
ERROR_CLASS = "tracemind.error.class"
CACHE_HIT = "tracemind.cache.hit"
GUARDRAIL_NAME = "tracemind.guardrail.name"
GUARDRAIL_BLOCKED = "tracemind.guardrail.blocked"
REPLAY_OF = "tracemind.replay.of"
RUN_ID = "tracemind.run.id"
CASE_ID = "tracemind.case.id"
REDACTED_FIELDS = "tracemind.redacted.fields"
TRUNCATED_FIELDS = "tracemind.truncated.fields"

#: Attributes the root-cause engine treats as candidate explanatory dimensions.
#: Low-cardinality, operator-actionable, and stable across releases.
CANDIDATE_DIMENSIONS: tuple[str, ...] = (
    LLM_PROVIDER,
    LLM_MODEL,
    LLM_RESPONSE_MODEL,
    LLM_FINISH_REASON,
    LLM_STREAM,
    PROMPT_ID,
    PROMPT_VERSION,
    RETRIEVAL_INDEX,
    RETRIEVAL_TOP_K,
    GUARDRAIL_NAME,
    CACHE_HIT,
    ERROR_TYPE,
    ERROR_CLASS,
    TOOL_NAME,
    SERVICE_NAME,
    DEPLOYMENT_ENV,
    SERVICE_VERSION,
)

#: Numeric attributes that are automatically bucketed into ordinal dimensions.
NUMERIC_DIMENSIONS: tuple[str, ...] = (
    LLM_TEMPERATURE,
    LLM_INPUT_TOKENS,
    LLM_OUTPUT_TOKENS,
    RETRIEVAL_DOC_COUNT,
    RETRIEVAL_MAX_SCORE,
    AGENT_STEP,
    RETRY_COUNT,
)

#: Attribute keys whose values are free-form user or model text. These are
#: redacted by policy and never used as root-cause dimensions.
PAYLOAD_KEYS: frozenset[str] = frozenset(
    {
        LLM_PROMPT,
        LLM_COMPLETION,
        LLM_SYSTEM_PROMPT,
        TOOL_INPUT,
        TOOL_OUTPUT,
        RETRIEVAL_QUERY,
    }
)

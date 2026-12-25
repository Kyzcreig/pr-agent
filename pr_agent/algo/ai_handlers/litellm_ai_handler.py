import asyncio
import contextlib
import json
import os
from typing import Any, cast

import litellm
import openai
import requests
from litellm import acompletion
from tenacity import retry, retry_if_exception

from pr_agent.algo import (CLAUDE_EXTENDED_THINKING_MODELS,
                           NO_SUPPORT_TEMPERATURE_MODELS,
                           STREAMING_REQUIRED_MODELS,
                           SUPPORT_REASONING_EFFORT_MODELS,
                           USER_MESSAGE_ONLY_MODELS)
from pr_agent.algo.ai_handlers.base_ai_handler import BaseAiHandler
from pr_agent.algo.ai_handlers.litellm_helpers import (
    MockResponse, _get_azure_ad_token, _handle_streaming_response,
    _process_litellm_extra_body)
from pr_agent.algo.ai_handlers.stream_timing import (stream_completion,
                                                     stream_settings)
from pr_agent.algo.utils import ReasoningEffort, get_version
from pr_agent.config_loader import get_settings
from pr_agent.log import get_logger

MODEL_RETRIES = 2
DUMMY_LITELLM_API_KEY = "dummy_key"  # placeholder set when no OpenAI key is configured
# Moonshot kimi-k3 reasoning_effort values (no "medium"); an absent field means max.
KIMI_REASONING_EFFORTS = frozenset({"low", "high", "max"})
# litellm providers whose request body is OpenAI chat-completions (no Anthropic-only fields).
_CHAT_WIRE_PROVIDERS = frozenset({"openai", "custom_openai"})


def _as_bool(value, default: bool) -> bool:
    """Parse a config value that may arrive as a bool (toml) or a string (env override)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "on")
    return default


def _configured_client_retries():
    """config.num_retries as a non-negative int, or None (unset/invalid = client defaults).

    Invalid values are logged and ignored rather than raised: this is read on the request
    path, and a config typo should not fail the run - nor be wrapped and retried as an API
    error by the caller's exception handling.
    """
    value = get_settings().config.get("num_retries", None)
    if value is None:
        return None
    try:
        parsed = int(str(value).strip())
    except ValueError:
        get_logger().warning(f"Ignoring invalid config.num_retries: {value!r}")
        return None
    if parsed < 0:
        get_logger().warning(f"Ignoring negative config.num_retries: {parsed}")
        return None
    return parsed


def _configured_same_model_attempts() -> int:
    """config.same_model_attempts as a positive int; unset/invalid keeps MODEL_RETRIES (fork-only knob).

    Total chat_completion attempts on the SAME model, i.e. the handler's own tenacity layer.
    Set to 1 when an outer layer owns retries, so one handler call is exactly one provider call.
    """
    value = get_settings().config.get("same_model_attempts", None)
    if value is None:
        return MODEL_RETRIES
    try:
        parsed = int(str(value).strip())
    except ValueError:
        get_logger().warning(f"Ignoring invalid config.same_model_attempts: {value!r}")
        return MODEL_RETRIES
    if parsed < 1:
        get_logger().warning(f"Ignoring non-positive config.same_model_attempts: {parsed}")
        return MODEL_RETRIES
    return parsed


def _stop_same_model_retries(retry_state) -> bool:
    """tenacity stop predicate: read config.same_model_attempts at call time, not import time."""
    return retry_state.attempt_number >= _configured_same_model_attempts()


# Bound at import, as the previous retry_if_exception_type decorator bound them.
_API_ERROR, _RATE_LIMIT_ERROR, _TIMEOUT_ERROR = openai.APIError, openai.RateLimitError, openai.APITimeoutError


def _should_retry_same_model(exc: BaseException) -> bool:
    """Whether chat_completion retries the SAME model, before falling back to fallback_models.

    With config.retry_same_model_on_timeout set to false, a timed-out call is handed to the
    fallback-models loop instead of being replayed on the model that just missed the deadline.
    """
    if isinstance(exc, _RATE_LIMIT_ERROR):
        return False
    if isinstance(exc, _TIMEOUT_ERROR):
        return _as_bool(get_settings().config.get("retry_same_model_on_timeout", True), default=True)
    return isinstance(exc, _API_ERROR)


class LiteLLMAIHandler(BaseAiHandler):
    """
    This class handles interactions with the OpenAI API for chat completions.
    It initializes the API key and other settings from a configuration file,
    and provides a method for performing chat completions using the OpenAI ChatCompletion API.
    """

    def __init__(self):
        """
        Initializes the OpenAI API key and other settings from a configuration file.
        Raises a ValueError if the OpenAI key is missing.
        """
        self.azure = False
        self.api_base = None
        self.repetition_penalty = None
        self._aws_imds_mode = False
        self._aws_static_creds = None
        self._aws_imds_fell_back = False
        self._aws_boto3_creds = None  # original boto3 credentials object for IMDS refresh
        self._aws_bedrock_lock = asyncio.Lock()
        self.last_usage = {}

        if get_settings().get("LITELLM.DISABLE_AIOHTTP", False):
            litellm.disable_aiohttp_transport = True
        if get_settings().get("OPENAI.KEY", None):
            openai.api_key = get_settings().openai.key
            litellm.openai_key = get_settings().openai.key
        elif 'OPENAI_API_KEY' not in os.environ:
            litellm.api_key = DUMMY_LITELLM_API_KEY
        if os.environ.get("AWS_USE_IMDS", "").strip().lower() in ("1", "true", "yes"):
            import boto3
            import botocore.exceptions
            session = boto3.Session()
            try:
                creds = session.get_credentials()
                if creds:
                    self._aws_boto3_creds = creds  # store for refresh; avoids env-var re-read
                    self._write_frozen_aws_creds_to_env(creds.get_frozen_credentials())
                    self._aws_imds_mode = True
                    get_logger().info("Using ambient AWS credentials from IMDS/task-role/IRSA")
                else:
                    get_logger().warning(
                        "AWS_USE_IMDS is set but boto3 found no credentials; "
                        "falling through to static keys"
                    )
            except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError):
                # ClientError is intentionally not a BotoCoreError subclass in botocore's
                # design; it is raised by STS-backed providers (AssumeRole, IRSA web-identity).
                get_logger().exception(
                    "AWS_USE_IMDS: failed to resolve credentials via boto3; "
                    "falling through to static keys"
                )
            if not os.environ.get("AWS_REGION_NAME"):
                if get_settings().get("aws.AWS_REGION_NAME"):
                    os.environ["AWS_REGION_NAME"] = get_settings().aws.AWS_REGION_NAME
                else:
                    try:
                        region = session.region_name
                        if region:
                            os.environ["AWS_REGION_NAME"] = region
                            get_logger().info(f"AWS region resolved from environment: {region}")
                        else:
                            get_logger().warning(
                                "AWS_USE_IMDS: could not determine AWS region; "
                                "set AWS_REGION_NAME explicitly"
                            )
                    except Exception as e:
                        get_logger().warning(f"AWS_USE_IMDS: failed to resolve region via boto3: {e}")
            if get_settings().get("aws.AWS_ACCESS_KEY_ID"):
                if get_settings().aws.AWS_SECRET_ACCESS_KEY and get_settings().aws.AWS_REGION_NAME:
                    static_creds = {
                        "AWS_ACCESS_KEY_ID": get_settings().aws.AWS_ACCESS_KEY_ID,
                        "AWS_SECRET_ACCESS_KEY": get_settings().aws.AWS_SECRET_ACCESS_KEY,
                        "AWS_REGION_NAME": get_settings().aws.AWS_REGION_NAME,
                    }
                    static_token = get_settings().get("aws.AWS_SESSION_TOKEN", None)
                    if static_token:
                        static_creds["AWS_SESSION_TOKEN"] = static_token
                    if self._aws_imds_mode:
                        # IMDS succeeded; stash static keys for runtime fallback only
                        self._aws_static_creds = static_creds
                    else:
                        # IMDS failed; activate static credentials immediately and stash
                        # them so the runtime fallback path is also available if needed.
                        self._aws_static_creds = static_creds
                        os.environ["AWS_ACCESS_KEY_ID"] = static_creds["AWS_ACCESS_KEY_ID"]
                        os.environ["AWS_SECRET_ACCESS_KEY"] = static_creds["AWS_SECRET_ACCESS_KEY"]
                        os.environ["AWS_REGION_NAME"] = static_creds["AWS_REGION_NAME"]
                        if static_token:
                            os.environ["AWS_SESSION_TOKEN"] = static_token
                        elif "AWS_SESSION_TOKEN" in os.environ:
                            del os.environ["AWS_SESSION_TOKEN"]
                        get_logger().info(
                            "AWS_USE_IMDS: IMDS resolution failed; using static credentials"
                        )
        elif get_settings().get("aws.AWS_ACCESS_KEY_ID"):
            assert get_settings().aws.AWS_SECRET_ACCESS_KEY and get_settings().aws.AWS_REGION_NAME, "AWS credentials are incomplete"
            os.environ["AWS_ACCESS_KEY_ID"] = get_settings().aws.AWS_ACCESS_KEY_ID
            os.environ["AWS_SECRET_ACCESS_KEY"] = get_settings().aws.AWS_SECRET_ACCESS_KEY
            os.environ["AWS_REGION_NAME"] = get_settings().aws.AWS_REGION_NAME
            static_token = get_settings().get("aws.AWS_SESSION_TOKEN", None)
            if static_token:
                os.environ["AWS_SESSION_TOKEN"] = static_token
            elif "AWS_SESSION_TOKEN" in os.environ:
                del os.environ["AWS_SESSION_TOKEN"]
        if get_settings().get("LITELLM.DROP_PARAMS", None):
            litellm.drop_params = get_settings().litellm.drop_params
        if get_settings().get("LITELLM.SUCCESS_CALLBACK", None):
            litellm.success_callback = get_settings().litellm.success_callback
        if get_settings().get("LITELLM.FAILURE_CALLBACK", None):
            litellm.failure_callback = get_settings().litellm.failure_callback
        if get_settings().get("LITELLM.SERVICE_CALLBACK", None):
            litellm.service_callback = get_settings().litellm.service_callback
        if get_settings().get("OPENAI.ORG", None):
            litellm.organization = get_settings().openai.org
        if get_settings().get("OPENAI.API_TYPE", None):
            if get_settings().openai.api_type == "azure":
                self.azure = True
                litellm.azure_key = get_settings().openai.key
        if get_settings().get("OPENAI.API_VERSION", None):
            litellm.api_version = get_settings().openai.api_version
        if get_settings().get("OPENAI.API_BASE", None):
            litellm.api_base = get_settings().openai.api_base
            self.api_base = get_settings().openai.api_base
        if get_settings().get("ANTHROPIC.KEY", None):
            litellm.anthropic_key = get_settings().anthropic.key
        if get_settings().get("COHERE.KEY", None):
            litellm.cohere_key = get_settings().cohere.key
        if get_settings().get("GROQ.KEY", None):
            litellm.api_key = get_settings().groq.key
        if get_settings().get("SAMBANOVA.KEY", None):
            litellm.api_key = get_settings().sambanova.key
        if get_settings().get("REPLICATE.KEY", None):
            litellm.replicate_key = get_settings().replicate.key
        if get_settings().get("XAI.KEY", None):
            litellm.api_key = get_settings().xai.key
        if get_settings().get("HUGGINGFACE.KEY", None):
            litellm.huggingface_key = get_settings().huggingface.key
        if get_settings().get("HUGGINGFACE.API_BASE", None) and 'huggingface' in get_settings().config.model:
            litellm.api_base = get_settings().huggingface.api_base
            self.api_base = get_settings().huggingface.api_base
        if get_settings().get("OLLAMA.API_BASE", None):
            litellm.api_base = get_settings().ollama.api_base
            self.api_base = get_settings().ollama.api_base
        if get_settings().get("OLLAMA.API_KEY", None):
            litellm.api_key = get_settings().ollama.api_key
        if get_settings().get("HUGGINGFACE.REPETITION_PENALTY", None):
            self.repetition_penalty = float(get_settings().huggingface.repetition_penalty)
        if get_settings().get("VERTEXAI.VERTEX_PROJECT", None):
            litellm.vertex_project = get_settings().vertexai.vertex_project
            litellm.vertex_location = get_settings().get(
                "VERTEXAI.VERTEX_LOCATION", None
            )
        # Google AI Studio
        # SEE https://docs.litellm.ai/docs/providers/gemini
        if get_settings().get("GOOGLE_AI_STUDIO.GEMINI_API_KEY", None):
          os.environ["GEMINI_API_KEY"] = get_settings().google_ai_studio.gemini_api_key

        # Support deepseek models
        if get_settings().get("DEEPSEEK.KEY", None):
            os.environ['DEEPSEEK_API_KEY'] = get_settings().get("DEEPSEEK.KEY")

        # Support deepinfra models
        if get_settings().get("DEEPINFRA.KEY", None):
            os.environ['DEEPINFRA_API_KEY'] = get_settings().get("DEEPINFRA.KEY")

        # Support mistral models
        if get_settings().get("MISTRAL.KEY", None):
            os.environ["MISTRAL_API_KEY"] = get_settings().get("MISTRAL.KEY")

        # Support codestral models
        if get_settings().get("CODESTRAL.KEY", None):
            os.environ["CODESTRAL_API_KEY"] = get_settings().get("CODESTRAL.KEY")

        # Support Databricks-hosted models (e.g. Azure Databricks serving endpoints).
        # Uses PAT/key authentication via LiteLLM's env vars.
        # SEE https://docs.litellm.ai/docs/providers/databricks
        if get_settings().get("DATABRICKS.API_KEY", None):
            os.environ["DATABRICKS_API_KEY"] = get_settings().get("DATABRICKS.API_KEY")
        if get_settings().get("DATABRICKS.API_BASE", None):
            os.environ["DATABRICKS_API_BASE"] = get_settings().get("DATABRICKS.API_BASE")

        # Check for Azure AD configuration
        if get_settings().get("AZURE_AD.CLIENT_ID", None):
            self.azure = True
            # Generate access token using Azure AD credentials from settings
            access_token = _get_azure_ad_token()
            litellm.api_key = access_token
            openai.api_key = access_token

            # Set API base from settings
            self.api_base = get_settings().azure_ad.api_base
            litellm.api_base = self.api_base
            openai.api_base = self.api_base

        # Support for Openrouter models
        if get_settings().get("OPENROUTER.KEY", None):
            openrouter_api_key = get_settings().get("OPENROUTER.KEY", None)
            os.environ["OPENROUTER_API_KEY"] = openrouter_api_key
            litellm.api_key = openrouter_api_key
            openai.api_key = openrouter_api_key

            openrouter_api_base = get_settings().get("OPENROUTER.API_BASE", "https://openrouter.ai/api/v1")
            os.environ["OPENROUTER_API_BASE"] = openrouter_api_base
            self.api_base = openrouter_api_base
            litellm.api_base = openrouter_api_base

        # Models that only use user message
        self.user_message_only_models = USER_MESSAGE_ONLY_MODELS

        # Model that doesn't support temperature argument
        self.no_support_temperature_models = NO_SUPPORT_TEMPERATURE_MODELS

        # Models that support reasoning effort
        self.support_reasoning_models = SUPPORT_REASONING_EFFORT_MODELS

        # Models that support extended thinking (config override replaces the built-in list when non-empty)
        override = get_settings().config.get("claude_extended_thinking_models_override", []) or []
        if override and not isinstance(override, list):
            get_logger().warning(
                "Invalid claude_extended_thinking_models_override in config; expected a list of model names. "
                "Falling back to the built-in Claude extended-thinking model list."
            )
            override = []
        elif override and not all(isinstance(model, str) and model.strip() for model in override):
            get_logger().warning(
                "Invalid claude_extended_thinking_models_override in config; "
                "expected a list of model name strings. "
                "Falling back to the built-in Claude extended-thinking model list."
            )
            override = []
        # Store stripped names so exact-match checks against the model succeed even when the config
        # entries contain surrounding whitespace (validation above already used model.strip()).
        self.claude_extended_thinking_models = (
            [model.strip() for model in override] if override else CLAUDE_EXTENDED_THINKING_MODELS
        )

        # Models that require streaming
        self.streaming_required_models = STREAMING_REQUIRED_MODELS

    @staticmethod
    def _write_frozen_aws_creds_to_env(frozen) -> None:
        """Write a botocore FrozenCredentials snapshot into os.environ for litellm/Bedrock."""
        os.environ["AWS_ACCESS_KEY_ID"] = frozen.access_key
        os.environ["AWS_SECRET_ACCESS_KEY"] = frozen.secret_key
        if frozen.token:
            os.environ["AWS_SESSION_TOKEN"] = frozen.token
        elif "AWS_SESSION_TOKEN" in os.environ:
            del os.environ["AWS_SESSION_TOKEN"]

    def _refresh_aws_imds_credentials(self) -> bool:
        """Refresh ambient AWS credentials from boto3 provider chain. Called before each Bedrock call
        to avoid serving stale credentials from long-lived processes (EC2 roles rotate every ~6h).

        Uses the credentials object stored during __init__ rather than creating a new boto3.Session,
        which would read the already-set AWS_* env vars and return stale values.

        Returns True on success, False on failure (caller should trigger static fallback)."""
        import botocore.exceptions
        try:
            if self._aws_boto3_creds is None:
                get_logger().warning("IMDS credential refresh: no boto3 credentials object stored")
                return False
            self._write_frozen_aws_creds_to_env(self._aws_boto3_creds.get_frozen_credentials())
            return True
        except (botocore.exceptions.BotoCoreError, botocore.exceptions.ClientError):
            # ClientError (STS/AssumeRole failures) is not a BotoCoreError subclass.
            get_logger().exception("IMDS credential refresh failed")
            return False

    def _activate_static_aws_fallback(self):
        """Swap process env to static credentials for Bedrock fallback after IMDS failure."""
        os.environ["AWS_ACCESS_KEY_ID"] = self._aws_static_creds["AWS_ACCESS_KEY_ID"]
        os.environ["AWS_SECRET_ACCESS_KEY"] = self._aws_static_creds["AWS_SECRET_ACCESS_KEY"]
        os.environ["AWS_REGION_NAME"] = self._aws_static_creds["AWS_REGION_NAME"]
        if "AWS_SESSION_TOKEN" in self._aws_static_creds:
            os.environ["AWS_SESSION_TOKEN"] = self._aws_static_creds["AWS_SESSION_TOKEN"]
        elif "AWS_SESSION_TOKEN" in os.environ:
            del os.environ["AWS_SESSION_TOKEN"]
        self._aws_imds_fell_back = True
        get_logger().warning("Bedrock call failed with ambient (IMDS) credentials; retrying with static credentials")

    def prepare_logs(self, response, system, user, resp, finish_reason):
        response_log = response.dict().copy()
        response_log['system'] = system
        response_log['user'] = user
        response_log['output'] = resp
        response_log['finish_reason'] = finish_reason
        if hasattr(self, 'main_pr_language'):
            response_log['main_pr_language'] = self.main_pr_language
        else:
            response_log['main_pr_language'] = 'unknown'
        return response_log

    def _configure_claude_extended_thinking(self, model: str, kwargs: dict) -> dict:
        """
        Configure Claude extended thinking parameters if applicable.

        Args:
            model (str): The AI model being used
            kwargs (dict): The keyword arguments for the model call

        Returns:
            dict: Updated kwargs with extended thinking configuration
        """
        extended_thinking_budget_tokens = get_settings().config.get("extended_thinking_budget_tokens", 2048)
        extended_thinking_max_output_tokens = get_settings().config.get("extended_thinking_max_output_tokens", 4096)

        # Validate extended thinking parameters
        if not isinstance(extended_thinking_budget_tokens, int) or extended_thinking_budget_tokens <= 0:
            raise ValueError(f"extended_thinking_budget_tokens must be a positive integer, got {extended_thinking_budget_tokens}")
        if not isinstance(extended_thinking_max_output_tokens, int) or extended_thinking_max_output_tokens <= 0:
            raise ValueError(f"extended_thinking_max_output_tokens must be a positive integer, got {extended_thinking_max_output_tokens}")
        if extended_thinking_max_output_tokens < extended_thinking_budget_tokens:
            raise ValueError(f"extended_thinking_max_output_tokens ({extended_thinking_max_output_tokens}) must be greater than or equal to extended_thinking_budget_tokens ({extended_thinking_budget_tokens})")

        kwargs["thinking"] = {
            "type": "enabled",
            "budget_tokens": extended_thinking_budget_tokens
        }
        if get_settings().config.verbosity_level >= 2:
            get_logger().info(f"Adding max output tokens {extended_thinking_max_output_tokens} to model {model}, extended thinking budget tokens: {extended_thinking_budget_tokens}")
        kwargs["max_tokens"] = extended_thinking_max_output_tokens

        # temperature may only be set to 1 when thinking is enabled
        if get_settings().config.verbosity_level >= 2:
            get_logger().info("Temperature may only be set to 1 when thinking is enabled with claude models.")
        kwargs["temperature"] = 1

        return kwargs

    @staticmethod
    def _is_claude_adaptive_thinking_model(model: str) -> bool:
        """Detect adaptive-only Claude models (Opus 4.7/4.8, Sonnet 5).

        These models reject thinking={"type": "enabled", "budget_tokens": ...} with an
        HTTP 400 and only accept thinking={"type": "adaptive"} (verified live against the
        Anthropic Messages API). Match on the model basename so provider prefixes
        (anthropic/, bedrock/...) and separator variants (4-7 / 4.7 / 4_7) all hit.
        """
        model_lower = model.lower()
        return any(
            fragment in model_lower
            for fragment in (
                "opus-4-7", "opus_4_7", "opus-4.7", "opus_4.7",
                "opus-4-8", "opus_4_8", "opus-4.8", "opus_4.8",
                # Opus 5.x: a non-adaptive request carries temperature, which opus-5-5 rejects
                # with HTTP 400 "`temperature` is deprecated for this model" (t_37e14181).
                "opus-5", "opus_5",
                "sonnet-5", "sonnet_5", "sonnet-5.0", "sonnet_5.0",
            )
        )

    @staticmethod
    def _ensure_litellm_reasoning_support(model: str) -> None:
        """
        Register supports_reasoning for an adaptive Claude model litellm's cost map does not know.

        litellm only accepts the thinking kwarg for Anthropic when its model-cost map marks the
        model supports_reasoning. That map is fetched from GitHub at import; when the fetch fails
        litellm falls back to the map bundled with the wheel, which can predate the model and then
        rejects thinking with UnsupportedParamsError. Known models are left untouched.
        """
        try:
            provider = litellm.get_llm_provider(model)[1]
            if provider != "anthropic" or litellm.supports_reasoning(model=model):
                return
        except Exception as e:
            get_logger().warning(f"Could not check litellm reasoning support for {model}: {e}")
            return
        litellm.register_model({model: {"litellm_provider": provider, "mode": "chat", "supports_reasoning": True}})
        get_logger().info(f"Registered supports_reasoning for {model}: absent from litellm's model cost map")

    @staticmethod
    def _routes_chat_wire(model: str) -> bool:
        """True when litellm sends ``model`` over the OpenAI chat-completions wire."""
        try:
            return litellm.get_llm_provider(model)[1] in _CHAT_WIRE_PROVIDERS
        except Exception:
            return False

    def _configure_claude_adaptive_thinking(self, model: str, kwargs: dict) -> dict:
        """
        Configure adaptive thinking for adaptive-only Claude models.

        Sends thinking={"type": "adaptive"} plus output_config={"effort": <level>} derived
        from config.reasoning_effort (both accepted with HTTP 200 by the Anthropic wire;
        thinking.effort inline is rejected with HTTP 400 "Extra inputs are not permitted").
        Temperature is forced to 1: the API rejects any other value in adaptive mode.

        On an OpenAI chat-completions route (``openai/<claude>`` through a chat bridge)
        the Anthropic-only ``thinking``/``output_config`` fields are not chat wire: litellm
        drops ``thinking`` under drop_params but forwards ``output_config``, and a strict
        chat relay rejects the mixed body. There the effort travels as the chat field
        ``reasoning_effort`` (passed through like the GPT-5 branch) and no Anthropic field
        is sent.
        """
        config_effort = get_settings().config.reasoning_effort
        try:
            ReasoningEffort(config_effort)
            effort = config_effort
        except (ValueError, TypeError):
            effort = None
        if self._routes_chat_wire(model):
            if effort in ("low", "medium", "high", "xhigh"):
                kwargs["reasoning_effort"] = effort
                kwargs["allowed_openai_params"] = ["reasoning_effort"]
            get_logger().info(
                f"Using chat-wire effort for adaptive model {model}"
                + (f" with reasoning_effort '{effort}'" if effort in ("low", "medium", "high", "xhigh") else "")
            )
            kwargs["temperature"] = 1
            return kwargs
        self._ensure_litellm_reasoning_support(model)
        kwargs["thinking"] = {"type": "adaptive"}
        # The output_config.effort field accepts low/medium/high/xhigh/max; skip the
        # OpenAI-only values ("none", "minimal") and let the API pick its default.
        if effort in ("low", "medium", "high", "xhigh"):
            kwargs["output_config"] = {"effort": effort}
        get_logger().info(
            f"Using adaptive thinking for model {model}"
            + (f" with output_config effort '{effort}'" if effort in ("low", "medium", "high", "xhigh") else "")
        )
        # temperature may only be set to 1 when thinking/adaptive mode is enabled
        kwargs["temperature"] = 1
        return kwargs

    def add_litellm_callbacks(self, kwargs) -> dict:
        captured_extra = []

        def capture_logs(message):
            # Parsing the log message and context
            record = message.record
            log_entry = {}
            if record.get('extra', None).get('command', None) is not None:
                log_entry.update({"command": record['extra']["command"]})
            if record.get('extra', {}).get('pr_url', None) is not None:
                log_entry.update({"pr_url": record['extra']["pr_url"]})

            # Append the log entry to the captured_logs list
            captured_extra.append(log_entry)

        # Adding the custom sink to Loguru
        handler_id = get_logger().add(capture_logs)
        get_logger().debug("Capturing logs for litellm callbacks")
        get_logger().remove(handler_id)

        context = captured_extra[0] if len(captured_extra) > 0 else None

        command = context.get("command", "unknown")
        pr_url = context.get("pr_url", "unknown")
        git_provider = get_settings().config.git_provider

        metadata = dict()
        callbacks = litellm.success_callback + litellm.failure_callback + litellm.service_callback
        if "langfuse" in callbacks:
            metadata.update({
                "trace_name": command,
                "tags": [git_provider, command, f'version:{get_version()}'],
                "trace_metadata": {
                    "command": command,
                    "pr_url": pr_url,
                },
            })
        if "langsmith" in callbacks:
            metadata.update({
                "run_name": command,
                "tags": [git_provider, command, f'version:{get_version()}'],
                "extra": {
                    "metadata": {
                        "command": command,
                        "pr_url": pr_url,
                    }
                },
            })

        # Adding the captured logs to the kwargs
        kwargs["metadata"] = metadata

        return kwargs

    @property
    def deployment_id(self):
        """
        Returns the deployment ID for the OpenAI API.
        """
        return get_settings().get("OPENAI.DEPLOYMENT_ID", None)

    @retry(
        retry=retry_if_exception(_should_retry_same_model),
        stop=_stop_same_model_retries,
    )
    async def chat_completion(self, model: str, system: str, user: str, temperature: float = 0.2, img_path: str = None):
        # Parsed before the request try/except so a config error is not wrapped and retried as an API error.
        client_retries = _configured_client_retries()
        # Serialize env-var mutation + Bedrock call for IMDS mode to prevent concurrent
        # requests from interleaving os.environ credentials during asyncio.gather usage.
        _bedrock_imds = self._aws_imds_mode and 'bedrock/' in model
        async with (self._aws_bedrock_lock if _bedrock_imds else contextlib.nullcontext()):
            if _bedrock_imds and not self._aws_imds_fell_back:
                if not self._refresh_aws_imds_credentials() and self._aws_static_creds:
                    self._activate_static_aws_fallback()
                    self._aws_imds_fell_back = True
            try:
                resp, finish_reason = None, None
                deployment_id = self.deployment_id
                # Capture the original model string so an explicit provider prefix in the
                # user config (e.g. "azure/gpt-5...") can be preserved when the GPT-5 branch
                # rebuilds the routed model name below.
                user_model = model
                # Capture the provider prefix before any rewriting below. Databricks auth/endpoint
                # selection keys off this; rewriting (e.g. 'azure/' + model when Azure is enabled in
                # a multi-provider config) would otherwise hide the 'databricks/' prefix and bypass
                # the guards that keep Databricks on its own DATABRICKS_API_KEY/DATABRICKS_API_BASE.
                is_databricks = model.startswith("databricks/")
                if self.azure and not is_databricks:
                    model = 'azure/' + model
                if 'claude' in model and not system:
                    system = "No system prompt provided"
                    get_logger().warning(
                        "Empty system prompt for claude model. Adding a newline character to prevent OpenAI API error.")
                messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]

                if img_path:
                    try:
                        # check if the image link is alive
                        r = requests.head(img_path, allow_redirects=True)
                        if r.status_code == 404:
                            error_msg = f"The image link is not [alive](img_path).\nPlease repost the original image as a comment, and send the question again with 'quote reply' (see [instructions](https://pr-agent-docs.codium.ai/tools/ask/#ask-on-images-using-the-pr-code-as-context))."
                            get_logger().error(error_msg)
                            return f"{error_msg}", "error"
                    except Exception as e:
                        get_logger().error(f"Error fetching image: {img_path}", e)
                        return f"Error fetching image: {img_path}", "error"
                    messages[1]["content"] = [{"type": "text", "text": messages[1]["content"]},
                                              {"type": "image_url", "image_url": {"url": img_path}}]

                thinking_kwargs_gpt5 = None
                thinking_kwargs_kimi = None
                # Detect GPT-5 family regardless of provider prefix(es) on the model name.
                # Users sometimes put a provider prefix in config (e.g. "openai/gpt-5.1-codex-max"),
                # and Azure mode auto-prepends "azure/", which together can produce stacked prefixes
                # like "azure/openai/gpt-5...". Without normalization the GPT-5 path is skipped and
                # litellm rejects the request with UnsupportedParamsError for temperature=0.2.
                model_base = model
                while model_base.startswith(('openai/', 'azure/')):
                    model_base = model_base.removeprefix('openai/').removeprefix('azure/')
                if model_base.startswith('gpt-5'):
                    # Use configured reasoning_effort or default to MEDIUM
                    config_effort = get_settings().config.reasoning_effort
                    try:
                        ReasoningEffort(config_effort)
                        effort = config_effort
                    except (ValueError, TypeError):
                        effort = ReasoningEffort.MEDIUM.value
                        if config_effort is not None:
                            get_logger().warning(
                                f"Invalid reasoning_effort '{config_effort}' in config. "
                                f"Using default '{effort}'. Valid values: {[e.value for e in ReasoningEffort]}"
                            )

                    thinking_kwargs_gpt5 = {
                        "reasoning_effort": effort,
                        "allowed_openai_params": ["reasoning_effort"],
                    }
                    get_logger().info(f"Using reasoning_effort='{effort}' for GPT-5 model")
                    # Routing priority: Azure mode > explicit provider prefix in user config > openai/
                    # default. This preserves an explicit "azure/" the user wrote in config even when
                    # self.azure is false, and avoids stacking when self.azure already added "azure/".
                    if self.azure:
                        provider_prefix = 'azure/'
                    elif user_model.startswith('azure/'):
                        provider_prefix = 'azure/'
                    elif user_model.startswith('openai/'):
                        provider_prefix = 'openai/'
                    else:
                        provider_prefix = 'openai/'
                    model = provider_prefix + model_base.replace('_thinking', '')  # remove _thinking suffix
                elif model_base.startswith('gpt-6') and get_settings().config.get(
                        "enable_gpt6_reasoning_effort", False):
                    # GPT-6 family takes the same payload as GPT-5. Gated behind
                    # enable_gpt6_reasoning_effort (default false): callers that already set
                    # reasoning_effort for every model keep a byte-identical gpt-6 request
                    # (no reasoning_effort, no provider-prefix rewrite) unless explicitly enabled.
                    config_effort = get_settings().config.reasoning_effort
                    try:
                        ReasoningEffort(config_effort)
                        effort = config_effort
                    except (ValueError, TypeError):
                        effort = ReasoningEffort.MEDIUM.value
                        if config_effort is not None:
                            get_logger().warning(
                                f"Invalid reasoning_effort '{config_effort}' in config. "
                                f"Using default '{effort}'. Valid values: {[e.value for e in ReasoningEffort]}"
                            )
                    thinking_kwargs_gpt5 = {
                        "reasoning_effort": effort,
                        "allowed_openai_params": ["reasoning_effort"],
                    }
                    get_logger().info(f"Using reasoning_effort='{effort}' for GPT-6 model")
                    if self.azure or user_model.startswith('azure/'):
                        provider_prefix = 'azure/'
                    else:
                        provider_prefix = 'openai/'
                    model = provider_prefix + model_base
                elif model_base.startswith('grok') and get_settings().config.get(
                        "enable_grok_reasoning_effort", False):
                    # Grok-family models accept the OpenAI reasoning_effort parameter; send the exact
                    # same payload shape as the GPT-5 branch (reasoning_effort + allowed_openai_params).
                    # Gated behind enable_grok_reasoning_effort (default false) so existing grok
                    # deployments keep a byte-identical wire request unless explicitly enabled.
                    config_effort = get_settings().config.reasoning_effort
                    try:
                        ReasoningEffort(config_effort)
                        effort = config_effort
                    except (ValueError, TypeError):
                        effort = ReasoningEffort.MEDIUM.value
                        if config_effort is not None:
                            get_logger().warning(
                                f"Invalid reasoning_effort '{config_effort}' in config. "
                                f"Using default '{effort}'. Valid values: {[e.value for e in ReasoningEffort]}"
                            )

                    thinking_kwargs_gpt5 = {
                        "reasoning_effort": effort,
                        "allowed_openai_params": ["reasoning_effort"],
                    }
                    get_logger().info(f"Using reasoning_effort='{effort}' for Grok model")
                elif model_base.rsplit('/', 1)[-1].startswith('kimi') and get_settings().config.get(
                        "enable_kimi_reasoning_effort", False):
                    # Moonshot kimi-k3 always reasons; reasoning_effort accepts low/high/max and an absent
                    # field means max. Gated behind enable_kimi_reasoning_effort (default false) so existing
                    # kimi requests stay byte-identical. Temperature is kept: Moonshot pins it (callers send
                    # temperature=1) and rejects any other value, so this branch does not reuse the
                    # temperature-dropping GPT-5 kwargs. A value kimi does not accept is not sent (a 400
                    # would fail the review), leaving the vendor default.
                    config_effort = get_settings().config.reasoning_effort
                    if config_effort in KIMI_REASONING_EFFORTS:
                        thinking_kwargs_kimi = {
                            "reasoning_effort": config_effort,
                            "allowed_openai_params": ["reasoning_effort"],
                        }
                        get_logger().info(f"Using reasoning_effort='{config_effort}' for Kimi model")
                    else:
                        get_logger().warning(
                            f"reasoning_effort '{config_effort}' is not accepted by kimi models "
                            f"(valid: {sorted(KIMI_REASONING_EFFORTS)}); sending none (vendor default)"
                        )


                # Currently, some models do not support a separate system and user prompts
                if model in self.user_message_only_models or get_settings().config.custom_reasoning_model:
                    user = f"{system}\n\n\n{user}"
                    system = ""
                    get_logger().info(f"Using model {model}, combining system and user prompts")
                    messages = [{"role": "user", "content": user}]

                # Build request kwargs after normalizing messages for the target model.
                # Databricks selects its endpoint via the DATABRICKS_API_BASE env var; don't let an
                # api_base configured by another provider (OpenRouter/Ollama/Azure AD/OpenAI) during
                # __init__ override it in multi-provider configs. None lets LiteLLM read the env var.
                api_base = os.environ.get("DATABRICKS_API_BASE") if is_databricks else self.api_base
                kwargs = {
                        "model": model,
                        "deployment_id": deployment_id,
                        "messages": messages,
                        "timeout": get_settings().config.ai_timeout,
                        "api_base": api_base,
                    }

                # Caps the completion client's own per-call retries, which otherwise
                # multiply this handler's retry attempts.
                if client_retries is not None:
                    kwargs["num_retries"] = client_retries
                    kwargs["max_retries"] = client_retries

                # Add temperature only if model supports it
                if model not in self.no_support_temperature_models and not get_settings().config.custom_reasoning_model:
                    # get_logger().info(f"Adding temperature with value {temperature} to model {model}.")
                    kwargs["temperature"] = temperature

                if thinking_kwargs_gpt5:
                    kwargs.update(thinking_kwargs_gpt5)
                    if 'temperature' in kwargs:
                        del kwargs['temperature']
                if thinking_kwargs_kimi:
                    kwargs.update(thinking_kwargs_kimi)

                # Add reasoning_effort if model supports it
                if model in self.support_reasoning_models:
                    config_effort = get_settings().config.reasoning_effort
                    try:
                        ReasoningEffort(config_effort)
                        reasoning_effort = config_effort
                    except (ValueError, TypeError):
                        reasoning_effort = ReasoningEffort.MEDIUM.value
                        if config_effort is not None:
                            get_logger().warning(
                                f"Invalid reasoning_effort '{config_effort}' in config. "
                                f"Using default '{reasoning_effort}'. Valid values: {[e.value for e in ReasoningEffort]}"
                            )

                    get_logger().info(f"Adding reasoning_effort with value {reasoning_effort} to model {model}.")
                    kwargs["reasoning_effort"] = reasoning_effort

                # Adaptive-only Claude models (Opus 4.7/4.8, Sonnet 5) reject budget_tokens with
                # HTTP 400 and instead take thinking={"type": "adaptive"} plus an optional
                # output_config={"effort": ...} (verified live against the Anthropic wire).
                # Gated behind enable_claude_adaptive_thinking (default false).
                if self._is_claude_adaptive_thinking_model(model) and get_settings().config.get(
                        "enable_claude_adaptive_thinking", False):
                    kwargs = self._configure_claude_adaptive_thinking(model, kwargs)
                # https://docs.anthropic.com/en/docs/build-with-claude/extended-thinking
                elif (model in self.claude_extended_thinking_models) and get_settings().config.get("enable_claude_extended_thinking", False):
                    kwargs = self._configure_claude_extended_thinking(model, kwargs)

                if get_settings().litellm.get("enable_callbacks", False):
                    kwargs = self.add_litellm_callbacks(kwargs)

                seed = get_settings().config.get("seed", -1)
                if temperature > 0 and seed >= 0:
                    raise ValueError(f"Seed ({seed}) is not supported with temperature ({temperature}) > 0")
                elif seed >= 0:
                    get_logger().info(f"Using fixed seed of {seed}")
                    kwargs["seed"] = seed

                if self.repetition_penalty:
                    kwargs["repetition_penalty"] = self.repetition_penalty

                #Added support for extra_headers while using litellm to call underlying model, via a api management gateway, would allow for passing custom headers for security and authorization
                if get_settings().get("LITELLM.EXTRA_HEADERS", None):
                    try:
                        litellm_extra_headers = json.loads(get_settings().litellm.extra_headers)
                        if not isinstance(litellm_extra_headers, dict):
                            raise ValueError("LITELLM.EXTRA_HEADERS must be a JSON object")
                    except json.JSONDecodeError as e:
                        raise ValueError(f"LITELLM.EXTRA_HEADERS contains invalid JSON: {str(e)}")
                    kwargs["extra_headers"] = litellm_extra_headers

                # Support for custom OpenAI body fields (e.g., Flex Processing)
                kwargs = _process_litellm_extra_body(kwargs)

                # Support for Bedrock custom inference profile via model_id
                model_id = get_settings().get("litellm.model_id")
                if model_id and 'bedrock/' in model:
                    kwargs["model_id"] = model_id
                    get_logger().info(f"Using Bedrock custom inference profile: {model_id}")

                get_logger().debug("Prompts", artifact={"system": system, "user": user})

                if get_settings().config.verbosity_level >= 2:
                    get_logger().info(f"\nSystem prompt:\n{system}")
                    get_logger().info(f"\nUser prompt:\n{user}")

                # Inject api_key to the call. This key is populated during init by providers
                # like Groq, SambaNova, XAI, Azure AD, and OpenRouter. Skip if None or placeholder.
                # Databricks authenticates via the DATABRICKS_API_KEY/DATABRICKS_API_BASE env vars,
                # so don't override it with another provider's key in multi-provider configs.
                if (litellm.api_key and litellm.api_key != DUMMY_LITELLM_API_KEY
                        and not is_databricks):
                    kwargs["api_key"] = litellm.api_key

                # Get completion with automatic streaming detection
                resp, finish_reason, response_obj = await self._get_completion(**kwargs)
                usage = cast(dict[str, Any], response_obj.dict().get("usage", {}))
                self.last_usage = dict(usage or {})

            except openai.RateLimitError as e:
                get_logger().error(f"Rate limit error during LLM inference: {e}")
                raise
            except openai.APIError as e:
                if _bedrock_imds and not self._aws_imds_fell_back and self._aws_static_creds:
                    self._activate_static_aws_fallback()
                    # Retry immediately while still holding the lock so that the
                    # env-var swap is fully visible to this call. Letting @retry
                    # handle the retry would release the lock between attempts,
                    # allowing a concurrent coroutine to overwrite os.environ.
                    resp, finish_reason, response_obj = await self._get_completion(**kwargs)
                else:
                    get_logger().warning(f"Error during LLM inference: {e}")
                    raise
            except Exception as e:
                get_logger().warning(f"Unknown error during LLM inference: {e}")
                raise openai.APIError from e

            get_logger().debug(f"\nAI response:\n{resp}")

            # log the full response for debugging
            response_log = self.prepare_logs(response_obj, system, user, resp, finish_reason)
            get_logger().debug("Full_response", artifact=response_log)

            # for CLI debugging
            if get_settings().config.verbosity_level >= 2:
                get_logger().info(f"\nAI response:\n{resp}")

            return resp, finish_reason

    async def _get_completion(self, **kwargs):
        """
        Wrapper that automatically handles streaming for required models.
        """
        model = kwargs["model"]
        if model in self.streaming_required_models:
            kwargs["stream"] = True
            get_logger().info(f"Using streaming mode for model {model}")
            response = await acompletion(**kwargs)
            resp, finish_reason = await _handle_streaming_response(response)
            # Create MockResponse for streaming since we don't have the full response object
            mock_response = MockResponse(resp, finish_reason)
            return resp, finish_reason, mock_response
        timing_dir, idle = stream_settings()
        if timing_dir or idle:
            resp, finish_reason, usage = await stream_completion(acompletion, kwargs, timing_dir, idle)
            if not resp and finish_reason is None:
                raise openai.APIError("Empty streaming response received without proper completion",
                                      request=None, body=None)
            response = MockResponse(resp, finish_reason)
            response.dict()["usage"] = usage
            return resp, finish_reason, response
        else:
            response = await acompletion(**kwargs)
            if response is None or len(response["choices"]) == 0:
                raise openai.APIError
            return (response["choices"][0]['message']['content'],
                    response["choices"][0]["finish_reason"],
                    response)

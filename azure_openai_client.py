"""Azure OpenAI client wrapper (course utilities: chat, embeddings, token usage)."""

from __future__ import annotations

import base64
import logging
import os
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from dotenv import load_dotenv
from openai import AzureOpenAI, BadRequestError

_ROOT = Path(__file__).resolve().parent
logger = logging.getLogger(__name__)


class AzureOpenAIClient:
    def __init__(self) -> None:
        # Prefer project-local .env next to this package
        load_dotenv(_ROOT / ".env", override=False)
        load_dotenv(override=True)

        self.client = AzureOpenAI(
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )
        self.deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT")
        self.deployment_embedding = os.getenv("AZURE_OPENAI_DEPLOYMENT_EMBEDDING")

    def set_deployment_name(self, deployment_name: str) -> None:
        self.deployment_name = deployment_name

    def get_deployment_name(self) -> str | None:
        return self.deployment_name

    def get_response(self, messages: list[dict]) -> object | str:
        try:
            return self.client.chat.completions.create(
                model=self.deployment_name,
                messages=messages,
            )
        except BadRequestError as e:
            error_message = e.json_body.get("error", {}).get("message", "An error occurred")
            return f"Error: {error_message}"

    def create_chat_completion_with_retry(
        self,
        messages: list[dict[str, Any]],
        *,
        max_attempts: int = 4,
        base_delay_sec: float = 1.0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        max_completion_tokens: int | None = None,
        deployment: str | None = None,
    ) -> tuple[Any, str | None]:
        """
        Chat completion with exponential backoff on transient failures.
        Returns (response, None) on success, or (None, error_message) after exhausting retries.
        """
        last_err: str | None = None
        for attempt in range(max_attempts):
            try:
                kwargs: dict[str, Any] = {
                    "model": deployment or self.deployment_name,
                    "messages": messages,
                }
                if tools is not None:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = tool_choice
                if max_completion_tokens is not None:
                    kwargs["max_completion_tokens"] = max_completion_tokens
                return self.client.chat.completions.create(**kwargs), None
            except Exception as e:
                last_err = str(e)
                logger.warning(
                    "Azure OpenAI request failed (attempt %s/%s): %s",
                    attempt + 1,
                    max_attempts,
                    e,
                )
                if attempt + 1 >= max_attempts:
                    break
                time.sleep(base_delay_sec * (2**attempt))
        return None, last_err

    @staticmethod
    def _merge_stream_tool_calls(tool_acc: dict[int, dict[str, Any]]) -> list[SimpleNamespace] | None:
        if not tool_acc:
            return None
        out: list[SimpleNamespace] = []
        for idx in sorted(tool_acc.keys()):
            row = tool_acc[idx]
            tid = (row.get("id") or "").strip() or f"call_{idx}"
            fn = SimpleNamespace(
                name=row["function"]["name"],
                arguments=row["function"]["arguments"],
            )
            out.append(SimpleNamespace(id=tid, type=row.get("type") or "function", function=fn))
        return out

    def create_chat_completion_stream_with_retry(
        self,
        messages: list[dict[str, Any]],
        *,
        max_attempts: int = 4,
        base_delay_sec: float = 1.0,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
        max_completion_tokens: int | None = None,
        deployment: str | None = None,
        on_content_delta: Callable[[str], None] | None = None,
    ) -> tuple[Any, str | None]:
        """
        Streaming chat completion with retries. Invokes ``on_content_delta`` for each text token chunk.
        Reconstructs ``tool_calls`` from stream deltas so the agent loop stays unchanged.
        ``usage`` may be None when the API omits it in stream mode.
        """
        last_err: str | None = None
        model = deployment or self.deployment_name
        for attempt in range(max_attempts):
            content_parts: list[str] = []
            tool_acc: dict[int, dict[str, Any]] = {}
            usage_obj: Any = None
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "stream": True,
                }
                if tools is not None:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = tool_choice
                if max_completion_tokens is not None:
                    kwargs["max_completion_tokens"] = max_completion_tokens

                stream = self.client.chat.completions.create(**kwargs)
                for chunk in stream:
                    if getattr(chunk, "usage", None) is not None:
                        usage_obj = chunk.usage
                    ch0 = chunk.choices[0] if chunk.choices else None
                    if ch0 is None:
                        continue
                    delta = ch0.delta
                    if delta is None:
                        continue
                    if getattr(delta, "content", None):
                        piece = delta.content or ""
                        if piece:
                            content_parts.append(piece)
                            if on_content_delta:
                                on_content_delta(piece)
                    if getattr(delta, "tool_calls", None):
                        for tc in delta.tool_calls:
                            idx = getattr(tc, "index", 0) or 0
                            if idx not in tool_acc:
                                tool_acc[idx] = {"id": "", "type": "function", "function": {"name": "", "arguments": ""}}
                            if getattr(tc, "id", None):
                                tool_acc[idx]["id"] = tc.id or tool_acc[idx]["id"]
                            if getattr(tc, "type", None):
                                tool_acc[idx]["type"] = tc.type or tool_acc[idx]["type"]
                            fn = getattr(tc, "function", None)
                            if fn is not None:
                                if getattr(fn, "name", None):
                                    tool_acc[idx]["function"]["name"] += fn.name or ""
                                if getattr(fn, "arguments", None):
                                    tool_acc[idx]["function"]["arguments"] += fn.arguments or ""

                merged_tools = self._merge_stream_tool_calls(tool_acc)
                msg = SimpleNamespace(
                    content="".join(content_parts) or None,
                    tool_calls=merged_tools,
                )
                choice = SimpleNamespace(message=msg)
                resp = SimpleNamespace(choices=[choice], usage=usage_obj)
                return resp, None
            except Exception as e:
                last_err = str(e)
                logger.warning(
                    "Azure OpenAI stream failed (attempt %s/%s): %s",
                    attempt + 1,
                    max_attempts,
                    e,
                )
                if attempt + 1 >= max_attempts:
                    break
                time.sleep(base_delay_sec * (2**attempt))
        return None, last_err

    def get_response_to_image(self, system_message: str, user_prompt: str, image_path: str) -> object | str:
        try:
            with open(image_path, "rb") as image_file:
                encoded_image = base64.b64encode(image_file.read()).decode("utf-8")

            messages = [
                {"role": "system", "content": system_message},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": user_prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{encoded_image}"},
                        },
                    ],
                },
            ]

            return self.client.chat.completions.create(
                model=self.deployment_name,
                messages=messages,
            )
        except BadRequestError as e:
            error_message = getattr(e, "message", "An error occurred")
            print(f"BadRequestError: {error_message}")
            return f"Error: {error_message}"
        except Exception as e:
            print(f"Unexpected error: {str(e)}")
            return f"Error: {str(e)}"

    def generate_embedding(self, text: str, dimensions: int = 1536) -> object:
        return self.client.embeddings.create(
            model=self.deployment_embedding,
            input=text,
            dimensions=dimensions,
        )

    @staticmethod
    def _format_usd(amount: float) -> str:
        formatted = f"{amount:.8f}".rstrip("0").rstrip(".")
        if "." not in formatted:
            formatted = f"{formatted}.00"
        return f"${formatted}"

    def get_token_usage(self, response: object | dict) -> dict:
        usage = response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)
        if usage is None:
            raise ValueError("Response does not contain usage information.")

        completion_tokens = usage.get("completion_tokens", 0) if isinstance(usage, dict) else usage.completion_tokens
        prompt_tokens = usage.get("prompt_tokens", 0) if isinstance(usage, dict) else usage.prompt_tokens
        total_tokens = usage.get("total_tokens", 0) if isinstance(usage, dict) else usage.total_tokens
        cost_per_prompt_token = 2.5 / 1_000_000
        cost_per_completion_token = 10 / 1_000_000
        if self.deployment_name == "gpt-4o-mini":
            cost_per_prompt_token = 0.15 / 1_000_000
            cost_per_completion_token = 0.6 / 1_000_000
        if self.deployment_name == "gpt-4.1-mini":
            cost_per_prompt_token = 0.4 / 1_000_000
            cost_per_completion_token = 1.6 / 1_000_000
        if self.deployment_name == "gpt-4.1":
            cost_per_prompt_token = 2 / 1_000_000
            cost_per_completion_token = 8 / 1_000_000
        if self.deployment_name == "gpt-5":
            cost_per_prompt_token = 1.25 / 1_000_000
            cost_per_completion_token = 10 / 1_000_000
        if self.deployment_name == "gpt-5-mini":
            cost_per_prompt_token = 0.25 / 1_000_000
            cost_per_completion_token = 2 / 1_000_000
        total_cost = (prompt_tokens * cost_per_prompt_token) + (completion_tokens * cost_per_completion_token)
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "cost": total_cost,
            "cost_display": self._format_usd(total_cost),
        }

    def check_prompt_filter(self, response: object) -> list:
        prompt_filter_results = response.prompt_filter_results[0]["content_filter_results"]
        return [
            category
            for category, data in prompt_filter_results.items()
            if data.get("severity", "safe") != "safe"
        ]

    def check_content_filter(self, response: object) -> list:
        content_filter_results = response.choices[0].content_filter_results
        return [
            category
            for category, data in content_filter_results.items()
            if data.get("severity", "safe") != "safe"
        ]

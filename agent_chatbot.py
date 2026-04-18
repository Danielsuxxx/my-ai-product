"""
Single-agent scheduler: Azure OpenAI proposes tools; Python executes GitHub calls.

Includes: bounded Azure retries, parallel tool execution, multi-turn history, and
**rolling LLM summarization** (not staged truncation) to manage context growth.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

from azure_openai_client import AzureOpenAIClient
from function_calling import GITHUB_TOOL_DEFINITIONS, GitHubClient, execute_github_tool
from prompt_engineering import build_agent_system_content, context_summarization_system_prompt

logger = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parent

# Context window: when message count exceeds threshold, fold older turns into a rolling summary.
_DEFAULT_SUMMARIZE_THRESHOLD = 28
_DEFAULT_RECENT_KEEP = 10
_TOOL_SNIP_MAX = 4000
_TRANSCRIPT_MAX = 12000

_FENCE_RE = re.compile(r"^```(?:json)?\s*\r?\n?(.*?)\r?\n?```\s*$", re.DOTALL | re.IGNORECASE)


def load_project_env() -> None:
    """Load environment variables from the student root folder."""
    env_path = _ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=True)


def _parse_tool_call_arguments(raw: str | None) -> tuple[Optional[dict[str, Any]], Optional[str]]:
    """
    Parse function-call arguments from the model: tolerate Markdown fences and stray prose
    by stripping fences and, if needed, taking the outermost JSON object substring.
    """
    s = (raw or "").strip()
    if not s:
        return {}, None
    m = _FENCE_RE.match(s)
    if m:
        s = m.group(1).strip()
    try:
        parsed = json.loads(s)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "tool_arguments_not_object"
    except json.JSONDecodeError:
        pass
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(s[start : end + 1])
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError:
            pass
    return None, "invalid_json_arguments"


def _clip_tool_output_for_context(content: str, max_chars: int = _TOOL_SNIP_MAX) -> tuple[str, bool]:
    if len(content) <= max_chars:
        return content, False
    return content[:max_chars] + "\n...[tool output truncated for context window]", True


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes", "on")


def _serialize_messages_for_summary(msgs: list[dict[str, Any]]) -> str:
    """Turn message slice into plain text; cap tool payloads to keep summarize input bounded."""
    parts: list[str] = []
    for m in msgs:
        role = m.get("role", "?")
        if role == "tool":
            c = str(m.get("content", ""))
            if len(c) > _TOOL_SNIP_MAX:
                c = c[:_TOOL_SNIP_MAX] + "\n...[truncated]"
            parts.append(f"[tool {m.get('tool_call_id', '')}]\n{c}")
        elif role == "assistant":
            body = m.get("content") or ""
            extra = ""
            if m.get("tool_calls"):
                extra = "\n" + json.dumps(m["tool_calls"], ensure_ascii=False)[:2000]
            parts.append(f"[assistant]\n{body}{extra}")
        elif role == "user":
            parts.append(f"[user]\n{m.get('content', '')}")
        else:
            parts.append(f"[{role}]\n{m.get('content', '')}")
    text = "\n\n".join(parts)
    if len(text) > _TRANSCRIPT_MAX:
        return text[:_TRANSCRIPT_MAX] + "\n...[transcript truncated for summarizer]"
    return text


class GitHubResearchAgent:
    """Single agent: single-shot or multi-turn, with rolling summarization for long sessions."""

    def __init__(
        self,
        github_client: Optional[GitHubClient] = None,
        max_tool_rounds: int = 6,
        azure_max_attempts: int = 4,
        summarize_message_threshold: Optional[int] = None,
        recent_messages_keep: Optional[int] = None,
        persist_memory: Optional[bool] = None,
        memory_path: Optional[str | Path] = None,
    ):
        load_project_env()
        self._github = github_client or GitHubClient(token=os.getenv("GITHUB_TOKEN"))
        self._max_tool_rounds = max_tool_rounds
        self._azure_max_attempts = azure_max_attempts
        self._azure = AzureOpenAIClient()
        self._messages: list[dict[str, Any]] = []
        self._rolling_summary: str = ""
        self._entry_mode: str = "chat"

        if persist_memory is None:
            pv = os.getenv("AGENT_PERSIST_MEMORY", "1").strip().lower()
            self._persist_enabled = pv not in ("0", "false", "no", "off")
        else:
            self._persist_enabled = persist_memory
        mp = memory_path or os.getenv("AGENT_MEMORY_PATH", str(_ROOT / "memory.json"))
        self._memory_path = Path(mp).expanduser().resolve()

        th = summarize_message_threshold if summarize_message_threshold is not None else int(
            os.getenv("CONTEXT_SUMMARIZE_THRESHOLD", str(_DEFAULT_SUMMARIZE_THRESHOLD))
        )
        rk = recent_messages_keep if recent_messages_keep is not None else int(
            os.getenv("CONTEXT_RECENT_KEEP", str(_DEFAULT_RECENT_KEEP))
        )
        self._summarize_threshold = max(12, th)
        self._recent_keep = max(4, min(rk, self._summarize_threshold - 2))

        if self._persist_enabled:
            self._load_memory_file()

    def _step_log(self, message: str) -> None:
        if _env_flag("AGENT_STEP_LOG"):
            logger.info("[agent] %s", message)

    def _load_memory_file(self) -> None:
        if not self._memory_path.is_file():
            return
        try:
            data = json.loads(self._memory_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("rolling_summary"), str):
                self._rolling_summary = data["rolling_summary"]
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("Could not load memory file: %s", e)

    def _persist_memory(self) -> None:
        if not self._persist_enabled:
            return
        try:
            self._memory_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {"version": 1, "rolling_summary": self._rolling_summary}
            self._memory_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as e:
            logger.warning("Could not persist memory: %s", e)

    def _erase_memory_file(self) -> None:
        try:
            if self._memory_path.is_file():
                self._memory_path.unlink()
        except OSError as e:
            logger.warning("Could not erase memory file: %s", e)

    def _persist_if_chat(self) -> None:
        if self._entry_mode == "chat" and self._persist_enabled:
            self._persist_memory()

    def reset_conversation(self, *, clear_persisted_memory: bool = False) -> None:
        """Clear transcript and rolling summary. Optionally delete on-disk rolling memory."""
        self._messages = []
        self._rolling_summary = ""
        if clear_persisted_memory:
            self._erase_memory_file()

    def _sync_system_message(self) -> None:
        """Refresh system prompt (updates **Current Date**) and inject rolling summary."""
        content = build_agent_system_content(self._rolling_summary)
        if self._messages and self._messages[0].get("role") == "system":
            self._messages[0]["content"] = content
        else:
            self._messages.insert(0, {"role": "system", "content": content})

    def _llm_fold_transcript(self, prior_memory: str, transcript: str) -> Optional[str]:
        """One no-tools completion that merges prior memory + new transcript into updated memory."""
        user_blob = (
            "PRIOR_MEMORY:\n"
            + (prior_memory.strip() or "(none)")
            + "\n\n---\nNEW_TRANSCRIPT:\n"
            + transcript
        )
        msgs = [
            {"role": "system", "content": context_summarization_system_prompt()},
            {"role": "user", "content": user_blob},
        ]
        resp, err = self._azure.create_chat_completion_with_retry(
            msgs,
            max_attempts=max(2, self._azure_max_attempts // 2),
            tools=None,
            max_completion_tokens=900,
        )
        if resp is None or err:
            logger.warning("Summarization call failed: %s", err)
            return None
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        return text if text else None

    def _maybe_compress_context(self) -> None:
        """
        If the message list is too long, summarize everything except the system slot and the
        last ``_recent_keep`` messages into ``_rolling_summary``, then drop the folded middle.
        """
        if len(self._messages) <= self._summarize_threshold:
            return
        if not self._messages or self._messages[0].get("role") != "system":
            return

        recent = self._messages[-self._recent_keep :]
        middle = self._messages[1 : -self._recent_keep]
        if not middle:
            return

        transcript = _serialize_messages_for_summary(middle)
        merged = self._llm_fold_transcript(self._rolling_summary, transcript)
        if not merged:
            logger.warning("Skipping context compression this round (summarizer returned nothing).")
            return

        self._rolling_summary = merged
        self._messages = [{"role": "system", "content": build_agent_system_content(self._rolling_summary)}] + recent
        logger.info("Context compressed via rolling summary (%s messages kept).", len(self._messages))
        if self._entry_mode == "chat":
            self._persist_memory()

    def _notify_phase(self, phase: str, detail: str = "") -> None:
        cb = getattr(self, "_on_phase", None)
        if not cb:
            return
        try:
            cb(phase, detail)
        except Exception:
            logger.exception("on_phase callback failed")

    def run_single(
        self,
        user_query: str,
        *,
        on_stream_delta: Optional[Callable[[str], None]] = None,
        on_phase: Optional[Callable[[str, str], None]] = None,
    ) -> dict[str, Any]:
        """One isolated question: reset in-RAM state (does not erase on-disk chat memory)."""
        self._on_stream_delta = on_stream_delta
        self._on_phase = on_phase
        try:
            self._entry_mode = "single"
            self.reset_conversation(clear_persisted_memory=False)
            self._sync_system_message()
            self._messages.append({"role": "user", "content": user_query})
            self._sync_system_message()
            self._maybe_compress_context()
            return self._run_tool_loop()
        finally:
            self._on_stream_delta = None
            self._on_phase = None

    def chat(
        self,
        user_text: str,
        *,
        on_stream_delta: Optional[Callable[[str], None]] = None,
        on_phase: Optional[Callable[[str, str], None]] = None,
    ) -> dict[str, Any]:
        """Multi-turn: append user text, refresh system date, summarize if needed, then act."""
        self._on_stream_delta = on_stream_delta
        self._on_phase = on_phase
        try:
            self._entry_mode = "chat"
            self._sync_system_message()
            self._messages.append({"role": "user", "content": user_text})
            self._sync_system_message()
            self._maybe_compress_context()
            return self._run_tool_loop()
        finally:
            self._on_stream_delta = None
            self._on_phase = None

    def _run_tool_loop(self) -> dict[str, Any]:
        total_usage: Optional[dict[str, Any]] = None
        last_error: Optional[str] = None
        stream_cb = getattr(self, "_on_stream_delta", None)

        for round_i in range(self._max_tool_rounds):
            self._step_log(f"Step 1 (round {round_i + 1}): LLM is deciding which tools to call…")
            self._notify_phase("llm", f"round {round_i + 1}/{self._max_tool_rounds}")
            if stream_cb is not None:
                response, err = self._azure.create_chat_completion_stream_with_retry(
                    self._messages,
                    max_attempts=self._azure_max_attempts,
                    tools=GITHUB_TOOL_DEFINITIONS,
                    tool_choice="auto",
                    on_content_delta=stream_cb,
                )
            else:
                response, err = self._azure.create_chat_completion_with_retry(
                    self._messages,
                    max_attempts=self._azure_max_attempts,
                    tools=GITHUB_TOOL_DEFINITIONS,
                    tool_choice="auto",
                )
            if response is None:
                last_error = err
                self._step_log("Step 1 failed: Azure completion error after retries.")
                break

            choice = response.choices[0]
            msg = choice.message
            usage = getattr(response, "usage", None)
            if usage is not None:
                total_usage = {
                    "prompt_tokens": usage.prompt_tokens,
                    "completion_tokens": usage.completion_tokens,
                    "total_tokens": usage.total_tokens,
                }

            assistant_payload: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if getattr(msg, "tool_calls", None):
                assistant_payload["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments or "{}",
                        },
                    }
                    for tc in msg.tool_calls
                ]
            self._messages.append(assistant_payload)

            if not getattr(msg, "tool_calls", None):
                self._step_log("Step 4: Model returned a final answer (no tool calls in this round).")
                self._sync_system_message()
                self._persist_if_chat()
                return {
                    "answer": (msg.content or "").strip(),
                    "messages": self._messages,
                    "usage": total_usage,
                    "error": last_error,
                }

            tool_calls = list(msg.tool_calls)
            parallel = len(tool_calls) > 1
            tnames = ", ".join(tc.function.name for tc in tool_calls)
            self._notify_phase(
                "tools",
                f"{len(tool_calls)} call(s){' (parallel)' if parallel else ''}: {tnames}",
            )
            self._step_log(
                f"Step 2 (round {round_i + 1}): Executing {len(tool_calls)} GitHub tool call(s)"
                f"{' in parallel' if parallel else ''}…"
            )

            def _run_one_tool(tc: Any) -> tuple[str, str, bool]:
                name = tc.function.name
                args, parse_err = _parse_tool_call_arguments(tc.function.arguments)
                if parse_err or args is None:
                    return tc.id, json.dumps({"error": parse_err or "invalid_json_arguments"}), False
                try:
                    result = execute_github_tool(self._github, name, args)
                    out = json.dumps(result, ensure_ascii=False)
                except Exception as e:
                    logger.exception("Tool execution failed")
                    out = json.dumps({"error": str(e)}, ensure_ascii=False)
                clipped, was_clipped = _clip_tool_output_for_context(out)
                return tc.id, clipped, was_clipped

            any_clipped = False
            if len(tool_calls) <= 1:
                for tc in tool_calls:
                    tid, content, clipped_flag = _run_one_tool(tc)
                    any_clipped = any_clipped or clipped_flag
                    self._messages.append({"role": "tool", "tool_call_id": tid, "content": content})
            else:
                max_workers = min(8, len(tool_calls))
                by_id: dict[str, tuple[str, bool]] = {}
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = {pool.submit(_run_one_tool, tc): tc.id for tc in tool_calls}
                    for fut in as_completed(futures):
                        tid, content, clipped_flag = fut.result()
                        by_id[tid] = (content, clipped_flag)
                for tc in tool_calls:
                    content, clipped_flag = by_id[tc.id]
                    any_clipped = any_clipped or clipped_flag
                    self._messages.append({"role": "tool", "tool_call_id": tc.id, "content": content})

            if any_clipped:
                self._step_log(
                    f"Step 3 (round {round_i + 1}): Pruned oversized tool JSON to ≤{_TOOL_SNIP_MAX} chars for the next LLM turn."
                )
            else:
                self._step_log(f"Step 3 (round {round_i + 1}): Tool payloads within size limits; feeding back to the model.")

        msg = (
            last_error
            or "Stopped after maximum tool rounds without a final answer. Increase max_tool_rounds or simplify the task."
        )
        self._sync_system_message()
        self._persist_if_chat()
        return {
            "answer": msg,
            "messages": self._messages,
            "usage": total_usage,
            "error": last_error,
        }


def run_query(user_query: str, **kwargs: Any) -> dict[str, Any]:
    """Convenience wrapper for scripts (single-turn)."""
    agent = GitHubResearchAgent(**kwargs)
    return agent.run_single(user_query)

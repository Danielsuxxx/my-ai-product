#!/usr/bin/env python3
"""
CLI entry: one-shot query, interactive multi-turn session, optional JSON trace for logs.

Streamlit or other UIs can import ``GitHubResearchAgent`` from ``agent_chatbot`` the same way.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap
import threading
import itertools
import time
from typing import Any

from agent_chatbot import GitHubResearchAgent
from prompt_engineering import cli_follow_up_tip, cli_welcome_banner, interactive_cli_hint

DEFAULT_QUERY = "Summarize the microsoft/vscode repository (stars, language, recent activity)."

# ==========================================
# Terminal Spinner for loading state 
# ==========================================
class Spinner:
    """A simple terminal spinner to show loading state in a background thread."""
    def __init__(self, message="AI is reasoning and fetching data, please wait..."):
        self.spinner = itertools.cycle(['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'])
        self.message = message
        self.running = False
        self.thread = None

    def spin(self):
        while self.running:
            # \033[96m is Cyan, \033[0m resets color
            sys.stdout.write(f"\r\033[96m{next(self.spinner)} {self.message}\033[0m")
            sys.stdout.flush()
            time.sleep(0.1)
        # Clear the line when stopped
        sys.stdout.write("\r\033[K") 

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self.spin, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join()
# ==========================================


def _configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.WARNING
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")


def _print_result(
    result: dict[str, Any],
    trace_json: bool,
    *,
    show_follow_up_tip: bool,
    skip_answer_body: bool = False,
) -> int:
    answer = result.get("answer", "").strip()
    if answer and not skip_answer_body:
        print("\n🤖 Assistant:\n")
        print(answer)
    if trace_json:
        print("\n--- trace (JSON) ---\n")
        print(json.dumps(result.get("messages", []), ensure_ascii=False, indent=2))
    if result.get("usage"):
        print("\n--- token usage ---\n", json.dumps(result["usage"], indent=2))
    if show_follow_up_tip and not result.get("error"):
        print("\n" + cli_follow_up_tip())
    if result.get("error"):
        print("\n--- error ---\n", result["error"], file=sys.stderr)
        return 1
    return 0


def _interactive_loop(trace_json: bool, show_banner: bool, *, stream: bool) -> int:
    if show_banner:
        print(cli_welcome_banner())
    print(interactive_cli_hint())
    
    agent = GitHubResearchAgent()
    exit_code = 0
    
    while True:
        try:
            line = input("\n🧑 You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            break
        if not line:
            print("(Empty input — type a question, or 'quit' to exit.)")
            continue
        low = line.lower()
        if low in ("quit", "exit", "q"):
            print("Goodbye.")
            break
        
        if stream:
            print("\n🤖 Assistant:\n", flush=True)

            def _on_delta(t: str) -> None:
                sys.stdout.write(t)
                sys.stdout.flush()

            def _on_phase(phase: str, detail: str) -> None:
                if phase == "llm":
                    sys.stderr.write(f"[agent] LLM {detail}\n")
                elif phase == "tools":
                    sys.stderr.write(f"[agent] Tools — {detail}\n")
                sys.stderr.flush()

            result = agent.chat(line, on_stream_delta=_on_delta, on_phase=_on_phase)
            print()
            code = _print_result(result, trace_json, show_follow_up_tip=True, skip_answer_body=True)
        else:
            spinner = Spinner()
            spinner.start()
            try:
                result = agent.chat(line)
            finally:
                spinner.stop()
            code = _print_result(result, trace_json, show_follow_up_tip=True)
        exit_code = max(exit_code, code)
    return exit_code


def main(argv: list[str] | None = None) -> int:
    epilog = textwrap.dedent(
        """
        Examples:
          python main.py "Top Python LLM repos by stars"
          python main.py --trace-json "Compare torvalds/linux and git/git"
          python main.py -i

        Memory & debugging:
          Multi-turn memory uses rolling summary; persisted to memory.json between runs
          (disable with AGENT_PERSIST_MEMORY=0). One-shot mode resets RAM only.
          Verbose agent steps: AGENT_STEP_LOG=1 python main.py -i
          Stream final answer tokens: python main.py --stream -i
        """
    ).strip()
    parser = argparse.ArgumentParser(
        description="GitHub Q&A via Azure OpenAI function calling (MSBA7035 Assignment 2).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=epilog,
    )
    parser.add_argument(
        "query",
        nargs="?",
        default=None,
        help="Natural-language question (one-shot). Ignored with -i.",
    )
    parser.add_argument(
        "-i",
        "--interactive",
        action="store_true",
        help="Multi-turn terminal chat (context is rolling-summarized when long).",
    )
    parser.add_argument(
        "--trace-json",
        action="store_true",
        help="Print full message trace after each answer (for submission logs).",
    )
    parser.add_argument(
        "--no-banner",
        action="store_true",
        help="Hide the welcome banner in interactive mode.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Debug logging.")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Stream final-answer tokens to stdout; show llm/tools phases on stderr. Disables spinner.",
    )
    args = parser.parse_args(argv)

    _configure_logging(args.verbose)

    if args.interactive:
        return _interactive_loop(args.trace_json, show_banner=not args.no_banner, stream=args.stream)

    query = args.query if args.query is not None else DEFAULT_QUERY
    print("Running one-shot query. Tip: use -i for follow-up questions; use --trace-json for logs.\n")
    agent = GitHubResearchAgent()

    if args.stream:
        print("\n🤖 Assistant:\n", flush=True)

        def _osd(t: str) -> None:
            sys.stdout.write(t)
            sys.stdout.flush()

        def _op(phase: str, detail: str) -> None:
            if phase == "llm":
                sys.stderr.write(f"[agent] LLM {detail}\n")
            elif phase == "tools":
                sys.stderr.write(f"[agent] Tools — {detail}\n")
            sys.stderr.flush()

        result = agent.run_single(query, on_stream_delta=_osd, on_phase=_op)
        print()
        return _print_result(result, args.trace_json, show_follow_up_tip=False, skip_answer_body=True)

    spinner = Spinner("AI is processing the one-shot query...")
    spinner.start()
    try:
        result = agent.run_single(query)
    finally:
        spinner.stop()

    return _print_result(result, args.trace_json, show_follow_up_tip=False)


if __name__ == "__main__":
    sys.exit(main())
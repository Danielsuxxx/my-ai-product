"""
LLM tool definitions (JSON Schema) and the GitHub REST execution layer.

Only the two assignment endpoints are used:
- GET https://api.github.com/search/repositories
- GET https://api.github.com/repos/{owner}/{repo}
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Optional

import requests

logger = logging.getLogger(__name__)

GITHUB_SEARCH_URL = "https://api.github.com/search/repositories"
GITHUB_REPO_URL = "https://api.github.com/repos/{owner}/{repo}"

# --- JSON tool schemas (Azure OpenAI / OpenAI function calling) ---

GITHUB_TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_github_repositories",
            "description": (
                "Search GitHub repositories using the public search API. Use this for exploratory "
                "or fuzzy queries (topics, languages, keywords). "
                "Do NOT use this when the user already specified an exact owner/repo pair "
                "(use get_repository_metadata instead). "
                "Translate natural language into GitHub search syntax when helpful "
                "(e.g. language:python, topic:machine-learning, stars:>100)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "q": {
                        "type": "string",
                        "description": "GitHub search query string (the q parameter).",
                    },
                    "sort": {
                        "type": "string",
                        "enum": ["stars", "forks", "updated"],
                        "description": "Optional sort field for results.",
                    },
                    "order": {
                        "type": "string",
                        "enum": ["asc", "desc"],
                        "description": "Optional sort order.",
                    },
                    "per_page": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 30,
                        "description": "How many repositories to return (capped for token efficiency).",
                    },
                },
                "required": ["q"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_repository_metadata",
            "description": (
                "Fetch canonical metadata for one repository when the owner and name are known, "
                "e.g. 'microsoft/vscode' → owner=microsoft, repo=vscode. "
                "For comparing multiple repositories, call this tool once per repository "
                "(parallel tool calls are supported)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "owner": {
                        "type": "string",
                        "description": "Repository owner (user or organization).",
                    },
                    "repo": {
                        "type": "string",
                        "description": "Repository name without the owner prefix.",
                    },
                },
                "required": ["owner", "repo"],
            },
        },
    },
]

# --- Response pruning (reduce token load for the next LLM turn) ---

_REPO_SUMMARY_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "name",
        "full_name",
        "description",
        "html_url",
        "language",
        "stargazers_count",
        "forks_count",
        "open_issues_count",
        "watchers_count",
        "created_at",
        "updated_at",
        "pushed_at",
        "topics",
        "default_branch",
        "archived",
        "disabled",
        "fork",
        "private",
        "size",
    }
)


def normalize_repo_dict(raw: dict[str, Any]) -> dict[str, Any]:
    """Keep a compact subset of fields for tool outputs shown to the model."""
    return {k: raw[k] for k in _REPO_SUMMARY_KEYS if k in raw}


def _parse_reset_ts(response: requests.Response) -> Optional[int]:
    reset = response.headers.get("x-ratelimit-reset")
    if reset is None:
        return None
    try:
        return int(reset)
    except ValueError:
        return None


class GitHubAPIError(Exception):
    """Raised when GitHub returns an error after retries are exhausted."""

    def __init__(self, message: str, status_code: Optional[int] = None, body: Optional[str] = None):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class GitHubClient:
    """HTTP client with bounded retries on rate-limit responses."""

    def __init__(
        self,
        token: Optional[str] = None,
        max_retries: int = 5,
        user_agent: str = "MSBA7035-GitHub-Agent/1.0",
        session: Optional[requests.Session] = None,
        request_impl: Optional[Callable[..., requests.Response]] = None,
    ):
        self._token = (token or "").strip() or None
        self._max_retries = max(1, max_retries)
        self._user_agent = user_agent
        self._session = session or requests.Session()
        self._request_impl = request_impl or self._session.request

    def _headers(self) -> dict[str, str]:
        h = {
            "Accept": "application/vnd.github+json",
            "User-Agent": self._user_agent,
            "X-GitHub-Api-Version": "2022-11-28",
        }
        if self._token:
            h["Authorization"] = f"Bearer {self._token}"
        return h

    def _sleep_for_rate_limit(self, response: requests.Response, attempt: int) -> None:
        reset_ts = _parse_reset_ts(response)
        now = int(time.time())
        if reset_ts is not None and reset_ts > now:
            wait = max(0, reset_ts - now) + 2
        else:
            wait = min(60, 2**attempt)
        logger.warning("GitHub rate limit; sleeping %ss before retry", wait)
        time.sleep(wait)

    def _request(self, method: str, url: str, **kwargs: Any) -> requests.Response:
        last_response: Optional[requests.Response] = None
        for attempt in range(self._max_retries):
            resp = self._request_impl(method, url, headers=self._headers(), timeout=60, **kwargs)
            last_response = resp
            if resp.status_code == 429:
                if attempt + 1 >= self._max_retries:
                    break
                self._sleep_for_rate_limit(resp, attempt)
                continue
            if resp.status_code == 403:
                remaining = resp.headers.get("x-ratelimit-remaining")
                if remaining == "0" and attempt + 1 < self._max_retries:
                    self._sleep_for_rate_limit(resp, attempt)
                    continue
                return resp
            return resp
        assert last_response is not None
        return last_response

    def search_repositories(
        self,
        q: str,
        sort: Optional[str] = None,
        order: Optional[str] = None,
        per_page: int = 10,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"q": q, "per_page": max(1, min(100, int(per_page)))}
        if sort:
            params["sort"] = sort
        if order:
            params["order"] = order
        r = self._request("GET", GITHUB_SEARCH_URL, params=params)
        if not r.ok:
            raise GitHubAPIError(
                f"GitHub search failed: {r.status_code}",
                status_code=r.status_code,
                body=r.text[:2000],
            )
        data = r.json()
        items = [normalize_repo_dict(x) for x in data.get("items", [])]
        return {
            "total_count": data.get("total_count"),
            "incomplete_results": data.get("incomplete_results"),
            "items": items,
        }

    def get_repository(self, owner: str, repo: str) -> dict[str, Any]:
        owner = owner.strip().strip("/")
        repo = repo.strip().strip("/")
        url = GITHUB_REPO_URL.format(owner=owner, repo=repo)
        r = self._request("GET", url)
        if not r.ok:
            raise GitHubAPIError(
                f"GitHub repo lookup failed: {r.status_code}",
                status_code=r.status_code,
                body=r.text[:2000],
            )
        return normalize_repo_dict(r.json())

    def get_repositories_parallel(self, repos: list[tuple[str, str]]) -> list[dict[str, Any]]:
        results: list[Optional[dict[str, Any]]] = [None] * len(repos)

        def _job(idx: int, own: str, name: str) -> tuple[int, dict[str, Any]]:
            try:
                return idx, self.get_repository(own, name)
            except GitHubAPIError as e:
                return idx, {
                    "error": str(e),
                    "status_code": e.status_code,
                    "owner": own,
                    "repo": name,
                }

        with ThreadPoolExecutor(max_workers=min(8, max(1, len(repos)))) as pool:
            futures = {pool.submit(_job, i, o, n): i for i, (o, n) in enumerate(repos)}
            for fut in as_completed(futures):
                idx, payload = fut.result()
                results[idx] = payload
        return [x for x in results if x is not None]


def hint_for_github_error(status: Optional[int]) -> str:
    """Short guidance returned to the model when a GitHub call fails."""
    if status == 401:
        return (
            "Authentication failed. Set a valid GITHUB_TOKEN in .env for higher quotas or private data."
        )
    if status == 403:
        return "Forbidden — often secondary rate limit or token scope. Wait or verify token permissions."
    if status == 404:
        return "Repository not found. Check owner/repo spelling."
    if status == 429:
        return "Rate limited by GitHub even after backoff. Wait until the quota resets."
    return "See GitHub API documentation for this status code."


def execute_github_tool(github: GitHubClient, name: str, args: dict[str, Any]) -> Any:
    """Run one tool by name; returns JSON-serializable data for the LLM."""
    if name == "search_github_repositories":
        q = args.get("q", "")
        sort = args.get("sort")
        order = args.get("order")
        per_page = int(args.get("per_page") or 10)
        per_page = max(1, min(30, per_page))
        try:
            return github.search_repositories(q=q, sort=sort, order=order, per_page=per_page)
        except GitHubAPIError as e:
            return {"error": str(e), "status_code": e.status_code, "hint": hint_for_github_error(e.status_code)}

    if name == "get_repository_metadata":
        owner = args.get("owner", "")
        repo = args.get("repo", "")
        try:
            return github.get_repository(owner, repo)
        except GitHubAPIError as e:
            return {"error": str(e), "status_code": e.status_code, "hint": hint_for_github_error(e.status_code)}

    return {"error": f"unknown_tool:{name}"}

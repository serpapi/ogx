# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import json
from typing import Any, cast

import httpx2
from pydantic import SecretStr

from ogx.core.request_headers import NeedsRequestProviderData
from ogx.web_search import WebSearch, WebSearchResult, WebSearchSource
from ogx_api import ProviderSpec, ToolDef

from .config import SerpApiSearchConfig


class SerpApiSearchWebSearchImpl(WebSearch, NeedsRequestProviderData):
    """Web search backend using SerpApi's Google Light engine."""

    _SEARCH_URL = "https://serpapi.com/search.json"
    _CONTEXT_SIZE_TO_COUNT = {"low": 3, "medium": 5, "high": 10}
    _HTTP_ERRORS = {
        401: "the API key is missing or invalid",
        403: "the API key or account is not allowed to search",
        429: "the rate limit or search quota was reached",
    }

    # Automatically set by the resolver when instantiating the provider.
    __provider_id__: str
    __provider_spec__: ProviderSpec

    def __init__(self, config: SerpApiSearchConfig) -> None:
        self.config = config
        self._client: httpx2.AsyncClient | None = None

    async def initialize(self) -> None:
        self._client = httpx2.AsyncClient(timeout=self.config.to_httpx_timeout(), follow_redirects=False)

    async def shutdown(self) -> None:
        if self._client:
            await self._client.aclose()
            self._client = None

    def available_providers(self) -> list[str]:
        return [self.__provider_id__]

    async def is_available(self) -> bool:
        return self._get_api_key() is not None

    def _get_api_key(self) -> SecretStr | None:
        provider_data = self.get_request_provider_data(quiet=True)
        if provider_data and provider_data.serpapi_search_api_key:
            return cast(SecretStr, provider_data.serpapi_search_api_key)
        return self.config.api_key or None

    async def tool_def(self, provider_id: str | None = None) -> ToolDef:
        return ToolDef(
            name="web_search",
            description="Search the web for information",
            input_schema={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "The query to search for"}},
                "required": ["query"],
            },
        )

    async def search(
        self,
        provider_id: str | None,
        query: str,
        *,
        search_context_size: str | None = None,
        allowed_domains: list[str] | None = None,
        user_location: dict[str, Any] | None = None,
    ) -> WebSearchResult:
        if allowed_domains:
            site_filter = " OR ".join(f"site:{domain}" for domain in allowed_domains)
            query = f"{query} ({site_filter})"

        params = {"engine": "google_light", "q": query}
        if user_location and user_location.get("country"):
            params["gl"] = str(user_location["country"]).lower()

        rows = await self._search_page(params)
        result_limit = self._CONTEXT_SIZE_TO_COUNT.get(search_context_size or "", self.config.max_results)
        results = []
        sources = []
        for row in rows[:result_limit]:
            url = row.get("link")
            results.append({"title": row.get("title", ""), "url": url, "content": row.get("snippet", "")})
            if isinstance(url, str) and url:
                sources.append(WebSearchSource(url=url))

        return WebSearchResult(content=json.dumps({"query": query, "results": results}), query=query, sources=sources)

    async def _search_page(self, params: dict[str, str]) -> list[dict[str, Any]]:
        client = self._client
        if client is None:
            raise RuntimeError("Failed to query SerpApi: provider not initialized.")
        api_key = self._get_api_key()
        if not api_key:
            raise RuntimeError("Failed to query SerpApi: the API key is missing.")

        result = await self._fetch(client, params, api_key)
        if isinstance(result, str):
            raise RuntimeError(f"Failed to query SerpApi: {result}.")
        return result

    async def _fetch(
        self, client: httpx2.AsyncClient, params: dict[str, str], api_key: SecretStr
    ) -> list[dict[str, Any]] | str:
        # HTTP Core's target extension sets the path sent on the wire without
        # putting the key in the request URL that HTTPX logs.
        target = httpx2.URL(self._SEARCH_URL, params={**params, "api_key": api_key.get_secret_value()}).raw_path
        try:
            response = await client.get(
                self._SEARCH_URL,
                params=params,
                headers={"Accept": "application/json", "User-Agent": "ogx"},
                extensions={"target": target},
            )
        except httpx2.HTTPError as exc:
            # Raise in the caller so the original exception (and request) isn't chained.
            return type(exc).__name__

        if response.is_redirect:
            return "redirects are not allowed"
        if not response.is_success:
            return self._HTTP_ERRORS.get(response.status_code, f"HTTP {response.status_code}")

        try:
            payload = response.json()
        except ValueError:
            return "invalid JSON response"
        if not isinstance(payload, dict):
            return "invalid JSON response"
        if "error" in payload:
            error = payload["error"]
            if isinstance(error, str) and "hasn't returned any results" in error:
                return []
            return "the service returned an error"
        rows = payload.get("organic_results", [])
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            return "invalid JSON response"
        return rows

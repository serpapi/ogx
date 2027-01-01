# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any
from urllib.parse import parse_qs, urlsplit

import httpx2
import pytest
from pydantic import SecretStr

from ogx.core.request_headers import RequestProviderDataContext
from ogx.providers.registry.web_search import available_providers
from ogx.providers.remote.web_search.serpapi_search import get_adapter_impl
from ogx.providers.remote.web_search.serpapi_search.config import SerpApiSearchConfig
from ogx.providers.remote.web_search.serpapi_search.serpapi_search import SerpApiSearchWebSearchImpl

_TEST_KEY = "serpapi-test+key"
_ENCODED_KEY = "serpapi-test%2Bkey"

type SearchServer = tuple[list[str], list[bytes]]


@pytest.fixture
async def serpapi_search() -> AsyncIterator[SerpApiSearchWebSearchImpl]:
    impl = await get_adapter_impl(SerpApiSearchConfig(api_key=SecretStr(_TEST_KEY), max_results=2), {})
    impl.__provider_spec__ = next(
        spec for spec in available_providers() if spec.provider_type == "remote::serpapi-search"
    )
    try:
        yield impl
    finally:
        await impl.shutdown()


@pytest.fixture
async def search_server(monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[SearchServer]:
    requests: list[str] = []
    responses: list[bytes] = []

    async def handle_request(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            request = await reader.readuntil(b"\r\n\r\n")
            requests.append(request.decode("ascii").split(" ")[1])
            writer.write(responses.pop(0))
            await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    async with await asyncio.start_server(handle_request, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setattr(SerpApiSearchWebSearchImpl, "_SEARCH_URL", f"http://127.0.0.1:{port}/search.json")
        yield requests, responses


def _response(status: int, payload: dict[str, Any], headers: str = "") -> bytes:
    body = json.dumps(payload).encode()
    return (
        f"HTTP/1.1 {status} Test\r\nContent-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\nConnection: close\r\n{headers}\r\n".encode()
        + body
    )


async def test_search_sends_query_and_trims_results(
    serpapi_search: SerpApiSearchWebSearchImpl, search_server: SearchServer, caplog: pytest.LogCaptureFixture
) -> None:
    requests, responses = search_server
    observed: list[httpx2.Request] = []

    async def capture_request(response: httpx2.Response) -> None:
        observed.append(response.request)

    assert serpapi_search._client is not None
    serpapi_search._client.event_hooks["response"].append(capture_request)
    responses.append(
        _response(
            200,
            {
                "organic_results": [
                    {"title": "First", "link": "https://example.com/1", "snippet": "Example"},
                    {"title": "Second", "link": "https://example.com/2"},
                    {"title": "Third", "link": "https://example.com/3"},
                ]
            },
        )
    )
    with caplog.at_level("INFO", logger="httpx2"):
        result = await serpapi_search.search(
            None, "docs", allowed_domains=["example.com", "example.net"], user_location={"country": "GB"}
        )

    query = "docs (site:example.com OR site:example.net)"
    target = urlsplit(requests[0])
    assert target.path == "/search.json"
    assert parse_qs(target.query) == {
        "engine": ["google_light"],
        "q": [query],
        "api_key": [_TEST_KEY],
        "gl": ["gb"],
    }
    assert "HTTP Request: GET" in caplog.text
    assert "api_key" not in caplog.text
    assert _TEST_KEY not in caplog.text
    assert _ENCODED_KEY not in caplog.text
    assert "api_key" not in observed[0].url.params
    assert result.query == query
    assert json.loads(result.content) == {
        "query": query,
        "results": [
            {"title": "First", "url": "https://example.com/1", "content": "Example"},
            {"title": "Second", "url": "https://example.com/2", "content": ""},
        ],
    }
    assert [source.url for source in result.sources] == ["https://example.com/1", "https://example.com/2"]


async def test_provider_data_overrides_config_key(
    serpapi_search: SerpApiSearchWebSearchImpl, search_server: SearchServer
) -> None:
    requests, responses = search_server
    responses.append(_response(200, {}))
    with RequestProviderDataContext({"serpapi_search_api_key": "override-key"}):
        await serpapi_search.search(None, "q")
    assert parse_qs(urlsplit(requests[0]).query)["api_key"] == ["override-key"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"error": "Google Light hasn't returned any results for this query."},
        {"error": "Google hasn't returned any results for this query."},
    ],
)
async def test_empty_results(
    serpapi_search: SerpApiSearchWebSearchImpl, search_server: SearchServer, payload: dict[str, Any]
) -> None:
    _, responses = search_server
    responses.append(_response(200, payload))
    result = await serpapi_search.search(None, "no results")
    assert json.loads(result.content) == {"query": "no results", "results": []}
    assert result.sources == []


@pytest.mark.parametrize(
    ("status", "message"),
    [
        (200, "the service returned an error"),
        (401, "the API key is missing or invalid"),
        (403, "the API key or account is not allowed"),
        (429, "the rate limit or search quota was reached"),
        (503, "HTTP 503"),
    ],
)
async def test_errors_do_not_expose_key(
    serpapi_search: SerpApiSearchWebSearchImpl,
    search_server: SearchServer,
    status: int,
    message: str,
) -> None:
    _, responses = search_server
    responses.append(_response(status, {"error": _TEST_KEY}))
    with pytest.raises(RuntimeError, match=message) as exc_info:
        await serpapi_search.search(None, "q")
    assert exc_info.value.__context__ is None
    assert _TEST_KEY not in str(exc_info.value)
    assert _ENCODED_KEY not in str(exc_info.value)


async def test_transport_error_does_not_chain_request(
    serpapi_search: SerpApiSearchWebSearchImpl, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def disconnect(_transport: httpx2.AsyncHTTPTransport, request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout(f"connection failed for {request.extensions['target']!r}", request=request)

    monkeypatch.setattr(httpx2.AsyncHTTPTransport, "handle_async_request", disconnect)
    with pytest.raises(RuntimeError, match=r"SerpApi: ReadTimeout\.") as exc_info:
        await serpapi_search.search(None, "q")
    assert exc_info.value.__context__ is None
    assert _ENCODED_KEY not in str(exc_info.value)


async def test_does_not_follow_redirect(
    serpapi_search: SerpApiSearchWebSearchImpl, search_server: SearchServer
) -> None:
    requests, responses = search_server
    responses.extend([_response(302, {}, headers="Location: /capture\r\n"), _response(200, {})])
    with pytest.raises(RuntimeError, match="redirects are not allowed"):
        await serpapi_search.search(None, "q")
    assert len(requests) == 1

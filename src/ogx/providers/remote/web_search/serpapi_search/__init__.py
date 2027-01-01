# Copyright (c) The OGX Contributors.
# All rights reserved.
#
# This source code is licensed under the terms described in the LICENSE file in
# the root directory of this source tree.

from typing import Any

from pydantic import BaseModel, SecretStr

from ogx_api import Api

from .config import SerpApiSearchConfig
from .serpapi_search import SerpApiSearchWebSearchImpl


class SerpApiSearchProviderDataValidator(BaseModel):
    """Validator for per-request SerpApi credentials."""

    serpapi_search_api_key: SecretStr


async def get_adapter_impl(config: SerpApiSearchConfig, _deps: dict[Api, Any]) -> SerpApiSearchWebSearchImpl:
    impl = SerpApiSearchWebSearchImpl(config)
    await impl.initialize()
    return impl

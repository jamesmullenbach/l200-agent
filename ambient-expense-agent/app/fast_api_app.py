# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import contextlib
import functools
import os
from collections.abc import AsyncIterator

import aiohttp
from a2a.server.tasks import InMemoryTaskStore
from dotenv import load_dotenv
from fastapi import FastAPI
from google.adk.cli.fast_api import get_fast_api_app
from google.adk.runners import Runner

from app.app_utils import services
from app.app_utils.a2a import attach_a2a_routes
from app.app_utils.reasoning_engine_adapter import (
    attach_reasoning_engine_routes,
)

load_dotenv()

# Exact hosts, not 169.254.0.0/16: Python's proxy_bypass (used by aiohttp)
# ignores CIDR ranges, and only the metadata server should skip the gateway.
_AGENT_GATEWAY_NO_PROXY_HOSTS = (
    "169.254.169.254",
    "metadata.google.internal",
    "127.0.0.1",
    "localhost",
)


def _configure_agent_gateway() -> None:
    """Default aiohttp to HTTPS_PROXY, keeping metadata and loopback direct."""
    existing: list[str] = []
    for var in ("NO_PROXY", "no_proxy"):
        for raw in os.environ.get(var, "").split(","):
            if entry := raw.strip():
                existing.append(entry)
    # Appending to "*" breaks Python's wildcard bypass; sync lowercase no_proxy
    # too because urllib ignores NO_PROXY whenever no_proxy is set on POSIX.
    merged = (
        "*"
        if "*" in existing
        else ",".join(dict.fromkeys([*existing, *_AGENT_GATEWAY_NO_PROXY_HOSTS]))
    )
    os.environ["NO_PROXY"] = merged
    if "no_proxy" in os.environ:
        os.environ["no_proxy"] = merged

    # aiohttp defaults trust_env=False, so sessions that leave it unset (e.g.
    # google-auth's async transport) would bypass the Agent Gateway egress proxy.
    # Callers that pass trust_env=False explicitly keep their choice.
    aiohttp.ClientSession.__init__ = functools.partialmethod(
        aiohttp.ClientSession.__init__, trust_env=True
    )


_configure_agent_gateway()
allow_origins = (
    os.getenv("ALLOW_ORIGINS", "").split(",") if os.getenv("ALLOW_ORIGINS") else None
)
otel_to_cloud = os.environ.get(
    "GOOGLE_CLOUD_AGENT_ENGINE_ENABLE_TELEMETRY", ""
).lower() in ("true", "1")

AGENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    from app.agent import app as adk_app
    from app.agent import root_agent

    runner = Runner(
        app=adk_app,
        session_service=services.get_session_service(),
        artifact_service=services.get_artifact_service(),
        auto_create_session=True,
    )
    app.state.runner = runner
    app.state.agent_app_name = adk_app.name
    await attach_a2a_routes(
        app,
        agent=root_agent,
        runner=runner,
        task_store=InMemoryTaskStore(),
        rpc_path=f"/a2a/{adk_app.name}",
    )
    yield


app: FastAPI = get_fast_api_app(
    agents_dir=AGENT_DIR,
    web=True,
    artifact_service_uri=services.ARTIFACT_SERVICE_URI,
    allow_origins=allow_origins,
    session_service_uri=services.SESSION_SERVICE_URI,
    otel_to_cloud=otel_to_cloud,
    lifespan=lifespan,
)
app.title = "ambient-expense-agent"
app.description = "API for interacting with the Agent ambient-expense-agent"

# Proxy routes so the Google Cloud console playground (reasoning_engine SDK) can
# talk to this agent alongside the native adk_api routes.
attach_reasoning_engine_routes(app)


# Main execution
if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)

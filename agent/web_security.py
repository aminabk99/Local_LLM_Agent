"""Request guard shared by the chat server and the streaming server.

Both servers can run shell commands and neither has a login, so any request
that did not come from this machine's own pages has to be refused *before* the
agent starts. CORS alone does not do that: it only stops a browser from reading
the response, not from sending the request.

Two checks:
  - Host must be a known local name (blocks DNS rebinding).
  - Origin, when a browser sends one, must be this server or a listed origin
    (blocks other websites from driving the agent).

This is not a login. Anyone who can reach the port with a non-browser client can
still use the agent, so keep the servers bound to 127.0.0.1.
"""

from __future__ import annotations

import os
from urllib.parse import urlsplit

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

_DEFAULT_HOSTS = "localhost,127.0.0.1,::1"


def _env_list(name: str, default: str) -> list[str]:
    return [v.strip() for v in os.getenv(name, default).split(",") if v.strip()]


def _hostname(netloc: str) -> str:
    try:
        return (urlsplit(f"//{netloc}").hostname or "").lower()
    except ValueError:
        return ""


def is_request_allowed(
    host: str, origin: str | None, allowed_hosts: list[str], allowed_origins: list[str]
) -> bool:
    if _hostname(host) not in allowed_hosts:
        return False
    if origin is None or origin in allowed_origins:
        return True
    return urlsplit(origin).netloc.lower() == host.lower()


def protect(app: FastAPI, default_origins: str) -> None:
    """Add the Host/Origin guard and a matching CORS policy to `app`.

    AGENT_CORS_ORIGINS and AGENT_ALLOWED_HOSTS (comma separated) override the
    localhost-only defaults.
    """
    origins = _env_list("AGENT_CORS_ORIGINS", default_origins)
    hosts = [h.lower() for h in _env_list("AGENT_ALLOWED_HOSTS", _DEFAULT_HOSTS)]

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        if not is_request_allowed(
            request.headers.get("host", ""), request.headers.get("origin"), hosts, origins
        ):
            return JSONResponse({"detail": "Request refused: untrusted host or origin."}, status_code=403)
        return await call_next(request)

    app.add_middleware(
        CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"]
    )

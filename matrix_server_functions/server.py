from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Tuple
from urllib.parse import urlparse

import httpx
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("matrix-homeserver")

DEFAULT_TIMEOUT_S = 5.0
USER_AGENT = "matrix-hs-mcp/0.1.0"

def _normalize_base_url(homeserver: str) -> str:
    hs = homeserver.strip()

    if "://" not in hs:
        hs = f"https://{hs}"

    parsed = urlparse(hs)
    scheme = parsed.scheme or "https"
    netloc = parsed.netloc or parsed.path
    return f"{scheme}://{netloc}".rstrip("/")


def _extract_host(homeserver: str) -> str:
    hs = homeserver.strip()
    if "://" not in hs:
        return hs.split("/")[0]
    parsed = urlparse(hs)
    return (parsed.netloc or parsed.path).split("/")[0]


async def _get_json(
    client: httpx.AsyncClient,
    url: str,
    timeout_s: float,
) -> Tuple[Dict[str, Any] | None, float, int | None, str | None]:
    start = time.perf_counter()
    status_code: int | None = None
    error_str: str | None = None
    data: Dict[str, Any] | None

    try:
        resp = await client.get(
            url,
            timeout=timeout_s,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
        )
        status_code = resp.status_code
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        data = None
        error_str = repr(e)

    end = time.perf_counter()
    latency_ms = (end - start) * 1000.0
    return data, latency_ms, status_code, error_str


def _msc_to_unstable_key(msc: str) -> str:
    m = msc.strip()
    if m.startswith("org.matrix."):
        return m
    if m.startswith("msc"):
        return f"org.matrix.{m}"
    return f"org.matrix.msc{m}"

@mcp.tool()
async def matrix_well_known_server(
    homeserver: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> str:
    host = _extract_host(homeserver)
    url = f"https://{host}/.well-known/matrix/server"

    async with httpx.AsyncClient() as client:
        data, latency_ms, status_code, error_str = await _get_json(
            client, url, timeout_s
        )

    m_server = None
    if isinstance(data, dict):
        m_server = data.get("m.server")

    result: Dict[str, Any] = {
        "homeserver": homeserver,
        "request_url": url,
        "status_code": status_code,
        "latency_ms": latency_ms,
        "error": error_str,
        "raw": data,
        "parsed": {
            "m_server": m_server,
        },
    }
    return json.dumps(result, indent=2, ensure_ascii=False)


@mcp.tool()
async def matrix_client_versions(
    homeserver: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> str:
    base = _normalize_base_url(homeserver)
    url = f"{base}/_matrix/client/versions"

    async with httpx.AsyncClient() as client:
        data, latency_ms, status_code, error_str = await _get_json(
            client, url, timeout_s
        )

    versions = []
    unstable_features: Dict[str, Any] = {}
    if isinstance(data, dict):
        versions = data.get("versions") or []
        unstable_features = data.get("unstable_features") or {}

    result: Dict[str, Any] = {
        "homeserver": homeserver,
        "base_url": base,
        "request_url": url,
        "status_code": status_code,
        "latency_ms": latency_ms,
        "error": error_str,
        "versions": versions,
        "unstable_features": unstable_features,
        "raw": data,
    }
    return json.dumps(result, indent=2, ensure_ascii=False)


@mcp.tool()
async def matrix_hs_capabilities_from_versions(
    homeserver: str,
    mscs: List[str],
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> str:
    base = _normalize_base_url(homeserver)
    url = f"{base}/_matrix/client/versions"

    async with httpx.AsyncClient() as client:
        data, latency_ms, status_code, error_str = await _get_json(
            client, url, timeout_s
        )

    unstable_features: Dict[str, Any] = {}
    versions: List[str] = []
    if isinstance(data, dict):
        unstable_features = data.get("unstable_features") or {}
        versions = data.get("versions") or []

    msc_results: List[Dict[str, Any]] = []
    for m in mscs:
        key = _msc_to_unstable_key(m)
        raw_val = unstable_features.get(key)
        supported = bool(raw_val)
        msc_results.append(
            {
                "requested": m,
                "unstable_key": key,
                "supported": supported,
                "raw_value": raw_val,
            }
        )

    result: Dict[str, Any] = {
        "homeserver": homeserver,
        "base_url": base,
        "request_url": url,
        "request_status": {
            "status_code": status_code,
            "latency_ms": latency_ms,
            "error": error_str,
        },
        "matrix_versions": versions,
        "msc_checks": msc_results,
        "unstable_features": unstable_features,
        "raw": data,
    }
    return json.dumps(result, indent=2, ensure_ascii=False)


@mcp.tool()
async def matrix_federation_version(
    homeserver: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> str:
    base = _normalize_base_url(homeserver)
    url = f"{base}/_matrix/federation/v1/version"

    async with httpx.AsyncClient() as client:
        data, latency_ms, status_code, error_str = await _get_json(
            client, url, timeout_s
        )

    server_info = None
    name = None
    if isinstance(data, dict):
        server_info = data.get("server")
        name = data.get("name")

    result: Dict[str, Any] = {
        "homeserver": homeserver,
        "base_url": base,
        "request_url": url,
        "status_code": status_code,
        "latency_ms": latency_ms,
        "error": error_str,
        "server": server_info,
        "name": name,
        "raw": data,
    }
    return json.dumps(result, indent=2, ensure_ascii=False)


@mcp.tool()
async def matrix_hs_health_check(
    homeserver: str,
    timeout_s: float = DEFAULT_TIMEOUT_S,
) -> str:
    host = _extract_host(homeserver)
    well_known_url = f"https://{host}/.well-known/matrix/server"
    base = _normalize_base_url(homeserver)
    client_versions_url = f"{base}/_matrix/client/versions"
    fed_version_url = f"{base}/_matrix/federation/v1/version"

    async with httpx.AsyncClient() as client:
        wk_data, wk_latency, wk_status, wk_err = await _get_json(
            client, well_known_url, timeout_s
        )
        client_data, client_latency, client_status, client_err = await _get_json(
            client, client_versions_url, timeout_s
        )
        fed_data, fed_latency, fed_status, fed_err = await _get_json(
            client, fed_version_url, timeout_s
        )

    if client_data is not None and client_err is None:
        overall_status = "ok"
    elif client_status and 500 <= client_status < 600:
        overall_status = "down"
    else:
        overall_status = "degraded"

    result: Dict[str, Any] = {
        "homeserver": homeserver,
        "base_url": base,
        "status": overall_status,
        "checks": {
            "well_known": {
                "url": well_known_url,
                "status_code": wk_status,
                "latency_ms": wk_latency,
                "error": wk_err,
                "raw": wk_data,
            },
            "client_versions": {
                "url": client_versions_url,
                "status_code": client_status,
                "latency_ms": client_latency,
                "error": client_err,
                "raw": client_data,
            },
            "federation_version": {
                "url": fed_version_url,
                "status_code": fed_status,
                "latency_ms": fed_latency,
                "error": fed_err,
                "raw": fed_data,
            },
        },
    }
    return json.dumps(result, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    mcp.run(transport="stdio")

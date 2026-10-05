"""Stateless MCP over HTTP for a private, allowlisted Runpod account.

AWS Lambda HTTP API v2 entry point. Cognito handles login and PKCE; this service
verifies access tokens and never exposes the Runpod credential to the chat client.
"""

import base64
import json
import os
import re
from functools import lru_cache
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, Request, build_opener

READ = "runpod/read"
WRITE = "runpod/write"
VERSIONS = ("2025-03-26", "2025-06-18", "2025-11-25")
ID = {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,128}$"}


def tool(name, description, properties=None, required=None, write=False):
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties or {},
            "required": required or [],
            "additionalProperties": False,
        },
        "annotations": {
            "readOnlyHint": not write,
            "destructiveHint": write,
            "idempotentHint": not write,
            "openWorldHint": True,
        },
        "securitySchemes": [{"type": "oauth2", "scopes": [WRITE if write else READ]}],
    }


TOOLS = [
    tool(
        "list_pods",
        "List allowed Pods and hourly prices; omits environment variables and credentials.",
    ),
    tool(
        "stop_pod",
        "Stop an allowed Pod. Interrupts running work; confirm results are saved first.",
        {"pod_id": ID},
        ["pod_id"],
        write=True,
    ),
    tool("list_endpoints", "List the Serverless endpoint IDs this interface may use."),
    tool(
        "endpoint_health",
        "Get worker and queue statistics for an allowed endpoint.",
        {"endpoint_id": ID},
        ["endpoint_id"],
    ),
    tool(
        "submit_job",
        "Submit one asynchronous job to an approved existing worker. Incurs Runpod compute charges. Do not retry an uncertain submission; it may already be running. Research experiments must pass a pilot before full runs.",
        {
            "endpoint_id": ID,
            "input": {"type": "object"},
            "timeout_seconds": {"type": "integer", "minimum": 5, "maximum": 900},
        },
        ["endpoint_id", "input"],
        write=True,
    ),
    tool(
        "job_status",
        "Read job status and output. Runpod output expires 30 minutes after completion; workers must persist research artifacts separately.",
        {"endpoint_id": ID, "job_id": ID},
        ["endpoint_id", "job_id"],
    ),
    tool(
        "cancel_job",
        "Cancel a queued or running job on an approved endpoint.",
        {"endpoint_id": ID, "job_id": ID},
        ["endpoint_id", "job_id"],
        write=True,
    ),
]


def allowed(kind):
    return {
        item.strip() for item in os.environ.get(f"ALLOWED_{kind}", "").split(",") if item.strip()
    }


def check_id(value, kind=None):
    if not isinstance(value, str) or not re.fullmatch(ID["pattern"], value):
        raise ValueError("Invalid resource ID")
    if kind and value not in allowed(kind):
        raise ValueError("Resource is not in the interface allowlist")
    return value


@lru_cache(maxsize=1)
def jwks():
    import jwt

    return jwt.PyJWKClient(os.environ["COGNITO_ISSUER"] + "/.well-known/jwks.json")


def authenticate(headers):
    import jwt

    auth = headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        raise ValueError("Missing bearer token")
    token = auth[7:]
    claims = jwt.decode(
        token,
        jwks().get_signing_key_from_jwt(token).key,
        algorithms=["RS256"],
        issuer=os.environ["COGNITO_ISSUER"],
        audience=os.environ["PUBLIC_URL"] + "/mcp",
        options={"require": ["exp", "iat", "sub", "iss", "aud", "client_id", "token_use"]},
    )
    if claims["token_use"] != "access" or claims["client_id"] != os.environ["COGNITO_CLIENT_ID"]:
        raise ValueError("Wrong token type or client")
    if claims["sub"] not in allowed("SUBJECTS"):
        raise ValueError("User is not authorized")
    if READ not in claims.get("scope", "").split():
        raise ValueError("Missing read scope")
    return claims


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # Never forward the Runpod bearer credential to another host.


def runpod(path, method="GET", body=None, jobs=False):
    import boto3

    # Fetch on each request so rotation takes effect immediately; do not log it.
    value = boto3.client("secretsmanager").get_secret_value(
        SecretId=os.environ["RUNPOD_SECRET_ARN"]
    )["SecretString"]
    key = json.loads(value)["RUNPOD_API_KEY"]
    base = "https://api.runpod.ai/v2/" if jobs else "https://rest.runpod.io/v1/"
    request = Request(
        base + path,
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    try:
        with build_opener(NoRedirect).open(request, timeout=15) as response:
            raw = response.read(512_001)
            if len(raw) > 512_000:
                raise ValueError("Output too large for chat; retrieve the worker's saved artifact")
            return json.loads(raw) if raw else {"ok": True}
    except HTTPError as exc:
        # Upstream bodies may include configuration or credentials.
        raise ValueError(f"Runpod returned HTTP {exc.code}") from None


def execute(name, args, claims):
    definition = next((t for t in TOOLS if t["name"] == name), None)
    if definition is None:
        raise ValueError("Unknown tool")
    schema = definition["inputSchema"]
    if not isinstance(args, dict) or set(args) - set(schema["properties"]):
        raise ValueError("Unexpected arguments")
    if set(schema["required"]) - set(args):
        raise ValueError("Missing required arguments")
    if not definition["annotations"]["readOnlyHint"] and (
        WRITE not in claims.get("scope", "").split() or os.environ.get("ENABLE_WRITES") != "true"
    ):
        raise ValueError("Writes are disabled or the token lacks write scope")
    if name == "list_endpoints":
        return {"endpoint_ids": sorted(allowed("ENDPOINTS"))}
    if name == "list_pods":
        fields = ("id", "name", "desiredStatus", "costPerHr", "adjustedCostPerHr", "gpuCount")
        return [
            {key: pod[key] for key in fields if key in pod}
            for pod in runpod("pods")
            if pod.get("id") in allowed("PODS")
        ]
    if name == "stop_pod":
        pod = check_id(args["pod_id"], "PODS")
        runpod(f"pods/{pod}/stop", "POST")
        return {"pod_id": pod, "stop_requested": True}
    endpoint = check_id(args["endpoint_id"], "ENDPOINTS")
    if name == "endpoint_health":
        return runpod(f"{endpoint}/health", jobs=True)
    if name == "submit_job":
        timeout = args.get("timeout_seconds", 600)
        if type(timeout) is not int or not 5 <= timeout <= 900:
            raise ValueError("Timeout must be an integer from 5 to 900 seconds")
        if not isinstance(args["input"], dict) or len(json.dumps(args["input"])) > 32_000:
            raise ValueError("Input must be an object no larger than 32 KB")
        return runpod(
            f"{endpoint}/run",
            "POST",
            {
                "input": args["input"],
                "policy": {"executionTimeout": timeout * 1000, "ttl": (timeout + 3600) * 1000},
            },
            jobs=True,
        )
    job = check_id(args["job_id"])
    operation = "status" if name == "job_status" else "cancel"
    return runpod(
        f"{endpoint}/{operation}/{job}", "GET" if operation == "status" else "POST", jobs=True
    )


def reply(status, body=None, extra=None):
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json",
            "Cache-Control": "no-store",
            "X-Content-Type-Options": "nosniff",
            **(extra or {}),
        },
        "body": "" if body is None else json.dumps(body),
    }


def handler(event, context):
    base = os.environ["PUBLIC_URL"]
    path = event.get("rawPath", "/")
    method = event["requestContext"]["http"]["method"]
    if method == "GET" and path in (
        "/.well-known/oauth-protected-resource",
        "/.well-known/oauth-protected-resource/mcp",
    ):
        return reply(
            200,
            {
                "resource": base + "/mcp",
                "authorization_servers": [base],
                "scopes_supported": [READ, WRITE],
            },
        )
    if method == "GET" and path == "/.well-known/oauth-authorization-server":
        domain = os.environ["COGNITO_DOMAIN"]
        return reply(
            200,
            {
                "issuer": base,
                "authorization_endpoint": domain + "/oauth2/authorize",
                "token_endpoint": domain + "/oauth2/token",
                "jwks_uri": os.environ["COGNITO_ISSUER"] + "/.well-known/jwks.json",
                "response_types_supported": ["code"],
                "grant_types_supported": ["authorization_code", "refresh_token"],
                "token_endpoint_auth_methods_supported": ["none"],
                "code_challenge_methods_supported": ["S256"],
                "scopes_supported": ["openid", READ, WRITE],
            },
        )
    if method == "GET" and path == "/":
        return reply(
            200,
            {
                "service": "Runpod chat interface",
                "mcp_path": "/mcp",
                "authentication": "OAuth with a pre-registered Cognito client",
            },
        )
    if path != "/mcp":
        return reply(404, {"error": "Not found"})
    headers = {k.lower(): v for k, v in event.get("headers", {}).items()}
    if headers.get("origin") and headers["origin"] not in {"https://chatgpt.com", base}:
        return reply(403, {"error": "Invalid origin"})
    try:
        claims = authenticate(headers)
    except Exception:
        return reply(
            401,
            {"error": "Unauthorized"},
            {
                "WWW-Authenticate": f'Bearer resource_metadata="{base}/.well-known/oauth-protected-resource/mcp"',
            },
        )
    if method != "POST":
        return reply(
            405, {"error": "Use POST; this stateless server has no SSE stream"}, {"Allow": "POST"}
        )
    if headers.get("mcp-protocol-version", VERSIONS[0]) not in VERSIONS:
        return reply(400, {"error": "Unsupported MCP protocol version"})
    raw = event.get("body", "")
    try:
        if event.get("isBase64Encoded"):
            raw = base64.b64decode(raw, validate=True).decode()
        if len(raw) > 40_000:
            return reply(413, {"error": "Request too large"})
        message = json.loads(raw)
    except (ValueError, UnicodeError):
        return reply(
            400, {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        )
    if (
        not isinstance(message, dict)
        or message.get("jsonrpc") != "2.0"
        or not isinstance(message.get("method"), str)
    ):
        return reply(
            400,
            {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid request"}},
        )
    if "id" not in message:
        return reply(202)  # Notifications must never execute tools.
    response = {"jsonrpc": "2.0", "id": message["id"]}
    params = message.get("params", {})
    if not isinstance(params, dict):
        return reply(200, {**response, "error": {"code": -32602, "message": "Invalid params"}})
    rpc = message["method"]
    if rpc == "initialize":
        version = params.get("protocolVersion")
        result = {
            "protocolVersion": version if version in VERSIONS else VERSIONS[-1],
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "runpod-interface", "version": "0.1.0"},
        }
    elif rpc == "ping":
        result = {}
    elif rpc == "tools/list":
        result = {"tools": TOOLS}
    elif rpc == "tools/call":
        try:
            value = execute(params.get("name"), params.get("arguments", {}), claims)
            result = {"content": [{"type": "text", "text": json.dumps(value)}], "isError": False}
        except ValueError as exc:
            result = {"content": [{"type": "text", "text": str(exc)}], "isError": True}
        except Exception:
            result = {
                "content": [
                    {
                        "type": "text",
                        "text": "Service request failed. For a submission, check the Runpod queue before retrying.",
                    }
                ],
                "isError": True,
            }
    else:
        return reply(200, {**response, "error": {"code": -32601, "message": "Method not found"}})
    return reply(200, {**response, "result": result})

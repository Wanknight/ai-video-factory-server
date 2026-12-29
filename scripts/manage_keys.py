#!/usr/bin/env python3
"""CLI helper to create, list, revoke, and delete dynamic VideoFlow API keys.

Uses Python stdlib only — works directly on Zhenwu 810E or any admin workstation.

Examples:
  export VF_ADMIN_URL="http://127.0.0.1:8866"
  export VF_ADMIN_TOKEN="<your VF_API_TOKEN>"

  # Create a client key for an agent on 192.x subnet
  python3 scripts/manage_keys.py create --user alice --name "alice-cursor-mcp" \
    --projects proj_alice --rpm 60 --ttl-days 30

  # List keys (masked prefixes only)
  python3 scripts/manage_keys.py list

  # Revoke a key immediately (no gateway restart needed)
  python3 scripts/manage_keys.py revoke key_a1b2c3d4
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Optional


def _request(method: str, url: str, token: str, payload: Optional[dict] = None) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        print(f"ERROR HTTP {exc.code}: {body}", file=sys.stderr)
        sys.exit(1)


def _split_csv(val: Optional[str]) -> Optional[list[str]]:
    if not val:
        return None
    items = [x.strip() for x in val.split(",") if x.strip()]
    return items or None


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage VideoFlow dynamic API keys")
    parser.add_argument("--url", default=os.getenv("VF_ADMIN_URL", "http://127.0.0.1:8866"))
    parser.add_argument("--token", default=os.getenv("VF_ADMIN_TOKEN") or os.getenv("VF_API_TOKEN", ""))
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_create = sub.add_parser("create", help="Create a new API key (prints plaintext once)")
    p_create.add_argument("--user", required=True)
    p_create.add_argument("--name", default="")
    p_create.add_argument("--role", choices=["user", "admin"], default="user")
    p_create.add_argument("--projects", help="Comma-separated allowed project IDs (e.g. proj_alice)")
    p_create.add_argument("--models", help="Comma-separated allowed model IDs (e.g. qwen-image,qwen3-tts,wan22)")
    p_create.add_argument("--scopes", help="Comma-separated scopes (omit for standard client scopes)")
    p_create.add_argument("--rpm", type=int, default=60, help="Requests per minute limit (0=unlimited)")
    p_create.add_argument("--ttl-days", type=float, default=None, help="Expire after N days (omit=never)")

    sub.add_parser("list", help="List all dynamic API keys")

    p_revoke = sub.add_parser("revoke", help="Revoke a key immediately")
    p_revoke.add_argument("key_id")

    p_del = sub.add_parser("delete", help="Permanently delete a key record")
    p_del.add_argument("key_id")

    args = parser.parse_args()
    if not args.token:
        print("ERROR: set VF_ADMIN_TOKEN (or VF_API_TOKEN) or pass --token", file=sys.stderr)
        sys.exit(1)
    base = args.url.rstrip("/")

    if args.cmd == "create":
        payload = {
            "user": args.user,
            "name": args.name,
            "role": args.role,
            "allowed_projects": _split_csv(args.projects),
            "allowed_models": _split_csv(args.models),
            "scopes": _split_csv(args.scopes),
            "rpm_limit": args.rpm,
            "ttl_sec": int(args.ttl_days * 86400) if args.ttl_days else None,
        }
        res = _request("POST", f"{base}/v1/admin/keys", args.token, payload)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "list":
        res = _request("GET", f"{base}/v1/admin/keys", args.token)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "revoke":
        res = _request("POST", f"{base}/v1/admin/keys/{args.key_id}/revoke", args.token)
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif args.cmd == "delete":
        res = _request("DELETE", f"{base}/v1/admin/keys/{args.key_id}", args.token)
        print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

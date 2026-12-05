#!/usr/bin/env python3
"""One-time local helper to build `GDRIVE_OAUTH_JSON` for Colab Secrets (0-popup Drive API v3).

Usage:
  1. Auto-extract from existing ~/.config/rclone/rclone.conf (if custom client_id/client_secret present):
       python3 scripts/make_gdrive_oauth_secret.py
  2. Or generate a fresh OAuth refresh token from a Google Cloud Desktop OAuth JSON file:
       python3 scripts/make_gdrive_oauth_secret.py --client-secret-json ~/Downloads/client_secret_xxx.json

Copies the resulting JSON directly to macOS clipboard (`pbcopy`) without printing secrets to stdout.
"""

from __future__ import annotations

import argparse
import configparser
import http.server
import json
import subprocess
import sys
import urllib.parse
import urllib.request
import webbrowser
from pathlib import Path
from typing import Optional

DRIVE_SCOPE = "https://www.googleapis.com/auth/drive"
TOKEN_URI = "https://oauth2.googleapis.com/token"
AUTH_URI = "https://accounts.google.com/o/oauth2/v2/auth"


def _copy_to_clipboard(text: str) -> bool:
    try:
        subprocess.run(["pbcopy"], input=text.encode("utf-8"), check=True)
        return True
    except Exception:
        return False


def _try_extract_from_ini(ini_path: Path) -> Optional[dict]:
    if not ini_path.exists():
        return None
    parser = configparser.ConfigParser()
    parser.read(ini_path, encoding="utf-8")
    for sec_name in parser.sections():
        sec = parser[sec_name]
        if sec.get("type", "").strip().lower() != "drive":
            continue
        cid = sec.get("client_id", "").strip()
        csec = sec.get("client_secret", "").strip()
        tok_raw = sec.get("token", "").strip()
        if cid and csec and tok_raw:
            tok = json.loads(tok_raw)
            if tok.get("refresh_token"):
                print(f"[OK] Found full OAuth credentials in [{sec_name}] of {ini_path}")
                return {
                    "client_id": cid,
                    "client_secret": csec,
                    "refresh_token": tok["refresh_token"],
                    "token_uri": TOKEN_URI,
                }
        else:
            print(
                f"[INFO] Found Drive section [{sec_name}] in {ini_path}, "
                f"has_client_id={bool(cid)}, has_client_secret={bool(csec)}."
            )
    return None


def _run_local_oauth_flow(client_id: str, client_secret: str) -> dict:
    auth_code_holder: dict[str, Optional[str]] = {"code": None, "error": None}

    class _CallbackHandler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            qs = urllib.parse.parse_qs(parsed.query)
            if "code" in qs:
                auth_code_holder["code"] = qs["code"][0]
                body = b"<h2>Auth OK! You can close this tab and return to terminal.</h2>"
            else:
                auth_code_holder["error"] = qs.get("error", ["unknown"])[0]
                body = b"<h2>Auth failed. Please check terminal.</h2>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return

    server = http.server.HTTPServer(("127.0.0.1", 0), _CallbackHandler)
    port = server.server_address[1]
    redirect_uri = f"http://127.0.0.1:{port}"

    params = urllib.parse.urlencode(
        {
            "client_id": client_id,
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": DRIVE_SCOPE,
            "access_type": "offline",
            "prompt": "consent",
        }
    )
    url = f"{AUTH_URI}?{params}"
    print("Opening browser for one-time Google Drive OAuth login...")
    webbrowser.open(url)
    print(f"If browser didn't open, visit:\n{url}\n")

    server.handle_request()
    server.server_close()

    if auth_code_holder["error"] or not auth_code_holder["code"]:
        raise RuntimeError(f"OAuth authorization failed: {auth_code_holder['error']}")

    data = urllib.parse.urlencode(
        {
            "code": auth_code_holder["code"],
            "client_id": client_id,
            "client_secret": client_secret,
            "redirect_uri": redirect_uri,
            "grant_type": "authorization_code",
        }
    ).encode("utf-8")
    req = urllib.request.Request(TOKEN_URI, data=data, method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        tok = json.loads(resp.read().decode("utf-8"))

    if "refresh_token" not in tok:
        raise RuntimeError("No refresh_token returned by Google OAuth. Try revoking old access and retrying.")

    return {
        "client_id": client_id,
        "client_secret": client_secret,
        "refresh_token": tok["refresh_token"],
        "token_uri": TOKEN_URI,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build GDRIVE_OAUTH_JSON for Colab Secrets.")
    parser.add_argument(
        "--client-secret-json",
        type=str,
        default=None,
        help="Path to Google Cloud Desktop OAuth client_secret_*.json",
    )
    args = parser.parse_args()

    result = None
    if args.client_secret_json:
        raw = json.loads(Path(args.client_secret_json).expanduser().read_text(encoding="utf-8"))
        cfg = raw.get("installed") or raw.get("web") or raw
        result = _run_local_oauth_flow(cfg["client_id"], cfg["client_secret"])
    else:
        default_ini = Path.home() / ".config" / "rclone" / "rclone.conf"
        result = _try_extract_from_ini(default_ini)
        if result is None:
            print(
                "\n[NEXT STEP] 你的 rclone.conf 里未包含自定义的 client_id / client_secret。\n"
                "请在 Google Cloud Console (APIs & Services -> Credentials -> Create OAuth client ID -> Desktop app)\n"
                "下载 client_secret_*.json，然后运行：\n"
                "  python3 scripts/make_gdrive_oauth_secret.py --client-secret-json ~/Downloads/client_secret_xxx.json"
            )
            sys.exit(1)

    payload = json.dumps(result, separators=(",", ":"))
    if _copy_to_clipboard(payload):
        print("\n✅ GDRIVE_OAUTH_JSON 已复制到剪贴板！（未在终端打印明文密钥）")
        print("现在去 Colab 左侧 🔑 Secrets -> Add new secret:")
        print("  Name : GDRIVE_OAUTH_JSON")
        print("  Value: Cmd+V 粘贴，并打开右侧 Notebook access 开关。")
    else:
        print("\n[WARN] pbcopy unavailable. Paste this into Colab Secret GDRIVE_OAUTH_JSON:")
        print(payload)


if __name__ == "__main__":
    main()

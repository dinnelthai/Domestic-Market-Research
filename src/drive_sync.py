"""Pure official Google Drive API v3 sync client (zero rclone, zero curl|bash, zero OAuth popups).

Authenticates silently in Colab/headless environments using official `google-auth` +
`google-api-python-client` from one of:
  1. `GDRIVE_OAUTH_JSON`: JSON containing `refresh_token`, `client_id`, `client_secret`
     (full personal MyDrive 2TB quota — recommended).
  2. `GDRIVE_SA_JSON`: Google Cloud Service Account JSON (works on Shared Drives or updating existing files).
  3. `DRIVE_AUTH_B64` / legacy base64 INI secret containing an OAuth token with `client_id` & `client_secret`.
"""

from __future__ import annotations

import base64
import configparser
import io
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]
FOLDER_MIME = "application/vnd.google-apps.folder"


def _parse_credentials_from_secret(
    oauth_json: Optional[str] = None,
    sa_json: Optional[str] = None,
    ini_b64: Optional[str] = None,
):
    """Build official google-auth Credentials from Colab Secrets without interactive OAuth."""
    from google.auth.transport.requests import Request
    from google.oauth2 import service_account
    from google.oauth2.credentials import Credentials

    if oauth_json and oauth_json.strip():
        data = json.loads(oauth_json.strip())
        creds = Credentials(
            token=data.get("token") or data.get("access_token"),
            refresh_token=data["refresh_token"],
            token_uri=data.get("token_uri", "https://oauth2.googleapis.com/token"),
            client_id=data["client_id"],
            client_secret=data["client_secret"],
            scopes=data.get("scopes", DRIVE_SCOPES),
        )
        creds.refresh(Request())
        return creds, "GDRIVE_OAUTH_JSON"

    if sa_json and sa_json.strip():
        info = json.loads(sa_json.strip())
        creds = service_account.Credentials.from_service_account_info(
            info, scopes=DRIVE_SCOPES
        )
        return creds, "GDRIVE_SA_JSON"

    if ini_b64 and ini_b64.strip():
        raw_text = base64.b64decode(ini_b64.strip()).decode("utf-8")
        parser = configparser.ConfigParser()
        parser.read_string(raw_text)
        for section in parser.sections():
            sec = parser[section]
            if sec.get("type", "").strip().lower() != "drive":
                continue
            token_str = sec.get("token", "").strip()
            client_id = sec.get("client_id", "").strip()
            client_secret = sec.get("client_secret", "").strip()
            if token_str and client_id and client_secret:
                tok = json.loads(token_str)
                creds = Credentials(
                    token=tok.get("access_token"),
                    refresh_token=tok["refresh_token"],
                    token_uri="https://oauth2.googleapis.com/token",
                    client_id=client_id,
                    client_secret=client_secret,
                    scopes=DRIVE_SCOPES,
                )
                creds.refresh(Request())
                return creds, f"INI_OAUTH({section})"
            raise ValueError(
                f"Detected Drive section [{section}] in base64 config, but `client_id` / `client_secret` "
                "are missing so official google-auth cannot refresh the token without external binaries. "
                "Please set Colab Secret `GDRIVE_OAUTH_JSON` (with client_id, client_secret, refresh_token)."
            )

    raise RuntimeError(
        "No official Drive secret found. Please add `GDRIVE_OAUTH_JSON` (recommended) or "
        "`GDRIVE_SA_JSON` in Colab Secrets and enable Notebook access."
    )


class DriveSyncClient:
    """Official Google Drive API v3 wrapper for unattended dataset pull and result push."""

    def __init__(self, credentials: Any, auth_source: str = "custom") -> None:
        from googleapiclient.discovery import build

        self.auth_source = auth_source
        self.service = build("drive", "v3", credentials=credentials, cache_discovery=False)

    @classmethod
    def from_colab_or_env(cls) -> "DriveSyncClient":
        def _get_secret(name: str) -> Optional[str]:
            val = os.environ.get(name)
            if val:
                return val
            try:
                from google.colab import userdata

                return userdata.get(name)
            except Exception:
                return None

        creds, source = _parse_credentials_from_secret(
            oauth_json=_get_secret("GDRIVE_OAUTH_JSON"),
            sa_json=_get_secret("GDRIVE_SA_JSON"),
            ini_b64=_get_secret("DRIVE_AUTH_B64") or _get_secret("RCLONE_CONF_B64"),
        )
        return cls(credentials=creds, auth_source=source)

    def find_child(
        self, parent_id: str, name: str, mime_type: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        safe_name = name.replace("'", "\\'")
        q_parts = [f"'{parent_id}' in parents", f"name = '{safe_name}'", "trashed = false"]
        if mime_type:
            q_parts.append(f"mimeType = '{mime_type}'")
        resp = (
            self.service.files()
            .list(
                q=" and ".join(q_parts),
                fields="files(id, name, mimeType, size)",
                pageSize=5,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
            )
            .execute()
        )
        files = resp.get("files", [])
        return files[0] if files else None

    def ensure_folder(self, parent_id: str, name: str) -> str:
        existing = self.find_child(parent_id, name, mime_type=FOLDER_MIME)
        if existing:
            return str(existing["id"])
        meta = {"name": name, "mimeType": FOLDER_MIME, "parents": [parent_id]}
        created = (
            self.service.files()
            .create(body=meta, fields="id", supportsAllDrives=True)
            .execute()
        )
        return str(created["id"])

    def list_children(self, parent_id: str) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        page_token: Optional[str] = None
        while True:
            resp = (
                self.service.files()
                .list(
                    q=f"'{parent_id}' in parents and trashed = false",
                    fields="nextPageToken, files(id, name, mimeType, size)",
                    pageSize=100,
                    pageToken=page_token,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute()
            )
            items.extend(resp.get("files", []))
            page_token = resp.get("nextPageToken")
            if not page_token:
                break
        return items

    def download_file(self, file_id: str, dest_path: Path, chunk_mb: int = 32) -> Path:
        from googleapiclient.http import MediaIoBaseDownload

        dest_path.parent.mkdir(parents=True, exist_ok=True)
        request = self.service.files().get_media(fileId=file_id, supportsAllDrives=True)
        with dest_path.open("wb") as fh:
            downloader = MediaIoBaseDownload(fh, request, chunksize=chunk_mb * 1024 * 1024)
            done = False
            while not done:
                _, done = downloader.next_chunk()
        return dest_path

    def upload_or_update_file(
        self, local_path: Path, parent_id: str, chunk_mb: int = 16
    ) -> str:
        from googleapiclient.http import MediaFileUpload

        existing = self.find_child(parent_id, local_path.name)
        media = MediaFileUpload(
            str(local_path),
            resumable=True,
            chunksize=chunk_mb * 1024 * 1024,
        )
        if existing:
            res = (
                self.service.files()
                .update(
                    fileId=existing["id"],
                    media_body=media,
                    fields="id",
                    supportsAllDrives=True,
                )
                .execute()
            )
            return str(res["id"])
        meta = {"name": local_path.name, "parents": [parent_id]}
        res = (
            self.service.files()
            .create(
                body=meta,
                media_body=media,
                fields="id",
                supportsAllDrives=True,
            )
            .execute()
        )
        return str(res["id"])

    def resolve_root_folder(
        self,
        folder_name: str = "sol_meme_data",
        folder_id: Optional[str] = None,
        create_if_missing: bool = False,
    ) -> str:
        if folder_id:
            return folder_id
        found = self.find_child("root", folder_name, mime_type=FOLDER_MIME)
        if not found:
            if create_if_missing:
                return self.ensure_folder("root", folder_name)
            raise FileNotFoundError(f"Google Drive folder '{folder_name}' not found under MyDrive root.")
        return str(found["id"])

    def pull_raw_inputs(
        self,
        local_work_root: Path,
        folder_name: str = "sol_meme_data",
        folder_id: Optional[str] = None,
    ) -> List[Path]:
        """Download files from `raw_inbox/` if non-empty, else fall back to `raw_trades.zip`."""
        root_id = self.resolve_root_folder(folder_name=folder_name, folder_id=folder_id)
        downloaded: List[Path] = []

        inbox_folder = self.find_child(root_id, "raw_inbox", mime_type=FOLDER_MIME)
        if inbox_folder:
            inbox_items = [
                f
                for f in self.list_children(inbox_folder["id"])
                if f.get("mimeType") != FOLDER_MIME
                and (f["name"].endswith(".zip") or f["name"].endswith(".json"))
            ]
            if inbox_items:
                local_inbox = local_work_root / "raw_inbox"
                local_inbox.mkdir(parents=True, exist_ok=True)
                for item in inbox_items:
                    dest = local_inbox / item["name"]
                    print(f"[Drive API] Downloading raw_inbox/{item['name']} ...")
                    self.download_file(item["id"], dest)
                    downloaded.append(dest)
                return downloaded

        archive = self.find_child(root_id, "raw_trades.zip")
        if archive:
            dest = local_work_root / "raw_trades.zip"
            print("[Drive API] Downloading raw_trades.zip ...")
            self.download_file(archive["id"], dest)
            downloaded.append(dest)
            return downloaded

        pq_folder = self.find_child(root_id, "parquet_clean", mime_type=FOLDER_MIME)
        if pq_folder:
            pq_items = [
                f
                for f in self.list_children(pq_folder["id"])
                if f.get("mimeType") != FOLDER_MIME and f["name"].endswith(".parquet")
            ]
            if pq_items:
                local_pq = local_work_root / "parquet_clean"
                local_pq.mkdir(parents=True, exist_ok=True)
                for item in pq_items:
                    dest = local_pq / item["name"]
                    print(f"[Drive API] Downloading pre-cleaned parquet_clean/{item['name']} ...")
                    self.download_file(item["id"], dest)
                    downloaded.append(dest)
                return downloaded

        raise FileNotFoundError(
            f"Neither `raw_inbox/*`, `raw_trades.zip`, nor `parquet_clean/*.parquet` found in Drive folder `{folder_name}`."
        )

    def push_outputs(
        self,
        local_work_root: Path,
        run_id: str,
        folder_name: str = "sol_meme_data",
        folder_id: Optional[str] = None,
        archive_run: bool = True,
    ) -> int:
        """Upload parquet_clean, master_tables, and playbook_outputs back to Google Drive."""
        root_id = self.resolve_root_folder(
            folder_name=folder_name, folder_id=folder_id, create_if_missing=True
        )
        runs_root_id = self.ensure_folder(root_id, "runs") if archive_run else None
        run_dir_id = self.ensure_folder(runs_root_id, run_id) if runs_root_id else None

        uploaded_count = 0
        for sub in ("parquet_clean", "master_tables", "playbook_outputs"):
            local_dir = local_work_root / sub
            if not local_dir.exists():
                continue
            remote_sub_id = self.ensure_folder(root_id, sub)
            remote_arch_id = (
                self.ensure_folder(run_dir_id, sub)
                if (run_dir_id and sub in ("master_tables", "playbook_outputs"))
                else None
            )
            for fp in sorted(local_dir.iterdir()):
                if not fp.is_file() or fp.name.startswith("."):
                    continue
                self.upload_or_update_file(fp, remote_sub_id)
                uploaded_count += 1
                if remote_arch_id:
                    self.upload_or_update_file(fp, remote_arch_id)
        return uploaded_count

#!/usr/bin/env python3
"""Shared runtime helpers for taiko scale experiment tools.

- Resolves the repository root from __file__ (no hardcoded machine paths).
- Installs a non-interactive client-credentials token provider on data.api so
  long background runs never block on input() when an OAuth token expires.

Credentials are read from environment OSU_CLIENT_ID / OSU_CLIENT_SECRET first,
falling back to data/secret.json (git-ignored). Secret values are never printed.
"""
import json
import os
import sys
import threading
import time

import requests

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup_repo():
    os.chdir(REPO)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    return REPO


def db_stats(db_path="result/data.db"):
    import sqlite3
    if not os.path.exists(db_path):
        return {}
    conn = sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)
    try:
        out = {}
        for name, q in [
            ("users", "SELECT COUNT(*) FROM User"),
            ("beatmaps", "SELECT COUNT(*) FROM Beatmap"),
            ("scores", "SELECT COUNT(*) FROM Score"),
            ("dirty_users", "SELECT COUNT(*) FROM User WHERE dirty=1"),
            ("users_with_scores", "SELECT COUNT(DISTINCT user_id) FROM Score"),
        ]:
            try:
                out[name] = conn.execute(q).fetchone()[0]
            except Exception:
                out[name] = None
        try:
            out["beatmaps_missing_star"] = conn.execute(
                "SELECT COUNT(*) FROM Beatmap WHERE game_mode='taiko' AND (mod_star IS NULL OR mod_star='{}')"
            ).fetchone()[0]
        except Exception:
            out["beatmaps_missing_star"] = None
        return out
    finally:
        conn.close()


class TokenManager:
    """Non-interactive osu! OAuth client-credentials token manager."""

    def __init__(self, auth_path="auth.json", refresh_margin=120):
        self.auth_path = auth_path
        self.refresh_margin = refresh_margin
        self._lock = threading.Lock()

    def _credentials(self):
        cid = os.environ.get("OSU_CLIENT_ID")
        csec = os.environ.get("OSU_CLIENT_SECRET")
        if cid and csec:
            return str(cid), str(csec)
        secret_path = os.path.join(REPO, "data", "secret.json")
        if os.path.exists(secret_path):
            with open(secret_path, encoding="utf-8") as fh:
                sec = json.load(fh)
            cid = cid or sec.get("client_id")
            csec = csec or sec.get("client_secret")
        if not cid or not csec:
            raise RuntimeError("缺少 osu! client_id/client_secret（设置 OSU_CLIENT_ID/OSU_CLIENT_SECRET 或 data/secret.json）")
        return str(cid), str(csec)

    def refresh(self):
        cid, csec = self._credentials()
        resp = requests.post(
            "https://osu.ppy.sh/oauth/token",
            data={
                "client_id": cid,
                "client_secret": csec,
                "grant_type": "client_credentials",
                "scope": "public",
            },
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        expires_in = float(data.get("expires_in") or 3600)
        payload = {
            "token_type": data.get("token_type", "Bearer"),
            "access_token": data["access_token"],
            "expires_in": data.get("expires_in", 3600),
            "expire_time": time.time() + max(120.0, expires_in - self.refresh_margin),
        }
        tmp = self.auth_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(payload, fh)
        os.replace(tmp, self.auth_path)
        print(f"[auth] refreshed client-credentials token, valid for ~{int(payload['expire_time'] - time.time())}s", flush=True)
        return payload

    def get_access_token(self):
        from data import api
        with self._lock:
            auth_data = {}
            if os.path.exists(self.auth_path):
                try:
                    with open(self.auth_path, encoding="utf-8") as fh:
                        auth_data = json.load(fh)
                except (OSError, ValueError):
                    auth_data = {}
            # Also respect tokens refreshed directly via file by other processes
            expire_time = float(auth_data.get("expire_time", 0) or 0)
            if not auth_data.get("access_token") or time.time() >= expire_time - 60:
                auth_data = self.refresh()
            return auth_data["token_type"] + " " + auth_data["access_token"]


def install_auth_and_pacing(min_interval=0.35):
    """Configure data.api for unattended client-credentials runs."""
    from data import api
    tm = TokenManager()
    api.get_access_token = tm.get_access_token
    api.REQUEST_MIN_INTERVAL = float(min_interval)
    # Mint a fresh token right away so failures surface immediately.
    tm.refresh()
    print(f"[auth] installed non-interactive token provider; REQUEST_MIN_INTERVAL={api.REQUEST_MIN_INTERVAL}s", flush=True)
    return tm

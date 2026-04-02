
import os
import time
import json
import http.server
import urllib.parse
import urllib.request
from pathlib import Path

import jwt
from dotenv import load_dotenv

ROOT = Path(__file__).parent.parent
load_dotenv(ROOT / ".env.local", override=True)

LIVEKIT_URL    = os.environ.get("LIVEKIT_URL", "ws://127.0.0.1:7880")
API_KEY        = os.environ["LIVEKIT_API_KEY"]
API_SECRET     = os.environ["LIVEKIT_API_SECRET"]
PORT           = 8080
SERVE_DIR      = Path(__file__).parent


def make_agent_token() -> str:
    """Token for the server to dispatch agent jobs."""
    now = int(time.time())
    return jwt.encode(
        {
            "jti": f"server-{now}",
            "iss": API_KEY,
            "sub": "server",
            "nbf": now - 10,
            "exp": now + 60,
            "video": {"roomCreate": True, "roomAdmin": True},
        },
        API_SECRET,
        algorithm="HS256",
    )


def dispatch_agent(room: str) -> bool:
    """Tell the LiveKit server to dispatch an agent to the room."""
    try:
        http_url = LIVEKIT_URL.replace("ws://", "http://").replace("wss://", "https://")
        url      = f"{http_url}/twirp/livekit.RoomService/CreateRoom"
        token    = make_agent_token()
        payload  = json.dumps({"name": room}).encode()
        req      = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type":  "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            print(f"[SERVER] Room created: {resp.status}", flush=True)
        return True
    except Exception as e:
        print(f"[SERVER] dispatch warning (room may already exist): {e}", flush=True)
        return False


def make_token(room: str, identity: str) -> str:
    now = int(time.time())
    return jwt.encode(
        {
            "jti": f"{identity}-{now}",
            "iss": API_KEY,
            "sub": identity,
            "name": identity,
            "nbf": now - 10,
            "exp": now + 3600,
            "video": {
                "roomJoin": True,
                "room": room,
                "canPublish": True,
                "canSubscribe": True,
                "canPublishData": True,
            },
        },
        API_SECRET,
        algorithm="HS256",
    )


class Handler(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(SERVE_DIR), **kwargs)

    def do_GET(self):
        # Token endpoint: /token?room=jobnova-xxx&identity=candidate-xxx
        if self.path.startswith("/token"):
            parsed = urllib.parse.urlparse(self.path)
            params = urllib.parse.parse_qs(parsed.query)
            room     = params.get("room",     ["jobnova-test"])[0]
            identity = params.get("identity", ["candidate-test"])[0]

            token = make_token(room, identity)
            # Ensure the room exists so the agent worker picks it up
            dispatch_agent(room)
            body  = json.dumps({
                "token": token,
                "url":   LIVEKIT_URL,
                "room":  room,
            }).encode()

            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
            return

        # Latest report endpoint: /report
        if self.path == "/report" or self.path == "/report/latest":
            reports_dir = SERVE_DIR / "reports"
            if not reports_dir.exists():
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"No reports yet.")
                return
            reports = sorted(reports_dir.glob("report_*.html"), key=lambda f: f.stat().st_mtime, reverse=True)
            if not reports:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"No reports yet.")
                return
            latest = reports[0]
            body = latest.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        # Serve all other files normally
        super().do_GET()

    def log_message(self, fmt, *args):
        print(f"[SERVER] {fmt % args}", flush=True)


if __name__ == "__main__":
    print(f"[SERVER] Serving on http://localhost:{PORT}", flush=True)
    print(f"[SERVER] LiveKit URL: {LIVEKIT_URL}", flush=True)
    print(f"[SERVER] Open: http://localhost:{PORT}/frontend.html", flush=True)
    with http.server.HTTPServer(("", PORT), Handler) as httpd:
        httpd.serve_forever()
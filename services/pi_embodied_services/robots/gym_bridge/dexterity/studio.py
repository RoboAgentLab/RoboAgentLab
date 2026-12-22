"""Serve a local RoboUI on the MuJoCo render thread. Only the four hand actions reach the simulation."""

import argparse
import base64
import json
import re
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image

from .env_server import INTERVAL, DexterityFacade
from .recording import STATIC, Recording, json_bytes

FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/style.css": ("style.css", "text/css; charset=utf-8"),
}
RUNS = Path.home() / "Movies" / "RoboAgentLab" / "Dexterity"


def jpeg(rgb):
    raw = BytesIO()
    Image.fromarray(rgb).save(raw, "JPEG", quality=90, subsampling=0)
    return raw.getvalue()


def encode(data):
    return base64.b64encode(data).decode()


class Studio:
    def __init__(self, folder):
        self.env = DexterityFacade()
        self.folder = folder
        self.record = Recording(folder / self.env.run_id)
        self.images = {}

    def reset(self, task, seed, mode):
        e = self.env
        e.reset(task, seed, mode)
        self.record.close()
        self.record = Recording(self.folder / e.run_id)
        self.images.clear()

    def read(self):
        e = self.env
        for v in e.cameras:
            if v not in self.images:
                self.images[v] = jpeg(e.render_camera(v))
        return {
            "kind": "state",
            **e.observe(),
            "settings": e.settings(),
            "views": {v: encode(pic) for v, pic in self.images.items()},
            "saved": str(self.record.folder)
            if self.record.saved == e.version
            else None,
        }

    def move(self, action, version, view, emit):
        e = self.env
        if view not in e.cameras:
            raise ValueError("未知相机")

        def frame(active):
            image = jpeg(active.render_camera(view))
            readings = active.readings()
            self.record.record(active, image, view, readings)
            emit(
                {
                    "kind": "frame",
                    "photo": encode(image),
                    "touch": readings,
                    "time_ms": active.time_ms,
                }
            )

        if not self.record.rows:
            image = self.images.get(view) or jpeg(e.render_camera(view))
            self.record.record(e, image, view, e.readings())
        e.capture = frame
        try:
            e.step(action, version)
        finally:
            e.capture = None
        self.images.clear()
        if e.time_ms % INTERVAL != 0:
            frame(e)
        if e.score.outcome != "running":
            self.record.save(e)

    def close(self):
        self.env.close()
        self.record.close()


class LocalHTTP(HTTPServer):
    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(1.5)
        return conn, address


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def local(self):
        address = "127.0.0.1:" + str(self.server.server_port)
        return (
            self.headers.get("Host") == address
            and self.headers.get("Origin", "http://" + address) == "http://" + address
        )

    def ok(self, mime, length=None, partial=None, replay=False):
        self.send_response(200 if partial is None else 206)
        if partial:
            self.send_header("Content-Range", partial)
        if mime == "video/mp4":
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Type", mime)
        csp = "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"
        if replay:
            csp += "; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'none'"
        self.send_header("Content-Security-Policy", csp)
        self.send_header("X-Content-Type-Options", "nosniff")
        if length is not None:
            self.send_header("Content-Length", str(length))
        self.end_headers()

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        path = urlsplit(self.path).path
        if path.startswith("/saved/"):
            return self.saved(path)
        if path == "/health":
            raw = b"ral-d01-v1"
            mime = "text/plain"
        elif path == "/state":
            raw = json_bytes(self.server.studio.read())
            mime = "application/json"
        elif path in FILES:
            file, mime = FILES[path]
            raw = (STATIC / file).read_bytes()
        else:
            return self.send_error(404)
        self.ok(mime, len(raw))
        self.wfile.write(raw)

    def saved(self, path):
        match = re.fullmatch(
            r"/saved/(d01-[a-z]+-[0-9a-f]{12})/(replay\.html|episode\.mp4)", path
        )
        if not match:
            return self.send_error(404)
        folder = self.server.studio.folder
        target = (folder / match[1] / match[2]).resolve()
        if not target.is_relative_to(folder) or not target.is_file():
            return self.send_error(404)
        if match[2] == "replay.html":
            data = target.read_bytes()
            self.ok("text/html; charset=utf-8", len(data), replay=True)
            return self.wfile.write(data)
        size = target.stat().st_size
        start, end, partial = 0, size - 1, None
        if "Range" in self.headers:
            limits = re.fullmatch(
                "bytes=([0-9]{1,16})-([0-9]{0,16})", self.headers["Range"]
            )
            if not limits:
                return self.send_error(416)
            start = int(limits[1])
            end = min(end, int(limits[2] or end))
            if start > end:
                return self.send_error(416)
            partial = f"bytes {start}-{end}/{size}"
        self.ok("video/mp4", end - start + 1, partial)
        with target.open("rb") as video:
            video.seek(start)
            while video.tell() <= end:
                piece = video.read(min(256 * 1024, end - video.tell() + 1))
                if not piece:
                    break
                try:
                    self.wfile.write(piece)
                except OSError:
                    break

    def do_POST(self):
        if (
            not self.local()
            or self.headers.get("X-D01") != "sim"
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(403)
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 4096:
                raise ValueError
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                raise ValueError
        except (ValueError, TypeError):
            return self.send_error(400)
        self.ok("application/x-ndjson")
        disconnected = False

        def emit(msg):
            nonlocal disconnected
            if disconnected:
                return
            try:
                self.wfile.write(json_bytes(msg) + b"\n")
            except OSError:
                disconnected = True

        studio = self.server.studio
        env = studio.env
        try:
            if data.get("run_id") != env.run_id or data.get("version") != env.version:
                raise ValueError("其他窗口更新了本回合，已刷新画面。")
            if self.path == "/reset":
                studio.reset(data["task"], data["seed"], data["mode"])
            elif self.path == "/move":
                studio.move(data["action"], data["version"], data["view"], emit)
            elif self.path == "/save":
                studio.record.save(env)
            else:
                raise ValueError("未知请求")
        except (KeyError, TypeError, ValueError) as exc:
            emit({"kind": "error", "message": str(exc)})
        except (OSError, subprocess.CalledProcessError) as exc:
            print("Recording:", exc, file=sys.stderr)
            emit(
                {
                    "kind": "error",
                    "message": "录像保存失败。请检查本地可用空间，然后再次保存。",
                }
            )
        emit(studio.read())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=18745)
    parser.add_argument("--runs", type=Path, default=RUNS)
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    with LocalHTTP(("127.0.0.1", args.port), Handler) as server:
        server.studio = Studio(args.runs.resolve())
        try:
            server.studio.read()
            url = "http://127.0.0.1:" + str(server.server_port) + "/"
            print(url, flush=True)
            if args.open:
                subprocess.run(["/usr/bin/open", url], check=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.studio.close()


if __name__ == "__main__":
    main()

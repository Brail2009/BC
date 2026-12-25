"""
Локальный HTTP-сервер для визуального интерфейса.

Запуск:
    python api.py
Открыть в браузере:
    http://127.0.0.1:8000/
"""
from __future__ import annotations

import json
import mimetypes
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

from core import AnalysisError, analyze

BASE_DIR = Path(__file__).resolve().parent
UI_DIR = BASE_DIR / "ui"               # index.html
REPORTS_DIR = BASE_DIR / "reports"     # скриншоты


class Handler(BaseHTTPRequestHandler):
    # --- вспомогательные ---
    def _send_json(self, data: dict, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(404, "Not found")
            return
        ctype, _ = mimetypes.guess_type(str(path))
        if ctype is None:
            ctype = "application/octet-stream"
        body = path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # --- маршруты ---
    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_file(UI_DIR / "index.html")
            return

        # /reports/screenshots/... — раздача скриншотов
        if path.startswith("/reports/"):
            rel = path[len("/reports/"):]
            target = (REPORTS_DIR / rel).resolve()
            # защита от выхода за пределы reports/
            try:
                target.relative_to(REPORTS_DIR.resolve())
            except ValueError:
                self.send_error(403, "Forbidden")
                return
            self._send_file(target)
            return

        self.send_error(404, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path != "/analyze":
            self.send_error(404, "Not found")
            return

        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
            target = (payload.get("target") or "").strip()
        except Exception:
            self._send_json({"status": "error", "error": "bad json"}, status=400)
            return

        if not target:
            self._send_json({"status": "error", "error": "empty target"}, status=400)
            return

        try:
            result = analyze(target)
        except AnalysisError as exc:
            self._send_json({"status": "error", "error": str(exc)}, status=400)
            return
        except Exception as exc:
            self._send_json({"status": "error", "error": f"internal error: {exc}"}, status=500)
            return

        data = asdict(result)

        # преобразуем абсолютные/относительные пути скриншотов в URL,
        # которые отдаёт этот же сервер (/reports/...)
        shots = []
        for p in data.get("screenshot_paths") or []:
            try:
                rel = Path(p).resolve().relative_to(REPORTS_DIR.resolve())
                shots.append("/reports/" + rel.as_posix())
            except Exception:
                # если путь не внутри reports/ — оставляем как есть
                shots.append(p)
        data["screenshot_paths"] = shots

        self._send_json(data, status=200)

    def log_message(self, fmt, *args):
        print(f"[api] {fmt % args}")


def main() -> None:
    server = ThreadingHTTPServer(("127.0.0.1", 8000), Handler)
    print("Сервер запущен: http://127.0.0.1:8000/")
    print("Ctrl+C — остановить")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановлено")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
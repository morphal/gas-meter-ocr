"""Fake HTTP camera for tests and manual checks.  Binds to the given host only (default 127.0.0.1).

    python tests/fake_camera.py --host 127.0.0.1 --port 18099 --start 1234.500 --step 0.004
"""
import argparse
import hashlib
import re
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

USER, PASSWORD = "cam", "pw-secret-123"
BOUNDARY = "frame"


def _ctype(data):
    return "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"


class _Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, ctype, body=b"", extra=()):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in extra:
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _part(self, data, cl=True):
        head = f"--{BOUNDARY}\r\nContent-Type: {_ctype(data)}\r\n"
        if cl:
            head += f"Content-Length: {len(data)}\r\n"
        self.wfile.write(head.encode() + b"\r\n" + data + b"\r\n")

    def _mjpeg_head(self, extra=""):
        self.wfile.write(f"HTTP/1.0 200 OK\r\nContent-Type: multipart/x-mixed-replace; "
                         f"boundary={BOUNDARY}\r\n{extra}\r\n".encode())

    def do_GET(self):
        cam = self.server.cam
        u = urlsplit(self.path)
        q = parse_qs(u.query)
        cam.requests.append(u.path)
        try:
            self._route(cam, u.path, q)
        except OSError:
            pass
        finally:
            cam.disconnected.set()

    def _route(self, cam, path, q):
        if path == "/snapshot":
            data = cam.frames()
            self._send(200, _ctype(data), data)
        elif path == "/stream":
            ct = "multipart/x-mixed-replace" + ("" if q.get("nb") else f"; boundary={BOUNDARY}")
            self.send_response(200)
            self.send_header("Content-Type", ct)
            self.end_headers()
            for _ in range(400):
                self._part(cam.frames(), cl=not q.get("cl") == ["0"])
                self.wfile.flush()
                time.sleep(cam.part_interval)
        elif path == "/half":
            data = cam.frames()
            self.send_response(200)
            self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={BOUNDARY}")
            self.end_headers()
            self.wfile.write(f"--{BOUNDARY}\r\nContent-Type: image/jpeg\r\n"
                             f"Content-Length: {len(data)}\r\n\r\n".encode() + data[:len(data) // 2])
        elif path == "/onepart":         # one complete part, then silence
            self._mjpeg_head()
            self._part(cam.frames())
            cam.closing.wait(10)
        elif path == "/reset":           # one complete part, then a connection reset
            self._mjpeg_head()
            self._part(cam.frames())
            time.sleep(0.2)
            self.connection.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            socket.close(self.connection.detach())
        elif path == "/chunkcut":        # chunked stream closed without its last chunk
            self._mjpeg_head("Transfer-Encoding: chunked\r\n")
            data = cam.frames()
            part = (f"--{BOUNDARY}\r\nContent-Type: {_ctype(data)}\r\n"
                    f"Content-Length: {len(data)}\r\n\r\n").encode() + data + b"\r\n"
            self.wfile.write(f"{len(part):x}\r\n".encode() + part + b"\r\n")
        elif path == "/stall":           # half a body without Content-Length, then silence
            time.sleep(0.3)
            data = cam.frames()
            self.wfile.write(f"HTTP/1.0 200 OK\r\nContent-Type: {_ctype(data)}\r\n\r\n".encode()
                             + data[:len(data) // 2])
            cam.closing.wait(10)
        elif path == "/trickle":
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            self.wfile.write(b"\xff\xd8\xff")
            while True:
                self.wfile.write(b"\x00")
                self.wfile.flush()
                time.sleep(0.3)
        elif path == "/slowstatus":      # status line that never ends
            while True:
                self.wfile.write(b"H")
                self.wfile.flush()
                time.sleep(0.3)
        elif path == "/slowheaders":     # headers that never end
            self.wfile.write(b"HTTP/1.0 200 OK\r\n")
            while True:
                self.wfile.write(b"X-Pad: 1\r\n")
                self.wfile.flush()
                time.sleep(0.3)
        elif path == "/big":
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            block = b"\xff\xd8\xff" + bytes(65533)
            while True:
                self.wfile.write(block)
        elif path in ("/basic/snapshot", "/digest/snapshot"):
            ok = not cam.reject and self._authorised(cam, path)
            stale = ok and path.startswith("/digest") and cam.stale > 0
            cam.stale -= stale
            if ok and not stale:
                data = cam.frames()
                self._send(200, _ctype(data), data)
            elif path.startswith("/basic"):
                self._send(401, "text/plain", b"auth", [("WWW-Authenticate", 'Basic realm="cam"')])
            else:
                ch = (f'Digest realm="cam", nonce="{cam.nonce}", qop="auth", algorithm=MD5, '
                      f'opaque="op"' + (", stale=true" if stale else ""))
                self._send(401, "text/plain", b"auth", [("WWW-Authenticate", ch)])
        elif path == "/redirect":
            self._send(302, "text/plain", b"", [("Location", "/snapshot")])
        elif path == "/html":
            self._send(200, "text/html", b"<html>nope</html>")
        elif path == "/empty":
            self._send(200, "image/jpeg", b"")
        else:
            self._send(404, "text/plain", b"not found")

    def _authorised(self, cam, path):
        h = self.headers.get("Authorization", "")
        if path.startswith("/basic"):
            import base64
            return h == "Basic " + base64.b64encode(f"{USER}:{PASSWORD}".encode()).decode()
        if not h.startswith("Digest "):
            return False
        f = {k: a or b for k, a, b in re.findall(r'(\w+)=(?:"([^"]*)"|([^,\s]*))', h[7:])}
        md5 = lambda s: hashlib.md5(s.encode()).hexdigest()  # noqa: E731
        ha1 = md5(f"{USER}:cam:{PASSWORD}")
        ha2 = md5(f"GET:{f.get('uri')}")
        want = md5(f"{ha1}:{f.get('nonce')}:{f.get('nc')}:{f.get('cnonce')}:auth:{ha2}")
        return (f.get("username") == USER and f.get("nonce") == cam.nonce
                and f.get("response") == want)


class FakeCamera:
    def __init__(self, frames, host="127.0.0.1", port=0, part_interval=0.02):
        self.frames, self.part_interval = frames, part_interval
        self.nonce = hashlib.md5(str(time.time()).encode()).hexdigest()
        self.requests = []
        self.disconnected = threading.Event()     # set whenever a handler finishes
        self.closing = threading.Event()          # releases the paths that hang
        self.reject, self.stale = False, 0        # digest: refuse all; answer stale=true N times
        self.server = ThreadingHTTPServer((host, port), _Handler)
        self.server.daemon_threads = True
        self.server.cam = self
        self.host, self.port = host, self.server.server_address[1]
        self._thread = None

    def url(self, path="/snapshot"):
        return f"http://{self.host}:{self.port}{path}"

    def start(self):
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self.closing.set()
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self):
        return self.start()

    def __exit__(self, *a):
        self.stop()


def _synth_frames(start, step, holder):
    """The value changes per request (not per stream part), like a slowly running meter."""
    import cv2
    from meter_ocr import synth
    cache = {}

    def frames():
        v = f"{start + step * len(holder[0].requests):.3f}"
        if v not in cache:
            fr = synth.render_frame(synth.text_for_value(v))
            cache.clear()
            cache[v] = cv2.imencode(".jpg", fr.frame, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
        return cache[v]
    return frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--start", type=float, default=1234.5)
    ap.add_argument("--step", type=float, default=0.004)
    a = ap.parse_args()
    holder = []
    cam = FakeCamera(_synth_frames(a.start, a.step, holder), a.host, a.port, part_interval=0.5)
    holder.append(cam)
    print(f"fake camera on {cam.url('/')}", flush=True)
    try:
        cam.server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    main()

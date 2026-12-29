"""Fetch one frame from an HTTP camera (snapshot or MJPEG) with hard limits.  Stdlib only."""
from __future__ import annotations

import http.client
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass

CHUNK = 65536
_MAGIC = (b"\xff\xd8\xff", b"\x89PNG\r\n\x1a\n", b"BM")
_HDR_END = re.compile(rb"\r?\n\r?\n")


class FetchError(Exception):
    """The message is safe to log: no URL userinfo, no query values."""


@dataclass
class Frame:
    data: bytes
    kind: str           # "snapshot" | "mjpeg"
    content_type: str
    ext: str            # jpg | png | bin, from the magic bytes
    elapsed_s: float


def redact_url(url: str) -> str:
    try:
        u = urllib.parse.urlsplit(url)
        if _stray_at(u):
            return "<invalid url>"
        host = u.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if u.port:
            host += f":{u.port}"
    except ValueError:
        return "<invalid url>"
    q = "&".join(f"{p.split('=', 1)[0]}=***" if "=" in p else "***"
                 for p in u.query.split("&") if p)
    return urllib.parse.urlunsplit((u.scheme, host, u.path, q, ""))


def _stray_at(u) -> bool:
    """An '@' after the authority means an unescaped '/', '?' or '#' in the userinfo."""
    return "@" in u.path or "@" in u.query or "@" in u.fragment


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a, **k):    # credentials must not follow to another host
        return None


class _Digest(urllib.request.HTTPDigestAuthHandler):
    """One authenticated attempt, one more for a stale nonce: repeating rejected credentials can
    lock the camera account."""
    attempts = 0

    def retry_http_digest_auth(self, req, auth):
        stale = re.search(r'\bstale\s*=\s*"?true\b', auth, re.I)
        if self.attempts > (1 if stale else 0):
            raise urllib.error.HTTPError(req.full_url, 401, "digest auth rejected", None, None)
        self.attempts += 1
        return super().retry_http_digest_auth(req, auth)


class _Limit(Exception):
    """Deadline or byte limit reached (internal)."""


def _ext(data: bytes) -> str:
    return "jpg" if data.startswith(_MAGIC[0]) else "png" if data.startswith(_MAGIC[1]) else "bin"


def _check_image(data: bytes, ctype: str):
    if not data:
        raise FetchError("empty frame")
    if not ctype.lower().startswith("image/") and not data.startswith(_MAGIC):
        raise FetchError("response is not an image")


class Camera:
    def __init__(self, url, user=None, password=None, *, tls_verify=True, timeout_s=15.0,
                 max_bytes=16 << 20, mjpeg_skip=1):
        u = urllib.parse.urlsplit(url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise ValueError("camera URL must be http or https")
        if _stray_at(u):
            raise ValueError("camera URL has '@' after the host: percent-encode special "
                             "characters in the user name and password")
        user = user or (urllib.parse.unquote(u.username) if u.username else None)
        password = password or (urllib.parse.unquote(u.password) if u.password else "")
        host = f"[{u.hostname}]" if ":" in u.hostname else u.hostname
        self._url = urllib.parse.urlunsplit(
            (u.scheme, host + (f":{u.port}" if u.port else ""), u.path, u.query, ""))
        self._label = redact_url(url)
        self.timeout_s, self.max_bytes, self.mjpeg_skip = timeout_s, max_bytes, mjpeg_skip
        self._socks = []        # sockets of the current fetch, shut down by the deadline timer
        self._killed = False

        def track(sock):
            self._socks.append(sock)
            if self._killed:        # opened after the deadline (auth retry): the timer is gone
                self._kill()

        class _Mixin:
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                self._create_connection = self._registered

            def _registered(self, *a, **k):
                sock = socket.create_connection(*a, **k)
                track(sock)
                return sock

        class Conn(_Mixin, http.client.HTTPConnection):
            pass

        class SConn(_Mixin, http.client.HTTPSConnection):
            def connect(self):
                super().connect()
                track(self.sock)    # TLS wrapping detached the registered raw socket

        ctx = None if tls_verify else ssl._create_unverified_context()

        class HTTP(urllib.request.HTTPHandler):
            def http_open(self, req):
                return self.do_open(Conn, req)

        class HTTPS(urllib.request.HTTPSHandler):
            def https_open(self, req):
                return self.do_open(SConn, req, context=ctx)

        self._http, self._https, self._passwords = HTTP, HTTPS, None
        if user:
            self._passwords = urllib.request.HTTPPasswordMgrWithDefaultRealm()
            self._passwords.add_password(None, self._url, user, password)

    def _opener(self):
        """Per fetch: the auth handlers count attempts and keep the count when an error escapes."""
        handlers = [urllib.request.ProxyHandler({}), _NoRedirect(), self._http(), self._https()]
        if self._passwords:
            handlers += [urllib.request.HTTPBasicAuthHandler(self._passwords),
                         _Digest(self._passwords)]
        return urllib.request.build_opener(*handlers)

    def __repr__(self):
        return f"Camera({self._label})"

    def _kill(self):
        self._killed = True
        for sk in list(self._socks):
            try:
                # not SSLSocket.shutdown: it drops the TLS state under the reading thread
                socket.socket.shutdown(sk, socket.SHUT_RDWR)
            except OSError:
                pass

    def fetch(self) -> Frame:
        t0 = time.monotonic()
        resp = None
        self._socks.clear()
        self._killed = False
        # hard limit for the whole exchange (status line, headers, auth retry, body)
        timer = threading.Timer(self.timeout_s, self._kill)
        timer.daemon = True
        timer.start()
        try:
            req = urllib.request.Request(self._url, headers={"User-Agent": "meter-ocr"})
            resp = self._opener().open(req, timeout=self.timeout_s)
            ctype = resp.headers.get("Content-Type", "") or ""
            deadline = t0 + self.timeout_s
            if ctype.lower().startswith("multipart/"):
                data, ptype = self._mjpeg(resp, ctype, deadline)
                kind = "mjpeg"
            else:
                data, ptype = self._snapshot(resp, deadline), ctype
                kind = "snapshot"
            _check_image(data, ptype)
            return Frame(data, kind, ptype, _ext(data), time.monotonic() - t0)
        except FetchError:
            raise
        except urllib.error.HTTPError as e:
            raise FetchError(f"HTTPError: HTTP {e.code} {e.reason}") from None
        except urllib.error.URLError as e:
            r = e.reason
            detail = (getattr(r, "strerror", None) or getattr(r, "verify_message", None)
                      or "") if isinstance(r, OSError) else ""
            raise FetchError(f"URLError: {type(r).__name__} {detail}".strip()) from None
        except OSError as e:
            raise FetchError(f"{type(e).__name__}: {e.strerror or ''}".strip()) from None
        except Exception as e:  # noqa: BLE001  http.client errors, ValueError, ...
            raise FetchError(f"{type(e).__name__}") from None
        finally:
            timer.cancel()
            if resp is not None:
                resp.close()
            for sk in self._socks:
                sk.close()
            self._socks.clear()

    def _reader(self, resp, deadline):
        """fill(buf) -> False at EOF; raises _Limit on deadline or byte limit."""
        total = 0

        def fill(buf):
            nonlocal total
            if time.monotonic() > deadline:
                raise _Limit
            chunk = resp.read1(CHUNK)
            if not chunk:
                return False
            total += len(chunk)
            buf += chunk
            if total > self.max_bytes:
                raise _Limit
            return True
        return fill

    def _snapshot(self, resp, deadline) -> bytes:
        cl = resp.headers.get("Content-Length")
        if cl and cl.isdigit() and int(cl) > self.max_bytes:
            raise FetchError("frame too large")
        buf, fill = bytearray(), self._reader(resp, deadline)
        try:
            while fill(buf):
                pass
        except _Limit:
            raise FetchError("fetch timed out or frame too large") from None
        if self._killed:    # Linux: recv on a shut down socket returns b"", like a normal end
            raise FetchError("fetch timed out")
        return bytes(buf)

    def _mjpeg(self, resp, ctype, deadline):
        buf, fill = bytearray(), self._reader(resp, deadline)
        got = []
        try:
            for part in self._parts(resp, ctype, buf, fill):
                got.append(part)
                if len(got) > self.mjpeg_skip:
                    break
        except _Limit:
            if not got:
                raise FetchError("stream timed out or too large before a complete frame") from None
        except (OSError, http.client.HTTPException):    # timeout, reset, cut chunked stream
            if not got:
                raise
        if not got:
            raise FetchError("stream ended before a complete frame")
        return got[-1]

    @staticmethod
    def _parts(resp, ctype, buf, fill):
        b = resp.headers.get_param("boundary")
        if b:
            delim = b"--" + b.strip('"').removeprefix("--").encode()
        else:
            while True:     # first body line that starts with "--"
                m = re.search(rb"(?:^|\n)(--[^\r\n]+)", bytes(buf))
                if m:
                    delim = m.group(1).rstrip()
                    break
                if not fill(buf):
                    return
        i = buf.find(delim)
        while i < 0:
            if not fill(buf):
                return
            i = buf.find(delim)
        del buf[:i + len(delim)]
        while True:
            while True:
                m = _HDR_END.search(buf)
                if m or len(buf) >= 2 and bytes(buf[:2]) == b"--":
                    break
                if not fill(buf):
                    return
            if not m:           # closing "--boundary--"
                return
            head = bytes(buf[:m.start()]).decode("latin-1")
            del buf[:m.end()]
            hdr = {}
            for line in head.splitlines():
                k, _, v = line.partition(":")
                hdr[k.strip().lower()] = v.strip()
            part_type = hdr.get("content-type", "")
            n = hdr.get("content-length", "")
            if n.isdigit():
                n = int(n)
                while len(buf) < n:
                    if not fill(buf):
                        return
                body = bytes(buf[:n])
                del buf[:n]
                yield body, part_type
                end = 0
            else:
                end = buf.find(b"\r\n" + delim)
                while end < 0:
                    if not fill(buf):
                        return
                    end = buf.find(b"\r\n" + delim)
                yield bytes(buf[:end]), part_type
                del buf[:end + 2]
                end = 0
            i = buf.find(delim)
            while i < 0:
                if not fill(buf):
                    return
                i = buf.find(delim)
            del buf[:i + len(delim)]

import http.client
import logging
import socket
import ssl
import time

import cv2
import numpy as np
import pytest

from fake_camera import PASSWORD, USER, FakeCamera
from meter_ocr.camera import Camera, FetchError, redact_url


def _img(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, 255, (24, 32, 3), dtype=np.uint8)


JPG = [cv2.imencode(".jpg", _img(i))[1].tobytes() for i in range(8)]
PNG = cv2.imencode(".png", _img(9))[1].tobytes()


@pytest.fixture
def cam():
    n = [0]

    def frames():
        n[0] += 1
        return JPG[(n[0] - 1) % len(JPG)]
    with FakeCamera(frames) as c:
        yield c


def test_snapshot_jpeg_and_png_identical():
    with FakeCamera(lambda: JPG[0]) as c:
        f = Camera(c.url("/snapshot")).fetch()
        assert (f.data, f.kind, f.ext) == (JPG[0], "snapshot", "jpg") and f.elapsed_s >= 0
    with FakeCamera(lambda: PNG) as c:
        f = Camera(c.url("/snapshot")).fetch()
        assert (f.data, f.ext, f.content_type) == (PNG, "png", "image/png")


@pytest.mark.parametrize("query", ["", "?cl=0", "?nb=1", "?cl=0&nb=1"])
@pytest.mark.parametrize("skip", [0, 1, 3])
def test_mjpeg_returns_part_after_skip(cam, query, skip):
    cam.disconnected.clear()
    f = Camera(cam.url("/stream" + query), mjpeg_skip=skip, timeout_s=5).fetch()
    assert f.kind == "mjpeg" and f.data == JPG[skip] and f.ext == "jpg"
    assert cam.disconnected.wait(5), "connection was not closed after the frame"


def test_trickle_times_out(cam):
    t = time.monotonic()
    with pytest.raises(FetchError):
        Camera(cam.url("/trickle"), timeout_s=1).fetch()
    assert time.monotonic() - t < 7


def test_big_stops_at_max_bytes(cam):
    with pytest.raises(FetchError):
        Camera(cam.url("/big"), max_bytes=300_000, timeout_s=5).fetch()


def test_half_part_is_not_returned(cam):
    with pytest.raises(FetchError):
        Camera(cam.url("/half"), timeout_s=3).fetch()


@pytest.mark.parametrize("path", ["/html", "/empty", "/missing", "/basic/snapshot", "/redirect"])
def test_bad_responses(cam, path):
    with pytest.raises(FetchError):
        Camera(cam.url(path), timeout_s=3).fetch()


def test_connection_refused():
    with FakeCamera(lambda: JPG[0]) as c:
        url = c.url("/snapshot")
    with pytest.raises(FetchError):
        Camera(url, timeout_s=3).fetch()


@pytest.mark.parametrize("url", ["file:///etc/passwd", "ftp://127.0.0.1/x", "http://"])
def test_bad_schemes(url):
    with pytest.raises((FetchError, ValueError)):
        Camera(url).fetch()


@pytest.mark.parametrize("path", ["/basic/snapshot", "/digest/snapshot"])
def test_auth_from_arguments_and_url(cam, path):
    f = Camera(cam.url(path), USER, PASSWORD).fetch()
    assert f.data in JPG
    url = cam.url(path).replace("http://", f"http://{USER}:{PASSWORD}@")
    assert Camera(url).fetch().data in JPG
    with pytest.raises(FetchError):
        Camera(cam.url(path), USER, "wrong").fetch()


def test_no_secret_in_logs_or_errors(cam, caplog):
    caplog.set_level(logging.DEBUG)
    secret_q = "tok3n-abc"
    errs = []
    for path, kw in [("/digest/snapshot", dict(user=USER, password="wrong-pw-777")),
                     ("/missing", {}), ("/html", {}), ("/trickle", dict(timeout_s=1))]:
        url = cam.url(path + f"?key={secret_q}").replace("http://", f"http://{USER}:{PASSWORD}@")
        try:
            Camera(url, **kw).fetch()
        except FetchError as e:
            errs.append(str(e))
    text = " ".join(errs) + " " + caplog.text
    for s in (PASSWORD, "wrong-pw-777", secret_q):
        assert s not in text
    assert PASSWORD not in repr(Camera(cam.url("/x").replace("http://", f"http://{USER}:{PASSWORD}@")))


def test_redact_url():
    assert redact_url("http://u:p@10.0.0.1:8080/a/b?x=1&token=abc") == \
        "http://10.0.0.1:8080/a/b?x=***&token=***"
    assert redact_url("https://host/snap?abc123") == "https://host/snap?***"
    assert redact_url("http://[::1]:80/x#frag") == "http://[::1]:80/x"
    assert redact_url("http://host/p") == "http://host/p"
    assert "secret" not in redact_url("http://host:notaport/?k=secret")


@pytest.mark.parametrize("path", ["/slowstatus", "/slowheaders"])
def test_hard_deadline_covers_status_line_and_headers(cam, path):
    import threading
    t = time.monotonic()
    with pytest.raises(FetchError):
        Camera(cam.url(path), timeout_s=1).fetch()
    assert time.monotonic() - t < 3
    time.sleep(0.3)
    assert not [t for t in threading.enumerate() if isinstance(t, threading.Timer)]   # no timer left


def test_hard_deadline_works_when_tls_wrapping_detaches_the_socket(cam, monkeypatch):
    """Like SSLContext.wrap_socket: a new object takes over the descriptor (no certificate needed)."""
    class Ctx:
        verify_mode, check_hostname, post_handshake_auth = ssl.CERT_NONE, False, None

        def wrap_socket(self, sock, server_hostname=None):
            timeout = sock.gettimeout()
            new = socket.socket(fileno=sock.detach())
            new.settimeout(timeout)
            return new
    monkeypatch.setattr(ssl, "_create_unverified_context", lambda *a, **k: Ctx())
    url = cam.url("/slowheaders").replace("http://", "https://")
    t = time.monotonic()
    with pytest.raises(FetchError):
        Camera(url, tls_verify=False, timeout_s=1).fetch()
    assert 0.8 < time.monotonic() - t < 3


def test_connection_opened_after_the_deadline_is_closed(cam, monkeypatch):
    """The timer fires once; the auth retry may open its socket after that."""
    real = socket.create_connection

    def late(*a, **k):
        time.sleep(1.2)
        return real(*a, **k)
    monkeypatch.setattr(socket, "create_connection", late)
    t = time.monotonic()
    with pytest.raises(FetchError):
        Camera(cam.url("/slowheaders"), timeout_s=1).fetch()
    assert time.monotonic() - t < 4


@pytest.mark.parametrize("url", ["http://u:pa/ss@host/x", "http://u:pa?ss@host/x",
                                 "http://u:pa#ss@host/x", "http://host/x?next=a@b"])
def test_at_sign_outside_authority_is_rejected_without_showing_it(url):
    with pytest.raises(ValueError) as ei:
        Camera(url)
    assert "pa" not in str(ei.value).replace("password", "")
    assert redact_url(url) == "<invalid url>"


def test_same_camera_works_again_after_rejections(cam):
    c = Camera(cam.url("/digest/snapshot"), USER, PASSWORD, timeout_s=3)
    assert c.fetch().data in JPG
    cam.reject = True
    for _ in range(3):
        with pytest.raises(FetchError):
            c.fetch()
    cam.reject = False
    assert c.fetch().data in JPG


@pytest.mark.parametrize("path", ["/basic/snapshot", "/digest/snapshot"])
def test_rejected_credentials_are_tried_once(cam, path):
    with pytest.raises(FetchError, match="401"):
        Camera(cam.url(path), USER, "wrong", timeout_s=3).fetch()
    assert len(cam.requests) == 2          # the challenge, then one authenticated attempt


def test_stale_nonce_gets_one_more_try(cam):
    c = Camera(cam.url("/digest/snapshot"), USER, PASSWORD, timeout_s=3)
    cam.stale = 1
    assert c.fetch().data in JPG and len(cam.requests) == 3
    cam.requests.clear()
    cam.stale = 99
    with pytest.raises(FetchError, match="401"):
        c.fetch()
    assert len(cam.requests) == 3


def test_socket_timeout_is_the_fetch_timeout(cam, monkeypatch):
    """A camera may be silent for more than 5 s when the fetch timeout allows it."""
    seen, real = [], socket.create_connection
    monkeypatch.setattr(socket, "create_connection",
                        lambda address, timeout, *a: seen.append(timeout) or real(address, timeout, *a))
    Camera(cam.url("/snapshot"), timeout_s=30).fetch()
    assert seen == [30]


@pytest.mark.parametrize("path", ["/onepart", "/reset", "/chunkcut"])
def test_mjpeg_keeps_the_part_it_has_when_the_stream_breaks(cam, path):
    f = Camera(cam.url(path), timeout_s=1).fetch()
    assert (f.data, f.kind) == (JPG[0], "mjpeg")


def test_body_cut_by_the_deadline_is_not_a_frame(cam, monkeypatch):
    real = http.client.HTTPResponse.read1

    def read1(self, *a):    # as on Linux: recv returns b"" once the timer has shut the socket down
        try:
            return real(self, *a)
        except OSError:
            return b""
    monkeypatch.setattr(http.client.HTTPResponse, "read1", read1)
    with pytest.raises(FetchError, match="timed out"):
        Camera(cam.url("/stall"), timeout_s=1).fetch()

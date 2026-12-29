import builtins
import json
import logging
import socket
import time
from types import SimpleNamespace

import pytest

from meter_ocr.mqtt import NullPublisher, Publisher

S = SimpleNamespace(mqtt_host="broker.invalid", mqtt_port=1883, mqtt_user="u", mqtt_password="pw-xyz-987",
                    mqtt_tls=False, mqtt_ca_file="", base_topic="meter_ocr/gas",
                    ha_prefix="homeassistant", device_id="gas_meter", device_name="Gas meter",
                    ha_state_class="total")


class FakeClient:
    def __init__(self):
        self.calls, self.sent = [], []

    def _rec(self, name, *a, **k):
        self.calls.append((name, a, k))

    def username_pw_set(self, *a, **k): self._rec("username_pw_set", *a, **k)
    def tls_set(self, *a, **k): self._rec("tls_set", *a, **k)
    def will_set(self, *a, **k): self._rec("will_set", *a, **k)
    def reconnect_delay_set(self, *a, **k): self._rec("reconnect_delay_set", *a, **k)
    def connect_async(self, *a, **k): self._rec("connect_async", *a, **k)
    def loop_start(self): self._rec("loop_start")
    def loop_stop(self): self._rec("loop_stop")
    def disconnect(self): self._rec("disconnect")
    def subscribe(self, t): self._rec("subscribe", t)

    def publish(self, topic, payload, qos=0, retain=False):
        self.sent.append((topic, payload, qos, retain))
        self._rec("publish", topic)


def make(**kw):
    c = FakeClient()
    return Publisher(SimpleNamespace(**{**S.__dict__, **kw}), "0.2.0", client=c), c


def connect(p, c):
    p._on_connect(c, None, {}, 0, None)


def topics(c):
    return [t for t, *_ in c.sent]


def test_lwt_before_connect_and_never_blocks():
    p, c = make()
    p.start()
    names = [n for n, *_ in c.calls]
    assert names.index("will_set") < names.index("connect_async") < names.index("loop_start")
    will = next(a for n, a, k in c.calls if n == "will_set")
    assert will[0] == "meter_ocr/gas/availability" and will[1] == "offline"
    assert next(k for n, a, k in c.calls if n == "will_set") == {"qos": 1, "retain": True}


def test_on_connect_publishes_discovery_online_value_diag():
    p, c = make()
    p.start()
    p.publish_value("1234.567", "2026-01-01T00:00:00Z")
    p.publish_diag({"status": "ok", "confidence": 99.5})
    assert c.sent == []                                  # not connected: nothing sent
    connect(p, c)
    assert ("subscribe", ("homeassistant/status",), {}) in c.calls
    # value and diag are QoS 0: a QoS 1 resend after a reconnect would overwrite the newer value
    assert all(r and q == (0 if t.endswith(("/value", "/diag")) else 1) for t, _, q, r in c.sent)
    cfg = [t for t in topics(c) if t.endswith("/config")]
    assert sorted(cfg) == sorted(f"homeassistant/sensor/gas_meter/{k}/config"
                                 for k in ("gas", "status", "confidence", "last_good"))
    gas = json.loads(dict((t, p_) for t, p_, *_ in c.sent)["homeassistant/sensor/gas_meter/gas/config"])
    assert gas["device_class"] == "gas" and gas["unit_of_measurement"] == "m³"
    assert gas["state_class"] == "total" and gas["unique_id"] == "gas_meter_gas"
    assert gas["state_topic"] == "meter_ocr/gas/value"
    assert gas["availability_topic"] == "meter_ocr/gas/availability"
    assert gas["device"]["identifiers"] == ["gas_meter"] and gas["device"]["sw_version"] == "0.2.0"
    sent = {t: p_ for t, p_, *_ in c.sent}
    assert sent["meter_ocr/gas/availability"] == "online"
    assert sent["meter_ocr/gas/value"] == "1234.567"
    assert json.loads(sent["meter_ocr/gas/diag"])["status"] == "ok"


def test_disconnected_publish_is_silent_and_newest_value_goes_out_on_reconnect():
    p, c = make()
    p.start()
    connect(p, c)
    p._on_disconnect(c, None, None)
    c.sent.clear()
    p.publish_value("1.000", "t")
    p.publish_value("2.000", "t")
    p.publish_diag({"status": "fetch_error"})
    assert c.sent == []
    connect(p, c)
    vals = [pl for t, pl, *_ in c.sent if t.endswith("/value")]
    assert vals == ["2.000"]


def test_connected_publish_goes_out_immediately():
    p, c = make()
    connect(p, c)
    c.sent.clear()
    p.publish_value("3.000", "t")
    assert c.sent == [("meter_ocr/gas/value", "3.000", 0, True)]


def test_ha_birth_republishes_all():
    p, c = make()
    connect(p, c)
    p.publish_value("5.000", "t")
    c.sent.clear()
    p._on_message(c, None, SimpleNamespace(topic="homeassistant/status", payload=b"offline"))
    assert c.sent == []
    p._on_message(c, None, SimpleNamespace(topic="homeassistant/status", payload=b"online"))
    assert len([t for t in topics(c) if t.endswith("/config")]) == 4
    assert "meter_ocr/gas/value" in topics(c)


def test_stop_publishes_offline():
    p, c = make()
    p.start()
    connect(p, c)
    c.sent.clear()
    p.stop()
    assert c.sent == [("meter_ocr/gas/availability", "offline", 1, True)]
    assert [n for n, *_ in c.calls][-2:] == ["disconnect", "loop_stop"]


def test_refused_connect_does_nothing():
    p, c = make()
    p._on_connect(c, None, {}, 5, None)
    assert not p.connected and c.sent == []


def test_tls_and_user(monkeypatch):
    p, c = make(mqtt_tls=True, mqtt_ca_file="/ca.pem")
    p.start()
    assert ("tls_set", (), {"ca_certs": "/ca.pem"}) in c.calls
    assert ("username_pw_set", ("u", "pw-xyz-987"), {}) in c.calls


def test_without_paho_gives_clear_error(monkeypatch):
    real = builtins.__import__

    def fake(name, *a, **k):
        if name.startswith("paho"):
            raise ImportError(name)
        return real(name, *a, **k)
    monkeypatch.setattr(builtins, "__import__", fake)
    with pytest.raises(RuntimeError, match=r"meter-ocr\[mqtt\]"):
        Publisher(SimpleNamespace(**S.__dict__), "0.2.0")


def test_null_publisher_is_inert():
    n = NullPublisher()
    n.start(); n.publish_value("1", "t"); n.publish_diag({}); n.stop()
    assert n.connected is False


def test_password_not_in_repr_or_logs(caplog):
    caplog.set_level(logging.DEBUG)
    p, c = make()
    p.start()
    connect(p, c)
    p._on_connect(c, None, {}, 5, None)
    assert "pw-xyz-987" not in repr(p) + caplog.text


def unreachable(caplog):
    return [r.getMessage() for r in caplog.records
            if r.levelno == logging.WARNING and "cannot connect" in r.getMessage()]


def test_unreachable_broker_is_logged_at_most_every_five_minutes(monkeypatch, caplog):
    now = [1000.0]
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    p, c = make(mqtt_user="user-4711")

    def fail(later):
        now[0] += later
        c.on_connect_fail(c, None)
        return len(unreachable(caplog))
    assert [fail(0), fail(299), fail(1), fail(10)] == [1, 1, 2, 2]
    connect(p, c)
    assert fail(1) == 3                                  # the link was up in between
    assert "broker.invalid:1883" in unreachable(caplog)[0]
    assert "pw-xyz-987" not in caplog.text and "user-4711" not in caplog.text


def test_real_client_reports_a_closed_port(caplog):
    pytest.importorskip("paho.mqtt.client")
    with socket.create_server(("127.0.0.1", 0)) as s:
        port = s.getsockname()[1]
    p = Publisher(SimpleNamespace(**{**S.__dict__, "mqtt_host": "127.0.0.1", "mqtt_port": port}), "t")
    p.start()
    try:
        end = time.monotonic() + 8
        while not unreachable(caplog) and time.monotonic() < end:
            time.sleep(0.05)
    finally:
        p.stop()
    assert unreachable(caplog) == [f"mqtt cannot connect to 127.0.0.1:{port}"]

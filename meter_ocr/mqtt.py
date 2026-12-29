"""MQTT publisher with Home Assistant discovery.  paho is imported only when a Publisher is made."""
from __future__ import annotations

import json
import logging
import threading
import time

log = logging.getLogger(__name__)


class NullPublisher:
    """Log-only mode."""
    connected = False

    def start(self): ...
    def stop(self): ...
    def publish_value(self, text, iso): ...
    def publish_diag(self, d): ...


class Publisher:
    def __init__(self, settings, version, client=None):
        self.s, self.version = settings, version
        if client is None:
            try:
                import paho.mqtt.client as mqtt
            except ImportError:
                raise RuntimeError("install meter-ocr[mqtt]") from None
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2,
                                 client_id=f"meter_ocr_{settings.device_id}")
        self.client = client
        self.connected = False
        self._lock = threading.Lock()
        self._value = self._diag = None
        self._fail_logged = None    # monotonic time of the last "cannot connect" warning
        self._base = settings.base_topic
        self._status_topic = f"{settings.ha_prefix}/status"
        client.on_connect, client.on_disconnect = self._on_connect, self._on_disconnect
        client.on_message = self._on_message
        client.on_connect_fail = self._on_connect_fail

    def __repr__(self):
        return f"Publisher({self.s.mqtt_host}:{self.s.mqtt_port})"

    def start(self):
        s, c = self.s, self.client
        if s.mqtt_user:
            c.username_pw_set(s.mqtt_user, s.mqtt_password or None)
        if s.mqtt_tls:
            c.tls_set(ca_certs=s.mqtt_ca_file or None)
        c.will_set(f"{self._base}/availability", "offline", qos=1, retain=True)
        c.reconnect_delay_set(1, 60)
        c.connect_async(s.mqtt_host, s.mqtt_port, keepalive=60)
        c.loop_start()

    def stop(self):
        with self._lock:
            if self.connected:
                info = self.client.publish(f"{self._base}/availability", "offline", qos=1,
                                           retain=True)
                try:
                    info.wait_for_publish(2)
                except Exception:  # noqa: BLE001
                    pass
        self.client.disconnect()
        self.client.loop_stop()

    def publish_value(self, text, iso):
        with self._lock:
            self._value = text
            if self.connected:
                self._pub("value", text)

    def publish_diag(self, d):
        with self._lock:
            self._diag = json.dumps(d, default=str, allow_nan=False)
            if self.connected:
                self._pub("diag", self._diag)

    def _pub(self, sub, payload, qos=0):
        # QoS 0: paho resends unacknowledged QoS 1 messages after on_connect, so an old value
        # would overwrite the newer retained one.  _send_all covers the losses.
        self.client.publish(f"{self._base}/{sub}", payload, qos=qos, retain=True)

    def _discovery(self):
        s, b = self.s, self._base
        common = {"availability_topic": f"{b}/availability",
                  "device": {"identifiers": [s.device_id], "name": s.device_name,
                             "manufacturer": "meter_ocr", "sw_version": self.version}}
        diag = {"entity_category": "diagnostic"}
        ents = {
            "gas": {"name": "Gas", "state_topic": f"{b}/value", "device_class": "gas",
                    "unit_of_measurement": "m³", "state_class": s.ha_state_class,
                    "suggested_display_precision": 3},
            "status": {"name": "Status", "state_topic": f"{b}/diag",
                       "value_template": "{{ value_json.status }}",
                       "json_attributes_topic": f"{b}/diag", **diag},
            "confidence": {"name": "Confidence", "state_topic": f"{b}/diag",
                           "value_template": "{{ value_json.confidence }}",
                           "unit_of_measurement": "%", "state_class": "measurement", **diag},
            "last_good": {"name": "Last good reading", "state_topic": f"{b}/diag",
                          "value_template": "{{ value_json.last_accepted_time }}",
                          "device_class": "timestamp", **diag},
        }
        for key, e in ents.items():
            e = {**e, "unique_id": f"{s.device_id}_{key}", **common}
            yield f"{s.ha_prefix}/sensor/{s.device_id}/{key}/config", json.dumps(e)

    def _send_all(self):
        for topic, payload in self._discovery():
            self.client.publish(topic, payload, qos=1, retain=True)
        self._pub("availability", "online", qos=1)
        if self._value is not None:
            self._pub("value", self._value)
        if self._diag is not None:
            self._pub("diag", self._diag)

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if getattr(reason_code, "is_failure", bool(reason_code)):
            log.warning("mqtt connect refused: %s", reason_code)
            return
        log.info("mqtt connected to %s:%s", self.s.mqtt_host, self.s.mqtt_port)
        with self._lock:
            self.connected = True
            self._fail_logged = None
            client.subscribe(self._status_topic)
            self._send_all()

    def _on_connect_fail(self, client, userdata):
        now = time.monotonic()
        if self._fail_logged is None or now - self._fail_logged >= 300:
            self._fail_logged = now
            log.warning("mqtt cannot connect to %s:%s", self.s.mqtt_host, self.s.mqtt_port)

    def _on_disconnect(self, client, userdata, *args):
        self.connected = False
        log.warning("mqtt disconnected")

    def _on_message(self, client, userdata, msg):
        if msg.topic == self._status_topic and msg.payload.strip() == b"online":
            with self._lock:
                if self.connected:
                    self._send_all()

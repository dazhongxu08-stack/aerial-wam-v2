"""Bridge the D5 internal control plane out onto Wi-Fi.

The Orin publishes and subscribes AMAFOS::Stream on domain 101, tag
PUDU_INTERNAL, over the wired 10.254.254.0/24 network. This process joins
that plane on the USB ethernet and offers the same control topics on Wi-Fi.
Samples are copied through. Nothing is published at startup.
"""

import argparse
import multiprocessing
import os
import queue
import subprocess
import time
from dataclasses import dataclass
from typing import Annotated, Sequence

from cyclonedds.builtin import (
    BuiltinDataReader,
    BuiltinTopicDcpsPublication,
    BuiltinTopicDcpsSubscription,
)
from cyclonedds.core import Listener, Policy, Qos
from cyclonedds.domain import Domain, DomainParticipant
from cyclonedds.idl import IdlStruct
from cyclonedds.idl.types import sequence, uint8
from cyclonedds.pub import DataWriter
from cyclonedds.sub import DataReader
from cyclonedds.topic import Topic
from cyclonedds.util import duration

# Robot subscribes to these. A Wi-Fi client writes them; the wire side forwards.
TO_ROBOT = (
    ("d5w_battery_query_request", "reliable"),
    ("d5w_locomotion_command_request", "reliable"),
    ("d5w_locomotion_gear_query_request", "reliable"),
    ("d5w_locomotion_status_query_request", "reliable"),
    ("d5w_locomotion_style_query_request", "reliable"),
    ("d5w_locomotion_speed", "besteffort"),
    ("d5w_locomotion_posture", "besteffort"),
    ("d5w_locomotion_gear_setting", "besteffort"),
    ("d5w_locomotion_style_setting", "besteffort"),
)

# Robot publishes these. The wire side reads them and the Wi-Fi side offers them.
# Raw lidar clouds stay on the wire; they are too large to mirror onto the LAN.
FROM_ROBOT = (
    ("d5w_battery_query_response", "reliable"),
    ("d5w_locomotion_command_response", "reliable"),
    ("d5w_locomotion_gear_query_response", "reliable"),
    ("d5w_locomotion_status_query_response", "reliable"),
    ("d5w_locomotion_style_query_response", "reliable"),
    ("d5w_imu_data", "besteffort"),
    ("d5w_localization_data", "besteffort"),
    ("d5w_localization_status", "besteffort"),
    ("d5w_navigation_status", "besteffort"),
)


@dataclass
class Stream(IdlStruct, typename="AMAFOS::Stream"):
    m_data: Annotated[Sequence[int], sequence(uint8, 10485760)]


def _qos(kind: str) -> Qos:
    common = (
        Policy.History.KeepLast(depth=5 if kind == "reliable" else 1),
        Policy.DataRepresentation(
            use_cdrv0_representation=True,
            use_xcdrv2_representation=True,
        ),
    )
    if kind == "reliable":
        return Qos(
            Policy.Reliability.Reliable(max_blocking_time=duration(seconds=10)),
            Policy.Durability.TransientLocal,
            *common,
        )
    return Qos(
        Policy.Reliability.BestEffort,
        Policy.Durability.Volatile,
        *common,
    )


def _xml(iface, peers, multicast, index):
    peer_xml = "".join(f'<Peer Address="{peer}"/>' for peer in peers)
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<CycloneDDS xmlns="https://cdds.io/config">
  <Domain Id="any">
    <General>
      <Transport>udp</Transport>
      <AllowMulticast>{multicast}</AllowMulticast>
      <Interfaces>
        <NetworkInterface name="{iface}" prefer_multicast="false" presence_required="true"/>
      </Interfaces>
      <DontRoute>false</DontRoute>
      <EnableMulticastLoopback>true</EnableMulticastLoopback>
    </General>
    <Discovery>
      <Tag>PUDU_INTERNAL</Tag>
      <ParticipantIndex>{index}</ParticipantIndex>
      <MaxAutoParticipantIndex>30</MaxAutoParticipantIndex>
      <Peers>{peer_xml}</Peers>
    </Discovery>
  </Domain>
</CycloneDDS>
"""


def _listener(label: str) -> Listener:
    class _L(Listener):
        def on_publication_matched(self, writer, status) -> None:
            print(f"{label} pub_matched {status.current_count}", flush=True)

        def on_subscription_matched(self, reader, status) -> None:
            print(f"{label} sub_matched {status.current_count}", flush=True)

        def on_offered_incompatible_qos(self, writer, status) -> None:
            print(f"{label} offered_incompatible {status.last_policy_id}", flush=True)

        def on_requested_incompatible_qos(self, reader, status) -> None:
            print(f"{label} requested_incompatible {status.last_policy_id}", flush=True)

    return _L()


def run_side(role: str, domain_id: int, config: str, inbox, outbox) -> None:
    # An inherited URI replaces this XML and pins both sides to the wire.
    os.environ.pop("CYCLONEDDS_URI", None)
    config = config.replace(
        "</Domain>",
        "<Tracing><Verbosity>config</Verbosity>"
        f"<OutputFile>/tmp/pudu-d5-docs/dds-{role}.log</OutputFile></Tracing></Domain>",
    )
    # Domain.__del__ deletes the whole domain. Keep this object for the process lifetime,
    # or the participant falls back to the default interface (Wi-Fi) and misses the robot.
    domain = Domain(domain_id, config)
    Stream.__idl__.fill_type_data()
    participant = DomainParticipant(domain_id)
    holders = []
    writers = {}
    readers = []
    if role == "wire":
        write_topics, read_topics = TO_ROBOT, FROM_ROBOT
    else:
        write_topics, read_topics = FROM_ROBOT, TO_ROBOT
    for name, kind in write_topics:
        label = f"{role} {name}"
        listener = _listener(label)
        holders.append(listener)
        topic = Topic(participant, name, Stream)
        writers[name] = DataWriter(participant, topic, qos=_qos(kind), listener=listener)
    for name, kind in read_topics:
        label = f"{role} {name}"
        listener = _listener(label)
        holders.append(listener)
        topic = Topic(participant, name, Stream)
        readers.append((name, DataReader(participant, topic, qos=_qos(kind), listener=listener)))
    print(f"{role} ready writers={len(writers)} readers={len(readers)}", flush=True)
    forwarded = {}
    while True:
        for name, reader in readers:
            for sample in reader.take(8):
                payload = bytes(sample.m_data)
                outbox.put((name, payload))
                forwarded[name] = forwarded.get(name, 0) + 1
                if forwarded[name] == 1 or forwarded[name] % 100 == 0:
                    print(f"{role} forward {name} n={forwarded[name]} {len(payload)}B", flush=True)
        while True:
            try:
                name, payload = inbox.get_nowait()
            except queue.Empty:
                break
            writer = writers.get(name)
            if writer is None:
                continue
            writer.write(Stream(m_data=payload))
            print(f"{role} wrote {name} {len(payload)}B", flush=True)
        if domain.domain_id < 0:
            raise RuntimeError(f"{role} domain closed")
        time.sleep(0.02)


def listen(seconds: float) -> None:
    """Subscribe on Wi-Fi and report samples the bridge forwarded. Writes nothing."""
    participant = DomainParticipant(102)
    holders = []
    readers = []
    matched = {}

    def _on_match(name: str):
        class _L(Listener):
            def on_subscription_matched(self, reader, status) -> None:
                matched[name] = status.current_count
                print(f"wifi-client {name} matched {status.current_count}", flush=True)

        return _L()

    for name, kind in FROM_ROBOT:
        listener = _on_match(name)
        holders.append(listener)
        topic = Topic(participant, name, Stream)
        readers.append((name, DataReader(participant, topic, qos=_qos(kind), listener=listener)))
    counts = {}
    deadline = time.time() + seconds
    while time.time() < deadline:
        for name, reader in readers:
            for sample in reader.take(8):
                raw = bytes(sample.m_data)
                counts[name] = counts.get(name, 0) + 1
                if counts[name] == 1:
                    text = raw.decode("utf-8", "replace")
                    print(f"DATA {name} {len(raw)}B {text[:160]!r}", flush=True)
        time.sleep(0.05)
    print("COUNTS " + " ".join(f"{name}={counts.get(name, 0)}" for name, _ in FROM_ROBOT), flush=True)


def peek(seconds: float) -> None:
    participant = DomainParticipant(102)
    pubs = BuiltinDataReader(participant, BuiltinTopicDcpsPublication)
    subs = BuiltinDataReader(participant, BuiltinTopicDcpsSubscription)
    found = set()
    deadline = time.time() + seconds
    want = {name for name, _ in TO_ROBOT + FROM_ROBOT}
    while time.time() < deadline:
        for kind, reader in (("W", pubs), ("R", subs)):
            for sample in reader.take(20):
                if sample.topic_name in want:
                    found.add(f"{kind} {sample.topic_name}")
        time.sleep(0.2)
    print(f"PEEK {len(found)}")
    for line in sorted(found):
        print(line)


def _ifaddr(dev: str) -> str:
    return subprocess.check_output(["ipconfig", "getifaddr", dev], text=True).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description="Forward D5 control between the wire and Wi-Fi")
    parser.add_argument("--peek", action="store_true", help="list control topics visible on Wi-Fi, then exit")
    parser.add_argument("--listen", action="store_true", help="read forwarded dog data from Wi-Fi, then exit")
    parser.add_argument("--peek-seconds", type=float, default=8.0)
    parser.add_argument("--peer", default="", help="Wi-Fi discovery peer. Default is this machine.")
    args = parser.parse_args()
    os.environ.pop("CYCLONEDDS_URI", None)
    wifi_ip = _ifaddr("en0")
    if args.peek or args.listen:
        peer = args.peer or wifi_ip
        domain = Domain(102, _xml("en0", (peer,), "true", "8"))
        if args.listen:
            listen(args.peek_seconds)
        else:
            peek(args.peek_seconds)
        del domain
        return
    wire_ip = _ifaddr("en7")
    wifi_config = _xml("en0", (wifi_ip,), "true", "5")
    wire_config = _xml("en7", ("10.254.254.1", "10.254.254.10"), "false", "0")
    ctx = multiprocessing.get_context("spawn")
    to_wire = ctx.Queue()
    to_wifi = ctx.Queue()
    wire = ctx.Process(
        target=run_side,
        args=("wire", 101, wire_config, to_wire, to_wifi),
        name="d5-wire",
    )
    wifi = ctx.Process(
        target=run_side,
        args=("wifi", 102, wifi_config, to_wifi, to_wire),
        name="d5-wifi",
    )
    wire.start()
    wifi.start()
    print(
        f"bridge wire={wire_ip} domain=101 wifi={wifi_ip} domain=102 tag=PUDU_INTERNAL",
        flush=True,
    )
    try:
        while wire.is_alive() and wifi.is_alive():
            time.sleep(0.5)
    finally:
        wire.terminate()
        wifi.terminate()
        wire.join(timeout=2)
        wifi.join(timeout=2)
    raise SystemExit("bridge side stopped")


if __name__ == "__main__":
    main()

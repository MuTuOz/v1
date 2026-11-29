"""pcap -> half-open 5-second windows -> testbed_net_v1 feature rows (CSV).

The SAME function is used to build the training set and to score live captures,
so the trained model always sees features produced the identical way (parity by
construction). Offline only: reads an explicitly supplied pcap, never sniffs or
sends. Capture the pcap separately, e.g. on the monitored host:

    sudo tcpdump -i eth0 -w capture.pcap

then:

    python3 -m testbed_pipeline.extract_features capture.pcap \
        --monitor-ip 10.96.27.10 --out windows.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from .feature_contract import FEATURES, META_COLUMNS, STAT_FUNCS, FEATURE_VERSION


def _mss(tcp) -> int | None:
    for opt in getattr(tcp, "options", []) or []:
        if (isinstance(opt, tuple) and opt[0] in ("MSS", "mss")) and opt[1] is not None:
            try:
                return int(opt[1])
            except (TypeError, ValueError):
                return None
    return None


def extract_windows(packets, monitor_ip: str, window_seconds: int = 5, origin: float = 0.0):
    """Yield one dict per non-empty window: meta columns + the 63 features."""
    from scapy.layers.inet import IP, TCP, UDP
    from scapy.layers.l2 import Ether

    groups: dict[float, list] = defaultdict(list)
    for pkt in packets:
        if IP not in pkt:
            continue
        ip = pkt[IP]
        if monitor_ip not in (ip.src, ip.dst):
            continue
        ts = float(pkt.time)
        if not math.isfinite(ts):
            continue
        start = origin + math.floor((ts - origin) / window_seconds) * window_seconds
        groups[start].append(pkt)

    for start, ps in sorted(groups.items()):
        ips = [p[IP] for p in ps]
        times = sorted(float(p.time) for p in ps)
        deltas = list(np.diff(times)) if len(times) > 1 else []
        row: dict[str, float] = {name: 0.0 for name in FEATURES}

        # ---- count groups ----
        row["network_packets_all_count"] = len(ps)
        row["network_packets_src_count"] = sum(ip.src == monitor_ip for ip in ips)
        row["network_packets_dst_count"] = sum(ip.dst == monitor_ip for ip in ips)
        def uniq(getter):
            vals = [getter(p) for p in ps]
            src = {a for a, _ in vals if a is not None}
            dst = {b for _, b in vals if b is not None}
            return len(src | dst), len(src), len(dst)
        ipc = uniq(lambda p: (p[IP].src, p[IP].dst))
        row["network_ips_all_count"], row["network_ips_src_count"], row["network_ips_dst_count"] = ipc
        macc = uniq(lambda p: (p[Ether].src, p[Ether].dst) if Ether in p else (None, None))
        row["network_macs_all_count"], row["network_macs_src_count"], row["network_macs_dst_count"] = macc
        def ports(p):
            if TCP in p:
                return int(p[TCP].sport), int(p[TCP].dport)
            if UDP in p:
                return int(p[UDP].sport), int(p[UDP].dport)
            return None, None
        prtc = uniq(ports)
        row["network_ports_all_count"], row["network_ports_src_count"], row["network_ports_dst_count"] = prtc
        protos_src = {int(p[IP].proto) for p in ps if p[IP].src == monitor_ip}
        protos_dst = {int(p[IP].proto) for p in ps if p[IP].dst == monitor_ip}
        row["network_protocols_all_count"] = len({int(p[IP].proto) for p in ps})
        row["network_protocols_src_count"] = len(protos_src)
        row["network_protocols_dst_count"] = len(protos_dst)

        # ---- tcp flag counts ----
        for flag, bit in [("fin", 1), ("syn", 2), ("rst", 4), ("psh", 8), ("ack", 16), ("urg", 32)]:
            row[f"network_tcp-flags-{flag}_count"] = sum(
                TCP in p and bool(int(p[TCP].flags) & bit) for p in ps)

        # ---- fragmentation & interval ----
        row["network_fragmented-packets"] = sum(
            bool(int(ip.flags) & 1) or int(ip.frag) > 0 for ip in ips)
        row["network_interval-packets"] = float(np.mean(deltas)) if deltas else 0.0

        # ---- statistic groups ----
        def frame_len(p):
            return len(bytes(p))
        series = {
            "packet-size": [frame_len(p) for p in ps],
            "ip-length": [int(ip.len) if ip.len is not None else len(bytes(ip)) for ip in ips],
            "ttl": [int(ip.ttl) for ip in ips],
            "ip-flags": [int(ip.flags) for ip in ips],
            "tcp-flags": [int(p[TCP].flags) for p in ps if TCP in p],
            "window-size": [int(p[TCP].window) for p in ps if TCP in p],
            "payload-length": [len(bytes(p[TCP].payload if TCP in p else p[UDP].payload))
                               for p in ps if TCP in p or UDP in p],
            "header-length": [int(ip.ihl) * 4 if ip.ihl is not None else len(bytes(ip)) - len(bytes(ip.payload))
                              for ip in ips],
            "mss": [m for m in (_mss(p[TCP]) for p in ps if TCP in p) if m is not None],
            "time-delta": [float(d) for d in deltas],
        }
        for g, vals in series.items():
            if not vals:
                continue
            arr = np.asarray(vals, dtype=np.float64)
            for s, fn in STAT_FUNCS.items():
                row[f"network_{g}_{s}"] = float(fn(arr))

        meta = {
            "window_start_utc": start,
            "window_seconds": window_seconds,
            "monitor_ip": monitor_ip,
            "n_packets": len(ps),
            "n_tcp": sum(TCP in p for p in ps),
            "n_udp": sum(UDP in p for p in ps),
            "n_with_mss": len(series["mss"]),
        }
        yield {**meta, **row}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pcap", type=Path)
    ap.add_argument("--monitor-ip", required=True)
    ap.add_argument("--window-seconds", type=int, default=5)
    ap.add_argument("--origin", type=float, default=0.0,
                    help="window grid anchor (UTC seconds); keep 0 so windows align across captures")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"refusing to overwrite {a.out}")
    # Import the L2/L3 layers BEFORE opening the reader so scapy registers the
    # link-layer dissector for linktype 1 (Ethernet); otherwise PcapReader falls
    # back to Raw packets and no IP layer is seen.
    import scapy.layers.inet  # noqa: F401
    import scapy.layers.l2  # noqa: F401
    from scapy.utils import PcapReader
    cols = META_COLUMNS + FEATURES
    n = 0
    with PcapReader(str(a.pcap)) as packets, a.out.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for row in extract_windows(packets, a.monitor_ip, a.window_seconds, a.origin):
            w.writerow(row)
            n += 1
    print(json.dumps({"pcap": str(a.pcap), "monitor_ip": a.monitor_ip,
                      "feature_version": FEATURE_VERSION, "windows": n, "out": str(a.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

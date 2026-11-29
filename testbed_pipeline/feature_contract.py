"""testbed_net_v1 — feature contract for the physical Kali→Pi testbed dataset.

This is deliberately NOT the DataSense 71-feature schema. The project could never
verify semantic parity with DataSense's extractor (the raw pcap and extractor
code were never available; see docs/live_feature_compatibility_report.md). So for
the *own-testbed* dataset we define our own, fully pcap-derivable feature set and
use ONE extractor for both training and inference. Parity is then guaranteed by
construction, and any model trained on these features can be evaluated on live
captures produced by the same extractor.

63 features, all computed from an explicitly supplied pcap, for packets whose
source or destination IPv4 address is the monitored host, grouped into half-open
5-second UTC windows. No log/sensor features (the lab has no synchronised sensor
stream); no `network_fragmentation-score` (original formula unknown). Feature
NAMES reuse the DataSense names where a network feature maps cleanly, so the
frozen DataSense model can optionally be run on these windows later as a
domain-shift diagnostic — but that is a separate, clearly-labelled experiment,
not what this dataset is for.

Empty statistic groups (e.g. no TCP packet in a window → tcp-flags/window-size/mss
undefined) are filled with 0.0 and the fill is recorded per window via the
companion count columns (n_packets, n_tcp, n_with_mss), so low-evidence windows
can be filtered downstream. Preprocessing matches the baseline exactly:
NaN/±Inf→0, clip ±1e8, signed log1p, float32.
"""
from __future__ import annotations

import numpy as np

# ---- ordered feature list (the contract) -----------------------------------
_COUNT_GROUPS = ["packets", "ips", "macs", "ports", "protocols"]
_COUNT_DIRS = ["all", "src", "dst"]
_TCP_FLAGS = ["fin", "syn", "rst", "psh", "ack", "urg"]
_STAT_GROUPS = ["packet-size", "ip-length", "ttl", "ip-flags", "tcp-flags",
                "window-size", "payload-length", "header-length", "mss", "time-delta"]
_STATS = ["avg", "max", "min", "std_deviation"]


def _build_features() -> list[str]:
    feats: list[str] = []
    for g in _COUNT_GROUPS:
        for d in _COUNT_DIRS:
            feats.append(f"network_{g}_{d}_count")
    for fl in _TCP_FLAGS:
        feats.append(f"network_tcp-flags-{fl}_count")
    feats.append("network_fragmented-packets")
    feats.append("network_interval-packets")
    for g in _STAT_GROUPS:
        for s in _STATS:
            feats.append(f"network_{g}_{s}")
    return feats


FEATURES: list[str] = _build_features()
assert len(FEATURES) == 63, len(FEATURES)
assert len(set(FEATURES)) == 63

FEATURE_VERSION = "testbed_net_v1"
PREPROCESSING = "signed_log1p_clip_1e8"

# count / evidence columns that travel with every window but are NOT model inputs
META_COLUMNS = ["window_start_utc", "window_seconds", "monitor_ip",
                "n_packets", "n_tcp", "n_udp", "n_with_mss"]

STAT_FUNCS = {"avg": np.mean, "max": np.max, "min": np.min,
              "std_deviation": lambda a: np.std(a)}  # population std, ddof=0


def preprocess(matrix: np.ndarray) -> np.ndarray:
    """Baseline preprocessing, identical to the DataSense model path."""
    x = np.asarray(matrix, dtype=np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.clip(x, -1e8, 1e8)
    return (np.sign(x) * np.log1p(np.abs(x))).astype(np.float32)


def contract_rows() -> list[dict]:
    """Human-readable definition of every feature, for FEATURE_CONTRACT.md / audit."""
    defs = {}
    for g in _COUNT_GROUPS:
        for d in _COUNT_DIRS:
            if g in ("packets", "protocols"):
                where = "relative to the monitored IPv4 address (src = sent by it, dst = sent to it)"
            else:
                where = "src/dst taken from the packet header field; all = union of both"
            defs[f"network_{g}_{d}_count"] = (
                f"Count of distinct {g} ({d}), {where}." if g != "packets"
                else f"Number of packets in the window ({d}), {where}.")
    for fl in _TCP_FLAGS:
        defs[f"network_tcp-flags-{fl}_count"] = f"Packets in the window with the TCP {fl.upper()} flag bit set (non-TCP packets contribute 0)."
    defs["network_fragmented-packets"] = "Packets with the IPv4 More-Fragments flag set or a non-zero fragment offset."
    defs["network_interval-packets"] = "Mean seconds between consecutive packet arrivals in the window (0 if <2 packets)."
    stat_src = {
        "packet-size": "whole captured frame length in bytes",
        "ip-length": "IPv4 total-length header field in bytes",
        "ttl": "IPv4 TTL",
        "ip-flags": "IPv4 flags field as an integer",
        "tcp-flags": "TCP flags field as an integer (TCP packets only)",
        "window-size": "TCP window field (TCP packets only)",
        "payload-length": "transport payload length in bytes (TCP/UDP)",
        "header-length": "IPv4 header length in bytes (IHL*4)",
        "mss": "TCP MSS option value, present only on packets that carry it (usually SYN)",
        "time-delta": "seconds between consecutive packet arrivals (same series as interval-packets)",
    }
    for g in _STAT_GROUPS:
        for s in _STATS:
            kind = {"avg": "arithmetic mean", "max": "maximum", "min": "minimum",
                    "std_deviation": "population standard deviation (ddof=0)"}[s]
            defs[f"network_{g}_{s}"] = f"{kind} of {stat_src[g]} over the window; 0.0 if no applicable packet."
    return [{"index": i, "name": f, "definition": defs[f],
             "model_input": True, "feature_version": FEATURE_VERSION} for i, f in enumerate(FEATURES)]

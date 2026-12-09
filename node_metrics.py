"""Read nodes' performance metrics back from YellowDog: the CPU, RAM and GPU measurements
the metrics script in worker-userdata.sh reports from every node.

In the YCS cluster, the readings are the task pods' GPU nodes', which the cluster's
agent reports (ycs/agent/metrics.sh): rank 0's under the usual names, and a
multi-node run's other ranks' as rank<N>-<name>. measurements splits them by rank.

Each node's measurements are a track in YellowDog, tagged with the node's ID. The
Python SDK has no call for them, so this uses the REST API with the same API key:

  GET /metrics/tracks?namespaces=<namespace>
  GET /metrics/tracks/<track id>/measurements?metrics=<name>&timestamp.min=<time>&timestamp.max=<time>
"""

import os
import re
from datetime import datetime, timedelta, timezone

import requests
from yellowdog_client.common.credentials.api_key_authentication_headers_provider import (
    ApiKeyAuthenticationHeadersProvider,
)
from yellowdog_client.model import ApiKey, NodeSearch

from yd_common import DEFAULT_URL

# What the notebook charts, with a label and unit for each.
GPU_METRICS = {
    "gpu-utilization-percentage": "GPU utilisation (%)",
    "gpu-memory-utilization-percentage": "GPU memory in use (%)",
    "gpu-power-watts": "GPU power (W)",
    "cpu-utilization-percentage": "CPU utilisation (%)",
    "ram-utilization-percentage": "RAM in use (%)",
}
# Read too, for the notebook's summary, but not charted.
SUMMARY_METRICS = {"gpu-temperature-celsius": "GPU temperature (°C)"}
# YellowDog's measurements call takes at most this many metric names at once.
METRICS_PER_REQUEST = 10
TIMEOUT = 30
RANKED = re.compile(r"^rank([1-9][0-9]*)-(.+)$")


def _get(path: str, **params):
    response = requests.get(
        os.environ.get("YD_URL", DEFAULT_URL) + path, params=params, timeout=TIMEOUT,
        auth=ApiKeyAuthenticationHeadersProvider(ApiKey(os.environ["YD_KEY"], os.environ["YD_SECRET"])),
    )
    response.raise_for_status()
    return response.json()


def _time(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_nodes(client, pool_id: str | None = None, node_ids=()) -> dict[str, str]:
    """The nodes a run used, by ID, each with its role: every node in a pool made for
    the run (a secondary has no task of its own), else the nodes its tasks ran on."""
    found = {}
    if pool_id:
        for node in client.worker_pool_client.find_nodes(NodeSearch(workerPoolId=pool_id)):
            found[node.id] = (node.details.nodeType if node.details else None) or "node"
    for node_id in node_ids:
        found.setdefault(node_id, "node")
    return found


def measurements(namespace: str, nodes: dict[str, str], start: datetime, end: datetime,
                 metrics=(*GPU_METRICS, *SUMMARY_METRICS), ranks: int = 1) -> list[dict]:
    """Each reading the nodes sent between start and end: node, role, metric, time and value.

    With ranks above 1, a YCS agent's readings of a multi-node run: each rank's become
    a node of their own, "<node>/rank <N>", with the role "rank <N>".
    """
    names = list(metrics) + [f"rank{rank}-{name}" for rank in range(1, ranks) for name in metrics]
    tracks = {}
    page = _get("/metrics/tracks", namespaces=namespace)
    while True:
        for track in page.get("items", []):
            node_id = (track.get("tags") or {}).get("node-id")
            if node_id in nodes:
                tracks[track["id"]] = node_id
        if not page.get("nextSliceId"):
            break
        page = _get("/metrics/tracks", namespaces=namespace, sliceId=page["nextSliceId"])

    # A second either side: the API wants a range of at least a second.
    window = {"timestamp.min": _time(start - timedelta(seconds=1)), "timestamp.max": _time(end + timedelta(seconds=1))}
    rows = []
    for track_id, node_id in tracks.items():
        points = [point for first in range(0, len(names), METRICS_PER_REQUEST)
                  for point in _get(f"/metrics/tracks/{track_id}/measurements",
                                    metrics=names[first:first + METRICS_PER_REQUEST], **window)]
        for point in points:
            if point.get("averageValue") is None:  # a time with no reading
                continue
            node, role, metric = node_id, nodes[node_id], point["metric"]
            if ranks > 1:
                ranked = RANKED.match(metric)
                rank, metric = (int(ranked.group(1)), ranked.group(2)) if ranked else (0, metric)
                node, role = f"{node_id}/rank {rank}", f"rank {rank}"
            rows.append({"node": node, "role": role, "metric": metric,
                         "time": datetime.fromisoformat(point["timestamp"].replace("Z", "+00:00")),
                         "value": point["averageValue"]})
    return sorted(rows, key=lambda row: (row["node"], row["metric"], row["time"]))

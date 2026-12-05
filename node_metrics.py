"""Read nodes' performance metrics back from YellowDog: the CPU, RAM and GPU measurements
the metrics script in worker-userdata.sh reports from every node.

Each node's measurements are a track in YellowDog, tagged with the node's ID. The
Python SDK has no call for them, so this uses the REST API with the same API key:

  GET /metrics/tracks?namespaces=<namespace>
  GET /metrics/tracks/<track id>/measurements?metrics=<name>&timestamp.min=<time>&timestamp.max=<time>
"""

import os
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
}
TIMEOUT = 30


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
                 metrics=tuple(GPU_METRICS)) -> list[dict]:
    """Each reading the nodes sent between start and end: node, role, metric, time and value."""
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
        for point in _get(f"/metrics/tracks/{track_id}/measurements", metrics=list(metrics), **window):
            if point.get("averageValue") is None:  # a time with no reading
                continue
            rows.append({"node": node_id, "role": nodes[node_id], "metric": point["metric"],
                         "time": datetime.fromisoformat(point["timestamp"].replace("Z", "+00:00")),
                         "value": point["averageValue"]})
    return sorted(rows, key=lambda row: (row["node"], row["metric"], row["time"]))

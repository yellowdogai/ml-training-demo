"""node_metrics.py against a stubbed YellowDog metrics API: no account needed.

  python -m unittest discover tests
"""

import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import node_metrics  # noqa: E402

MAIN, SECONDARY, OTHER = "ydid:node:1", "ydid:node:2", "ydid:node:9"
START = datetime(2026, 12, 4, 14, 51, tzinfo=timezone.utc)
END = datetime(2026, 12, 4, 14, 55, tzinfo=timezone.utc)


def api(path, params):
    """Two pages of tracks, one of another node's; readings, one time without a value."""
    if path == "/metrics/tracks":
        if "sliceId" not in params:
            return {"items": [{"id": "t1", "tags": {"node-id": MAIN}}, {"id": "t9", "tags": {"node-id": OTHER}}],
                    "nextSliceId": "next"}
        return {"items": [{"id": "t2", "tags": {"node-id": SECONDARY}}], "nextSliceId": None}
    track = path.split("/")[3]
    return [
        {"metric": "gpu-utilization-percentage", "timestamp": "2026-12-04T14:53:11Z", "averageValue": 100.0 if track == "t1" else 50.0},
        {"metric": "gpu-utilization-percentage", "timestamp": "2026-12-04T14:53:12Z", "averageValue": None},
    ]


class MeasurementsTest(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def get(url, params, timeout, auth):
            path = url.split("/api", 1)[1]
            self.calls.append((path, params))
            return SimpleNamespace(json=lambda: api(path, params), raise_for_status=lambda: None)

        patches = [mock.patch.object(node_metrics.requests, "get", side_effect=get),
                   mock.patch.dict(os.environ, {"YD_KEY": "k", "YD_SECRET": "s", "YD_URL": "https://example.test/api"})]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_reads_only_the_run_s_nodes_across_every_page_of_tracks(self):
        rows = node_metrics.measurements("ns", {MAIN: "main", SECONDARY: "secondary"}, START, END)
        self.assertEqual([(r["role"], r["value"]) for r in rows], [("main", 100.0), ("secondary", 50.0)])
        self.assertNotIn("/metrics/tracks/t9/measurements", [path for path, _ in self.calls])

    def test_times_without_a_reading_are_left_out(self):
        rows = node_metrics.measurements("ns", {MAIN: "main"}, START, END)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["time"], datetime(2026, 12, 4, 14, 53, 11, tzinfo=timezone.utc))

    def test_asks_for_each_metric_over_the_run_with_a_second_either_side(self):
        node_metrics.measurements("ns", {MAIN: "main"}, START, END)
        path, params = self.calls[-1]
        self.assertEqual(path, "/metrics/tracks/t1/measurements")
        self.assertEqual(params["metrics"], [*node_metrics.GPU_METRICS, *node_metrics.SUMMARY_METRICS])
        self.assertEqual(params["timestamp.min"], "2026-12-04T14:50:59Z")
        self.assertEqual(params["timestamp.max"], "2026-12-04T14:55:01Z")
        self.assertEqual(self.calls[0], ("/metrics/tracks", {"namespaces": "ns"}))


class RunNodesTest(unittest.TestCase):
    def test_a_run_s_pool_gives_every_node_with_its_role_and_tasks_add_theirs(self):
        client = mock.MagicMock()
        client.worker_pool_client.find_nodes.return_value = [
            SimpleNamespace(id=MAIN, details=SimpleNamespace(nodeType="main")),
            SimpleNamespace(id=SECONDARY, details=SimpleNamespace(nodeType="secondary")),
        ]
        nodes = node_metrics.run_nodes(client, "ydid:wrkrpool:1", [MAIN])
        self.assertEqual(nodes, {MAIN: "main", SECONDARY: "secondary"})
        self.assertEqual(client.worker_pool_client.find_nodes.call_args.args[0].workerPoolId, "ydid:wrkrpool:1")

    def test_without_a_pool_the_tasks_nodes_are_used(self):
        client = mock.MagicMock()
        self.assertEqual(node_metrics.run_nodes(client, None, [OTHER]), {OTHER: "node"})
        client.worker_pool_client.find_nodes.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class ClusterRanksTest(unittest.TestCase):
    """A YCS run's readings: one agent's track, rank 1's under rank1- names."""

    def test_each_rank_becomes_a_node_of_its_own(self):
        calls = []

        def get(url, params, timeout, auth):
            path = url.split("/api", 1)[1]
            calls.append(params)
            if path == "/metrics/tracks":
                return SimpleNamespace(json=lambda: {"items": [{"id": "t1", "tags": {"node-id": MAIN}}]},
                                       raise_for_status=lambda: None)
            points = [{"metric": "gpu-utilization-percentage", "timestamp": "2026-12-04T14:53:11Z", "averageValue": 90.0},
                      {"metric": "rank1-gpu-utilization-percentage", "timestamp": "2026-12-04T14:53:11Z", "averageValue": 80.0}]
            # As the API does: only the metrics asked for, and at most 10 of them.
            assert len(params["metrics"]) <= node_metrics.METRICS_PER_REQUEST
            asked = [point for point in points if point["metric"] in params["metrics"]]
            return SimpleNamespace(json=lambda: asked, raise_for_status=lambda: None)

        with mock.patch.object(node_metrics.requests, "get", side_effect=get), \
                mock.patch.dict(os.environ, {"YD_KEY": "k", "YD_SECRET": "s", "YD_URL": "https://example.test/api"}):
            rows = node_metrics.measurements("ns", {MAIN: "node"}, START, END, ranks=2)
        asked = [name for params in calls[1:] for name in params["metrics"]]
        self.assertEqual(len(calls), 3)   # the tracks, then 12 names in two batches
        self.assertEqual(len(asked), len(set(asked)))
        self.assertIn("rank1-gpu-utilization-percentage", asked)
        self.assertIn("rank1-ram-utilization-percentage", asked)
        self.assertEqual([(r["node"], r["role"], r["metric"], r["value"]) for r in rows],
                         [(f"{MAIN}/rank 0", "rank 0", "gpu-utilization-percentage", 90.0),
                          (f"{MAIN}/rank 1", "rank 1", "gpu-utilization-percentage", 80.0)])

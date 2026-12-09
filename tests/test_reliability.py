"""What happens when things go wrong: APIs that fail or stall, runs that can't start,
set-ups that stop halfway, and tasks that are aborted. No account needed.

  python -m unittest discover tests
"""

import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import configure_gcp  # noqa: E402
import configure_ycs  # noqa: E402
import train  # noqa: E402
import ycs_cluster  # noqa: E402
from yellowdog_client.model import WorkerPoolStatus, WorkRequirementStatus  # noqa: E402

ENV = {"YD_KEY": "k", "YD_SECRET": "s", "HF_TOKEN": "secret-token"}


def find_bash() -> str | None:
    """The bash beside sh: on Windows, Git's, not WSL's bash.exe, which runs Linux instead."""
    sh = shutil.which("sh")
    if not sh:
        return None
    beside = Path(sh).with_name("bash.exe" if os.name == "nt" else "bash")
    return str(beside) if beside.exists() else shutil.which("bash")


BASH = find_bash()


def requirement(status):
    return SimpleNamespace(id="ydid:workreq:1", name="run", status=status,
                           taskGroups=[SimpleNamespace(id="ydid:taskgrp:1", starved=False)])


RUNNING, COMPLETED = requirement(WorkRequirementStatus.RUNNING), requirement(WorkRequirementStatus.COMPLETED)


class FollowTest(unittest.TestCase):
    def follow(self, client, **options):
        with mock.patch.object(train.time, "sleep"), mock.patch("builtins.print"):
            return train.follow(client, "ydid:workreq:1", **options)

    def test_a_passing_api_error_is_retried(self):
        client = mock.MagicMock()
        client.work_client.get_work_requirement_by_id.side_effect = [ConnectionError("blip"), RUNNING, COMPLETED]
        client.work_client.find_tasks.return_value = []
        self.assertEqual(self.follow(client), 0)

    def test_an_api_that_keeps_failing_gives_up_rather_than_waits_for_good(self):
        client = mock.MagicMock()
        client.work_client.get_work_requirement_by_id.side_effect = ConnectionError("down")
        with self.assertRaises(train.GaveUp):
            self.follow(client)
        self.assertEqual(client.work_client.get_work_requirement_by_id.call_count, train.POLL_FAILURES)

    def test_a_run_past_its_deadline_is_cancelled(self):
        client = mock.MagicMock()
        client.work_client.get_work_requirement_by_id.return_value = RUNNING
        with self.assertRaises(train.GaveUp) as gave_up:
            self.follow(client, deadline=time.monotonic() - 1)
        client.work_client.cancel_work_requirement_by_id.assert_called_once_with("ydid:workreq:1", True)
        self.assertIn("time allowed", str(gave_up.exception))

    def test_a_run_whose_pool_has_shut_down_is_cancelled(self):
        client = mock.MagicMock()
        client.work_client.get_work_requirement_by_id.return_value = RUNNING
        client.worker_pool_client.get_worker_pool_by_id.return_value = SimpleNamespace(status=WorkerPoolStatus.SHUTDOWN)
        with self.assertRaises(train.GaveUp) as gave_up:
            self.follow(client, pool_id="ydid:wrkrpool:1")
        client.work_client.cancel_work_requirement_by_id.assert_called_once()
        self.assertIn("SHUTDOWN", str(gave_up.exception))

    def test_the_deadline_allows_every_task_s_time_limit_and_the_wait(self):
        args = train.default_options(timeout_minutes=30, wait_minutes=60)
        with mock.patch.object(train.time, "monotonic", return_value=1000.0):
            self.assertEqual(train.follow_deadline(args, 3), 1000.0 + 60 * (60 + 90))


class MainTest(unittest.TestCase):
    def run_main(self, client, *extra):
        argv = ["train.py", "--hf-repo", "org/name", "--cloud", "aws", *extra]
        with mock.patch.object(sys, "argv", argv), mock.patch.dict("os.environ", ENV), \
                mock.patch.object(train, "make_client", return_value=client), \
                mock.patch.object(train.time, "sleep"), mock.patch.object(train, "ensure_dataset_on_hub"), \
                mock.patch("builtins.print"):
            return train.main()

    def client(self):
        client = mock.MagicMock()
        client.work_client.add_work_requirement.return_value = RUNNING
        return client

    def test_stopping_a_two_node_run_cancels_it_and_shuts_its_pool_down(self):
        client = self.client()
        client.work_client.get_work_requirement_by_id.side_effect = KeyboardInterrupt
        with mock.patch.object(train.multinode, "provision", return_value=("ydid:wrkrpool:1", "two nodes")):
            with self.assertRaises(KeyboardInterrupt):
                self.run_main(client, "--nodes", "2")
        client.work_client.cancel_work_requirement_by_id.assert_called_once()
        client.worker_pool_client.shutdown_worker_pool_by_id.assert_called_once_with("ydid:wrkrpool:1")

    def test_giving_up_fails_the_run(self):
        client = self.client()
        client.work_client.get_work_requirement_by_id.return_value = RUNNING
        with mock.patch.object(train, "follow_deadline", return_value=0.0):
            self.assertEqual(self.run_main(client), 1)
        client.work_client.cancel_work_requirement_by_id.assert_called_once()

    def test_a_single_node_run_is_left_to_finish_if_following_stops(self):
        client = self.client()
        client.work_client.get_work_requirement_by_id.side_effect = KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self.run_main(client)
        client.work_client.cancel_work_requirement_by_id.assert_not_called()


try:
    import yd_training_ui as ui
except ImportError:   # the notebook's packages aren't installed
    ui = None


@unittest.skipIf(ui is None, "needs the notebook's packages")
class NotebookTest(unittest.TestCase):
    def test_a_call_that_never_answers_holds_up_no_later_call(self):
        with mock.patch.object(ui, "CALL_TIMEOUT", 0.2):
            for _ in range(6):   # more than any pool of threads would hold
                self.assertIsNone(ui._call(time.sleep, 5))
            self.assertEqual(ui._call(lambda: "answered"), "answered")

    def test_a_failed_call_is_none_not_an_error(self):
        def fails():
            raise ConnectionError("down")
        self.assertIsNone(ui._call(fails))

    def test_a_failed_step_stops_a_headless_run_there(self):
        with mock.patch.object(ui, "AUTO", True), mock.patch.object(ui, "display"), \
                self.assertRaises(RuntimeError) as stopped:
            ui._failed("No usable region.", "See the <b>reasons</b> &amp; fix them.")
        self.assertEqual(str(stopped.exception), "No usable region. See the reasons & fix them.")

    def test_in_the_browser_a_failed_step_only_says_so(self):
        with mock.patch.object(ui, "AUTO", False), mock.patch.object(ui, "display") as shown:
            ui._failed("No usable region.", "detail")
        shown.assert_called_once()


class PasswordTest(unittest.TestCase):
    """A new keyring's password is shown at once, so a later step failing can't lose it."""

    def test_ycs(self):
        shown = []
        with mock.patch.multiple(configure_ycs, account_id=mock.DEFAULT, ensure_role=mock.DEFAULT,
                                 ensure_user=mock.DEFAULT, render_policy=mock.DEFAULT, applier_policy=mock.DEFAULT,
                                 log=mock.DEFAULT, ensure_credential=mock.Mock(return_value="the-password"),
                                 ensure_network=mock.Mock(side_effect=RuntimeError("network failed"))):
            with self.assertRaises(RuntimeError):
                configure_ycs.apply(mock.MagicMock(), ycs_cluster.load_config(), "ns", ycs=mock.MagicMock(),
                                    on_password=shown.append)
        self.assertEqual(shown, ["the-password"])

    def test_gcp(self):
        shown = []
        with mock.patch.multiple(configure_gcp, ensure_service_accounts=mock.DEFAULT, log=mock.DEFAULT,
                                 ensure_credential=mock.Mock(return_value="the-password"),
                                 ensure_firewall=mock.Mock(side_effect=RuntimeError("firewall failed"))):
            with self.assertRaises(RuntimeError):
                configure_gcp.apply(mock.MagicMock(), mock.MagicMock(), {}, "ns", [], on_password=shown.append)
        self.assertEqual(shown, ["the-password"])


class ElasticIpTest(unittest.TestCase):
    def test_teardown_releases_our_addresses_even_with_the_gateway_gone(self):
        released = []
        network = configure_ycs.Network(region="eu-west-2")   # no NAT gateway, no VPC: a teardown that stopped
        with mock.patch.object(configure_ycs, "find_network", return_value=network), \
                mock.patch.object(configure_ycs, "our_addresses",
                                  return_value=[{"AllocationId": "eipalloc-1", "PublicIp": "203.0.113.1"}]), \
                mock.patch.object(configure_ycs, "try_aws", side_effect=lambda *a, region: released.append(a) or ""), \
                mock.patch.object(configure_ycs, "log") as log:
            configure_ycs.delete_network(ycs_cluster.load_config())
        self.assertIn(("ec2", "release-address", "--allocation-id", "eipalloc-1"), released)
        self.assertIn("203.0.113.1: released", [c.args[0].strip() for c in log.call_args_list])

    def test_an_address_that_won_t_release_is_reported_as_billing(self):
        network = configure_ycs.Network(region="eu-west-2")
        with mock.patch.object(configure_ycs, "find_network", return_value=network), \
                mock.patch.object(configure_ycs, "our_addresses", return_value=[{"AllocationId": "eipalloc-1"}]), \
                mock.patch.object(configure_ycs, "try_aws", return_value="InvalidIPAddress.InUse"), \
                mock.patch.object(configure_ycs, "log") as log:
            configure_ycs.delete_network(ycs_cluster.load_config())
        self.assertTrue(any("NOT released, and billing" in c.args[0] for c in log.call_args_list))


STUB_CURL = r"""#!/bin/bash
# Stands in for curl: logs each call's arguments, the files its -H @ and --data-binary @
# name, and plays the uv download as $STUB_UV says: fail, or hang until killed.
echo "$*" >> "$STUB/curl-args"
previous=""
for arg in "$@"; do
  case "$previous" in
    -H|--data-binary) [[ "$arg" == @* && -r "${arg#@}" ]] && cat "${arg#@}" >> "$STUB/curl-files" ;;
  esac
  previous="$arg"
done
case "$*" in
  *astral-sh/uv*)
    touch "$STUB/started"
    if [[ "$STUB_UV" == hang ]]; then sleep 60; fi
    exit 22 ;;
esac
exit 0
"""


@unittest.skipUnless(BASH and shutil.which("sha256sum"), "needs bash")
class RunTaskTest(unittest.TestCase):
    """run_task.sh, with curl stubbed: its uv download fails or hangs, so it goes no further."""

    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.folder, True)
        stub = self.folder / "bin"
        stub.mkdir()
        (stub / "curl").write_text(STUB_CURL, encoding="utf-8", newline="\n")
        (stub / "curl").chmod(0o755)
        self.work = self.folder / "work"
        self.work.mkdir()
        (self.work / "run_task.sh").write_text((ROOT / "task" / "run_task.sh").read_text(encoding="utf-8"),
                                              encoding="utf-8", newline="\n")
        self.env = {"PATH": f"{stub.as_posix()}{os.pathsep}{os.environ['PATH']}", "STUB": self.folder.as_posix(),
                    "HF_REPO": "org/name", "HF_TOKEN": "secret-token", "RUN_ID": "run-1",
                    "TORCH_DEVICE": "cpu", "NODE_ZONE": "test-zone", "HOME": self.folder.as_posix()}

    def read(self, name: str) -> str:
        path = self.folder / name
        return path.read_text(encoding="utf-8") if path.exists() else ""

    def test_the_log_is_uploaded_with_the_token_never_on_curl_s_command_line(self):
        result = subprocess.run([BASH, "run_task.sh"], cwd=self.work, env={**self.env, "STUB_UV": "fail"},
                                capture_output=True, text=True, timeout=120)
        self.assertNotEqual(result.returncode, 0)
        arguments, files = self.read("curl-args"), self.read("curl-files")
        self.assertIn("huggingface.co/api/models/org/name/commit/logs", arguments)
        self.assertNotIn("secret-token", arguments)
        self.assertIn("Authorization: Bearer secret-token", files)
        self.assertIn("--retry", arguments.splitlines()[-1])
        self.assertIn('"path":"logs/run-1.txt"', files)
        self.assertEqual(sorted(p.name for p in self.work.iterdir() if p.name.startswith("tmp")), [])

    def test_an_aborted_run_stops_and_still_uploads_its_log(self):
        script = ("bash run_task.sh & pid=$!; "
                  'until [ -e "$STUB/started" ]; do sleep 0.2; done; sleep 1; '
                  'kill -TERM "$pid"; wait "$pid"; echo "exit=$?"')
        started = time.monotonic()
        result = subprocess.run([BASH, "-c", script], cwd=self.work, env={**self.env, "STUB_UV": "hang"},
                                capture_output=True, text=True, timeout=120)
        self.assertIn("exit=143", result.stdout, result.stdout + result.stderr)
        self.assertLess(time.monotonic() - started, 50)   # not the stub's 60 s download
        self.assertIn("aborted: stopping the run", result.stdout)
        self.assertIn("commit/logs", self.read("curl-args"))
        self.assertIn("(exit 143)", self.read("curl-files"))

    def test_in_a_cluster_pod_readings_go_to_the_pod_s_output_not_the_run_s_log(self):
        script = ("bash run_task.sh & pid=$!; "
                  'until [ -e "$STUB/started" ]; do sleep 0.2; done; sleep 3; '
                  'kill -TERM "$pid"; wait "$pid"; echo "exit=$?"')
        result = subprocess.run([BASH, "-c", script], cwd=self.work,
                                env={**self.env, "STUB_UV": "hang", "YD_METRICS_SECONDS": "1"},
                                capture_output=True, text=True, timeout=120)
        self.assertIn("exit=143", result.stdout, result.stdout + result.stderr)
        self.assertRegex(result.stdout, r"(?m)^@@yd-metrics cpu-utilization-percentage=[0-9.]+ ram-utilization-percentage=[0-9.]+")
        self.assertNotIn("@@yd-metrics", self.read("curl-files"))   # the log sent to Hugging Face
        self.assertNotIn("@@yd-metrics", (self.work / "run.log").read_text(encoding="utf-8"))

    def test_on_a_vm_there_are_no_readings_in_the_output(self):
        result = subprocess.run([BASH, "run_task.sh"], cwd=self.work, env={**self.env, "STUB_UV": "fail"},
                                capture_output=True, text=True, timeout=120)
        self.assertNotIn("@@yd-metrics", result.stdout)

    def test_the_wait_for_other_ranks_leaves_time_to_train(self):
        def wait_for(minutes: str | None) -> int:
            lines = [line for line in (ROOT / "task" / "run_task.sh").read_text(encoding="utf-8").splitlines()
                     if "RANKS_WAIT_SECONDS" in line and not line.lstrip().startswith(("#", "local"))][:3]
            env = {**os.environ, **({"TASK_TIMEOUT_MINUTES": minutes} if minutes else {})}
            env.pop("TASK_TIMEOUT_MINUTES", None) if minutes is None else None
            out = subprocess.run([BASH, "-c", "\n".join(lines) + '\necho "$RANKS_WAIT_SECONDS"'],
                                 env=env, capture_output=True, text=True)
            return int(out.stdout.strip())
        self.assertEqual(wait_for("30"), 22 * 60)
        self.assertEqual(wait_for("120"), 1500)
        self.assertEqual(wait_for("5"), 120)
        self.assertEqual(wait_for(None), 22 * 60)


if __name__ == "__main__":
    unittest.main()


@unittest.skipIf(ui is None, "needs the notebook's packages")
class GpuChartTest(unittest.TestCase):
    """Step 5's chart of each node's (or, in the YCS cluster, each rank's) GPU use."""

    def recorded(self, **extra):
        from datetime import datetime, timezone
        return {"nodes": {"ydid:node:1": "node"}, "run_id": "run-1", "ranks": 2, "cluster": True,
                "start": datetime(2026, 12, 9, 9, 19, tzinfo=timezone.utc),
                "end": datetime(2026, 12, 9, 9, 24, tzinfo=timezone.utc), **extra}

    def rows(self, last_minute: int):
        from datetime import datetime, timezone
        return [{"node": f"ydid:node:1/rank {rank}", "role": f"rank {rank}", "metric": metric,
                 "time": datetime(2026, 12, 9, 9, minute, tzinfo=timezone.utc), "value": 98.0}
                for rank in (0, 1) for metric in ui.node_metrics.GPU_METRICS for minute in range(20, last_minute + 1)]

    def test_the_summary_gives_each_rank_s_peaks_averages_and_energy_during_the_run(self):
        from datetime import datetime, timezone
        rows = [{"node": f"ydid:node:1/rank {rank}", "role": f"rank {rank}", "metric": metric,
                 "time": datetime(2026, 12, 9, 9, minute, tzinfo=timezone.utc), "value": value}
                for rank in (0, 1)
                for metric, values in {"gpu-utilization-percentage": [10, 90, 50], "gpu-power-watts": [30, 60, 30],
                                       "gpu-temperature-celsius": [40, 55, 50]}.items()
                for minute, value in zip((20, 21, 22), values)]
        rows.append({**rows[0], "time": datetime(2026, 12, 9, 9, 30, tzinfo=timezone.utc), "value": 100})  # after the run
        table = ui.performance_summary(self.recorded(), rows)
        self.assertEqual(list(table.columns), ["GPU node, rank 0", "GPU node, rank 1"])
        rank0 = table["GPU node, rank 0"]
        self.assertEqual((rank0["GPU utilisation, peak"], rank0["GPU utilisation, average"]), ("90%", "50%"))
        self.assertEqual(rank0["GPU energy over the run"], "3.3 Wh")   # 40 W for the run's 5 minutes
        self.assertEqual(rank0["GPU temperature, peak"], "55 °C")
        self.assertEqual(rank0["RAM in use, peak"], "–")   # no readings of it
        self.assertEqual(rank0["Readings"], "3")
        self.assertTrue(ui.performance_summary(self.recorded(), []).empty)

    def test_a_short_run_says_why_the_chart_shows_little(self):
        ui._state["nodes"] = self.recorded()
        def boxes(trained):
            with mock.patch.object(ui, "AUTO", True), mock.patch.object(ui, "metrics_enabled", return_value=True), \
                    mock.patch.object(ui.node_metrics, "measurements", return_value=self.rows(24)), \
                    mock.patch.object(ui, "display"), mock.patch.object(ui, "_box") as box, \
                    mock.patch.object(ui.widgets.Output, "append_display_data"):
                ui._gpu_chart(trained)
            return [call.args[1] for call in box.call_args_list]
        self.assertTrue(any("trained for 19 seconds" in title for title in boxes({"run_id": "run-1", "train_seconds": 18.6})))
        self.assertFalse(any("trained for" in title for title in boxes({"run_id": "run-1", "train_seconds": 120.4})))
        self.assertFalse(any("trained for" in title for title in boxes({"run_id": "another", "train_seconds": 5})))

    @unittest.skipIf(os.environ.get("DEMO_WORKLOAD"), "DEMO_WORKLOAD is set")
    def test_the_notebook_trains_busy_by_default(self):
        self.assertEqual(ui.AUTO_WORKLOAD, "busy")

    def test_a_cluster_run_is_one_line_per_rank_s_gpu_node(self):
        fig = ui.gpu_figure(self.recorded(), self.rows(24))
        self.assertEqual(sorted({trace.name for trace in fig.data}), ["GPU node, rank 0", "GPU node, rank 1"])

    def test_readings_are_complete_once_they_reach_the_end_of_the_run(self):
        self.assertFalse(ui._readings_complete(self.recorded(), []))
        self.assertFalse(ui._readings_complete(self.recorded(), self.rows(22)))
        self.assertTrue(ui._readings_complete(self.recorded(), self.rows(24)))

    def test_headless_it_waits_for_the_last_readings_then_draws_them(self):
        batches = [self.rows(22), self.rows(24)]
        ui._state["nodes"] = self.recorded()
        with mock.patch.object(ui, "AUTO", True), mock.patch.object(ui, "metrics_enabled", return_value=True), \
                mock.patch.object(ui.node_metrics, "measurements", side_effect=batches), \
                mock.patch.object(ui.time, "sleep") as slept, mock.patch.object(ui, "display"), \
                mock.patch.object(ui.widgets.Output, "append_display_data") as shown:
            ui._gpu_chart()
        self.assertEqual(slept.call_count, 1)
        figure = shown.call_args_list[0].args[0]
        self.assertEqual(len(figure.data), 2 * len(ui.node_metrics.GPU_METRICS))

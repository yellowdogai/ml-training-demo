"""The GPU metrics script worker-userdata.sh installs, run with bash and a stand-in nvidia-smi.

  python -m unittest discover tests
"""

import re
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

USER_DATA = Path(__file__).resolve().parent.parent / "worker-userdata.sh"
# YellowDog's rule for names, which the agent checks each metric against.
NAME = re.compile(r"[a-z](?:[a-z\d_-]{0,58}[a-z\d])?")


def metrics_script() -> str:
    """The script, as the heredoc in worker-userdata.sh writes it."""
    text = USER_DATA.read_text(encoding="utf-8")
    return re.search(r"<<'YD_METRICS'\n(.*?)\nYD_METRICS\n", text, re.S).group(1) + "\n"


@unittest.skipUnless(shutil.which("bash"), "needs bash")
class MetricsScriptTest(unittest.TestCase):
    def run_script(self, gpus: list[str] | None, stock: str = 'echo "cpu-utilization-percentage 12.5"') -> dict:
        """Run it in a folder like the agent's bin, with nvidia-smi printing gpus (or absent)."""
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            tools = folder / "tools"
            tools.mkdir()
            files = {folder / "metrics.sh": metrics_script(), folder / "metrics-stock.sh": f"#!/bin/sh\n{stock}\n"}
            if gpus is not None:
                files[tools / "nvidia-smi"] = "#!/bin/sh\ncat <<'EOF'\n" + "\n".join(gpus) + "\nEOF\n"
            else:
                # No GPU: PATH is only this folder, so a real nvidia-smi can't be found.
                files[tools / "dirname"] = '#!/bin/sh\nexec /usr/bin/dirname "$@"\n'
            for path, body in files.items():
                path.write_text(body, encoding="utf-8", newline="\n")
                path.chmod(path.stat().st_mode | stat.S_IEXEC)
            # The stand-ins first, then (with a GPU) the rest of PATH for sleep and awk.
            keep = "" if gpus is None else ':"$PATH"'
            command = (f'tools="$(cygpath -u "{tools}" 2>/dev/null || echo "{tools.as_posix()}")"; '
                       f'PATH="$tools"{keep} exec "$BASH" "{(folder / "metrics.sh").as_posix()}"')
            result = subprocess.run([shutil.which("bash"), "-c", command], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        values = {}
        for line in result.stdout.splitlines():
            name, value = line.split()
            self.assertRegex(name, NAME)
            self.assertLessEqual(len(name), 60)
            values[name] = float(value)
        return values

    def test_one_gpu_adds_its_measures_to_the_agent_s_own(self):
        values = self.run_script(["0, 80, 4000, 24000, 150.5, 60"])
        self.assertEqual(values["cpu-utilization-percentage"], 12.5)
        self.assertEqual(values["gpu-utilization-percentage"], 80)
        self.assertAlmostEqual(values["gpu-memory-utilization-percentage"], 100 * 4000 / 24000, places=2)
        self.assertEqual(values["gpu-power-watts"], 150.5)
        self.assertEqual(values["gpu-temperature-celsius"], 60)
        self.assertEqual(values["gpu-count"], 1)
        self.assertNotIn("gpu0-utilization-percentage", values)

    def test_several_gpus_are_averaged_and_also_reported_one_by_one(self):
        values = self.run_script(["0, 100, 1000, 2000, 100, 50", "1, 50, 500, 2000, 80, 70"])
        self.assertEqual(values["gpu-utilization-percentage"], 75)
        self.assertEqual(values["gpu-memory-utilization-percentage"], 37.5)
        self.assertEqual(values["gpu-power-watts"], 180)   # the node's total
        self.assertEqual(values["gpu-temperature-celsius"], 60)
        self.assertEqual(values["gpu-count"], 2)
        self.assertEqual(values["gpu0-utilization-percentage"], 100)
        self.assertEqual(values["gpu1-memory-utilization-percentage"], 25)

    def test_unsupported_readings_are_left_out_rather_than_sent_as_zero(self):
        values = self.run_script(["0, 30, 100, 1000, [N/A], [N/A]"])
        self.assertEqual(values["gpu-utilization-percentage"], 30)
        self.assertNotIn("gpu-power-watts", {k for k, v in values.items() if v})
        self.assertNotIn("gpu-temperature-celsius", {k for k, v in values.items() if v})

    def test_a_node_without_a_gpu_reports_only_the_agent_s_metrics(self):
        self.assertEqual(set(self.run_script(None)), {"cpu-utilization-percentage"})

    def test_a_gpu_that_doesn_t_answer_sends_nothing(self):
        self.assertEqual(set(self.run_script(["No devices were found"])), {"cpu-utilization-percentage"})


if __name__ == "__main__":
    unittest.main()

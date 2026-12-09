"""What the scripts share: settings from .env and yd-training.toml, and the platform client."""

import os
import re
import sys
import tomllib
from pathlib import Path

from dotenv import load_dotenv
from yellowdog_client import PlatformClient
from yellowdog_client.model import ApiKey, ServicesSchema

# Real environment variables win over .env.
load_dotenv()

DEFAULT_URL = "https://portal.yellowdog.ai/api"
DEFAULT_NAMESPACE = "development"
NAMESPACE = os.environ.get("YD_NAMESPACE", DEFAULT_NAMESPACE)
# Not config.toml: the YellowDog CLI reads a file of that name in the current directory as its own.
CONFIG = Path(__file__).resolve().parent / "yd-training.toml"


def load_toml(path: Path = CONFIG) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def metrics_enabled(path: Path = CONFIG) -> bool:
    """yd-training.toml's [metrics] enabled: performance monitoring on every node. On unless set false."""
    value = load_toml(path).get("metrics", {}).get("enabled", True)
    if not isinstance(value, bool):
        raise SystemExit(f"[metrics] enabled in {path.name} must be true or false, not {value!r}")
    return value


# The part of worker-userdata.sh that installs the GPU metrics script, between these lines.
METRICS_BLOCK = re.compile(r"^# >>> yd-training metrics\n.*?^# <<< yd-training metrics\n", re.S | re.M)


def node_user_data(script: Path, metrics: bool) -> str:
    """A node's boot script, with LF line endings; without the metrics part when monitoring is off."""
    text = script.read_text(encoding="utf-8").replace("\r\n", "\n")
    if not METRICS_BLOCK.search(text):
        raise RuntimeError(f"{script.name} has lost its '# >>> yd-training metrics' block")
    return text if metrics else METRICS_BLOCK.sub("", text)


# The GPU metrics script itself, inside that part: the heredoc worker-userdata.sh writes it from.
METRICS_SCRIPT = re.compile(r"<<'YD_METRICS'\n(.*?)^YD_METRICS\n", re.S | re.M)


def gpu_metrics_script(script: Path) -> str:
    """The script that prints a node's GPU metrics, as worker-userdata.sh installs it on
    VMs: the one copy, which a YCS task pod runs too, so the two report alike."""
    found = METRICS_SCRIPT.search(script.read_text(encoding="utf-8").replace("\r\n", "\n"))
    if not found:
        raise RuntimeError(f"{script.name} has lost its YD_METRICS script")
    return found.group(1)


def clouds(path: Path = CONFIG) -> dict[str, dict]:
    """yd-training.toml's [clouds.*]: for each, the YellowDog names train.py uses there."""
    found = load_toml(path).get("clouds", {})
    if not found:
        raise SystemExit(f"{path.name} has no [clouds.<name>] entries")
    return found


def cloud(name: str, path: Path = CONFIG) -> dict:
    """One [clouds.<name>] entry: worker_tag, and multinode_template where it has VMs to put close together."""
    entries = clouds(path)
    if name not in entries:
        raise SystemExit(f"no [clouds.{name}] in {path.name}; there is: {', '.join(entries)}")
    entry = entries[name]
    needed = ("worker_tag",) if entry.get("runner") == "kubernetes" else ("worker_tag", "multinode_template")
    missing = [key for key in needed if not entry.get(key)]
    if missing:
        raise SystemExit(f"[clouds.{name}] in {path.name} needs {', '.join(missing)}")
    return {**entry, "name": name}


def missing_env(*names: str) -> bool:
    """Report any unset variables; True means the caller should stop."""
    missing = [name for name in names if not os.environ.get(name)]
    if missing:
        print(f"set {', '.join(missing)} in .env or the environment", file=sys.stderr)
    return bool(missing)


def make_client() -> PlatformClient:
    return PlatformClient.create(
        ServicesSchema(defaultUrl=os.environ.get("YD_URL", DEFAULT_URL)),
        ApiKey(os.environ["YD_KEY"], os.environ["YD_SECRET"]),
    )

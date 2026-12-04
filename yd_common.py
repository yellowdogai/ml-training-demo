"""What the scripts share: settings from .env and yd-training.toml, and the platform client."""

import os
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


def clouds(path: Path = CONFIG) -> dict[str, dict]:
    """yd-training.toml's [clouds.*]: for each, the YellowDog names train.py uses there."""
    found = load_toml(path).get("clouds", {})
    if not found:
        raise SystemExit(f"{path.name} has no [clouds.<name>] entries")
    return found


def cloud(name: str, path: Path = CONFIG) -> dict:
    """One [clouds.<name>] entry: worker_tag and multinode_template, as YellowDog names them."""
    entries = clouds(path)
    if name not in entries:
        raise SystemExit(f"no [clouds.{name}] in {path.name}; there is: {', '.join(entries)}")
    entry = entries[name]
    missing = [key for key in ("worker_tag", "multinode_template") if not entry.get(key)]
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

"""The buttons and views behind yd-training.ipynb. Each notebook step calls one function here.

Step 1 chooses where to train: AWS or Google Cloud VMs, or a Kubernetes cluster from
YellowDog's cluster service (YCS), with nothing chosen until you pick. The set-up steps
(check, set up, clean up) are that choice's: they drive configure.py, configure_gcp.py
or configure_ycs.py. Training, results and sweeps are the same for all: like train.py,
they only use the YellowDog names in the [clouds.<name>] entry.

Nothing that costs money or changes an account happens without a button click. For a
headless run (jupyter nbconvert --execute), set DEMO_CLOUD to aws, gcp or ycs, and
DEMO_AUTO=1 to click Apply and Start training automatically; DEMO_NODES=2 makes that
training run multi-node, DEMO_WORKLOAD=quick makes it train for seconds, not 2 minutes, and
DEMO_SWEEP=1 also starts the sweep. Clean up is never automatic.
"""

import os

# Keep Hugging Face's download progress bars and Windows symlink warning out of the views.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import json  # noqa: E402
from html import unescape
from html import escape  # values from the clouds, YellowDog and Hugging Face go into HTML escaped
import re
import shutil
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ipywidgets as widgets
import numpy as np
import pandas as pd
import plotly.express as px
from IPython.display import HTML, Markdown, display

import configure
import configure_gcp
import configure_ycs
import multinode
import node_metrics
import train
import ycs_cluster
from yd_common import NAMESPACE, clouds, make_client, metrics_enabled  # also loads .env

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "task"))
from dataset import REPO_COPY, load_california_housing  # noqa: E402

AUTO = os.environ.get("DEMO_AUTO") == "1"
AUTO_SWEEP = os.environ.get("DEMO_SWEEP") == "1"
AUTO_CLOUD = os.environ.get("DEMO_CLOUD") or None
AUTO_NODES = int(os.environ.get("DEMO_NODES") or 1)
# Busy by default here, unlike train.py: the notebook's GPU chart needs a run long enough to show.
AUTO_WORKLOAD = os.environ.get("DEMO_WORKLOAD") or "busy"
POLL_SECONDS = 10
CALL_TIMEOUT = 30  # the SDK's requests have no timeout; a stalled one must not freeze the view

# What the notebook can set up in each cloud. The GPU and price notes are for the
# machine types in yd-training.toml as shipped: on-demand, per node, per hour.
SETUPS = {
    "aws": {"label": "AWS", "setup": "configure.py", "gpu": "NVIDIA A10G", "price": "about $1.00 to $1.40",
            "machine": lambda config: config["instance_type"]},
    "gcp": {"label": "Google Cloud", "setup": "configure_gcp.py", "gpu": "NVIDIA L4", "price": "about $0.85",
            "machine": lambda config: config["machine_type"]},
    # The cluster's GPU node pool takes the first of these types with capacity.
    "ycs": {"label": "Kubernetes (YCS)", "setup": "configure_ycs.py", "gpu": "NVIDIA T4, L4 or A10G",
            "price": "about $0.55 to $1.20", "machine": lambda config: " or ".join(config["instance_types"])},
}

STATE_COLOURS = {"node running": "#2ca02c", "no capacity": "#d62728", "some zones full": "#ff7f0e",
                 "not tried": "#bbbbbb", "usable": "#4c78a8", "skipped": "#d62728"}
REGION_PLACES = {
    # AWS
    "us-east-1": ("N. Virginia", 38.9, -77.4), "us-east-2": ("Ohio", 40.0, -83.0),
    "us-west-1": ("N. California", 37.8, -122.4), "us-west-2": ("Oregon", 45.6, -121.2),
    "ca-central-1": ("Montreal", 45.5, -73.6), "sa-east-1": ("Sao Paulo", -23.6, -46.6),
    "eu-west-1": ("Ireland", 53.3, -6.3), "eu-west-2": ("London", 51.5, -0.1),
    "eu-west-3": ("Paris", 48.9, 2.4), "eu-central-1": ("Frankfurt", 50.1, 8.7),
    "eu-north-1": ("Stockholm", 59.3, 18.1), "eu-south-2": ("Spain", 41.6, -0.9),
    "ap-south-1": ("Mumbai", 19.1, 72.9), "ap-northeast-1": ("Tokyo", 35.7, 139.7),
    "ap-northeast-2": ("Seoul", 37.6, 127.0), "ap-northeast-3": ("Osaka", 34.7, 135.5),
    "ap-southeast-1": ("Singapore", 1.4, 103.8), "ap-southeast-2": ("Sydney", -33.9, 151.2),
    "ap-east-1": ("Hong Kong", 22.3, 114.2),
    # Google Cloud
    "us-central1": ("Iowa", 41.3, -95.9), "us-east1": ("South Carolina", 33.2, -80.0),
    "us-east4": ("N. Virginia", 39.0, -77.5), "us-west1": ("Oregon", 45.6, -121.2),
    "us-west4": ("Las Vegas", 36.2, -115.1), "europe-west1": ("Belgium", 50.4, 3.8),
    "europe-west2": ("London", 51.5, -0.1), "europe-west3": ("Frankfurt", 50.1, 8.7),
    "europe-west4": ("Netherlands", 53.4, 6.8), "asia-east1": ("Taiwan", 24.1, 120.5),
    "asia-northeast1": ("Tokyo", 35.7, 139.7), "asia-southeast1": ("Singapore", 1.4, 103.8),
}

# "nodes": the step 4 run's nodes and when it ran, for the GPU chart in step 5.
_state = {"cloud": None, "run": None, "runs": [], "nodes": None}


class NoCloud(Exception):
    """A step that needs a cloud ran before one was chosen in step 1."""


# --- Small helpers --------------------------------------------------------------------

def _cloud() -> str:
    if not _state["cloud"]:
        raise NoCloud
    return _state["cloud"]


def _needs_cloud(step):
    """For a step's function: show how to choose a cloud, rather than fail, if none is chosen yet."""
    def wrapped(*args, **kwargs):
        try:
            return step(*args, **kwargs)
        except NoCloud:
            display(_box("warn", "Choose a cloud in step 1 first,", "then run this cell again."))
    wrapped.__doc__, wrapped.__name__ = step.__doc__, step.__name__
    return wrapped


def _config(name: str | None = None) -> dict:
    """The chosen cloud's settings, as its setup script reads them."""
    name = name or _cloud()
    if name == "ycs":
        return ycs_cluster.load_config()
    return configure.load_config() if name == "aws" else configure_gcp.load_config()


def _label(name: str | None = None) -> str:
    return SETUPS[name or _cloud()]["label"]


def _machine(config: dict) -> str:
    setup = SETUPS[_cloud()]
    if _cloud() == "ycs":
        return f"GPU node ({setup['machine'](config)}: 1 × {setup['gpu']})"
    return f"{setup['machine'](config)} (1 × {setup['gpu']})"


def _at_once(config: dict) -> int:
    """How many single-node runs may train at once: the pool's nodes, or the cluster's agents and GPUs."""
    if _cloud() == "ycs":
        return min(int(config.get("agents", 1)), int(config.get("max_gpus", 1)))
    return config["pool"]["max_nodes"]


def _locations(config: dict) -> list[str]:
    """The regions the cloud's templates try, in order."""
    return config["regions"] if _cloud() == "aws" else [config["region"]]


def _cluster_api(config: dict):
    """The YCS cluster's Kubernetes API, through YellowDog; None if it isn't running."""
    return ycs_cluster.cluster_api(config, NAMESPACE)


def _box(kind: str, title: str, body: str = "") -> HTML:
    colours = {"ok": ("#e8f5e9", "#2e7d32"), "warn": ("#fff8e1", "#b26a00"), "bad": ("#ffebee", "#c62828"),
               "info": ("#e3f2fd", "#1565c0")}
    background, border = colours[kind]
    # The ignore classes stop JupyterLab rendering text between two dollar signs as maths.
    return HTML(f'<div class="tex2jax_ignore mathjax_ignore" style="background:{background};border-left:4px solid {border};padding:8px 12px;'
                f'margin:6px 0;color:#222"><b>{title}</b>{"<br>" + body if body else ""}</div>')


def _call(fn, *args):
    """Run a YellowDog call with a time limit; None if it didn't answer in time, or failed.

    Each call has a thread of its own, so one that never answers holds up nothing after it.
    """
    result: dict = {}

    def run():
        try:
            result["value"] = fn(*args)
        except Exception as error:   # shown as a call that didn't answer; the caller tries again
            result["error"] = error

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(CALL_TIMEOUT)
    return result.get("value")


def _button(label: str, style: str = "success", width: str = "220px") -> widgets.Button:
    return widgets.Button(description=label, button_style=style, layout=widgets.Layout(width=width, height="36px"))


def _region_map(frame: pd.DataFrame, colour: str, height: int = 360):
    fig = px.scatter_geo(frame, lat="lat", lon="lon", color=colour, hover_name="place", text="order",
                         color_discrete_map=STATE_COLOURS, projection="natural earth")
    fig.update_traces(marker={"size": 18}, textfont={"color": "white", "size": 10})
    fig.update_layout(height=height, margin={"l": 0, "r": 0, "t": 10, "b": 0}, legend_title_text="")
    return fig


def _regions_frame(names) -> pd.DataFrame:
    rows = []
    for order, name in enumerate(names, start=1):
        place, lat, lon = REGION_PLACES.get(name, (name, 0.0, 0.0))
        rows.append({"order": order, "region": name, "place": place, "lat": lat, "lon": lon})
    return pd.DataFrame(rows)


def _hub_json(name: str, revision: str = "main") -> dict:
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(os.environ["HF_REPO"], name, revision=revision, force_download=True)).read_text(encoding="utf-8"))


def _log_tail(run_id: str, last: int = 30) -> str:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(os.environ["HF_REPO"], f"logs/{run_id}.txt", revision="logs", force_download=True)
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if not l.startswith("  ")]
    return "\n".join(lines[-last:])


def _guarded(handler, button: widgets.Button, retry_label: str, area: widgets.Output):
    """Run a button handler inside an output area, with any error shown there.

    What a click handler displays only reaches the notebook through an Output widget;
    otherwise JupyterLab puts it, and any error, in its log where no one sees it.
    """
    def run(clicked):
        failed = None
        with area:
            try:
                _run_shown(handler, clicked, button, retry_label)
            except Exception as error:   # only in a headless run: _run_shown re-raises then
                failed = error
        # Raised out here: an Output widget keeps any error raised inside it to itself,
        # and a headless run must fail.
        if failed:
            raise failed
    return run


def _run_shown(handler, clicked, button, retry_label):
    try:
        handler(clicked)
    except Exception as error:
        display(_box("bad", "That didn't work:", escape(f"{type(error).__name__}: {error}")))
        button.disabled, button.description = False, retry_label
        if AUTO:
            raise


def _show_password(password: str) -> None:
    """Show a new keyring's password once, without it being saved in the notebook file.

    A widget's value isn't written to the .ipynb (unless widget state saving is turned
    on), unlike ordinary output, and the button clears it. A headless run prints it to
    the terminal that started it instead, because nbconvert saves widget state.
    """
    if AUTO:
        sys.__stderr__.write(f"\nNew keyring password, which YellowDog can't show again. Save it now:\n  {password}\n\n")
        sys.__stderr__.flush()
        display(_box("warn", "A new keyring password was printed in the terminal that ran this notebook.",
                     "Save it in a password manager: YellowDog can't show it again."))
        return
    shown = widgets.HTML(_box("warn", "Save this keyring password in a password manager now. YellowDog can't show it again:",
                              f"<code style='font-size:15px'>{escape(password)}</code>").data)
    hide = _button("I've saved it: hide it", style="warning", width="240px")

    def clear(_):
        shown.value = _box("ok", "Password hidden.").data
        hide.close()

    hide.on_click(clear)
    display(shown, hide)


def _failed(title: str, detail: str) -> None:
    """Show why a step can't go on; in a headless run, fail it there, rather than carry on to
    a step that can only wait for something that will never be."""
    display(_box("bad", title, detail))
    if AUTO:
        raise RuntimeError(f"{title} {re.sub('<[^>]+>', '', unescape(detail))}")


def _click_if_auto(handler, button: widgets.Button) -> None:
    """In a headless run, act as if the button was clicked. Called directly, so errors fail the run."""
    if AUTO:
        handler(button)


def _keyring_warnings(client, keyring: str, worker_tag: str, replaces_pool: bool = True) -> list[str]:
    """What step 3 should point out before Apply, the same for every cloud."""
    warnings = []
    names = {k.name for k in client.keyring_client.find_all_keyrings()}
    if keyring not in names:
        warnings.append(f"The keyring <b>{keyring}</b> is new. Its password is shown <b>once</b> after Apply: "
                        "save it somewhere safe, because YellowDog can't show it again.")
    if not replaces_pool:
        return warnings
    pools = list(configure.our_pools(client, NAMESPACE, worker_tag))
    if any(p.claimedWorkerCount or p.workingWorkerCount for p in pools):
        warnings.append("The current worker pool is running a task, so it won't be replaced until it's idle.")
    elif pools:
        warnings.append(f"The current worker pool ({escape(pools[0].name)}) will be replaced by a new one.")
    return warnings


# --- Step 1: choose a cloud -------------------------------------------------------------

def choose_cloud() -> None:
    """Step 1: AWS or Google Cloud, for every step after this one. Nothing is chosen until you pick."""
    options = [(SETUPS[name]["label"], name) for name in clouds() if name in SETUPS]
    picker = widgets.ToggleButtons(options=options, value=None, style={"button_width": "170px"})
    shown = widgets.Output()

    def chosen(change):
        _state["cloud"] = change["new"]
        with shown:
            shown.clear_output()
            config = _config()
            if _cloud() == "ycs":
                display(_box("ok", f"Using {_label()}.",
                             f"Training runs in an EKS cluster in {config['region']} that YellowDog's cluster service "
                             f"provisions, on a {_machine(config)} the cluster starts when a task asks for one. "
                             f"Set up with {SETUPS['ycs']['setup']}'s settings in <code>yd-training.toml</code>. "
                             "Unlike the VM pools, the cluster bills while it stands: clean it up when you've finished."))
                return
            where = (f"{len(config['regions'])} AWS regions" if _cloud() == "aws"
                     else f"{len(config['zones'])} zones of {config['region']}")
            display(_box("ok", f"Using {_label()}.",
                         f"Training runs on {_machine(config)}, in {where}, tried in order. "
                         f"Set up with {SETUPS[_cloud()]['setup']}'s settings in <code>yd-training.toml</code>. "
                         "Run the next cells. To switch clouds, pick the other one and run them again."))

    picker.observe(chosen, names="value")
    display(widgets.HTML("<b>Where should training run?</b> On VMs in AWS or Google Cloud, or in a Kubernetes "
                         "cluster from YellowDog's cluster service (YCS), in AWS."), picker, shown)
    if AUTO:
        if AUTO_CLOUD not in SETUPS:
            raise RuntimeError("a headless run needs DEMO_CLOUD set to aws, gcp or ycs")
        picker.value = AUTO_CLOUD


# --- Step 2: check ----------------------------------------------------------------------

def _aws_checks() -> list[tuple[bool, str, str]]:
    profile = os.environ.get("AWS_PROFILE", "")
    if not shutil.which("aws"):
        return [(False, "AWS CLI installed", "Install the AWS CLI, then restart JupyterLab.")]
    try:
        account = configure.account_id()
        return [(True, f"Signed in to AWS (account {account}{', profile ' + profile if profile else ''})", "")]
    except RuntimeError as error:
        hint = f"aws sso login --profile {profile}" if profile else "aws sso login (or aws configure)"
        return [(False, "Signed in to AWS", f"Run <code>{hint}</code> in a terminal, then run this cell again. "
                                            f"To use a named profile, set AWS_PROFILE in .env. ({escape(str(error))})")]


def _gcp_checks() -> list[tuple[bool, str, str]]:
    if not shutil.which("gcloud"):
        return [(False, "gcloud CLI installed",
                 'Install it from <a href="https://cloud.google.com/sdk/docs/install" target="_blank">'
                 "cloud.google.com/sdk</a>, then restart JupyterLab.")]
    try:
        project = configure_gcp.project_of(_config())
    except SystemExit as error:
        return [(False, "Google Cloud project named", f"{escape(str(error))}.")]
    gcloud = configure_gcp.Gcloud(project)
    accounts = gcloud("auth", "list", "--filter=status:ACTIVE", check=False) or []
    if not accounts:
        return [(False, "Signed in to gcloud", "Run <code>gcloud auth login</code> in a terminal, then run this cell again.")]
    results = [(True, f"Signed in to gcloud ({escape(accounts[0].get('account', '?'))})", "")]
    found = gcloud("projects", "describe", project, check=False)
    results.append((bool(found), f"Google Cloud project {escape(project)} reachable",
                    "Check the project ID, and that this account can use it."))
    return results


def _checks() -> list[tuple[bool, str, str]]:
    results = []
    for name, why in (("YD_KEY", "the YellowDog application key"), ("YD_SECRET", "the YellowDog application key"),
                      ("HF_REPO", "the Hugging Face repository to publish to, as org/name"),
                      ("HF_TOKEN", "a Hugging Face token with write access")):
        results.append((bool(os.environ.get(name)), f"{name} is set in .env", f"Add {name}: {why}."))

    results += _gcp_checks() if _cloud() == "gcp" else _aws_checks()   # YCS's cluster is in AWS

    results.append((bool(configure.yd_path()), "YellowDog CLI installed",
                    "Run <code>python -m pip install -r requirements.txt</code> in a terminal, then restart JupyterLab."))

    if os.environ.get("YD_KEY") and os.environ.get("YD_SECRET"):
        client = make_client()
        try:
            client.keyring_client.find_all_keyrings()
            results.append((True, f"YellowDog key works (namespace {NAMESPACE})", ""))
        except Exception as error:  # the SDK raises its own types
            results.append((False, "YellowDog key works", f"YellowDog refused the key: {escape(str(error)[:200])}"))
        finally:
            client.close()

    if os.environ.get("HF_TOKEN"):
        try:
            from huggingface_hub import HfApi

            who = HfApi().whoami()
            role = who.get("auth", {}).get("accessToken", {}).get("role", "")
            results.append((role in ("write", "fineGrained"), f"Hugging Face token works ({escape(who['name'])}, {escape(role or 'unknown')} access)",
                            "The token needs write access to publish the model."))
        except Exception as error:
            results.append((False, "Hugging Face token works", f"Hugging Face refused the token: {escape(str(error)[:200])}"))
    return results


@_needs_cloud
def check() -> bool:
    """Step 2: everything the demo needs in the chosen cloud, with how to fix anything missing."""
    results = _checks()
    rows = "".join(
        f'<tr><td style="font-size:18px">{"✅" if ok else "❌"}</td><td>{label}'
        f'{"" if ok else "<br><span style=color:#c62828>" + fix + "</span>"}</td></tr>'
        for ok, label, fix in results
    )
    display(HTML(f"<table>{rows}</table>"))
    if all(ok for ok, _, _ in results):
        display(_box("ok", "All set.", "Go on to step 3."))
        return True
    _failed("Fix the items marked ❌, then run this cell again.",
            "Settings go in the <code>.env</code> file in the project folder. After changing it, "
            "restart the kernel (<b>Kernel > Restart Kernel</b>) and run the cells from the top.")
    return False


# --- Step 3: set up ---------------------------------------------------------------------

def _apply_button(apply, takes: str = "about a minute") -> None:
    button = _button("Apply configuration")
    result = widgets.Output()
    display(widgets.HTML(f"<b>If that looks right, click Apply.</b> It takes {takes}, and is safe to repeat."),
            button, result)

    def clicked(_):
        button.disabled, button.description = True, "Applying..."
        failed = None
        with result:
            client = make_client()
            try:
                # A new keyring's password is shown as soon as it's made, before a later step can fail.
                apply(client, _show_password)
                display(_box("ok", "Configured.", "Go on to step 4."))
                button.description = "Applied"
            except (Exception, SystemExit) as error:
                display(_box("bad", "Configuration failed:", escape(str(error))))
                button.disabled, button.description = False, "Try again"
                failed = error
            finally:
                client.close()
        # Raised out here, as an Output widget keeps errors raised inside it to itself.
        if failed and AUTO:
            raise RuntimeError(f"configuration failed: {failed}")

    button.on_click(clicked)
    _click_if_auto(clicked, button)


def _set_up_aws() -> None:
    config = _config()
    display(Markdown(f"Looking up {len(config['regions'])} regions in AWS. This takes about 20 seconds..."))
    out = widgets.Output()
    display(out)
    with out:  # each region's result, including why any was skipped, stays above the map
        try:
            regions = configure.discover_all(config)
        except SystemExit:
            regions = []
    usable = {r.name: r for r in regions}
    frame = _regions_frame(config["regions"])
    frame["state"] = ["usable" if name in usable else "skipped" for name in frame["region"]]
    frame["zones"] = [", ".join(s.zone for s in usable[n].subnets) if n in usable else "" for n in frame["region"]]
    _region_map(frame, "state").show()
    display(frame[["order", "region", "place", "state", "zones"]].set_index("order"))

    keyring, _, credential = config["credential"].partition("/")
    worker_tag = config["target"]["worker_tag"]
    n_sources = sum(len(r.subnets) for r in regions)
    plan = [
        f"AWS: the IAM user <b>{config['iam_user']}</b>, which may only launch {config['instance_type']} instances "
        f"tagged Project=yd-training in these regions, and stop or terminate only those (aws-policy.json).",
        f"AWS: security groups <b>{configure.SECURITY_GROUP}</b>, with no inbound rules, and "
        f"<b>{configure.MULTINODE_SECURITY_GROUP}</b>, open only to its own members, in each region's VPC.",
        f"YellowDog: its access key in the keyring <b>{keyring}</b>, an image family, "
        f"<b>{n_sources}</b> compute sources in <b>{len(regions)}</b> regions and the template "
        f"<b>{configure.template_name(config)}</b>; and for multi-node runs, as many sources again and the template "
        f"<b>{configure.multinode_template_name(config)}</b>. All in namespace <b>{NAMESPACE}</b>.",
        f"A worker pool, tag <b>{worker_tag}</b>, with up to <b>{config['pool']['max_nodes']}</b> "
        f"{config['instance_type']} node(s). It starts empty and costs nothing until you train.",
    ]
    display(_box("info", "Clicking Apply will set up:", "<br>".join("• " + p for p in plan)))

    warnings = []
    skipped = [n for n in config["regions"] if n not in usable]
    if skipped:
        warnings.append(f"{len(skipped)} region(s) skipped and won't be used: {', '.join(skipped)}. "
                        "See the reasons printed above the map; edit yd-training.toml to change.")
    client = make_client()
    try:
        warnings += _keyring_warnings(client, keyring, worker_tag)
    finally:
        client.close()
    if not regions:
        _failed("No usable region.", "See the reasons printed above the map. If you don't use each "
                "region's default VPC, set <code>AWS_VPC</code> in .env to your VPC's name or ID.")
        return
    for warning in warnings:
        display(_box("warn", "Check:", warning))

    def apply(client, on_password):
        print("1. AWS IAM user")
        configure.ensure_iam_user(config["iam_user"], config)
        print("2. YellowDog keyring")
        password = configure.ensure_credential(client, config["iam_user"], keyring, credential, False)
        if password:
            on_password(password)
        print("3. Security groups and YellowDog templates")
        configure.ensure_security_groups(regions, multinode=True)
        configure.RESOURCES.write_text(json.dumps(configure.all_resources(regions, config, NAMESPACE), indent=2) + "\n",
                                       encoding="utf-8")
        configure.yd_cli("resource", "create", "--namespace", NAMESPACE, str(configure.RESOURCES))
        print("4. Worker pool")
        configure.replace_pool(client, config["pool"], NAMESPACE, worker_tag, configure.template_name(config))

    _apply_button(apply)


def _set_up_gcp() -> None:
    config = _config()
    try:
        project = configure_gcp.project_of(config)
    except SystemExit as error:
        _failed("No project.", f"{escape(str(error))}. Then run step 2 again.")
        return
    gcloud = configure_gcp.Gcloud(project)
    display(Markdown(f"Checking project **{escape(project)}**: the image, and {len(config['zones'])} zones..."))
    out = widgets.Output()
    display(out)
    with out:  # each zone's result, including why any was skipped
        try:
            image = configure_gcp.check_image(gcloud, config)
            print(f"image {image}")
            zones = configure_gcp.usable_zones(gcloud, config)
        except (SystemExit, RuntimeError) as error:
            _failed("Can't set up yet:", escape(str(error)))
            return
    frame = pd.DataFrame({"order": range(1, len(config["zones"]) + 1), "zone": config["zones"],
                          "state": ["usable" if z in zones else "skipped" for z in config["zones"]]})
    display(frame.set_index("order"))

    keyring, _, _ = config["credential"].partition("/")
    worker_tag = config["target"]["worker_tag"]
    plan = [
        f"Google Cloud, in project <b>{escape(project)}</b>: service accounts <b>{config['provisioner']}</b> "
        f"(Compute Instance Admin, and use of the node account only) and <b>{config['node_account']}</b> (no roles).",
        f"Google Cloud: a firewall rule <b>{configure_gcp.FIREWALL_RULE}</b> that lets the nodes reach each other, "
        f"and nothing else reach them, on network {config.get('network', 'default')}.",
        f"YellowDog: a key for {config['provisioner']} in the keyring <b>{keyring}</b>; <b>{len(zones)}</b> compute "
        f"sources and the template <b>{configure_gcp.template_name(config)}</b>; and for multi-node runs, as many "
        f"sources again in compact placements and the template <b>{configure_gcp.multinode_template_name(config)}</b>. "
        f"All in namespace <b>{NAMESPACE}</b>.",
        f"A worker pool, tag <b>{worker_tag}</b>, with up to <b>{config['pool']['max_nodes']}</b> "
        f"{config['machine_type']} node(s). It starts empty and costs nothing until you train.",
    ]
    display(_box("info", "Clicking Apply will set up:", "<br>".join("• " + p for p in plan)))
    client = make_client()
    try:
        warnings = _keyring_warnings(client, keyring, worker_tag)
    finally:
        client.close()
    skipped = [z for z in config["zones"] if z not in zones]
    if skipped:
        warnings.append(f"{len(skipped)} zone(s) skipped and won't be used: {', '.join(skipped)}. See the reasons above.")
    for warning in warnings:
        display(_box("warn", "Check:", warning))

    _apply_button(lambda client, on_password: configure_gcp.apply(client, gcloud, config, NAMESPACE, zones,
                                                                  on_password=on_password))


def _set_up_ycs() -> None:
    config = _config()
    display(Markdown(f"Looking up the network in **{config['region']}** and any cluster already there..."))
    try:
        plan = configure_ycs.plan(config, NAMESPACE)
    except (RuntimeError, SystemExit) as error:
        _failed("Can't look it up:", f"{escape(str(error))}. Check the AWS sign-in in step 2.")
        return
    cluster = ycs_cluster.Ycs().find_live(NAMESPACE, config["cluster"])
    if cluster:
        display(_box("ok" if cluster["status"] == "RUNNING" else "info",
                     f"The cluster {escape(cluster['name'])} exists: {escape(cluster['status'])}.",
                     "Apply brings the rest up to date in a few minutes."))
    display(_box("info", "Clicking Apply will set up:", "<br>".join("• " + escape(line) for line in plan)))

    keyring, _, _ = config["credential"].partition("/")
    client = make_client()
    try:
        warnings = _keyring_warnings(client, keyring, config["target"]["worker_tag"], replaces_pool=False)
    finally:
        client.close()
    warnings.append("The cluster <b>bills while it stands</b>, about $0.20 an hour for its control plane, a NAT "
                    "gateway and the agent's node; GPU nodes bill only while a task runs. Remove it with "
                    "<b>Clean up</b> at the end of the notebook when you've finished.")
    for warning in warnings:
        display(_box("warn", "Check:", warning))

    _apply_button(lambda client, on_password: configure_ycs.apply(client, config, NAMESPACE, on_password=on_password),
                  takes="about 20 minutes the first time, while YellowDog provisions the cluster, and a few after that")


@_needs_cloud
def set_up() -> None:
    """Step 3: show what will be set up in the chosen cloud and any warnings, then apply it with a button."""
    {"aws": _set_up_aws, "gcp": _set_up_gcp, "ycs": _set_up_ycs}[_cloud()]()


# --- Step 4: train ----------------------------------------------------------------------

def _region_states(regions: pd.DataFrame, sources: pd.DataFrame) -> pd.DataFrame:
    states = []
    for region, group in sources.groupby("region", sort=False):
        if group["instances"].sum() > 0:
            state = "node running"
        elif (group["status"] == "ERRORED").all():
            state = "no capacity"
        elif (group["status"] == "ERRORED").any():
            state = "some zones full"
        else:
            state = "not tried"
        states.append({"region": region, "state": state})
    merged = regions.merge(pd.DataFrame(states), on="region", how="left") if states else regions.assign(state=None)
    return merged.fillna({"state": "not tried"})


def _cluster_view(api, config: dict) -> None:
    """A YCS run's pods, and the GPU nodes the cluster starts for them, from Kubernetes."""
    found = _call(ycs_cluster.run_view, api, config) if api else None
    if not found:
        display(HTML("<i>Waiting for the cluster to answer...</i>"))
        return
    pods, nodes = found
    if nodes:
        display(Markdown("**GPU nodes** (the cluster starts one per GPU a task asks for):"),
                pd.DataFrame(nodes).set_index("node"))
    if pods:
        display(Markdown("**The task's pods** (rank 0 publishes; for 2 nodes, rank 1 starts once rank 0 has a node):"),
                pd.DataFrame(pods)[["pod", "rank", "phase", "zone", "node", "waiting"]].set_index("pod"))
    elif not nodes:
        display(HTML("<i>No task pods yet: the cluster's agent picks the task up within seconds.</i>"))


def _watch(work_requirement_id: str, view: widgets.Output, header: widgets.HTML, worker_tag: str,
           deadline: float | None = None, pool_id: str | None = None) -> str:
    """Refresh the live view until the work finishes; returns its final status.

    For VMs, the pool's compute sources and the tasks, from YellowDog. For the YCS
    cluster, which has no compute sources, the task's pods and GPU nodes, from Kubernetes.
    As train.follow does, cancels the run, returning CANCELLED, once time.monotonic()
    passes deadline or pool_id, the run's own pool, has ended.
    """
    client = make_client()
    cluster = _cloud() == "ycs"
    config = _config()
    api = _call(_cluster_api, config) if cluster else None
    regions = None if cluster else _regions_frame(_locations(config))
    started = time.time()
    failures = 0
    try:
        while True:
            requirement = _call(client.work_client.get_work_requirement_by_id, work_requirement_id)
            if requirement is None:
                failures += 1
                if failures >= 3 * train.POLL_FAILURES:
                    raise RuntimeError(f"YellowDog didn't answer {failures} times in a row: the run may still be "
                                       f"going. See it in YellowDog's portal")
                header.value = f"<i>YellowDog didn't answer in {CALL_TIMEOUT} s; trying again...</i>"
                time.sleep(POLL_SECONDS)
                continue
            failures = 0
            status = requirement.status.name
            sources = pd.DataFrame([] if cluster else _call(configure.pool_sources, client, NAMESPACE, worker_tag) or [])
            tasks = pd.DataFrame(_call(train.task_states, client, work_requirement_id) or [])
            minutes = (time.time() - started) / 60
            where = ""
            if not tasks.empty and (tasks["region"] != "").any():
                running = tasks[tasks["region"] != ""].iloc[0]
                where = f" on a node from <b>{escape(running['source'])}</b>"
            header.value = (f"<b>{escape(requirement.name)}</b>: <b>{escape(status)}</b>{where} "
                            f"<span style='color:#666'>({minutes:.1f} min, updated {time.strftime('%H:%M:%S')})</span>")
            with view:
                view.clear_output(wait=True)
                if cluster:
                    _cluster_view(api, config)
                if not sources.empty:
                    _region_map(_region_states(regions, sources), "state", height=320).show()
                    tried = sources[sources["status"] != "NEW"]
                    if not tried.empty:
                        display(tried[["source", "status", "instances", "message"]].reset_index(drop=True))
                if not tasks.empty:
                    display(tasks[["run", "status"]] if cluster else tasks[["run", "status", "region", "source"]])
            if requirement.status in train.FINISHED:
                return status
            pool = _call(client.worker_pool_client.get_worker_pool_by_id, pool_id) if pool_id else None
            reason = None
            if pool is not None and pool.status in train.POOL_ENDED:
                reason = f"its worker pool is {pool.status.name}, so its task can't start"
            elif deadline is not None and time.monotonic() > deadline:
                reason = "it hasn't finished in the time allowed"
            if reason:
                train.cancel(client, work_requirement_id)
                header.value = f"<b>Cancelled</b>: {escape(reason)}."
                return "CANCELLED"
            time.sleep(POLL_SECONDS)
    finally:
        client.close()


def _start(runs: list, button: widgets.Button, done_label: str, nodes: int = 1, record_nodes: bool = False) -> bool:
    """Submit runs to the chosen cloud, show them live, then report each one's outcome.

    As train.py does: the cloud's [clouds.<name>] entry says where the task goes, and a
    multi-node run gets a pool of its own from the cloud's template.
    """
    header, view, outcome = widgets.HTML(), widgets.Output(), widgets.Output()
    display(header, view, outcome)
    name = runs[0].run_id.rsplit("-", 1)[0] if len(runs) > 1 else runs[0].run_id
    options = train.default_options(cloud=_cloud(), nodes=nodes)
    target, multinode_settings = train.resolve_target(options, runs[0].run_id)
    requirement, tasks = train.build_work_requirement(options, name, runs, os.environ["HF_TOKEN"])
    client = make_client()
    pool_id, finished = None, False
    started = datetime.now(timezone.utc)
    try:
        if multinode_settings:
            header.value = "Starting a worker pool for this run..."
            pool_id, what = multinode.provision(client, multinode_settings, target, NAMESPACE, runs[0].run_id)
            with outcome:
                display(_box("info", "A worker pool for this run:", escape(what)))
        header.value = "Submitting (and making sure the dataset is on Hugging Face)..."
        requirement_id = train.submit(client, requirement, tasks)
        header.value = "Submitted. YellowDog is looking for capacity..."
        status = _watch(requirement_id, view, header, options.worker_tag,
                        deadline=train.follow_deadline(options, len(tasks)), pool_id=pool_id)
        finished = True
        states = {s["run"]: s for s in train.task_states(client, requirement_id)}
        if record_nodes:
            # In the YCS cluster, the node is the agent's, which reports the run's pods'
            # GPU nodes, a multi-node run's by rank.
            ranks = nodes if _cloud() == "ycs" else 1
            _state["nodes"] = {"nodes": node_metrics.run_nodes(client, pool_id, [s["node_id"] for s in states.values()
                                                                                if s.get("node_id")]),
                               "start": started, "end": datetime.now(timezone.utc), "run_id": runs[0].run_id,
                               "ranks": ranks, "cluster": _cloud() == "ycs"}
    finally:
        if pool_id and (finished or "requirement_id" not in locals()):
            multinode.shutdown(client, pool_id)
            with outcome:
                display(_box("ok", "The run's worker pool is shut down."))
        elif pool_id:
            # Stopped while the run goes on: the run is left to finish, and its pool
            # shuts itself down once idle.
            with outcome:
                display(_box("warn", "The live view stopped, but the run carries on.",
                             f"Its worker pool shuts itself down {multinode_settings['idle_pool_minutes']} "
                             "minutes after the run ends."))
        client.close()
    with outcome:
        for run in runs:
            state = states.get(run.run_id, {})
            link = run.log_url(options.hf_repo)
            if state.get("status") == "COMPLETED":
                where = state.get("region") or "the cluster"
                display(_box("ok", escape(f"{run.run_id} finished, trained in {where}."),
                             f'<a href="{link}" target="_blank">Full log</a>'))
            else:
                display(_box("bad", escape(f"{run.run_id} ended {state.get('status', status)}."),
                             escape("; ".join(state.get("errors", []))) + f'<br><a href="{link}" target="_blank">Full log</a>'))
                try:
                    print(_log_tail(run.run_id))
                except Exception:
                    print("(no log: the run stopped before it could write one)")
    button.description = done_label
    button.disabled = False
    return all(states.get(r.run_id, {}).get("status") == "COMPLETED" for r in runs)


@_needs_cloud
def start_training() -> None:
    """Step 4: choose settings and one node or two, then start a training run with a button and watch it live."""
    config = _config()
    setup = SETUPS[_cloud()]
    epochs = widgets.IntSlider(value=100, min=10, max=300, step=10, description="Epochs",
                               style={"description_width": "80px"}, layout=widgets.Layout(width="420px"))
    seed = widgets.IntText(value=42, description="Seed", style={"description_width": "80px"},
                           layout=widgets.Layout(width="200px"))
    two = "2 nodes, one zone" if _cloud() == "ycs" else "2 nodes, close together"
    nodes = widgets.ToggleButtons(options=[("1 node", 1), (two, 2)], value=AUTO_NODES,
                                  description="Nodes", style={"description_width": "80px", "button_width": "190px"})
    workload = widgets.ToggleButtons(options=[("Quick: seconds", "quick"), ("Busy: 2 minutes", "busy")],
                                     value=AUTO_WORKLOAD, description="Workload",
                                     tooltips=["The small model, trained in seconds",
                                               "A wider model, trained for 2 minutes: a fuller GPU chart in step 5"],
                                     style={"description_width": "80px", "button_width": "190px"})
    plan = widgets.HTML()
    button = _button("Start training")
    display(widgets.HTML(f"<b>1.</b> Choose the settings (the defaults are fine). Training runs in <b>{_label()}</b>:"),
            epochs, seed, nodes, workload, plan)

    def describe(_=None):
        machine = _machine(config)
        busy = workload.value == "busy"
        epochs.disabled = busy  # a timed run trains for as many epochs as fit
        training = (f"train a wider model ({' × '.join(map(str, train.WORKLOADS['busy']['hidden-sizes']))}) for "
                    f"<b>{train.WORKLOADS['busy']['train-seconds'] // 60} minutes</b>, as many epochs as fit, so the GPU "
                    "chart in step 5 shows it at work" if busy else "train the small model, which takes seconds")
        if _cloud() == "ycs":
            gpus = int(config.get("max_gpus", 1))
            if nodes.value == 1:
                what = (f"• run the task as a pod on <b>one {machine}</b>, which the cluster starts in "
                        f"{config['region']} (or reuses, if one is idle), {setup['price']} an hour on demand;<br>"
                        f"• {training};<br>"
                        f"• take about <b>{8 if busy else 6} minutes</b> with a new node; the node goes "
                        f"{config.get('idle_node_minutes', 5)} minutes after the run;<br>")
            elif gpus < 2:
                what = (f"• <b>not run:</b> 2 nodes needs 2 GPUs, but <code>[ycs] max_gpus</code> in "
                        f"<code>yd-training.toml</code> is {gpus}. Raise it to 2, then click Apply in step 3 again;<br>")
            else:
                what = (f"• run a pod on each of <b>two GPU nodes</b> ({setup['machine'](config)}: 1 × {setup['gpu']} each) "
                        "in one zone: rank 0 first, then rank 1 in rank 0's "
                        f"zone, {setup['price']} an hour each;<br>"
                        "• measure the link between the pods, then " + training.replace("train ", "train one ", 1)
                        + " on both GPUs at once;<br>"
                        f"• take about <b>{12 if busy else 10} minutes</b> with new nodes;<br>")
        elif nodes.value == 1:
            what = (f"• start <b>one {machine}</b> in the first {'region' if _cloud() == 'aws' else 'zone'} with "
                    f"capacity, {setup['price']} an hour on demand;<br>"
                    f"• {training};<br>"
                    f"• take about <b>{12 if busy else 10} minutes</b>: ~4 to boot, ~{4 if busy else 2} to set up and "
                    "train, then 5 idle before it's terminated;<br>")
        else:
            what = (f"• start a worker pool for this run: <b>two {machine}</b> in one zone, placed close together, "
                    f"or none, {setup['price']} an hour each;<br>"
                    "• measure the link between the nodes, then " + training.replace("train ", "train one ", 1)
                    + " on both GPUs at once;<br>"
                    f"• take about <b>{7 if busy else 5} minutes</b>, then shut the pool down;<br>")
        plan.value = _box("info", "Clicking Start training will:", what +
                          f"• publish the model to <b>{escape(os.environ.get('HF_REPO') or '?')}</b> on Hugging Face, "
                          "replacing the one on main.").data

    nodes.observe(describe, names="value")
    workload.observe(describe, names="value")
    describe()
    area = widgets.Output()
    display(widgets.HTML("<b>2.</b> Click to start. The view below updates every 10 seconds until the run ends."),
            button, area)

    def start(_):
        button.disabled, button.description = True, "Training..."
        if _cloud() == "ycs" and nodes.value > int(config.get("max_gpus", 1)):
            raise RuntimeError(f"2 nodes needs [ycs] max_gpus of 2 or more in yd-training.toml; it is "
                               f"{config.get('max_gpus', 1)}. Raise it, then click Apply in step 3 again")
        settings = {**train.WORKLOADS[workload.value], "seed": seed.value}
        if workload.value == "quick":
            settings["epochs"] = epochs.value
        run = train.plan_runs(train.new_run_id(), settings)[0]
        _state["run"], _state["nodes"] = run, None
        if not _start([run], button, "Train again", nodes=nodes.value, record_nodes=True) and AUTO:
            raise RuntimeError(f"run {run.run_id} failed: see its log above")

    start = _guarded(start, button, "Try again", area)
    button.on_click(start)
    _click_if_auto(start, button)


# --- Step 5: results --------------------------------------------------------------------

def results() -> None:
    """Step 5: how good the model is, where it trained, and the model in use. Needs no cloud chosen."""
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from sklearn.model_selection import train_test_split

    repo = os.environ["HF_REPO"]
    run = _state["run"]
    revision = run.revision if run else "main"
    metrics = _hub_json("metrics.json", revision)
    if run and metrics.get("run_id") != run.run_id:
        display(_box("warn", "This notebook's run didn't publish a model,",
                     f"so this shows the latest one on main ({escape(str(metrics.get('run_id')))})."))
    node = metrics.get("node") or {}
    links = metrics.get("interconnect") or {}
    cards = [
        ("Test RMSE", f"{metrics['test_rmse']:.3f}"),
        ("Baseline (always the mean)", f"{metrics['baseline_test_rmse']:.3f}"),
        ("R²", f"{metrics['test_r2']:.3f}"),
        ("Cloud", SETUPS.get(node.get("cloud") or "", {}).get("label", node.get("cloud") or "?")),
        ("Trained in", node.get("availability_zone") or "?"),
        ("GPU", metrics.get("gpu_name") or "CPU"),
        ("Nodes", links.get("world_size", 1)),
        ("Training time", f"{metrics['train_seconds']} s"),
    ]
    if links:
        cards += [("All-reduce latency", f"{links['latency_us']} µs"),
                  ("Bus bandwidth", f"{links['bus_bandwidth_gbps']} Gbit/s")]
    display(HTML(
        "<div style='display:flex;gap:12px;flex-wrap:wrap'>" + "".join(
            f"<div style='border:1px solid #ddd;border-radius:6px;padding:10px 16px;min-width:140px'>"
            f"<div style='color:#666;font-size:12px'>{label}</div><div style='font-size:20px'><b>{escape(str(value))}</b></div></div>"
            for label, value in cards) + "</div>"))
    if links:
        display(_box("info", "Between the two nodes:",
                     "the latency is the time for the smallest all-reduce, and the bandwidth what a large one achieves. "
                     "Both come from the run itself, and show what the close placement buys."))
    display(HTML(f"<p>Run <code>{escape(str(metrics['run_id']))}</code>, published at "
                 f'<a href="https://huggingface.co/{repo}/tree/{revision}" target="_blank">huggingface.co/{repo}</a>. '
                 "RMSE is in &#36;100,000s: lower is better.</p>"))

    # Score the held-out test rows with the published ONNX file alone, as a server would.
    data = load_california_housing(HERE / "data", REPO_COPY)
    seed = (_state["run"].settings.get("seed") if _state["run"] else None) or 42
    _, x_test, _, y_test = train_test_split(data.data, data.target, test_size=0.1, random_state=seed)
    session = onnxruntime.InferenceSession(hf_hub_download(repo, "model.onnx", revision=revision, force_download=True))
    predicted = session.run(["output"], {"input": x_test.astype(np.float32)})[0][:, 0]
    rmse = float(np.sqrt(np.mean((predicted - y_test) ** 2)))
    match = abs(rmse - metrics["test_rmse"]) < 1e-3
    display(_box("ok" if match else "warn", f"model.onnx scored here: RMSE {rmse:.4f}",
                 "Matches the run's own result: the published file is the trained model." if match
                 else "Differs from the run's result. Was it trained with a different seed?"))

    test = pd.DataFrame(x_test, columns=data.feature_names).assign(actual=y_test, predicted=predicted)
    test["error"] = test["predicted"] - test["actual"]
    fig = px.scatter(test, x="actual", y="predicted", opacity=0.4,
                     title="Predicted against actual median house value ($100,000s)")
    fig.add_shape(type="line", x0=0, y0=0, x1=5.2, y1=5.2, line={"dash": "dash", "color": "grey"})
    fig.update_layout(height=420)
    fig.show()
    fig = px.scatter_geo(test, lat="Latitude", lon="Longitude", color="error", color_continuous_scale="RdBu_r",
                         range_color=(-1.5, 1.5), scope="usa", title="Where it over- (red) and under-predicts (blue)")
    fig.update_geos(fitbounds="locations")
    fig.update_traces(marker={"size": 4})
    fig.update_layout(height=460)
    fig.show()

    log = widgets.Output()
    with log:
        try:
            print(_log_tail(metrics["run_id"], last=40))
        except Exception:
            print("(no log for this run)")
    accordion = widgets.Accordion(children=[log])
    accordion.set_title(0, "The run's log (click to open)")
    display(accordion)
    _gpu_chart(metrics)
    display(_box("info", "Serve it:", "model.onnx is self-contained, so any KServe v2 server (Triton, MLServer) can serve it. "
                 "See the model card on Hugging Face for a request body."))


# The agents send readings in batches: how often, and for how long, the chart reads them
# again on its own while the end of the run's are still to come.
CHART_REFRESH_SECONDS = 30
CHART_REFRESH_MINUTES = 5


def gpu_figure(recorded: dict, rows: list[dict]):
    """The chart of a run's readings, from node_metrics.measurements: one line per node (for
    the YCS cluster, per rank's GPU node), one panel per measure, the run shaded."""
    frame = pd.DataFrame(rows)
    frame = frame[frame["metric"].isin(node_metrics.GPU_METRICS)].copy()
    if recorded.get("cluster"):
        # The pods' GPU nodes, which the cluster's agent reports: one per rank.
        frame["node"] = "GPU node, " + frame["role"].where(frame["role"].str.startswith("rank"), "rank 0")
    else:
        frame["node"] = frame["role"] + " (" + frame["node"].str[-6:] + ")"
    frame["measure"] = frame["metric"].map(node_metrics.GPU_METRICS)
    frame["time"] = frame["time"].dt.tz_convert(None)
    fig = px.line(frame, x="time", y="value", color="node", facet_row="measure", markers=True,
                  category_orders={"measure": list(node_metrics.GPU_METRICS.values())},
                  title=f"Run {recorded['run_id']}: a reading every 15 seconds from each node (times UTC)")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))
    fig.update_yaxes(matches=None, title_text="", rangemode="tozero")
    fig.add_vrect(x0=recorded["start"].astimezone(timezone.utc).replace(tzinfo=None),
                  x1=recorded["end"].astimezone(timezone.utc).replace(tzinfo=None),
                  fillcolor="#4c78a8", opacity=0.06, line_width=0)
    fig.update_layout(height=170 * len(node_metrics.GPU_METRICS) + 80, legend_title_text="")
    return fig


# A run that trains for less than this falls between a few readings, 15 s apart.
SHORT_TRAINING_SECONDS = 60


def performance_summary(recorded: dict, rows: list[dict]) -> pd.DataFrame:
    """Each node's (or rank's) readings during the run, summed up: one column per node."""
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame = frame[(frame["time"] >= recorded["start"]) & (frame["time"] <= recorded["end"])]
    hours = (recorded["end"] - recorded["start"]).total_seconds() / 3600
    columns = {}
    for (node, role), readings in frame.groupby(["node", "role"], sort=True):
        values = {metric: group["value"] for metric, group in readings.groupby("metric")}

        def stat(metric, how, unit, digits=0):
            series = values.get(metric)
            if series is None or series.empty:
                return "–"
            return f"{getattr(series, how)():,.{digits}f}{unit}"

        power = values.get("gpu-power-watts")
        label = ("GPU node, " + (role if role.startswith("rank") else "rank 0")) if recorded.get("cluster") \
            else f"{role} ({node[-6:]})"
        columns[label] = {
            "GPU utilisation, peak": stat("gpu-utilization-percentage", "max", "%"),
            "GPU utilisation, average": stat("gpu-utilization-percentage", "mean", "%"),
            "GPU memory in use, peak": stat("gpu-memory-utilization-percentage", "max", "%"),
            "GPU power, peak": stat("gpu-power-watts", "max", " W"),
            "GPU energy over the run": "–" if power is None or power.empty else f"{power.mean() * hours:,.1f} Wh",
            "GPU temperature, peak": stat("gpu-temperature-celsius", "max", " °C"),
            "CPU utilisation, average": stat("cpu-utilization-percentage", "mean", "%"),
            "RAM in use, peak": stat("ram-utilization-percentage", "max", "%"),
            "Readings": str(values.get("gpu-utilization-percentage", pd.Series(dtype=float)).size),
        }
    return pd.DataFrame(columns)


def _summary_html(recorded: dict, rows: list[dict]) -> HTML:
    table = performance_summary(recorded, rows)
    if table.empty:
        return HTML("")
    return HTML("<h4>During the run, on each node</h4>" + table.to_html(classes="yd-summary", border=0)
                + "<p style='color:#666'>Averages and energy cover the whole run, from Start training to "
                "COMPLETED, setup included. GPU memory stays low whatever the workload: the dataset is "
                "about 2 MB, so the model and its batches fit in a few hundred MB. Utilisation and power "
                "show the GPU at work.</p>")


def _readings_complete(recorded: dict, rows: list[dict]) -> bool:
    """Whether the readings reach the end of the run: the last batch has arrived."""
    return bool(rows) and max(row["time"] for row in rows) >= recorded["end"] - timedelta(seconds=30)


def _gpu_chart(trained: dict | None = None) -> None:
    """Each node's GPU and CPU use during the step 4 run, from YellowDog's metrics.

    The nodes' agents send their readings in batches, so the last minute of a run can
    arrive after it ends. Until it has, the chart reads them again on its own, every
    CHART_REFRESH_SECONDS for up to CHART_REFRESH_MINUTES; a headless run waits for
    them before drawing. The Refresh button reads them again at any time.
    trained is the run's metrics.json, which says how long it trained.
    """
    recorded = _state["nodes"]
    display(Markdown("### Performance on each node"))
    if not metrics_enabled():
        display(_box("info", "Performance monitoring is off.",
                     "<code>yd-training.toml</code> has <code>[metrics] enabled = false</code>, so the nodes send no "
                     "CPU, RAM or GPU readings. Set it to true and re-run the setup (Apply in step 2) to see them."))
        return
    if not recorded or not recorded["nodes"]:
        display(_box("info", "Train in step 4 to see each node's GPU use here.",
                     "The chart shows the run this notebook started, from the metrics YellowDog's agent "
                     "collects on every node (see the README's GPU metrics section)."))
        return
    seconds = (trained or {}).get("train_seconds")
    if (trained or {}).get("run_id") == recorded["run_id"] and seconds is not None and seconds < SHORT_TRAINING_SECONDS:
        display(_box("info", f"This run trained for {seconds:.0f} seconds, so the chart shows little.",
                     "Each node takes a reading every 15 seconds, so most of them land before or after "
                     "the training. For a chart that shows the GPUs at work, choose <b>Busy</b> in step 4 "
                     "and train again: it trains a wider model for 2 minutes."))
    chart, refresh = widgets.Output(), _button("Refresh", style="", width="120px")
    note = HTML("<p style='color:#666'>The shaded span is the run, from Start training to COMPLETED; "
                "the node may have booted before it.</p>")

    def read() -> list[dict]:
        return node_metrics.measurements(NAMESPACE, recorded["nodes"], recorded["start"],
                                         datetime.now(timezone.utc), ranks=recorded.get("ranks", 1))

    def show(*shown) -> None:
        # append_display_data, not "with chart:", so the refresh thread can update it too.
        chart.clear_output(wait=True)
        for item in shown:
            chart.append_display_data(item)

    def draw(rows: list[dict] | None = None, waiting: bool = False) -> bool:
        """Shows the readings; True once they reach the end of the run."""
        try:
            rows = read() if rows is None else rows
        except Exception as error:
            show(_box("warn", "Couldn't read the metrics from YellowDog:", escape(str(error)[:300])))
            return False
        complete = _readings_complete(recorded, rows)
        later = (f"Still arriving: this updates itself every {CHART_REFRESH_SECONDS} s for a few minutes."
                 if waiting and not complete else "Click Refresh shortly.")
        if not rows:
            show(_box("info", "No readings yet.", f"The nodes send them every minute or so. {later}"))
        elif complete or not waiting:
            show(gpu_figure(recorded, rows), note, _summary_html(recorded, rows))
        else:
            show(gpu_figure(recorded, rows), note, HTML(f"<p style='color:#666'>{later}</p>"),
                 _summary_html(recorded, rows))
        return complete

    def keep_reading() -> None:
        for _ in range(CHART_REFRESH_MINUTES * 60 // CHART_REFRESH_SECONDS):
            time.sleep(CHART_REFRESH_SECONDS)
            if draw(waiting=True):
                return
        draw()

    refresh.on_click(_guarded(lambda _=None: draw(), refresh, "Refresh", chart))
    display(refresh, chart)
    if AUTO:
        # Headless: wait for the end of the run's readings, so the saved notebook has them.
        rows = []
        for _ in range(CHART_REFRESH_MINUTES * 60 // CHART_REFRESH_SECONDS):
            rows = _call(read) or []
            if _readings_complete(recorded, rows):
                break
            time.sleep(CHART_REFRESH_SECONDS)
        draw(rows)
    elif not draw(waiting=True):
        threading.Thread(target=keep_reading, daemon=True).start()


# --- Optional: sweep --------------------------------------------------------------------

SWEEP_CHOICES = {
    "Learning rate 0.0003": {"learning-rate": 0.0003},
    "Learning rate 0.003": {"learning-rate": 0.003},
    "Wider: 128 × 128": {"hidden-sizes": [128, 128]},
    "Smaller: 32": {"hidden-sizes": [32]},
    "Deeper: 64 × 64 × 64": {"hidden-sizes": [64, 64, 64]},
}


@_needs_cloud
def sweep() -> None:
    """Optional: train several variants at once in the chosen cloud, each on its own node, and rank them."""
    config = _config()
    boxes = [widgets.Checkbox(value=i < 4, description=label, indent=False) for i, label in enumerate(SWEEP_CHOICES)]
    button = _button("Start sweep", style="warning")
    display(widgets.HTML(f"<b>1.</b> Tick the variants to train in <b>{_label()}</b> (each adds to step 4's settings):"),
            widgets.VBox(boxes))
    max_nodes = _at_once(config)
    if max_nodes < 2:
        how = ("set <code>agents</code> and <code>max_gpus</code> under <code>[ycs]</code>" if _cloud() == "ycs"
               else "set <code>max_nodes</code> under <code>[pool]</code>")
        display(_box("warn", f"Only {max_nodes} variant can train at a time, so they will run one after another.",
                     f"To run them side by side, {how} in <code>yd-training.toml</code> to the number of variants, "
                     "then click Apply in step 3 again."))
    display(_box("info", "Clicking Start sweep will:",
                 f"• start one {_machine(config)} per variant ({SETUPS[_cloud()]['price']} an hour each), "
                 f"up to {max_nodes} at once, each wherever there's capacity;<br>"
                 "• publish each variant to its own branch, <b>not</b> main, then rank them by test RMSE."))
    area = widgets.Output()
    display(widgets.HTML("<b>2.</b> Click to start."), button, area)

    def start(_):
        chosen = [SWEEP_CHOICES[b.description] for b in boxes if b.value]
        if not chosen:
            display(_box("warn", "Tick at least one variant."))
            return
        button.disabled, button.description = True, "Sweeping..."
        base = _state["run"].settings if _state["run"] else {}
        runs = train.plan_runs(train.new_run_id(), base, chosen)
        _state["runs"] = runs
        ok = _start(runs, button, "Sweep again")
        _rank(runs)
        if not ok and AUTO:
            raise RuntimeError("a sweep run failed: see its log above")

    start = _guarded(start, button, "Try again", area)
    button.on_click(start)
    if AUTO_SWEEP:
        start(button)


def _rank(runs) -> None:
    rows = []
    for run in runs:
        row = {"variant": run.train_args, "run": run.run_id}
        try:
            m = _hub_json("metrics.json", run.revision)
            row.update({"test RMSE": round(m["test_rmse"], 4), "R²": round(m["test_r2"], 3),
                        "trained in": (m.get("node") or {}).get("availability_zone", ""), "branch": run.revision})
        except Exception:
            row["test RMSE"] = None
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("test RMSE", na_position="last").reset_index(drop=True)
    display(Markdown("**Ranked by test RMSE (lower is better):**"), table)
    best = table.iloc[0]
    if best["test RMSE"] is not None:
        display(_box("ok", f"Best: {best['variant']}",
                     f'<a href="https://huggingface.co/{os.environ["HF_REPO"]}/tree/{best["branch"]}" target="_blank">'
                     f"Its model, on branch {best['branch']}</a>"))


# --- Optional: clean up -----------------------------------------------------------------

@_needs_cloud
def clean_up() -> None:
    """Optional: remove everything step 3 made in the chosen cloud. Never automatic."""
    config = _config()
    name = _cloud()
    if name == "ycs":
        what = (f"the cluster, its VPC {configure_ycs.NAME}, the Lambda, the worker pool, the AWS credential, "
                f"the IAM roles and IAM user {config['iam_user']}")
        kept = "The Hugging Face repository is not touched. It takes about 15 minutes."
    elif name == "aws":
        what = f"the pools, templates, security groups, AWS credential and IAM user {config['iam_user']}"
        kept = "Your VPCs and the Hugging Face repository are not touched."
    else:
        what = (f"the pools, templates, firewall rule, Google Cloud credential and service accounts "
                f"{config['provisioner']} and {config['node_account']}")
        kept = "The project and the Hugging Face repository are not touched."
    confirm = widgets.Checkbox(value=False, indent=False, description=f"I want to remove {what}",
                               layout=widgets.Layout(width="auto"))
    button = _button("Remove everything", style="danger")
    button.disabled = True
    result = widgets.Output()
    display(_box("warn", f"This removes everything step 3 set up in {_label()}.",
                 f"{kept} The keyring goes too once no other cloud's credential is in it. "
                 "Running step 3 again sets it all up afresh."),
            confirm, button, result)
    confirm.observe(lambda change: setattr(button, "disabled", not change["new"]), names="value")

    def remove(_):
        button.disabled, button.description = True, "Removing..."
        with result:
            client = make_client()
            try:
                if name == "ycs":
                    configure_ycs.teardown(client, ycs_cluster.Ycs(), config, NAMESPACE)
                elif name == "aws":
                    configure.teardown(client, config, NAMESPACE, config["target"]["worker_tag"])
                else:
                    gcloud = configure_gcp.Gcloud(configure_gcp.project_of(config))
                    configure_gcp.teardown(client, gcloud, config, NAMESPACE)
                display(_box("ok", "Removed."))
                button.description = "Removed"
            except (Exception, SystemExit) as error:
                display(_box("bad", "Clean up failed:", escape(str(error))))
                button.disabled, button.description = False, "Try again"
            finally:
                client.close()

    button.on_click(remove)

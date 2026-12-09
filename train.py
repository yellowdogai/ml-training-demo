"""Train on a cloud GPU with YellowDog and publish to Hugging Face: submit the task and follow it.

The task downloads the data, trains on a GPU and publishes the model to Hugging
Face. --cloud says where, and is always required:

  train.py --cloud aws
  train.py --cloud gcp --epochs 60 --seed 7
  train.py --cloud aws --sweep '[{"learning-rate": 0.003}, {"hidden-sizes": [128, 128]}, {}]'
  train.py --cloud aws --dry-run
  train.py --cloud gcp --nodes 2     # one run on two GPU nodes placed close together
  train.py --cloud ycs               # in a pod, in an EKS cluster from YellowDog's cluster service
  train.py --cloud ycs --nodes 2     # a pod on each of two GPU nodes in that cluster, in one zone

Nothing here depends on the cloud. --cloud <name> looks up [clouds.<name>] in
yd-training.toml, which names two things in YellowDog, made by that cloud's setup
script (configure.py for aws, configure_gcp.py for gcp):

  worker_tag          a single-node run (or each run of a sweep) goes to the
                      standing worker pool with this tag
  multinode_template  --nodes 2 makes a worker pool for the run from this
                      compute requirement template (multinode.py), and shuts it
                      down when the run ends
  runner              "kubernetes" for a cluster (configure_ycs.py): the same task,
                      which the cluster's agent runs as a pod (ycs_cluster.py)

A sweep submits one task per entry, each with those training settings on top of
the others. Sweep runs publish to their own branch of the repository
(sweep-<run id>), never to main, so they can't overwrite the published model.
With [pool] max_nodes above 1 in yd-training.toml they run in parallel, each on
its own node, wherever YellowDog finds capacity.

--nodes 2 trains one model on two nodes at once (PyTorch DDP).

Settings can come from .env; see .env.example. HF_TOKEN is set as an environment
variable on each task. yd-training.ipynb drives the same functions from a notebook.
"""

import argparse
import base64
import io
import json
import os
import sys
import tarfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from yellowdog_client import PlatformClient
from yellowdog_client.common.json import Json
from yellowdog_client.model import (
    RunSpecification,
    Task,
    TaskGroup,
    TaskSearch,
    TaskStatus,
    WorkerPoolStatus,
    WorkRequirement,
    WorkRequirementStatus,
)

import multinode
import ycs_cluster
from yd_common import NAMESPACE, cloud, clouds, gpu_metrics_script, make_client, missing_env

TASK_DIR = Path(__file__).resolve().parent / "task"
TASK_FILES = [
    "run_task.sh", "train_model.py", "dataset.py", "tabular_model.py", "onnx_export.py", "predict.py", "requirements.lock",
]
DATASET = Path(__file__).resolve().parent / "dataset" / "cal_housing.tgz"

# The code travels inside the task, so this needs no object store. The bundle is
# removed from the environment before anything else runs.
BOOTSTRAP = 'printf %s "$TASK_BUNDLE" | base64 -d | tar xz && unset TASK_BUNDLE && exec bash run_task.sh'

POLL_SECONDS = 20
FINISHED = {WorkRequirementStatus.COMPLETED, WorkRequirementStatus.FAILED, WorkRequirementStatus.CANCELLED}
# A run's own pool in these can't start its task: following it any longer is waiting for nothing.
POOL_ENDED = {WorkerPoolStatus.SHUTDOWN, WorkerPoolStatus.TERMINATED}
# How many polls in a row may fail, a network blip or a busy API, before following gives up.
POLL_FAILURES = 6

# task/train_model.py options a run or a sweep may set. Values must be numbers (or a
# list of whole numbers for hidden-sizes): they reach the node through the shell.
TRAIN_OPTIONS = {
    "epochs": int,
    "seed": int,
    "patience": int,
    "batch-size": int,
    "learning-rate": float,
    "hidden-sizes": list,
    "train-seconds": int,
}

# --workload: how much a run trains. quick is the task's own defaults: a small model
# that trains in seconds. busy keeps the GPU working for two minutes on any GPU, with
# a wider model and as many epochs as fit, for a fuller picture in the nodes' GPU metrics.
WORKLOADS = {
    "quick": {},
    "busy": {"train-seconds": 120, "hidden-sizes": [1024, 1024, 1024], "batch-size": 2048},
}


@dataclass
class Run:
    """One training task: its settings, and where it publishes."""

    run_id: str
    settings: dict = field(default_factory=dict)
    revision: str = "main"

    @property
    def train_args(self) -> str:
        parts = []
        for name, value in self.settings.items():
            values = value if isinstance(value, list) else [value]
            parts += [f"--{name}", *(str(v) for v in values)]
        return " ".join(parts)

    def log_url(self, repo: str) -> str:
        return f"https://huggingface.co/{repo}/blob/logs/logs/{self.run_id}.txt"


def check_settings(settings: dict) -> dict:
    for name, value in settings.items():
        kind = TRAIN_OPTIONS.get(name)
        if kind is None:
            raise ValueError(f"unknown training option '{name}'; use one of {', '.join(TRAIN_OPTIONS)}")
        if kind is list:
            if not (isinstance(value, list) and value and all(isinstance(v, int) and v > 0 for v in value)):
                raise ValueError(f"{name} must be a list of positive whole numbers, such as [64, 64]")
        elif isinstance(value, bool) or not isinstance(value, (int, float)) or (kind is int and not isinstance(value, int)):
            raise ValueError(f"{name} must be a {'whole number' if kind is int else 'number'}")
    return settings


def plan_runs(run_id: str, base: dict | None = None, sweep: list[dict] | None = None) -> list[Run]:
    """One run publishing to main, or one run per sweep entry, each on its own branch."""
    base = check_settings(dict(base or {}))
    if not sweep:
        return [Run(run_id, base)]
    return [
        Run(f"{run_id}-{n}", check_settings({**base, **entry}), revision=f"sweep-{run_id}-{n}")
        for n, entry in enumerate(sweep, start=1)
    ]


def default_options(**overrides) -> argparse.Namespace:
    """The command line's defaults, for calling these functions from a notebook."""
    return argparse.Namespace(**{**vars(build_parser().parse_args([])), **overrides})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--hf-repo", default=os.environ.get("HF_REPO"), help="Hugging Face repository to publish to, org/name.")
    parser.add_argument("--public", action="store_true", help="Create the repository as public (default private).")
    parser.add_argument("--namespace", default=NAMESPACE)
    parser.add_argument(
        "--cloud", choices=sorted(clouds()),
        help="Required: where to run, as named in yd-training.toml's [clouds.<name>]. There is no default.",
    )
    parser.add_argument("--worker-tag", help="Overrides the worker tag from [clouds.<name>].")
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default="cuda", help="cuda fails the task unless it can use a GPU."
    )
    parser.add_argument("--timeout-minutes", type=int, default=30, help="Aborts a task if it runs longer than this.")
    parser.add_argument(
        "--nodes", type=int, default=1, choices=[1, 2],
        help="2 trains on two GPU nodes at once: in a pool made for the run from the cloud's multinode_template, "
             "or with --cloud ycs as a pod on each of two GPU nodes in the cluster.",
    )
    parser.add_argument(
        "--workload", choices=list(WORKLOADS), default="quick",
        help="quick: a small model, trained in seconds. busy: a wider one, trained for 2 minutes. "
        "--epochs, --seed and --sweep settings go on top.",
    )
    parser.add_argument("--epochs", type=int, help="Passed to task/train_model.py.")
    parser.add_argument("--seed", type=int, help="Passed to task/train_model.py.")
    parser.add_argument(
        "--sweep", type=json.loads, help="A JSON list of training settings, one task each, e.g. "
        '\'[{"learning-rate": 0.003}, {"hidden-sizes": [128, 128]}]\'.'
    )
    parser.add_argument(
        "--wait-minutes", type=int, default=60,
        help="On top of each task's --timeout-minutes, how long a run may wait for a node before it's cancelled.",
    )
    parser.add_argument("--no-wait", action="store_true", help="Submit and exit without following the task.")
    parser.add_argument("--dry-run", action="store_true", help="Print the request and send nothing.")
    return parser


# The GPU metrics script the VMs' boot script installs, which a YCS task pod runs too.
USER_DATA = Path(__file__).resolve().parent / "worker-userdata.sh"
METRICS_FILE = "gpu-metrics.sh"


def bundle_task_code() -> str:
    """The task's files as a base64 tarball, with Unix line endings whatever the client's."""
    buffer = io.BytesIO()
    files = {name: (TASK_DIR / name).read_bytes() for name in TASK_FILES}
    files[METRICS_FILE] = gpu_metrics_script(USER_DATA).encode()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, content in files.items():
            content = content.replace(b"\r\n", b"\n")
            info = tarfile.TarInfo(name)
            info.size = len(content)
            info.mode = 0o755 if name.endswith(".sh") else 0o644
            tar.addfile(info, io.BytesIO(content))
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def build_work_requirement(
    args: argparse.Namespace, name: str, runs: list[Run], hf_token: str
) -> tuple[WorkRequirement, list[Task]]:
    bundle = bundle_task_code()
    tasks = [
        Task(
            name=run.run_id,
            taskType="bash",
            arguments=["-c", BOOTSTRAP],
            environment={
                "TASK_BUNDLE": bundle,
                "HF_REPO": args.hf_repo,
                "HF_REVISION": run.revision,
                "HF_TOKEN": hf_token,
                "HF_PUBLIC": "true" if args.public else "false",
                "TORCH_DEVICE": args.device,
                "RUN_ID": run.run_id,
                "TRAIN_ARGS": run.train_args,
                "NODES": str(args.nodes),
                # So the task knows how long it has, as for waiting for a multi-node run's other ranks.
                "TASK_TIMEOUT_MINUTES": str(args.timeout_minutes),
            },
        )
        for run in runs
    ]
    group = TaskGroup(
        name="training",
        runSpecification=RunSpecification(
            taskTypes=["bash"],
            workerTags=[args.worker_tag],
            namespaces=[args.namespace],
            taskTimeout=timedelta(minutes=args.timeout_minutes),
            maximumTaskRetries=0,
        ),
        finishIfAllTasksFinished=True,
        # In a sweep, one failed run shouldn't stop the others.
        finishIfAnyTaskFailed=len(runs) == 1,
    )
    kubernetes = getattr(args, "kubernetes", None)
    if kubernetes:
        # The same task, run by the cluster's agent as a pod; on a GPU node unless --device cpu.
        # With --nodes 2, a pod on each of two GPU nodes, which the task's pods find
        # through the cluster's DNS: no pool of their own, and no SSH between them.
        # Its pods go a few minutes after its time limit, should pod-run not be there to delete them.
        tasks = [ycs_cluster.pod_task(task, kubernetes, gpu=args.device == "cuda", nodes=args.nodes,
                                      deadline_minutes=args.timeout_minutes + 5)
                 for task in tasks]
        group.runSpecification.taskTypes = [ycs_cluster.TASK_TYPE]
    return WorkRequirement(namespace=args.namespace, name=name, taskGroups=[group]), tasks


def ensure_dataset_on_hub(repo: str, public: bool) -> None:
    """Copy dataset/cal_housing.tgz to the repository's "data" branch, once, for the nodes to load."""
    from huggingface_hub import HfApi

    api = HfApi()  # uses HF_TOKEN
    api.create_repo(repo, repo_type="model", private=not public, exist_ok=True)
    if api.file_exists(repo, DATASET.name, revision="data"):
        return
    api.create_branch(repo, branch="data", repo_type="model", exist_ok=True)
    api.upload_file(
        path_or_fileobj=DATASET, path_in_repo=DATASET.name, repo_id=repo, revision="data",
        commit_message="California Housing dataset, which training nodes load from here",
    )
    print(f"copied {DATASET.name} to the {repo} data branch", flush=True)


def submit(client: PlatformClient, work_requirement: WorkRequirement, tasks: list[Task]) -> str:
    """Submit the tasks, after making sure the dataset is where the nodes will look for it."""
    environment = tasks[0].environment
    ensure_dataset_on_hub(environment["HF_REPO"], environment["HF_PUBLIC"] == "true")
    submitted = client.work_client.add_work_requirement(work_requirement)
    client.work_client.add_tasks_to_task_group_by_id(submitted.taskGroups[0].id, tasks)
    return submitted.id


def task_states(client: PlatformClient, work_requirement_id: str) -> list[dict]:
    """Each task's status, and the region and compute source of the node running it."""
    states = []
    for task in client.work_client.find_tasks(TaskSearch(workRequirementId=work_requirement_id)):
        details = None
        if task.nodeId:
            details = client.worker_pool_client.get_node_by_id(task.nodeId).details
        states.append({
            "run": task.name,
            "status": task.status.name if task.status else "",
            "region": getattr(details, "region", None) or "",
            "source": getattr(details, "sourceName", None) or "",
            "node_id": task.nodeId or "",
            "errors": [f"{e.errorType} exit {e.processExitCode}: {e.error}" for e in task.errors or []],
        })
    return sorted(states, key=lambda s: s["run"])


class GaveUp(Exception):
    """Following a run stopped before it finished; the reason is the message."""


def follow(
    client: PlatformClient, work_requirement_id: str, on_poll: Callable[[WorkRequirement], None] | None = None,
    deadline: float | None = None, pool_id: str | None = None,
) -> int:
    """Report status changes until the work requirement finishes; 0 means every task completed.

    Raises GaveUp, having cancelled the run, once time.monotonic() passes deadline, or if
    pool_id, the run's own pool, has ended; and if the API fails POLL_FAILURES times in a row.
    """
    last = None
    warned_starved = False
    failures = 0
    while True:
        try:
            work_requirement = client.work_client.get_work_requirement_by_id(work_requirement_id)
            pool = client.worker_pool_client.get_worker_pool_by_id(pool_id) if pool_id else None
            failures = 0
        except Exception as error:   # the SDK raises its own errors as well as requests'
            failures += 1
            if failures >= POLL_FAILURES:
                raise GaveUp(f"YellowDog didn't answer {failures} times in a row: {error}") from error
            time.sleep(POLL_SECONDS)
            continue
        group = work_requirement.taskGroups[0]
        if on_poll:
            on_poll(work_requirement)
        elif work_requirement.status != last:
            print(f"{datetime.now():%H:%M:%S}  {work_requirement.status.name}", flush=True)
        last = work_requirement.status
        if group.starved and not warned_starved and not on_poll:
            print(
                "no worker yet. A scale-to-zero pool takes some minutes to start a node; "
                "if this persists, check a pool exists with this worker tag.",
                flush=True,
            )
            warned_starved = True
        if work_requirement.status in FINISHED:
            break
        reason = None
        if pool is not None and pool.status in POOL_ENDED:
            reason = f"the run's worker pool is {pool.status.name}, so its task can't start"
        elif deadline is not None and time.monotonic() > deadline:
            reason = "the run hasn't finished in the time allowed (--timeout-minutes plus --wait-minutes)"
        if reason:
            cancel(client, work_requirement_id)
            raise GaveUp(f"{reason}: cancelled it")
        time.sleep(POLL_SECONDS)

    failed = client.work_client.find_tasks(
        TaskSearch(workRequirementId=work_requirement_id, statuses=[TaskStatus.FAILED])
    )
    for task in failed:
        for error in task.errors or []:
            print(f"{task.name}: {error.errorType} exit {error.processExitCode}: {error.error}", file=sys.stderr)
    return 0 if work_requirement.status == WorkRequirementStatus.COMPLETED and not failed else 1


def cancel(client: PlatformClient, work_requirement_id: str) -> None:
    """Cancel the run, aborting any task it has running; best effort, as it may have ended."""
    try:
        client.work_client.cancel_work_requirement_by_id(work_requirement_id, True)
    except Exception as error:
        print(f"could not cancel {work_requirement_id}: {error}", file=sys.stderr, flush=True)


def follow_deadline(args, tasks: int) -> float:
    """When following gives up: each task's time limit, one after another at worst, plus the wait for a node."""
    return time.monotonic() + 60 * (args.wait_minutes + args.timeout_minutes * tasks)


def print_dry_run(work_requirement: WorkRequirement, tasks: list[Task]) -> None:
    """Print the request with the token and the bundle left out."""
    shown = []
    for task in tasks:
        environment = dict(task.environment)
        environment["HF_TOKEN"] = "<set>" if environment["HF_TOKEN"] else "<NOT SET>"
        environment["TASK_BUNDLE"] = f"<{len(environment['TASK_BUNDLE'])} characters of base64>"
        if "YD_POD_SCRIPT" in environment:
            environment["YD_POD_SCRIPT"] = f"<{len(environment['YD_POD_SCRIPT'])} characters of base64>"
        shown.append({**asdict(task), "environment": environment})
    print(json.dumps({"workRequirement": asdict(work_requirement), "tasks": shown}, indent=2, default=str))


def print_pool_dry_run(settings: dict, target: dict, namespace: str, run_id: str) -> None:
    """The run's pool as it would be requested, with the SSH keys left out."""
    keys = multinode.RunKeys("<private key>", "<public key>", "<host private key>", "<host public key>")
    usage, properties = multinode.build_pool_request(
        settings, target, namespace, run_id, f"<template {namespace}/{target['multinode_template']}>", keys
    )
    usage.userData = f"<{len(usage.userData)} characters: worker-userdata.sh and multinode.USER_DATA_EXTRA>"
    for groups in properties.nodeConfiguration.nodeEvents.values():
        for group in groups:
            for action in group.actions:
                if getattr(action, "path", "") == "mn-sshd.sh":
                    action.content = "<multinode.SECONDARY_SSHD>"
    # As the SDK sends it, so this shows the request the platform would get.
    print(json.dumps({"pool": Json.dump({"requirementTemplateUsage": usage, "provisionedProperties": properties})}, indent=2))


def resolve_target(args: argparse.Namespace, run_id: str) -> tuple[dict, dict | None]:
    """The cloud's [clouds.<name>] entry, and [multinode] for a multi-node run, else None.

    Sets args.worker_tag to where the task goes: the cloud's standing pool, or for
    --nodes 2 the pool made for this run alone.
    """
    target = cloud(args.cloud)
    if args.worker_tag:
        target["worker_tag"] = args.worker_tag
    args.kubernetes = ycs_cluster.load_config() if target.get("runner") == "kubernetes" else None
    if args.nodes > 1 and not args.kubernetes:
        args.worker_tag = multinode.worker_tag(target, run_id)
        return target, multinode.settings()
    args.worker_tag = target["worker_tag"]
    return target, None


def new_run_id() -> str:
    return f"yd-training-{datetime.now(timezone.utc):%Y%m%d-%H%M%S}"


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if not args.hf_repo:
        parser.error("set HF_REPO in .env or pass --hf-repo")
    run_id = new_run_id()
    base = {**WORKLOADS[args.workload],
            **{k: v for k, v in (("epochs", args.epochs), ("seed", args.seed)) if v is not None}}
    try:
        runs = plan_runs(run_id, base, args.sweep)
    except (ValueError, TypeError, AttributeError) as error:
        parser.error(f"--sweep: {error}")
    if not args.cloud:
        parser.error(f"say where to run: --cloud {' or --cloud '.join(sorted(clouds()))}")
    if args.nodes > 1:
        if args.sweep:
            parser.error("--nodes 2 trains one model; it can't be combined with --sweep")
        if args.device != "cuda":
            parser.error("--nodes 2 trains with NCCL, which needs --device cuda")
        chosen = cloud(args.cloud)
        if chosen.get("runner") == "kubernetes":
            max_gpus = int(ycs_cluster.load_config().get("max_gpus", 1))
            if max_gpus < args.nodes:
                parser.error(f"--nodes {args.nodes} needs a GPU each, but [ycs] max_gpus is {max_gpus}: "
                             "raise it, then run configure_ycs.py")
        elif not chosen.get("multinode_template"):
            parser.error(f"--cloud {args.cloud} has no multinode_template in yd-training.toml: it runs single-node only")
    target, multinode_settings = resolve_target(args, run_id)
    work_requirement, tasks = build_work_requirement(args, run_id, runs, os.environ.get("HF_TOKEN", ""))

    if args.dry_run:
        print_dry_run(work_requirement, tasks)
        if multinode_settings:
            print_pool_dry_run(multinode_settings, target, args.namespace, run_id)
        return 0

    if missing_env("YD_KEY", "YD_SECRET", "HF_TOKEN"):
        return 2

    client = make_client()
    pool_id = work_requirement_id = None
    finished = False
    try:
        if multinode_settings:
            pool_id, what = multinode.provision(client, multinode_settings, target, args.namespace, run_id)
            print(f"started worker pool {pool_id} for this run: {what}; tag {args.worker_tag}", flush=True)
        work_requirement_id = submit(client, work_requirement, tasks)
        print(f"submitted work requirement {work_requirement_id} ({run_id}, {len(runs)} task{'s' * (len(runs) > 1)})", flush=True)
        if args.no_wait:
            if pool_id:
                print("the run's pool shuts itself down once idle; it isn't being followed", flush=True)
                pool_id = None
            return 0
        try:
            status = follow(client, work_requirement_id, deadline=follow_deadline(args, len(tasks)), pool_id=pool_id)
        except GaveUp as error:
            print(f"gave up: {error}", file=sys.stderr, flush=True)
            status = 1
        finished = True
        # run_task.sh pushes each task's output there, success or failure.
        for run in runs:
            where = "" if run.revision == "main" else f"  model: https://huggingface.co/{args.hf_repo}/tree/{run.revision}"
            print(f"log: {run.log_url(args.hf_repo)}{where}")
        return status
    finally:
        if pool_id:
            # Stopped early, by Ctrl-C or an error: without its pool the run can never
            # finish, so cancel it too rather than leave it waiting for good.
            if work_requirement_id and not finished:
                cancel(client, work_requirement_id)
                print(f"cancelled {work_requirement_id}", flush=True)
            try:
                multinode.shutdown(client, pool_id)
                print(f"shut down worker pool {pool_id}", flush=True)
            except Exception as error:
                print(f"could not shut down worker pool {pool_id}: {error}. Shut it down in "
                      f"YellowDog's portal, or it shuts itself down once idle", file=sys.stderr, flush=True)
        client.close()


if __name__ == "__main__":
    sys.exit(main())

"""A worker pool for one multi-node run: two GPU nodes, close together, one worker between them.

train.py --nodes 2 --cloud <name> provisions it from the compute requirement
template that yd-training.toml's [clouds.<name>] names, submits the task to it, and
shuts it down when the run ends. Nothing here depends on the cloud: where the nodes
start, how they are placed close together and which image they boot are all in
the template (configure.py and configure_gcp.py make one each).

The nodes are typed by YellowDog: "main" gets the pool's only worker, so the task
runs there; "secondary" gets none. When both have registered, node actions (run by
each node's YellowDog agent, as the yd-agent user) set up a private SSH link
between them:

  secondary  starts an sshd of its own on SSH_PORT that accepts only this run's key
  main       gets the key, the secondary's host key and the nodes' private IPs

then a last action creates main's worker. The task (task/run_task.sh) uses that
link to copy the code to secondary and start its half of the training. The keys
are made for each run here, written only to the two nodes, and die with the pool.
"""

from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from yellowdog_client.model import (
    AutoShutdown,
    ComputeRequirementTemplateUsage,
    NodeActionGroup,
    NodeCreateWorkersAction,
    NodeEvent,
    NodeRunCommandAction,
    NodeType,
    NodeWorkerTarget,
    NodeWriteFileAction,
    ProvisionedWorkerPoolProperties,
    WorkerPoolNodeConfiguration,
)

from yd_common import load_toml, metrics_enabled, node_user_data

HERE = Path(__file__).resolve().parent
USER_DATA = HERE / "worker-userdata.sh"
MAIN, SECONDARY = "main", "secondary"
# The secondary's own sshd: not 22, so it never touches the image's sshd or its config.
SSH_PORT = 2222
# Where node actions write, as the YellowDog agent's own: its actions directory.
ACTIONS_DIR = "/var/opt/yellowdog/agent/data/actions"

# Root, at boot, after the agent is installed. sshd runs commands through the user's
# shell, and without PAM refuses a locked account ("!" in the password field, as a
# system user is made): "*" means no password, so key logins only. /run/sshd is
# checked for even when sshd runs as an ordinary user.
USER_DATA_EXTRA = """
# yd-training multi-node: the task's SSH link between the nodes runs as yd-agent.
usermod -s /bin/bash -p '*' yd-agent
mkdir -p /run/sshd
"""

# Run by the secondary's agent in ACTIONS_DIR once the keys are written there.
SECONDARY_SSHD = f"""#!/bin/bash
# Start an sshd as yd-agent that accepts only this run's key, on port {SSH_PORT}.
set -euo pipefail
dir="$PWD"
chmod 600 mn-host-key mn-authorized-keys
cat > mn-sshd-config <<EOF
Port {SSH_PORT}
HostKey $dir/mn-host-key
AuthorizedKeysFile $dir/mn-authorized-keys
PidFile $dir/mn-sshd.pid
AllowUsers $(id -un)
PubkeyAuthentication yes
PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM no
# The key files are 600 and yd-agent's; the agent's directories are laid out by its installer.
StrictModes no
EOF
/usr/sbin/sshd -t -f mn-sshd-config
/usr/sbin/sshd -f mn-sshd-config -E "$dir/mn-sshd.log"
echo "sshd listening on {SSH_PORT}"
"""

IP = "{{{{nodesByType.{type}.0.details.privateIpAddress}}}}"


def settings() -> dict:
    """yd-training.toml's [multinode]: the same in every cloud."""
    return {"nodes": 2, "idle_pool_minutes": 15, "node_boot_minutes": 20, **load_toml().get("multinode", {})}


@dataclass
class RunKeys:
    """An SSH key for main to log in with, and a host key for secondary's sshd, made for one run."""

    client_private: str
    client_public: str
    host_private: str
    host_public: str

    @staticmethod
    def generate() -> "RunKeys":
        def pair() -> tuple[str, str]:
            key = Ed25519PrivateKey.generate()
            private = key.private_bytes(
                serialization.Encoding.PEM, serialization.PrivateFormat.OpenSSH, serialization.NoEncryption()
            ).decode("ascii")
            public = key.public_key().public_bytes(
                serialization.Encoding.OpenSSH, serialization.PublicFormat.OpenSSH
            ).decode("ascii")
            return private, public

        return RunKeys(*pair(), *pair())


def node_configuration(keys: RunKeys, nodes: int) -> WorkerPoolNodeConfiguration:
    """Main and secondary types, and the actions that link them once all have registered."""
    if nodes != 2:
        # One secondary keeps the templates simple; more would loop over nodesByType.secondary.
        raise ValueError("multi-node runs use exactly 2 nodes")

    def write(path: str, content: str, node_type: str) -> NodeWriteFileAction:
        return NodeWriteFileAction(path=path, content=content, nodeTypes=[node_type])

    link = [
        write("mn-sshd.sh", SECONDARY_SSHD, SECONDARY),
        write("mn-host-key", keys.host_private, SECONDARY),
        write("mn-authorized-keys", keys.client_public + "\n", SECONDARY),
        NodeRunCommandAction(path="/bin/bash", arguments=["mn-sshd.sh"], nodeTypes=[SECONDARY]),
        write("mn-id", keys.client_private, MAIN),
        # Main trusts exactly the host key made for this run, at the secondary's address.
        write("mn-known-hosts", f"[{IP.format(type=SECONDARY)}]:{SSH_PORT} {keys.host_public}\n", MAIN),
        write("mn-peers", f"MAIN_IP={IP.format(type=MAIN)}\nSECONDARY_IP={IP.format(type=SECONDARY)}\n"
                          f"SSH_PORT={SSH_PORT}\n", MAIN),
        NodeRunCommandAction(path="/bin/chmod", arguments=["600", "mn-id"], nodeTypes=[MAIN]),
    ]
    # A group starts only when the one before has finished on every node: the worker,
    # and so the task, comes after the link is up.
    worker = [NodeCreateWorkersAction(totalWorkers=1, nodeTypes=[MAIN])]
    return WorkerPoolNodeConfiguration(
        nodeTypes=[NodeType(name=MAIN, count=1), NodeType(name=SECONDARY, count=nodes - 1)],
        nodeEvents={NodeEvent.STARTUP_NODES_ADDED: [NodeActionGroup(link), NodeActionGroup(worker)]},
    )


def worker_tag(cloud: dict, run_id: str) -> str:
    """A tag for this run alone, so its task can only land on its own pool.

    It starts with the cloud's worker tag, so configure.py --teardown finds the pool.
    """
    return f"{cloud['worker_tag']}-{run_id.removeprefix('yd-training-')}"


def build_pool_request(settings: dict, cloud: dict, namespace: str, run_id: str, template_id: str, keys: RunKeys,
                       metrics: bool | None = None):
    """The same for every cloud: the template supplies the sources, placement and image.
    metrics is yd-training.toml's [metrics] enabled when not given."""
    metrics = metrics_enabled() if metrics is None else metrics
    nodes = settings["nodes"]
    usage = ComputeRequirementTemplateUsage(
        templateId=template_id,
        requirementName=run_id,
        requirementNamespace=namespace,
        requirementTag=worker_tag(cloud, run_id),
        # All at once: the template's sources ask for every node or none, so they share a placement.
        targetInstanceCount=nodes,
        userData=node_user_data(USER_DATA, metrics) + USER_DATA_EXTRA.replace("\r\n", "\n"),
    )
    properties = ProvisionedWorkerPoolProperties(
        # None by default: node actions create main's one worker after the link is up.
        createNodeWorkers=NodeWorkerTarget.per_node(0),
        minNodes=0,
        maxNodes=nodes,
        nodeBootTimeout=timedelta(minutes=settings["node_boot_minutes"]),
        # Off: secondary has no worker, so it would count as idle for the whole run.
        # train.py shuts the pool down when the run ends; the idle pool shutdown below
        # catches a run that train.py stopped following.
        idleNodeShutdown=AutoShutdown(enabled=False),
        idlePoolShutdown=AutoShutdown(enabled=True, timeout=timedelta(minutes=settings["idle_pool_minutes"])),
        workerTag=worker_tag(cloud, run_id),
        nodeConfiguration=node_configuration(keys, nodes),
        # Every node's CPU, RAM and GPU use, from the metrics script worker-userdata.sh installs.
        metricsEnabled=metrics,
    )
    return usage, properties


def provision(client, settings: dict, cloud: dict, namespace: str, run_id: str) -> tuple[str, str]:
    """Start this run's pool from the cloud's template. Returns the pool's ID and the template's description."""
    name = cloud["multinode_template"]
    try:
        template = client.compute_client.get_compute_requirement_template_by_name(namespace, name)
    except Exception as error:  # the SDK raises its own types for a missing template
        raise SystemExit(f"no compute requirement template {namespace}/{name} for --cloud {cloud['name']}: "
                         f"run that cloud's setup script ({error})") from error
    usage, properties = build_pool_request(settings, cloud, namespace, run_id, template.id, RunKeys.generate())
    pool = client.worker_pool_client.provision_worker_pool(usage, properties)
    if not pool.id:
        raise RuntimeError("the platform did not return the new pool")
    return pool.id, template.description or name


def shutdown(client, pool_id: str) -> None:
    client.worker_pool_client.shutdown_worker_pool_by_id(pool_id)

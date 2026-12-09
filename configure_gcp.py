"""Set up everything train.py --cloud gcp needs in Google Cloud and YellowDog, from yd-training.toml.

  python configure_gcp.py --dry-run    # check the project, zones and image; changes nothing
  python configure_gcp.py              # set up, or bring up to date; safe to re-run
  python configure_gcp.py --teardown   # remove everything this made

What it does, in order (configure.py does the same for AWS):

1. Service accounts: one YellowDog provisions with, allowed to manage VMs in the
   project (Compute Instance Admin) and to attach the second, which the nodes run
   as and which has no roles at all.
2. YellowDog keyring: a key for the provisioning account, stored as a credential
   in the same keyring as the AWS one. The key is never printed or kept on disk.
3. Firewall: a rule letting the nodes reach each other on any port (NCCL picks
   its own), and nothing else: it matches only VMs running as the node account.
4. YellowDog templates, the zones tried in order in each:
   - for single-node runs, a compute source per zone;
   - for multi-node runs, named by multinode_template in [clouds.gcp], a compute
     source per zone that asks for every node at once in a compact placement policy.
5. Worker pool: replaces any pool with [clouds.gcp]'s worker tag with a new,
   scale-to-zero one, as configure.py does. Multi-node runs get a pool each from
   train.py instead (see multinode.py).

Needs the gcloud CLI, logged in as someone who can manage service accounts, IAM
and firewall rules in the project. The project must be named in yd-training.toml
or as GCP_PROJECT in .env: it is never taken from gcloud's default.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from yellowdog_client.model import GoogleCloudCredential

from configure import remove_credential, replace_pool, shut_down_pools, yd_cli
from yd_common import CONFIG, NAMESPACE, cloud, load_toml, make_client, missing_env

HERE = Path(__file__).resolve().parent
# What step 4 generates for the YellowDog CLI. Specific to your account, so not committed.
RESOURCES = HERE / "yellowdog-resources-gcp.json"
FIREWALL_RULE = "yd-training-nodes"
LABELS = {"project": "yd-training"}
# Allowed to create, run and delete VMs, and the placement policies they use.
PROVISIONER_ROLE = "roles/compute.instanceAdmin.v1"


def log(message: str) -> None:
    print(message, flush=True)


def load_config(path: Path = CONFIG) -> dict:
    """yd-training.toml's [gcp], with the shared [pool] and [multinode], and [clouds.gcp] as "target"."""
    toml = load_toml(path)
    if not toml.get("gcp"):
        raise SystemExit(f"{path.name} has no [gcp] section")
    return {**toml["gcp"], "pool": toml.get("pool", {}), "multinode": toml.get("multinode", {}),
            "target": cloud("gcp", path)}


def template_name(config: dict) -> str:
    """The single-node template."""
    return f"{config['machine_type']}-{config['region']}"


def multinode_template_name(config: dict) -> str:
    """Named by [clouds.gcp], which is how train.py --nodes 2 --cloud gcp finds it."""
    return config["target"]["multinode_template"]


class Gcloud:
    """gcloud, always against the configured project and never gcloud's default."""

    def __init__(self, project: str):
        self.project = project
        self.path = shutil.which("gcloud")

    def __call__(self, *args: str, check: bool = True):
        if not self.path:
            raise SystemExit("needs the gcloud CLI: https://cloud.google.com/sdk/docs/install")
        result = subprocess.run([self.path, *args, f"--project={self.project}", "--format=json", "--quiet"],
                                capture_output=True, text=True)
        if result.returncode != 0:
            if not check:
                return None
            lines = [line for line in result.stderr.strip().splitlines() if line.strip()]
            raise RuntimeError(lines[-1] if lines else f"gcloud {' '.join(args[:3])} failed")
        # {} for success with no output, so a caller can tell it from a failure (None).
        return json.loads(result.stdout) if result.stdout.strip() else {}


def project_of(config: dict) -> str:
    project = os.environ.get("GCP_PROJECT") or config.get("project")
    if not project:
        raise SystemExit("name the Google Cloud project: project in yd-training.toml's [gcp], or GCP_PROJECT in .env")
    return project


def account_email(config: dict, key: str, project: str) -> str:
    return f"{config[key]}@{project}.iam.gserviceaccount.com"


# --- 1. Service accounts --------------------------------------------------------------

def ensure_service_accounts(gcloud: Gcloud, config: dict) -> None:
    for key, purpose in (("provisioner", "YellowDog creates training VMs as this"),
                         ("node_account", "yd-training nodes run as this; it has no roles")):
        email = account_email(config, key, gcloud.project)
        if gcloud("iam", "service-accounts", "describe", email, check=False):
            log(f"  service account {email} exists")
        else:
            gcloud("iam", "service-accounts", "create", config[key], f"--display-name={purpose}")
            log(f"  created service account {email}")
    provisioner = f"serviceAccount:{account_email(config, 'provisioner', gcloud.project)}"
    gcloud("projects", "add-iam-policy-binding", gcloud.project, f"--member={provisioner}",
           f"--role={PROVISIONER_ROLE}", "--condition=None")
    # Only on the node account: the provisioner can attach it to VMs, and no other account.
    gcloud("iam", "service-accounts", "add-iam-policy-binding", account_email(config, "node_account", gcloud.project),
           f"--member={provisioner}", "--role=roles/iam.serviceAccountUser")
    log(f"  granted {PROVISIONER_ROLE}, and use of the node account only")


# --- 2. YellowDog keyring ---------------------------------------------------------------

def ensure_credential(client, gcloud: Gcloud, config: dict, rotate: bool) -> str | None:
    """Store a key for the provisioning account. Returns a new keyring's password, shown only once."""
    keyring, _, name = config["credential"].partition("/")
    password = None
    keyrings = {k.name: k for k in client.keyring_client.find_all_keyrings()}
    if keyring not in keyrings:
        password = client.keyring_client.add_keyring(keyring, "Cloud credentials YellowDog launches training nodes with").keyringPassword
        log(f"  created keyring {keyring}")
        existing = set()
    else:
        existing = {c.name for c in client.keyring_client.get_keyring(keyrings[keyring].id).credentials or []}
    if name in existing and not rotate:
        log(f"  credential {keyring}/{name} exists (--rotate-key replaces it)")
        return password

    email = account_email(config, "provisioner", gcloud.project)
    # gcloud only writes a key to a file: a private temporary one, removed straight after.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "key.json"
        try:
            gcloud("iam", "service-accounts", "keys", "create", str(path), f"--iam-account={email}")
        except RuntimeError as error:
            raise SystemExit(f"could not create a key for {email}: {error}\n"
                             "an organization policy (iam.disableServiceAccountKeyCreation) may forbid keys") from error
        key = path.read_text(encoding="utf-8")
    key_id = json.loads(key)["private_key_id"]
    client.keyring_client.put_credential_by_name(
        keyring, GoogleCloudCredential(name=name, serviceAccountKeyJson=key, description=f"service account {email}")
    )
    log(f"  stored key {key_id[:8]}... as {keyring}/{name}")
    # Keep only the key just stored.
    for old in gcloud("iam", "service-accounts", "keys", "list", f"--iam-account={email}", "--managed-by=user") or []:
        old_id = old["name"].rsplit("/", 1)[-1]
        if old_id != key_id:
            gcloud("iam", "service-accounts", "keys", "delete", old_id, f"--iam-account={email}")
            log(f"  deleted the old key {old_id[:8]}...")
    return password


# --- 3. Firewall ------------------------------------------------------------------------

def ensure_firewall(gcloud: Gcloud, config: dict) -> None:
    node = account_email(config, "node_account", gcloud.project)
    if gcloud("compute", "firewall-rules", "describe", FIREWALL_RULE, check=False):
        log(f"  firewall rule {FIREWALL_RULE} exists")
        return
    gcloud("compute", "firewall-rules", "create", FIREWALL_RULE, f"--network={config.get('network', 'default')}",
           "--direction=INGRESS", "--allow=tcp,udp,icmp", f"--source-service-accounts={node}",
           f"--target-service-accounts={node}", "--description=yd-training nodes reach each other, for NCCL and SSH")
    log(f"  created firewall rule {FIREWALL_RULE}: nodes to nodes only")


# --- 4. Zones and the YellowDog template ------------------------------------------------

def usable_zones(gcloud: Gcloud, config: dict) -> list[str]:
    """The configured zones that offer the machine type, in order."""
    zones = []
    for zone in config["zones"]:
        if not zone.startswith(config["region"] + "-"):
            log(f"  {zone:18} SKIPPED: not in region {config['region']}, where the placement policy is")
        elif gcloud("compute", "machine-types", "describe", config["machine_type"], f"--zone={zone}", check=False):
            log(f"  {zone:18} offers {config['machine_type']}")
            zones.append(zone)
        else:
            log(f"  {zone:18} SKIPPED: no {config['machine_type']} here")
    if not zones:
        raise SystemExit("no usable zone: see the reasons above")
    return zones


def check_image(gcloud: Gcloud, config: dict) -> str:
    """The image the family points to now: the nodes get the newest when they start."""
    image = config["image"]
    project, _, family = image.removeprefix("projects/").partition("/global/images/family/")
    if not family:
        return image
    found = Gcloud(project)("compute", "images", "describe-from-family", family, check=False)
    if not found:
        raise SystemExit(f"image family {family} not found in project {project}: update image in yd-training.toml")
    return found["name"]


def build_resources(zones: list[str], config: dict, project: str, namespace: str) -> list[dict]:
    """Compute sources and two templates: single-node, and multi-node in compact placements."""
    machine, nodes = config["machine_type"], config["multinode"].get("nodes", 2)

    def source(zone: str, multinode: bool) -> dict:
        spec = {
            "type": "co.yellowdog.platform.model.GceInstancesComputeSource",
            "name": f"{machine}-{zone}{'-compact' if multinode else ''}",
            "credential": config["credential"],
            "project": project,
            "region": config["region"],
            "zone": zone,
            "machineType": machine,
            "image": config["image"],
            # GPU VMs can't live-migrate.
            "hostMaintenanceBehaviour": "TERMINATE",
            "network": config.get("network", "default"),
            **({"subnetwork": config["subnetwork"]} if config.get("subnetwork") else {}),
            # Outbound internet, for the agent and package downloads, unless the network has Cloud NAT.
            "assignPublicIp": config.get("public_ip", True),
            "serviceAccountEmail": account_email(config, "node_account", project),
            "bootVolumeSizeGb": config.get("boot_volume_gb", 100),
            "instanceTags": LABELS,
        }
        if multinode:
            spec.update({
                # Every node from one zone or none from it, so the waterfall never splits a run.
                "limit": nodes,
                "specifyMinimum": True,
                # The point of all this: the VMs are placed close together in Google's network.
                "createCompactPlacementPolicy": True,
            })
        description = (f"{nodes} x {machine} in {zone}, all or none, in a compact placement policy" if multinode
                       else f"{machine} in {zone}")
        return {"resource": "ComputeSourceTemplate", "namespace": namespace, "description": description, "source": spec}

    def template(name: str, description: str, sources: list[dict]) -> dict:
        return {
            "resource": "ComputeRequirementTemplate",
            "type": "co.yellowdog.platform.model.ComputeRequirementStaticTemplate",
            "namespace": namespace,
            "name": name,
            "description": description,
            "strategyType": "co.yellowdog.platform.model.WaterfallProvisionStrategy",
            "sources": [{"sourceTemplateId": f"{namespace}/{s['source']['name']}"} for s in sources],
        }

    single = [source(zone, False) for zone in zones]
    multi = [source(zone, True) for zone in zones]
    return [
        *single,
        template(template_name(config), f"{machine} in one of: {', '.join(zones)}, tried in order", single),
        *multi,
        template(multinode_template_name(config),
                 f"{nodes} x {machine} in a compact placement policy, in one of: {', '.join(zones)}", multi),
    ]


def show_password(password: str) -> None:
    """A new keyring's password, printed once, as soon as it's made: not logged anywhere else
    or written to a file, and shown before any later step can fail and lose it."""
    log(f"  the keyring's password, which YellowDog can't show again. Save it in a password manager:\n"
        f"    {password}")


def apply(client, gcloud: Gcloud, config: dict, namespace: str, zones: list[str],
          rotate_key: bool = False, keep_pool: bool = False, on_password=show_password) -> None:
    """Steps 1 to 5, for the zones usable_zones found. A new keyring's password goes to
    on_password at once."""
    log("1. service accounts")
    ensure_service_accounts(gcloud, config)
    log("2. YellowDog keyring")
    password = ensure_credential(client, gcloud, config, rotate_key)
    if password:
        on_password(password)
    log("3. firewall")
    ensure_firewall(gcloud, config)
    log("4. templates")
    RESOURCES.write_text(json.dumps(build_resources(zones, config, gcloud.project, namespace), indent=2) + "\n",
                         encoding="utf-8")
    yd_cli("resource", "create", "--namespace", namespace, str(RESOURCES))
    log(f"  templates {namespace}/{template_name(config)} and {namespace}/{multinode_template_name(config)}:"
        f" {len(zones)} zones")
    log("5. worker pool")
    if keep_pool:
        log("  kept (--keep-pool)")
    else:
        replace_pool(client, config["pool"], namespace, config["target"]["worker_tag"], template_name(config))


# --- Teardown ---------------------------------------------------------------------------

def teardown(client, gcloud: Gcloud, config: dict, namespace: str) -> None:
    log("worker pools")
    shut_down_pools(client, namespace, config["target"]["worker_tag"])
    log("YellowDog templates and compute sources")
    if not RESOURCES.exists():
        RESOURCES.write_text(json.dumps(build_resources(config["zones"], config, gcloud.project, namespace), indent=2),
                             encoding="utf-8")
    yd_cli("resource", "remove", "--namespace", namespace, str(RESOURCES))
    RESOURCES.unlink()
    log(f"firewall rule {FIREWALL_RULE}")
    log("  deleted" if gcloud("compute", "firewall-rules", "delete", FIREWALL_RULE, check=False) is not None
        else "  none, or not deleted")
    remove_credential(client, config["credential"])
    for key in ("provisioner", "node_account"):
        email = account_email(config, key, gcloud.project)
        log(f"service account {email}")
        log("  deleted, with its keys" if gcloud("iam", "service-accounts", "delete", email, check=False) is not None
            else "  none, or not deleted")
    # The project role binding goes with the account; gcloud shows it as deleted:... until cleaned up.


# --- Main -------------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--namespace", default=NAMESPACE)
    parser.add_argument("--dry-run", action="store_true", help="Check the project, zones and image; change nothing.")
    parser.add_argument("--rotate-key", action="store_true", help="Replace the service account key in the keyring.")
    parser.add_argument("--keep-pool", action="store_true", help="Don't replace the worker pool.")
    parser.add_argument("--teardown", action="store_true",
                        help="Remove the pools, templates, firewall rule, credential and accounts.")
    parser.add_argument("--yes", action="store_true", help="Don't ask before --teardown.")
    args = parser.parse_args()

    config = load_config()
    gcloud = Gcloud(project_of(config))
    log(f"project {gcloud.project}")

    if args.dry_run:
        log(f"image {check_image(gcloud, config)}")
        zones = usable_zones(gcloud, config)
        log(f"\nwould set up, in project {gcloud.project} and namespace {args.namespace}:")
        log(f"  service accounts {config['provisioner']} ({PROVISIONER_ROLE}) and {config['node_account']} (no roles)")
        log(f"  a key for {config['provisioner']} in YellowDog as {config['credential']}")
        log(f"  firewall rule {FIREWALL_RULE} on network {config.get('network', 'default')}: nodes to nodes only")
        log(f"  {len(zones)} compute sources and template {template_name(config)}, for single-node runs")
        log(f"  {len(zones)} compute sources, each {config['multinode'].get('nodes', 2)} x {config['machine_type']} in a"
            f" compact placement policy, and template {multinode_template_name(config)}, for multi-node runs")
        log(f"  a worker pool with tag {config['target']['worker_tag']}, replacing any idle one")
        return 0

    if missing_env("YD_KEY", "YD_SECRET"):
        return 2
    client = make_client()
    try:
        if args.teardown:
            if not args.yes and input(f"remove the GCP setup from project {gcloud.project}? [y/N] ") != "y":
                return 1
            teardown(client, gcloud, config, args.namespace)
            return 0

        log(f"image {check_image(gcloud, config)}")
        zones = usable_zones(gcloud, config)
        apply(client, gcloud, config, args.namespace, zones, args.rotate_key, args.keep_pool)
    finally:
        client.close()
    log("\ndone. Next: python train.py --cloud gcp")
    return 0


if __name__ == "__main__":
    sys.exit(main())

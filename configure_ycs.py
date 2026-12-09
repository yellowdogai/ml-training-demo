"""Set up everything train.py --cloud ycs needs: an EKS cluster from YellowDog's cluster service (YCS).

  python configure_ycs.py --dry-run    # look up the region and show the plan; changes nothing
  python configure_ycs.py              # set up, or bring up to date; safe to re-run
  python configure_ycs.py --replace-cluster   # a new cluster, keeping the rest: reinstalls the connector
  python configure_ycs.py --teardown   # remove everything this made, the cluster included

YCS provisions an EKS Auto Mode cluster in your AWS account, with no public endpoint,
and reaches it through a connector that dials out to YellowDog. What this does, in
order, in [ycs] region:

1. AWS IAM: the roles EKS gives the cluster and its nodes, the connector-applier
   Lambda's role, and an IAM user YCS works as, limited by ycs/ycs-policy.json to
   those roles, this region's clusters named yd-* (the names YCS gives them) and the Lambda.
2. YellowDog keyring: an access key for that user, as configure.py does for AWS.
3. Network: a VPC of its own, yd-training-ycs. Private subnets for the cluster in
   zones offering the GPU instance types, one public subnet with a NAT gateway for
   their outbound traffic, and a security group, the only way in to the cluster's
   API server, which only the Lambda and the cluster's own ENIs are members of.
4. Lambda: ycs/connector-applier, which YCS invokes to install its connector in the
   new cluster. It runs in the VPC, the one place that reaches the API server.
5. Cluster: asks YCS for it and waits until kubectl reaches it through YellowDog,
   about 15 minutes the first time.
6. Worker pool: a configured worker pool, tag [clouds.ycs] worker_tag, that the
   agents in the cluster register with.
7. In the cluster, through YellowDog: a GPU node pool, which has no nodes until a task
   asks for a GPU, and the YellowDog agent, as in YellowDog's yellowdog-agent example.

The cluster stands until --teardown. Its control plane, the NAT gateway and a small
node for the agent bill all the time, about $0.20 an hour; GPU nodes only while a task runs.

Needs the AWS CLI, logged in as someone who can manage IAM, EC2 networking and
Lambda (AWS_PROFILE in .env works), and pip, to package the Lambda.
"""

import argparse
import json
import subprocess
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from yellowdog_client.model import AddConfiguredWorkerPoolRequest, ConfiguredWorkerPoolProperties

import ycs_cluster
from configure import aws, account_id, ensure_credential, log, our_pools, remove_credential, shut_down_pools
from yd_common import CONFIG, NAMESPACE, make_client, metrics_enabled, missing_env

HERE = Path(__file__).resolve().parent
POLICY = HERE / "ycs" / "ycs-policy.json"
# YCS names each EKS cluster it makes yd-<ids> (eks_cluster_name), so YCS and the Lambda
# are allowed only clusters named like that, not others in the same account and region.
YCS_CLUSTERS = "yd-*"
APPLIER = HERE / "ycs" / "connector-applier"

NAME = "yd-training-ycs"
PROJECT = "yd-training"
CLUSTER_ROLE = f"{NAME}-cluster"
NODE_ROLE = f"{NAME}-node"
APPLIER_NAME = f"{NAME}-connector-applier"   # the Lambda, its role and its security group
# Where the connector-applier is allowed to put the connector.
CONNECTOR_NAMESPACE = "yellowdog-connector"
LAMBDA_RUNTIME = "python3.13"

# The policies AWS requires for an EKS Auto Mode cluster, and for its nodes.
CLUSTER_POLICIES = [
    "arn:aws:iam::aws:policy/AmazonEKSClusterPolicy",
    "arn:aws:iam::aws:policy/AmazonEKSComputePolicy",
    "arn:aws:iam::aws:policy/AmazonEKSBlockStoragePolicyV2",
    "arn:aws:iam::aws:policy/AmazonEKSLoadBalancingPolicy",
    "arn:aws:iam::aws:policy/AmazonEKSNetworkingPolicy",
]
NODE_POLICIES = [
    "arn:aws:iam::aws:policy/AmazonEKSWorkerNodeMinimalPolicy",
    "arn:aws:iam::aws:policy/AmazonEC2ContainerRegistryPullOnly",
]
APPLIER_POLICIES = ["arn:aws:iam::aws:policy/service-role/AWSLambdaVPCAccessExecutionRole"]

CLUSTER_WAIT_MINUTES = 40
POLL_SECONDS = 20


def tags(resource_type: str, name: str) -> str:
    return f"ResourceType={resource_type},Tags=[{{Key=Name,Value={name}}},{{Key=Project,Value={PROJECT}}}]"


def named(name: str) -> list[str]:
    return [f"Name=tag:Name,Values={name}", f"Name=tag:Project,Values={PROJECT}"]


# --- 1. IAM ---------------------------------------------------------------------------

def trust(service: str) -> str:
    return json.dumps({"Version": "2012-10-17", "Statement": [{
        "Effect": "Allow", "Principal": {"Service": service},
        "Action": ["sts:AssumeRole", "sts:TagSession"] if service == "eks.amazonaws.com" else "sts:AssumeRole",
    }]})


def ensure_role(name: str, service: str, policies: list[str], inline: dict | None = None) -> str:
    try:
        arn = aws("iam", "get-role", "--role-name", name)["Role"]["Arn"]
        log(f"  role {name} exists")
    except RuntimeError:
        arn = aws("iam", "create-role", "--role-name", name, "--assume-role-policy-document", trust(service),
                  "--tags", f"Key=Project,Value={PROJECT}")["Role"]["Arn"]
        log(f"  created role {name}")
    for policy in policies:
        aws("iam", "attach-role-policy", "--role-name", name, "--policy-arn", policy)
    if inline:
        aws("iam", "put-role-policy", "--role-name", name, "--policy-name", name,
            "--policy-document", json.dumps(inline, separators=(",", ":")))
    return arn


def applier_policy(account: str, region: str) -> dict:
    """The Lambda finds the cluster's endpoint itself, and writes its logs."""
    return {"Version": "2012-10-17", "Statement": [
        {"Effect": "Allow", "Action": "eks:DescribeCluster", "Resource": f"arn:aws:eks:{region}:{account}:cluster/{YCS_CLUSTERS}"},
        {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
         "Resource": f"arn:aws:logs:{region}:{account}:log-group:/aws/lambda/{APPLIER_NAME}:*"},
    ]}


def lambda_arn(account: str, region: str) -> str:
    return f"arn:aws:lambda:{region}:{account}:function:{APPLIER_NAME}"


def render_policy(account: str, region: str, cluster_role: str, node_role: str) -> str:
    text = POLICY.read_text(encoding="utf-8")
    for placeholder, value in (("CLUSTER_ROLE_ARN", cluster_role), ("NODE_ROLE_ARN", node_role),
                               ("LAMBDA_ARN", lambda_arn(account, region)),
                               ("ACCOUNT_ID", account), ("REGION", region)):
        text = text.replace(placeholder, value)
    return json.dumps(json.loads(text), separators=(",", ":"))


def ensure_user(user: str, policy: str) -> None:
    try:
        aws("iam", "get-user", "--user-name", user)
        log(f"  IAM user {user} exists")
    except RuntimeError:
        aws("iam", "create-user", "--user-name", user, "--tags", f"Key=Project,Value={PROJECT}")
        log(f"  created IAM user {user}")
    aws("iam", "put-user-policy", "--user-name", user, "--policy-name", "yellowdog-ycs", "--policy-document", policy)
    log(f"  applied {POLICY.name}")


# --- 3. Network -----------------------------------------------------------------------

@dataclass
class Network:
    region: str
    zones: list[str] = field(default_factory=list)
    vpc: str = ""
    internet_gateway: str = ""
    public_subnet: str = ""
    private_subnets: list[str] = field(default_factory=list)
    nat_gateway: str = ""
    security_group: str = ""


def gpu_zones(config: dict) -> list[str]:
    """Zones offering any of the GPU instance types, in order; the cluster's subnets go there."""
    region = config["region"]
    offerings = aws("ec2", "describe-instance-type-offerings", "--location-type", "availability-zone",
                    "--filters", f"Name=instance-type,Values={','.join(config['instance_types'])}",
                    region=region)["InstanceTypeOfferings"]
    zones = sorted({o["Location"] for o in offerings})
    wanted = int(config.get("zones", 3))
    if len(zones) < 2:
        raise SystemExit(f"{', '.join(config['instance_types'])}: offered in {len(zones)} zone(s) of {region}; "
                         "EKS needs subnets in at least 2")
    return zones[:max(2, wanted)]


def find_one(kind: str, key: str, *filters: str, region: str) -> str:
    # describe-nat-gateways alone spells it --filter.
    option = "--filter" if kind == "nat-gateways" else "--filters"
    found = aws("ec2", f"describe-{kind}", option, *filters, region=region)
    items = next(iter(v for k, v in found.items() if isinstance(v, list)), [])
    return items[0][key] if items else ""


def find_network(config: dict) -> Network:
    """What exists already, by name; empty strings for what doesn't."""
    region = config["region"]
    network = Network(region, zones=gpu_zones(config))
    network.vpc = find_one("vpcs", "VpcId", *named(NAME), region=region)
    if not network.vpc:
        return network
    in_vpc = f"Name=vpc-id,Values={network.vpc}"
    network.internet_gateway = find_one("internet-gateways", "InternetGatewayId",
                                        f"Name=attachment.vpc-id,Values={network.vpc}", region=region)
    network.public_subnet = find_one("subnets", "SubnetId", in_vpc, *named(f"{NAME}-public"), region=region)
    for zone in network.zones:
        subnet = find_one("subnets", "SubnetId", in_vpc, *named(f"{NAME}-private-{zone}"), region=region)
        if subnet:
            network.private_subnets.append(subnet)
    network.nat_gateway = find_one("nat-gateways", "NatGatewayId", f"Name=vpc-id,Values={network.vpc}",
                                   "Name=state,Values=pending,available", region=region)
    network.security_group = find_one("security-groups", "GroupId", in_vpc, f"Name=group-name,Values={APPLIER_NAME}",
                                      region=region)
    return network


def ensure_network(config: dict) -> Network:
    region = config["region"]
    network = find_network(config)
    cidr = config.get("vpc_cidr", "10.42.0.0/16")
    prefix = ".".join(cidr.split(".")[:2])
    if not network.vpc:
        network.vpc = aws("ec2", "create-vpc", "--cidr-block", cidr, "--tag-specifications", tags("vpc", NAME),
                          region=region)["Vpc"]["VpcId"]
        aws("ec2", "wait", "vpc-available", "--vpc-ids", network.vpc, region=region)
        log(f"  created VPC {network.vpc} ({cidr})")
    # The cluster's private endpoint is found through the VPC's DNS.
    for attribute in ("--enable-dns-support", "--enable-dns-hostnames"):
        aws("ec2", "modify-vpc-attribute", "--vpc-id", network.vpc, attribute, "{\"Value\":true}", region=region)

    if not network.internet_gateway:
        network.internet_gateway = aws("ec2", "create-internet-gateway", "--tag-specifications",
                                       tags("internet-gateway", NAME), region=region)["InternetGateway"]["InternetGatewayId"]
        aws("ec2", "attach-internet-gateway", "--internet-gateway-id", network.internet_gateway,
            "--vpc-id", network.vpc, region=region)
        log(f"  created internet gateway {network.internet_gateway}")

    if not network.public_subnet:
        network.public_subnet = aws(
            "ec2", "create-subnet", "--vpc-id", network.vpc, "--cidr-block", f"{prefix}.0.0/24",
            "--availability-zone", network.zones[0], "--tag-specifications", tags("subnet", f"{NAME}-public"),
            region=region)["Subnet"]["SubnetId"]
        log(f"  created public subnet {network.public_subnet} in {network.zones[0]}, for the NAT gateway")
    network.private_subnets = []
    for n, zone in enumerate(network.zones, start=1):
        subnet = find_one("subnets", "SubnetId", f"Name=vpc-id,Values={network.vpc}",
                          *named(f"{NAME}-private-{zone}"), region=region)
        if not subnet:
            subnet = aws("ec2", "create-subnet", "--vpc-id", network.vpc, "--cidr-block", f"{prefix}.{16 * n}.0/20",
                         "--availability-zone", zone, "--tag-specifications", tags("subnet", f"{NAME}-private-{zone}"),
                         region=region)["Subnet"]["SubnetId"]
            # Where EKS puts internal load balancers, should anything ask for one.
            aws("ec2", "create-tags", "--resources", subnet, "--tags", "Key=kubernetes.io/role/internal-elb,Value=1",
                region=region)
            log(f"  created private subnet {subnet} in {zone}")
        network.private_subnets.append(subnet)

    if not network.nat_gateway:
        # An address of ours not in use, left by a run that stopped before its gateway
        # was made, or else a new one: either way, never one that's lost track of.
        spare = [a["AllocationId"] for a in our_addresses(region) if not a.get("AssociationId")]
        allocation = spare[0] if spare else aws("ec2", "allocate-address", "--domain", "vpc", "--tag-specifications",
                                                tags("elastic-ip", NAME), region=region)["AllocationId"]
        network.nat_gateway = aws("ec2", "create-nat-gateway", "--subnet-id", network.public_subnet,
                                  "--allocation-id", allocation, "--tag-specifications", tags("natgateway", NAME),
                                  region=region)["NatGateway"]["NatGatewayId"]
        log(f"  creating NAT gateway {network.nat_gateway} (a minute or two)")
    # Also for one found still pending: routes to it are no use until it's available.
    aws("ec2", "wait", "nat-gateway-available", "--nat-gateway-ids", network.nat_gateway, region=region)

    ensure_routes(network, f"{NAME}-public", [network.public_subnet], f"GatewayId={network.internet_gateway}")
    ensure_routes(network, f"{NAME}-private", network.private_subnets, f"NatGatewayId={network.nat_gateway}")

    if not network.security_group:
        group = aws("ec2", "create-security-group", "--group-name", APPLIER_NAME, "--vpc-id", network.vpc,
                    "--description", "yd-training YCS: the EKS API server and its connector Lambda, 443 only",
                    "--tag-specifications", tags("security-group", APPLIER_NAME), region=region)["GroupId"]
        aws("ec2", "authorize-security-group-ingress", "--group-id", group, "--ip-permissions",
            f"IpProtocol=tcp,FromPort=443,ToPort=443,UserIdGroupPairs=[{{GroupId={group}}}]", region=region)
        network.security_group = group
        log(f"  created security group {group}: members reach each other on 443, nothing else gets in")
    log(f"  VPC {network.vpc}: cluster subnets in {', '.join(network.zones)}")
    return network


def ensure_routes(network: Network, name: str, subnets: list[str], target: str) -> None:
    """A route table sending 0.0.0.0/0 to target, associated with these subnets."""
    region = network.region
    table = find_one("route-tables", "RouteTableId", f"Name=vpc-id,Values={network.vpc}", *named(name), region=region)
    if not table:
        table = aws("ec2", "create-route-table", "--vpc-id", network.vpc, "--tag-specifications",
                    tags("route-table", name), region=region)["RouteTable"]["RouteTableId"]
    described = aws("ec2", "describe-route-tables", "--route-table-ids", table, region=region)["RouteTables"][0]
    kind, _, value = target.partition("=")
    flag = f"--{'gateway-id' if kind == 'GatewayId' else 'nat-gateway-id'}"
    current = next((r for r in described.get("Routes", []) if r.get("DestinationCidrBlock") == "0.0.0.0/0"), None)
    if not current:
        aws("ec2", "create-route", "--route-table-id", table, "--destination-cidr-block", "0.0.0.0/0",
            flag, value, region=region)
    elif current.get(kind) != value:
        # A table kept from before, routing to a NAT gateway since replaced: a partly
        # finished --teardown deletes the gateway but may leave the VPC.
        aws("ec2", "replace-route", "--route-table-id", table, "--destination-cidr-block", "0.0.0.0/0",
            flag, value, region=region)
        log(f"  {name}: 0.0.0.0/0 now routes to {value}")
    associated = {a.get("SubnetId") for a in described.get("Associations", [])}
    for subnet in subnets:
        if subnet not in associated:
            aws("ec2", "associate-route-table", "--route-table-id", table, "--subnet-id", subnet, region=region)


# --- 4. Lambda ------------------------------------------------------------------------

def build_applier(directory: Path) -> Path:
    """ycs/connector-applier and its libraries, for Lambda's Linux, as a zip.

    The libraries are exactly those in its requirements.lock, checked against their hashes,
    whatever machine this runs on. boto3 is left out: the Lambda runtime has it.
    """
    packages = directory / "package"
    command = [sys.executable, "-m", "pip", "install", "--quiet", "--target", str(packages),
               "--platform", "manylinux2014_x86_64", "--implementation", "cp",
               "--python-version", LAMBDA_RUNTIME.removeprefix("python"), "--only-binary=:all:",
               "--require-hashes", "--no-deps", "-r", str(APPLIER / "requirements.lock")]
    if subprocess.run(command).returncode != 0:
        raise SystemExit("couldn't download the connector-applier's libraries with pip")
    archive = directory / "connector-applier.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zipped:
        for path in sorted(packages.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zipped.write(path, path.relative_to(packages).as_posix())
        for path in sorted((APPLIER / "connector_applier").rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts:
                zipped.write(path, path.relative_to(APPLIER).as_posix())
    return archive


def ensure_applier(network: Network, role: str, connector_image: str, connector_digest: str = "") -> str:
    region = network.region
    # Where the Lambda's connector comes from: [ycs] connector_image, a registry and
    # repository, and connector_digest, which pins the image whatever tag YCS asks for.
    registry, _, repository = connector_image.partition("/")
    digest = f",CONNECTOR_IMAGE_DIGEST={connector_digest}" if connector_digest else ""
    with tempfile.TemporaryDirectory() as directory:
        archive = build_applier(Path(directory))
        code = f"fileb://{archive.as_posix()}"
        settings = ["--runtime", LAMBDA_RUNTIME, "--handler", "connector_applier.handler.handler",
                    "--timeout", "300", "--memory-size", "256",
                    "--vpc-config", f"SubnetIds={','.join(network.private_subnets)},SecurityGroupIds={network.security_group}",
                    "--environment", f"Variables={{ALLOWED_NAMESPACE={CONNECTOR_NAMESPACE},"
                                     f"CONNECTOR_IMAGE_REGISTRY={registry},CONNECTOR_IMAGE_REPOSITORY={repository}{digest}}}"]
        try:
            arn = aws("lambda", "get-function", "--function-name", APPLIER_NAME, region=region)["Configuration"]["FunctionArn"]
        except RuntimeError:
            arn = ""
        if arn:
            aws("lambda", "update-function-code", "--function-name", APPLIER_NAME, "--zip-file", code, region=region)
            aws("lambda", "wait", "function-updated-v2", "--function-name", APPLIER_NAME, region=region)
            aws("lambda", "update-function-configuration", "--function-name", APPLIER_NAME, "--role", role,
                *settings, region=region)
            log(f"  updated Lambda {APPLIER_NAME}")
        else:
            # A new role takes a few seconds before Lambda may use it.
            for attempt in range(8):
                try:
                    arn = aws("lambda", "create-function", "--function-name", APPLIER_NAME, "--role", role,
                              "--zip-file", code, "--tags", f"Project={PROJECT}", *settings,
                              region=region)["FunctionArn"]
                    break
                except RuntimeError as error:
                    role_not_ready = "role" in str(error).lower()
                    if not role_not_ready or attempt == 7:
                        raise
                    time.sleep(10)
            log(f"  created Lambda {APPLIER_NAME} (a minute or so, while it joins the VPC)")
        aws("lambda", "wait", "function-active-v2", "--function-name", APPLIER_NAME, region=region)
    return arn


# --- 5. Cluster -----------------------------------------------------------------------

def eks_cluster_name(cluster_id: str) -> str:
    """The name YCS gives the EKS cluster, from YellowDog's ID for it, as its EKS driver does."""
    return cluster_id.lower().replace("ydid:cluster:", "yd-").replace(":", "-")


def ensure_cluster(ycs: "ycs_cluster.Ycs", config: dict, namespace: str, spec: dict) -> dict:
    cluster = ycs.find_live(namespace, config["cluster"])
    if cluster:
        log(f"  cluster {namespace}/{cluster['name']} exists: {cluster['status']}")
    else:
        cluster = ycs.provision(spec)
        log(f"  YCS is provisioning cluster {cluster['id']} (EKS name {eks_cluster_name(cluster['id'])})")
    last = cluster.get("status")
    deadline = time.monotonic() + CLUSTER_WAIT_MINUTES * 60
    started = time.monotonic()
    while cluster.get("status") != "RUNNING":
        if cluster.get("status") in ("TERMINATING", "TERMINATED"):
            raise SystemExit(f"cluster {cluster['id']} is {cluster['status']}: run again once it has gone")
        if cluster.get("status") != "PROVISIONING":
            # YCS's statuses today are PROVISIONING, RUNNING, TERMINATING and TERMINATED;
            # anything else won't become RUNNING by waiting.
            raise SystemExit(f"cluster {cluster['id']} is {cluster.get('status')}: see it in EKS as "
                             f"{eks_cluster_name(cluster['id'])}, then run with --replace-cluster")
        if time.monotonic() > deadline:
            raise SystemExit(f"cluster {cluster['id']} not running after {CLUSTER_WAIT_MINUTES} minutes: "
                             f"{cluster.get('status')}. See it in EKS as {eks_cluster_name(cluster['id'])}")
        time.sleep(POLL_SECONDS)
        cluster = ycs.get(cluster["id"])
        if cluster.get("status") != last:
            last = cluster.get("status")
            log(f"  {(time.monotonic() - started) / 60:4.1f} min  {last}")
    return cluster


def connect(ycs: "ycs_cluster.Ycs", cluster: dict, config: dict, wait_minutes: int = 15):
    """A Kubernetes client for the cluster, through YellowDog, once the connector has dialled in."""
    from kubernetes.client import VersionApi

    server = ycs.server(cluster["id"], config.get("proxy_url", ""))
    api = ycs_cluster.api_client(server, ycs.kube_token())
    deadline = time.monotonic() + wait_minutes * 60
    while True:
        try:
            version = VersionApi(api).get_code()
            log(f"  kubectl reaches it through {server}: Kubernetes {version.git_version}")
            return api, server
        except Exception as error:  # the connector not tunnelled yet: HTTP 400 from the proxy
            if time.monotonic() > deadline:
                raise SystemExit(f"no connection to the cluster through YellowDog after {wait_minutes} minutes "
                                 f"({error}). Check the {APPLIER_NAME} Lambda's logs in CloudWatch") from error
            time.sleep(POLL_SECONDS)


# --- 6. Worker pool -------------------------------------------------------------------

def ensure_worker_pool(client, config: dict, namespace: str, current: str | None = None) -> str:
    """A configured worker pool for the cluster's agents; returns a token they register with.

    current is the token the agents have now. While the pool stands, they keep it, so
    re-running doesn't restart them; without one, the pool gets a new token. A
    configured pool's size can't be changed, so a pool for a different number of
    agents is replaced; so is one whose metrics setting isn't [metrics] enabled.
    """
    tag = config["target"]["worker_tag"]
    agents = int(config.get("agents", 1))
    # The agents report the task pods' CPU, RAM and GPU use (ycs/agent/metrics.sh).
    metrics = metrics_enabled()
    existing = list(our_pools(client, namespace, tag))
    if existing:
        pool = client.worker_pool_client.get_worker_pool_by_id(existing[0].id)
        properties = getattr(pool, "properties", None)
        size = getattr(properties, "targetNodeCount", None)
        if size == agents and bool(getattr(properties, "metricsEnabled", False)) != metrics:
            # Only a new pool can change it, as with its size.
            client.worker_pool_client.shutdown_worker_pool_by_id(pool.id)
            log(f"  worker pool {pool.name} had metrics {'off' if metrics else 'on'}: shut down, and replaced")
        elif size == agents and current:
            log(f"  worker pool {pool.name} exists: the agents keep their token")
            return current
        elif size == agents:
            token = client.worker_pool_client.regenerate_configured_worker_pool_token_by_id(pool.id)
            log(f"  worker pool {pool.name} exists: new registration token")
            return token.secret
        else:
            client.worker_pool_client.shutdown_worker_pool_by_id(pool.id)
            log(f"  worker pool {pool.name} was for {size} agent(s), not {agents}: shut down, and replaced")
    response = client.worker_pool_client.add_configured_worker_pool(AddConfiguredWorkerPoolRequest(
        name=f"{tag}-pool-{time.strftime('%Y%m%d-%H%M%S')}",
        namespace=namespace,
        properties=ConfiguredWorkerPoolProperties(targetNodeCount=agents, workerTag=tag, metricsEnabled=metrics),
    ))
    log(f"  created worker pool {response.workerPool.name}: {agents} agent(s), tag {tag}, "
        f"metrics {'on' if metrics else 'off'}")
    return response.token.secret


# --- Teardown ---------------------------------------------------------------------------

def our_addresses(region: str) -> list[dict]:
    """The Elastic IPs this made, for the NAT gateway: they bill while kept, so are found by tag."""
    return aws("ec2", "describe-addresses", "--filters", *named(NAME), region=region).get("Addresses", [])


def try_aws(*args: str, region: str | None = None) -> str:
    """Run it; an error is returned as text, for --teardown to report and carry on."""
    try:
        aws(*args, region=region)
        return ""
    except RuntimeError as error:
        return str(error)


def delete_cluster(ycs: "ycs_cluster.Ycs", config: dict, namespace: str) -> None:
    cluster = ycs.find_live(namespace, config["cluster"])
    if not cluster:
        log("  none")
        return
    if cluster["status"] != "TERMINATING":
        ycs.terminate(cluster["id"])
    name = eks_cluster_name(cluster["id"])
    log(f"  terminating {cluster['id']} (EKS {name}); about 10 minutes")
    deadline = time.monotonic() + 30 * 60
    while time.monotonic() < deadline:
        try:
            status = aws("eks", "describe-cluster", "--name", name, region=config["region"])["cluster"]["status"]
        except RuntimeError as error:
            if "ResourceNotFound" in str(error) or "No cluster found" in str(error):
                # And once YCS has caught up, so a new cluster may take the name.
                while ycs.find_live(namespace, config["cluster"]) and time.monotonic() < deadline:
                    time.sleep(POLL_SECONDS)
                log("  deleted")
                return
            raise
        time.sleep(POLL_SECONDS)
    raise SystemExit(f"EKS cluster {name} still {status} after 30 minutes: run --teardown again later")


def delete_network(config: dict) -> None:
    region = config["region"]
    network = find_network(config)
    if network.nat_gateway:
        aws("ec2", "delete-nat-gateway", "--nat-gateway-id", network.nat_gateway, region=region)
        aws("ec2", "wait", "nat-gateway-deleted", "--nat-gateway-ids", network.nat_gateway, region=region)
        log(f"  deleted NAT gateway {network.nat_gateway}")
    # Every address of ours, found by tag rather than from the gateway: so one is released
    # even if an earlier teardown stopped after deleting the gateway.
    for address in our_addresses(region):
        problem = try_aws("ec2", "release-address", "--allocation-id", address["AllocationId"], region=region)
        log(f"  {address.get('PublicIp', address['AllocationId'])}: "
            + (f"NOT released, and billing: {problem}" if problem else "released"))
    if not network.vpc:
        log("  no VPC")
        return
    if network.internet_gateway:
        try_aws("ec2", "detach-internet-gateway", "--internet-gateway-id", network.internet_gateway,
                "--vpc-id", network.vpc, region=region)
        try_aws("ec2", "delete-internet-gateway", "--internet-gateway-id", network.internet_gateway, region=region)
    subnets = [s["SubnetId"] for s in aws("ec2", "describe-subnets", "--filters", f"Name=vpc-id,Values={network.vpc}",
                                          region=region)["Subnets"]]
    # A deleted Lambda's network interfaces can take 20 minutes or more to go, and
    # until they do, its subnets and security group can't be deleted.
    deadline = time.monotonic() + 40 * 60
    waiting = False
    while True:
        problems = [p for p in (try_aws("ec2", "delete-subnet", "--subnet-id", s, region=region) for s in subnets) if p]
        if network.security_group:
            problem = try_aws("ec2", "delete-security-group", "--group-id", network.security_group, region=region)
            if problem and "NotFound" not in problem:
                problems.append(problem)
        problems = [p for p in problems if "NotFound" not in p]
        if not problems:
            break
        if time.monotonic() > deadline:
            raise SystemExit(f"VPC {network.vpc} not deleted ({problems[0]}): run --teardown again later")
        if not waiting:
            log("  waiting for the Lambda's network interfaces to go (AWS can take 20 minutes or more)")
            waiting = True
        time.sleep(60)
    for table in aws("ec2", "describe-route-tables", "--filters", f"Name=vpc-id,Values={network.vpc}",
                     region=region)["RouteTables"]:
        if not any(a.get("Main") for a in table.get("Associations", [])):
            try_aws("ec2", "delete-route-table", "--route-table-id", table["RouteTableId"], region=region)
    problem = try_aws("ec2", "delete-vpc", "--vpc-id", network.vpc, region=region)
    log(f"  VPC {network.vpc} {'not deleted: ' + problem if problem else 'deleted, with its subnets'}")


def delete_role(name: str) -> None:
    try:
        for policy in aws("iam", "list-attached-role-policies", "--role-name", name)["AttachedPolicies"]:
            aws("iam", "detach-role-policy", "--role-name", name, "--policy-arn", policy["PolicyArn"])
        for policy in aws("iam", "list-role-policies", "--role-name", name)["PolicyNames"]:
            aws("iam", "delete-role-policy", "--role-name", name, "--policy-name", policy)
        aws("iam", "delete-role", "--role-name", name)
        log(f"  deleted role {name}")
    except RuntimeError as error:
        log(f"  role {name} not deleted: {error}")


def teardown(client, ycs, config: dict, namespace: str) -> None:
    region = config["region"]
    log("worker pool")
    shut_down_pools(client, namespace, config["target"]["worker_tag"])
    log("cluster")
    delete_cluster(ycs, config, namespace)
    log(f"Lambda {APPLIER_NAME}")
    for problem in (try_aws("lambda", "delete-function", "--function-name", APPLIER_NAME, region=region),
                    try_aws("logs", "delete-log-group", "--log-group-name", f"/aws/lambda/{APPLIER_NAME}", region=region)):
        if problem and "ResourceNotFound" not in problem:
            log(f"  {problem}")
    log(f"network {NAME}")
    delete_network(config)
    remove_credential(client, config["credential"])
    log("IAM")
    for role in (CLUSTER_ROLE, NODE_ROLE, APPLIER_NAME):
        delete_role(role)
    user = config["iam_user"]
    try:
        for key in aws("iam", "list-access-keys", "--user-name", user)["AccessKeyMetadata"]:
            aws("iam", "delete-access-key", "--user-name", user, "--access-key-id", key["AccessKeyId"])
        aws("iam", "delete-user-policy", "--user-name", user, "--policy-name", "yellowdog-ycs")
        aws("iam", "delete-user", "--user-name", user)
        log(f"  deleted IAM user {user}, with its access keys and policy")
    except RuntimeError as error:
        log(f"  IAM user {user} not deleted: {error}")


# --- Plan, apply and main -------------------------------------------------------------

def plan(config: dict, namespace: str) -> list[str]:
    """What apply sets up, for --dry-run and the notebook. Looks up the VPC; changes nothing."""
    network = find_network(config)
    keyring, _, credential = config["credential"].partition("/")
    return [
        f"AWS IAM: roles {CLUSTER_ROLE}, {NODE_ROLE} and {APPLIER_NAME}, and the IAM user {config['iam_user']}, "
        f"limited by {POLICY.name} to those roles, the region's EKS clusters named {YCS_CLUSTERS} and the Lambda.",
        f"YellowDog: that user's access key in the keyring {keyring}, as {credential}.",
        f"AWS network in {config['region']}: VPC {NAME}{' (exists, ' + network.vpc + ')' if network.vpc else ''}, "
        f"private subnets in {', '.join(network.zones)}, a NAT gateway, and security group {APPLIER_NAME}.",
        f"AWS Lambda {APPLIER_NAME}, from {APPLIER.relative_to(HERE).as_posix()}, which installs YellowDog's "
        f"connector in the new cluster.",
        f"YCS cluster {namespace}/{config['cluster']}: EKS Auto Mode, with GPU node pool {ycs_cluster.GPU_NODE_POOL} "
        f"({', '.join(config['instance_types'])}, at most {config.get('max_gpus', 1)} GPU(s) at once).",
        f"YellowDog: a configured worker pool, tag {config['target']['worker_tag']}, and {config.get('agents', 1)} "
        f"agent(s) in namespace {config['kubernetes_namespace']}, image {config['agent_image']}.",
    ]


def show_password(password: str) -> None:
    """A new keyring's password, printed once, as soon as it's made: not logged anywhere else
    or written to a file, and shown before a later step (the cluster can take 40 minutes)
    can fail and lose it."""
    log(f"  the keyring's password, which YellowDog can't show again. Save it in a password manager:\n"
        f"    {password}")


def apply(client, config: dict, namespace: str, rotate_key: bool = False,
          replace_cluster: bool = False, ycs: "ycs_cluster.Ycs | None" = None, on_password=show_password) -> str:
    """Set it all up, or bring it up to date. A new keyring's password goes to on_password
    at once. Returns the address kubectl reaches the cluster at."""
    ycs = ycs or ycs_cluster.Ycs()
    region = config["region"]
    keyring, _, credential = config["credential"].partition("/")
    log("1. AWS IAM")
    account = account_id()
    cluster_role = ensure_role(CLUSTER_ROLE, "eks.amazonaws.com", CLUSTER_POLICIES)
    node_role = ensure_role(NODE_ROLE, "ec2.amazonaws.com", NODE_POLICIES)
    applier_role = ensure_role(APPLIER_NAME, "lambda.amazonaws.com", APPLIER_POLICIES, applier_policy(account, region))
    ensure_user(config["iam_user"], render_policy(account, region, cluster_role, node_role))
    log("2. YellowDog keyring")
    password = ensure_credential(client, config["iam_user"], keyring, credential, rotate_key)
    if password:
        on_password(password)
    log(f"3. network, in {region}")
    network = ensure_network(config)
    log("4. connector-applier Lambda")
    applier = ensure_applier(network, applier_role, config["connector_image"], config.get("connector_digest", ""))
    log("5. cluster")
    if replace_cluster:
        delete_cluster(ycs, config, namespace)
    spec = ycs_cluster.cluster_spec(config, namespace, {
        "clusterRoleArn": cluster_role, "nodeRoleArn": node_role,
        "subnetIds": network.private_subnets, "securityGroups": [network.security_group],
        "lambdaArn": applier, "lambdaRoleArn": applier_role,
    })
    cluster = ensure_cluster(ycs, config, namespace, spec)
    api, server = connect(ycs, cluster, config)
    log("6. worker pool")
    token = ensure_worker_pool(client, config, namespace,
                               ycs_cluster.current_token(api, config["kubernetes_namespace"]))
    log("7. in the cluster")
    ycs_cluster.apply(api, ycs_cluster.cluster_manifests(config, token, ycs_cluster.agent_url(config)), log=log)
    # Only once any change has rolled out may a task be sent: one given to an agent
    # that then stops is lost.
    ycs_cluster.wait_for_agents(api, config, log=log)
    return server


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--namespace", default=NAMESPACE)
    parser.add_argument("--dry-run", action="store_true", help="Look up the region and show the plan; change nothing.")
    parser.add_argument("--rotate-key", action="store_true", help="Replace the AWS access key in the keyring.")
    parser.add_argument("--replace-cluster", action="store_true",
                        help="Delete the cluster and make a new one, keeping the rest; how the connector is reinstalled.")
    parser.add_argument("--teardown", action="store_true", help="Remove the cluster and everything else this made.")
    parser.add_argument("--yes", action="store_true", help="Don't ask before --teardown.")
    args = parser.parse_args()

    config = ycs_cluster.load_config(args.config)
    if args.dry_run:
        log(f"would set up, in {config['region']} and namespace {args.namespace}:")
        for line in plan(config, args.namespace):
            log(f"  {line}")
        return 0

    if missing_env("YD_KEY", "YD_SECRET"):
        return 2
    client = make_client()
    ycs = ycs_cluster.Ycs()
    try:
        if args.teardown:
            if not args.yes and input(f"delete cluster {args.namespace}/{config['cluster']}, VPC {NAME} and "
                                      f"IAM user {config['iam_user']}? [y/N] ") != "y":
                return 1
            teardown(client, ycs, config, args.namespace)
            return 0
        server = apply(client, config, args.namespace, args.rotate_key, args.replace_cluster, ycs)
    finally:
        client.close()
    log(f"\ndone. The agent registers in a minute or two. Next: python train.py --cloud ycs"
        f"\nkubectl reaches the cluster through YellowDog: server {server},"
        f"\nwith the bearer token yd_key_<base64 of YD_KEY:YD_SECRET>.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

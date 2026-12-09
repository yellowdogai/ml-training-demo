"""The YCS cluster: what runs in it, and how to reach it. Shared by configure_ycs.py and train.py.

YellowDog's cluster service (YCS) provisions an EKS cluster in your AWS account and
lets kubectl reach it through YellowDog, so the cluster's API server needs no public
endpoint. In it, configure_ycs.py runs the YellowDog agent, as in YellowDog's
yellowdog-agent example, registered with a configured worker pool. The agent runs
each task as a pod of its own (ycs/agent/pod-run) on a GPU node, which EKS Auto Mode
starts for the pod and removes once it is idle.

  train.py --cloud ycs   ->  YellowDog  ->  agent pod  ->  task pod on a GPU node
"""

import base64
import hashlib
import json
import os
import time
from dataclasses import replace
from pathlib import Path

import requests

from yd_common import CONFIG, DEFAULT_URL, cloud, load_toml, metrics_enabled

HERE = Path(__file__).resolve().parent
AGENT_DIR = HERE / "ycs" / "agent"

# The agent's task type for a task that runs as a pod: ycs/agent/pod-run.
TASK_TYPE = "pod"
GPU_NODE_POOL = "yd-training-gpu"
AGENT = "yellowdog-workers"
# The agent runs as the image's yd-agent user (ycs/agent/Dockerfile), unprivileged.
AGENT_UID = 10001
RESTRICTED = {"allowPrivilegeEscalation": False, "capabilities": {"drop": ["ALL"]}}
AGENT_TOKEN_SECRET = "yellowdog-agent-token"
LABELS = {"app.kubernetes.io/part-of": "yd-training"}
REQUIRED = ("region", "cluster", "kubernetes_namespace", "agent_image", "kubectl_image", "task_image", "connector_image",
            "instance_types", "iam_user", "credential")


def load_config(path: Path = CONFIG) -> dict:
    """yd-training.toml's [ycs], with [clouds.ycs] as "target"."""
    toml = load_toml(path)
    config = toml.get("ycs")
    if not config:
        raise SystemExit(f"{path.name} has no [ycs] section")
    missing = [key for key in REQUIRED if not config.get(key)]
    if missing:
        raise SystemExit(f"[ycs] in {path.name} needs {', '.join(missing)}")
    return {**config, "target": cloud("ycs", path)}


def platform_url() -> str:
    return os.environ.get("YD_URL", DEFAULT_URL).rstrip("/")


AGENT_URL = "https://api.yellowdog.ai"


def agent_url(config: dict) -> str:
    """Where the agents register: YellowDog's API, as the agent installer sets it.

    Not the SDK's URL: portal.yellowdog.ai/api doesn't serve the agent's API.
    """
    return (config.get("agent_url") or AGENT_URL).rstrip("/")


# --- YCS, YellowDog's cluster service -------------------------------------------------
#
# The Python SDK has the cluster models but no client for them yet, so these call
# the REST API, as the SDK would.

class YcsError(RuntimeError):
    pass


class Ycs:
    def __init__(self, key: str | None = None, secret: str | None = None, url: str | None = None, session=None):
        self.key = key or os.environ["YD_KEY"]
        self.secret = secret or os.environ["YD_SECRET"]
        self.url = (url or platform_url()).rstrip("/")
        self.session = session or requests.Session()

    def _call(self, method: str, path: str, attempts: int = 5, **kwargs) -> requests.Response:
        # Setup waits on YCS for many minutes: a dropped connection or DNS blip is retried.
        for attempt in range(attempts):
            try:
                response = self.session.request(
                    method, f"{self.url}/clusters{path}", timeout=60,
                    headers={"Authorization": f"yd-key {self.key}:{self.secret}", "Accept": "application/json"},
                    **kwargs,
                )
                break
            except (requests.ConnectionError, requests.Timeout):
                if attempt == attempts - 1:
                    raise
                time.sleep(5 * 2 ** attempt)
        if response.status_code >= 400:
            raise YcsError(f"{method} /clusters{path}: HTTP {response.status_code} {response.text[:500]}")
        return response

    def find(self, namespace: str, name: str) -> dict | None:
        """The cluster with this name, or None. A terminated one counts as none."""
        try:
            found = self._call("GET", f"/{namespace}/{name}").json()
        except YcsError as error:
            if "HTTP 404" in str(error):
                return None
            raise
        return None if found.get("status") == "TERMINATED" else found

    def find_live(self, namespace: str, base: str) -> dict | None:
        """The newest cluster named base, or base-<suffix>, that isn't terminated; or None.

        YCS keeps a terminated cluster's name, so each new cluster needs one of its own.
        """
        found = self._call("GET", "", params={"namespaces": namespace}).json().get("items") or []
        live = [c for c in found if c.get("status") != "TERMINATED"
                and (c.get("name") == base or str(c.get("name", "")).startswith(f"{base}-"))]
        return max(live, key=lambda c: c.get("createdTime") or "", default=None)

    def provision(self, spec: dict) -> dict:
        # Not retried: had the first request got through, a retry would ask for a second
        # cluster with the same name.
        return self._call("POST", "", attempts=1, json=spec).json()

    def get(self, cluster_id: str) -> dict:
        return self._call("GET", f"/{cluster_id}").json()

    def terminate(self, cluster_id: str) -> None:
        self._call("DELETE", f"/{cluster_id}", attempts=1)

    def server(self, cluster_id: str, proxy_url: str = "") -> str:
        """The cluster's address for kubectl: YellowDog's proxy, from the kubeconfig YCS gives.

        Where YCS doesn't serve a kubeconfig yet, the proxy is at <proxy_url>/cluster/<id>/proxy.
        """
        import yaml

        try:
            config = yaml.safe_load(self._call("GET", f"/{cluster_id}/clientConfiguration").text)
            return config["clusters"][0]["cluster"]["server"]
        except (YcsError, TypeError, KeyError, IndexError):
            if not proxy_url:
                raise
            return f"{proxy_url.rstrip('/')}/cluster/{cluster_id}/proxy"

    def kube_token(self) -> str:
        """How the proxy takes a YellowDog application key: yd_key_ and base64 of key:secret."""
        return "yd_key_" + base64.b64encode(f"{self.key}:{self.secret}".encode()).decode()


def new_cluster_name(config: dict) -> str:
    """[ycs] cluster and the time: YCS never reuses a name, even a terminated cluster's."""
    return f"{config['cluster']}-{time.strftime('%Y%m%d-%H%M%S')}"


def cluster_spec(config: dict, namespace: str, provider: dict, name: str | None = None) -> dict:
    """What YCS provisions: an EKS Auto Mode cluster, with these roles, subnets and connector Lambda."""
    spec = {
        "namespace": namespace,
        "name": name or new_cluster_name(config),
        "credential": config["credential"],
        "clusterProvider": {"type": "co.yellowdog.platform.model.EksClusterProvider", "region": config["region"],
                            **provider},
    }
    if config.get("connector_version"):
        spec["connectorImageVersion"] = config["connector_version"]
    return spec


# --- Kubernetes, through the proxy ----------------------------------------------------

def api_client(server: str, token: str):
    from kubernetes import client

    configuration = client.Configuration()
    configuration.host = server
    # YellowDog's proxy checks this and removes it; the connector in the cluster adds its own.
    configuration.api_key = {"authorization": f"Bearer {token}"}
    return client.ApiClient(configuration)


def apply(api, manifests: list[dict], log=print) -> None:
    """Server-side apply, as kubectl apply --server-side: creates or updates each in turn."""
    from kubernetes.dynamic import DynamicClient

    from kubernetes.dynamic.exceptions import NotFoundError

    dynamic = DynamicClient(api)
    for manifest in manifests:
        resource = dynamic.resources.get(api_version=manifest["apiVersion"], kind=manifest["kind"])
        strategy = manifest.get("spec", {}).get("strategy", {}).get("type") if manifest["kind"] == "Deployment" else None
        if strategy == "Recreate":
            # A Deployment made before this one rolled its pods over, and keeps the
            # defaulted rollingUpdate settings, which Recreate forbids: drop them first.
            try:
                live = resource.get(name=manifest["metadata"]["name"], namespace=manifest["metadata"].get("namespace"))
            except NotFoundError:
                live = None
            if live is not None and live.spec.strategy.type != "Recreate":
                resource.patch(body={"spec": {"strategy": {"type": "Recreate", "rollingUpdate": None}}},
                               name=manifest["metadata"]["name"], namespace=manifest["metadata"].get("namespace"),
                               content_type="application/strategic-merge-patch+json")
        resource.server_side_apply(body=manifest, namespace=manifest["metadata"].get("namespace"),
                                   field_manager="yd-training", force_conflicts=True)
        log(f"  applied {manifest['kind']} {manifest['metadata']['name']}")


def current_token(api, namespace: str) -> str | None:
    """The worker pool token the cluster's agents have now, from their Secret; None if there's none."""
    from kubernetes.client import CoreV1Api
    from kubernetes.client.exceptions import ApiException

    try:
        data = CoreV1Api(api).read_namespaced_secret(AGENT_TOKEN_SECRET, namespace).data or {}
    except ApiException as error:
        if error.status == 404:
            return None
        raise
    return base64.b64decode(data["token"]).decode() if data.get("token") else None


def wait_for_agents(api, config: dict, minutes: int = 10, log=print) -> None:
    """Until the agent Deployment's rollout is done: its pods current and ready, and none on the way out.

    Until then, YellowDog could still give a task to an agent that is about to stop.
    """
    from kubernetes.client import AppsV1Api, CoreV1Api

    namespace = config["kubernetes_namespace"]
    deadline = time.monotonic() + minutes * 60
    while True:
        deployment = AppsV1Api(api).read_namespaced_deployment(AGENT, namespace)
        status, wanted = deployment.status, deployment.spec.replicas
        pods = CoreV1Api(api).list_namespaced_pod(namespace, label_selector=f"app.kubernetes.io/name={AGENT}").items
        if ((status.observed_generation or 0) >= deployment.metadata.generation
                and (status.updated_replicas or 0) == wanted and (status.ready_replicas or 0) == wanted
                and len(pods) == wanted and not any(p.metadata.deletion_timestamp for p in pods)):
            log(f"  {wanted} agent(s) running")
            return
        if time.monotonic() > deadline:
            raise SystemExit(f"the agents weren't running after {minutes} minutes: see "
                             f"kubectl -n {namespace} get pods -l app.kubernetes.io/name={AGENT}")
        time.sleep(5)


# --- What runs in the cluster ---------------------------------------------------------

def _meta(name: str, namespace: str | None = None) -> dict:
    return {"name": name, **({"namespace": namespace} if namespace else {}), "labels": dict(LABELS)}


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def gpu_node_pool(config: dict) -> dict:
    """An EKS Auto Mode node pool for GPU instances: none until a task pod asks for a GPU.

    Auto Mode's own general-purpose pool has no GPU instances. Tainted, so only pods
    that ask for a GPU land here, and removed once empty for idle_node_minutes.
    """
    return {
        "apiVersion": "karpenter.sh/v1",
        "kind": "NodePool",
        "metadata": _meta(GPU_NODE_POOL),
        "spec": {
            "template": {
                "metadata": {"labels": dict(LABELS)},
                "spec": {
                    "nodeClassRef": {"group": "eks.amazonaws.com", "kind": "NodeClass", "name": "default"},
                    "requirements": [
                        {"key": "node.kubernetes.io/instance-type", "operator": "In",
                         "values": list(config["instance_types"])},
                        {"key": "karpenter.sh/capacity-type", "operator": "In", "values": ["on-demand"]},
                    ],
                    "taints": [{"key": "nvidia.com/gpu", "effect": "NoSchedule"}],
                },
            },
            # The cost ceiling: no more GPUs than this at once.
            "limits": {"nvidia.com/gpu": str(config.get("max_gpus", 1))},
            "disruption": {"consolidationPolicy": "WhenEmpty",
                           "consolidateAfter": f"{config.get('idle_node_minutes', 5)}m"},
        },
    }


def agent_manifests(config: dict, token: str, url: str, metrics: bool | None = None) -> list[dict]:
    """The YellowDog agent, as YellowDog's yellowdog-agent example runs it, with pod-run as its task type.

    Each agent pod is one node of the configured worker pool, with one worker, so
    [ycs] agents is how many tasks run at once. With metrics (yd-training.toml's
    [metrics] enabled when not given), the agent reports the task pods' CPU, RAM and GPU
    use, through ycs/agent/metrics.sh in place of its own script.
    """
    metrics = metrics_enabled() if metrics is None else metrics
    namespace = config["kubernetes_namespace"]
    configuration, run_script = _text(AGENT_DIR / "application.yaml"), _text(AGENT_DIR / "pod-run")
    templates = pod_templates(config, metrics)
    scripts = {"pod-run": run_script, **({"metrics.sh": _text(AGENT_DIR / "metrics.sh")} if metrics else {})}
    # Changing any of these replaces the agent pods, so they pick it up.
    digest = hashlib.sha256(json.dumps([token, url, configuration, scripts, templates]).encode()).hexdigest()[:16]
    agent_labels = {**LABELS, "app.kubernetes.io/name": AGENT}
    container = {
        "name": "agent",
        "image": config["agent_image"],
        "imagePullPolicy": "IfNotPresent",
        "env": [
            {"name": "YDA_TOKEN", "valueFrom": {"secretKeyRef": {"name": AGENT_TOKEN_SECRET, "key": "token"}}},
            {"name": "YDA_SERVICES_SCHEMA_DEFAULT_URL", "value": url},
            # pod-run makes this pod the owner of each run's pods and Secrets.
            {"name": "POD_NAME", "valueFrom": {"fieldRef": {"fieldPath": "metadata.name"}}},
            {"name": "POD_UID", "valueFrom": {"fieldRef": {"fieldPath": "metadata.uid"}}},
            {"name": "YDA_TASK_TYPES_0_NAME", "value": TASK_TYPE},
            {"name": "YDA_TASK_TYPES_0_RUN", "value": "/bin/pod-run"},
            # The image (ycs/agent/Dockerfile) runs the agent from YD_AGENT_HOME, which
            # holds application.yaml; its data goes in the pod's own volumes.
            {"name": "YD_AGENT_HOME", "value": "/opt/yellowdog/agent"},
            {"name": "YD_AGENT_DATA", "value": "/data"},
        ],
        "resources": {"requests": {"cpu": "500m", "memory": "512Mi"}, "limits": {"memory": "768Mi"}},
        "securityContext": RESTRICTED,
        "volumeMounts": [
            {"name": "task-bin", "mountPath": "/opt/yd-training/bin"},
            {"name": "data", "mountPath": "/data"},
            {"name": "actions", "mountPath": "/data/actions"},
            {"name": "workers", "mountPath": "/data/workers"},
            {"name": "configuration", "mountPath": "/opt/yellowdog/agent/application.yaml", "subPath": "application.yaml"},
            {"name": "pod-run", "mountPath": "/bin/pod-run", "subPath": "pod-run"},
            # What pod-run makes each pod, Service and NetworkPolicy from.
            {"name": "pod-run", "mountPath": TEMPLATES_DIR, "readOnly": True},
        ],
    }
    if metrics:
        # The task pods' readings, which pod-run keeps, in place of the agent pod's own.
        container["volumeMounts"].append({"name": "pod-run", "mountPath": AGENT_METRICS_SCRIPT,
                                          "subPath": "metrics.sh", "readOnly": True})
    deployment = {
        "apiVersion": "apps/v1",
        "kind": "Deployment",
        "metadata": _meta(AGENT, namespace),
        "spec": {
            "replicas": int(config.get("agents", 1)),
            # The old agents stop before new ones start: never two at once, where YellowDog
            # could give a task to an agent about to go.
            "strategy": {"type": "Recreate"},
            "selector": {"matchLabels": {"app.kubernetes.io/name": AGENT}},
            "template": {
                "metadata": {"labels": agent_labels, "annotations": {
                    "yd-training/configuration": digest,
                    # Auto Mode may empty a node to consolidate; never while an agent on it runs a task.
                    "karpenter.sh/do-not-disrupt": "true",
                }},
                "spec": {
                    "serviceAccountName": AGENT,
                    # The agent image's own user, yd-agent; the kubectl copy runs as it too.
                    "securityContext": {"runAsNonRoot": True, "runAsUser": AGENT_UID, "runAsGroup": AGENT_UID,
                                        "seccompProfile": {"type": "RuntimeDefault"}},
                    # pod-run runs kubectl, copied in from a kubectl image as in the example.
                    "initContainers": [{
                        "name": "copy-kubectl",
                        "image": config["kubectl_image"],
                        "command": ["/bin/cp", "/usr/local/bin/kubectl", "/opt/yd-training/bin/kubectl"],
                        "resources": {"requests": {"cpu": "100m", "memory": "128Mi"}, "limits": {"memory": "128Mi"}},
                        "securityContext": RESTRICTED,
                        "volumeMounts": [{"name": "task-bin", "mountPath": "/opt/yd-training/bin"}],
                    }],
                    "containers": [container],
                    # The agent image is built for amd64 only (ycs/agent/Dockerfile).
                    "nodeSelector": {"kubernetes.io/arch": "amd64"},
                    "volumes": [
                        {"name": "task-bin", "emptyDir": {"medium": "Memory"}},
                        {"name": "data", "emptyDir": {}},
                        {"name": "actions", "emptyDir": {}},
                        {"name": "workers", "emptyDir": {}},
                        {"name": "configuration", "configMap": {"name": "agent-configuration"}},
                        {"name": "pod-run", "configMap": {"name": "pod-run", "defaultMode": 0o755}},
                    ],
                },
            },
        },
    }
    return [
        # Kubernetes' baseline Pod Security: no privileged pods, host paths, host network
        # or added capabilities. Task pods still run as root, which the task image needs
        # to install packages.
        {"apiVersion": "v1", "kind": "Namespace", "metadata": {**_meta(namespace), "labels": {
            **LABELS, **{f"pod-security.kubernetes.io/{mode}": "baseline" for mode in ("enforce", "warn", "audit")}}}},
        {"apiVersion": "v1", "kind": "ServiceAccount", "metadata": _meta(AGENT, namespace)},
        # What pod-run does: a pod and a Secret per task, or per node of a multi-node
        # run, plus a headless Service that names that run's pods; this namespace only.
        {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "Role", "metadata": _meta(AGENT, namespace),
         "rules": [
             {"apiGroups": [""], "resources": ["pods"], "verbs": ["create", "get", "list", "watch", "delete", "patch"]},
             {"apiGroups": [""], "resources": ["pods/log"], "verbs": ["get"]},
             {"apiGroups": [""], "resources": ["secrets"], "verbs": ["create", "delete"]},
             {"apiGroups": [""], "resources": ["services"], "verbs": ["create", "delete"]},
             {"apiGroups": ["networking.k8s.io"], "resources": ["networkpolicies"], "verbs": ["create", "delete"]},
         ]},
        # No task pod takes connections, except a multi-node run's pods from each other,
        # which pod-run allows per run.
        {"apiVersion": "networking.k8s.io/v1", "kind": "NetworkPolicy", "metadata": _meta("task-pods-isolated", namespace),
         "spec": {"podSelector": {"matchLabels": {"yellowdog.ai/task-type": TASK_TYPE}},
                  "policyTypes": ["Ingress"], "ingress": []}},
        {"apiVersion": "rbac.authorization.k8s.io/v1", "kind": "RoleBinding", "metadata": _meta(AGENT, namespace),
         "roleRef": {"apiGroup": "rbac.authorization.k8s.io", "kind": "Role", "name": AGENT},
         "subjects": [{"kind": "ServiceAccount", "name": AGENT, "namespace": namespace}]},
        {"apiVersion": "v1", "kind": "Secret", "metadata": _meta(AGENT_TOKEN_SECRET, namespace),
         "type": "Opaque", "stringData": {"token": token}},
        {"apiVersion": "v1", "kind": "ConfigMap", "metadata": _meta("agent-configuration", namespace),
         "data": {"application.yaml": configuration}},
        {"apiVersion": "v1", "kind": "ConfigMap", "metadata": _meta("pod-run", namespace),
         "data": {**scripts, **templates}},
        deployment,
    ]


# EKS Auto Mode enforces NetworkPolicies only once its controller is on.
NETWORK_POLICY_CONTROLLER = {
    "apiVersion": "v1", "kind": "ConfigMap",
    "metadata": {"name": "amazon-vpc-cni", "namespace": "kube-system"},
    "data": {"enable-network-policy-controller": "true"},
}


def cluster_manifests(config: dict, token: str, url: str, metrics: bool | None = None) -> list[dict]:
    return [NETWORK_POLICY_CONTROLLER, gpu_node_pool(config), *agent_manifests(config, token, url, metrics)]


# --- A task, as a pod -----------------------------------------------------------------

# The task image is a plain CUDA base image: run_task.sh installs Python and PyTorch
# itself, as on a VM. It needs curl, which that image lacks.
PREPARE = ("command -v curl >/dev/null || for try in 1 2 3; do "
           "apt-get -o Acquire::Retries=5 update -qq && DEBIAN_FRONTEND=noninteractive "
           "apt-get -o Acquire::Retries=5 install -y -qq --no-install-recommends curl ca-certificates >/dev/null "
           "&& break; [ $try = 3 ] && exit 1; sleep 20; done")


# The agent pod that runs the task, which pod-run fills in: Kubernetes deletes the
# task's pods, Secrets and Service if that pod goes, so none is left running unwatched.
OWNER = [{"apiVersion": "v1", "kind": "Pod", "name": "__OWNER__", "uid": "__OWNER_UID__"}]

# A multi-node run: torchrun's rendezvous, on rank 0, and the dataset rank 0 serves.
RENDEZVOUS_PORT = 29500
DATASET_PORT = 8000


def task_pod(config: dict, gpu: bool = True, nodes: int = 1, metrics: bool = False) -> dict:
    """The pod one task runs in, or each of a multi-node run's: a template, which the
    cluster holds, so a task can't change what its pods may do.

    pod-run fills in __POD__, the pod's name and its Secret's; and for a multi-node
    run __RANK__ and __RUN__, the name its pods share. The task's script comes from
    the pod's Secret, as YD_TASK_SCRIPT, with the rest of the task's environment.
    With metrics, the pod prints its node's CPU, RAM and GPU use for the agent to report.
    """
    resources = {"requests": {"cpu": "2", "memory": "8Gi", "ephemeral-storage": "30Gi"}}
    if gpu:
        resources["limits"] = {"nvidia.com/gpu": "1"}
    spec = {
        "restartPolicy": "Never",
        # The longest any task pod may run: pod-run lowers it to the task's own time limit,
        # so a pod outlives its task only briefly even if nothing deletes it.
        "activeDeadlineSeconds": MAX_TASK_HOURS * 3600,
        # The task needs nothing from Kubernetes.
        "automountServiceAccountToken": False,
        "terminationGracePeriodSeconds": 30,
        "containers": [{
            "name": "task",
            "image": config["task_image"],
            "command": ["bash", "-c", f"{PREPARE}\n" + 'script="$YD_TASK_SCRIPT"; unset YD_TASK_SCRIPT; exec bash -c "$script"'],
            "workingDir": "/work",
            # The task's environment, HF_TOKEN included for rank 0: pod-run makes this Secret from it.
            "envFrom": [{"secretRef": {"name": "__POD__"}}],
            # Where the pod runs, recorded with the model. A pod can't reach the node's
            # instance metadata, but Kubernetes labels each pod with its node's zone.
            "env": [
                {"name": "NODE_CLOUD", "value": "aws"},
                {"name": "NODE_REGION", "valueFrom": {"fieldRef": {
                    "fieldPath": "metadata.labels['topology.kubernetes.io/region']"}}},
                {"name": "NODE_ZONE", "valueFrom": {"fieldRef": {
                    "fieldPath": "metadata.labels['topology.kubernetes.io/zone']"}}},
            ],
            "resources": resources,
            "volumeMounts": [{"name": "work", "mountPath": "/work"}],
        }],
        "volumes": [{"name": "work", "emptyDir": {}}],
    }
    if metrics:
        # run_task.sh prints readings this often; pod-run passes them to the agent.
        spec["containers"][0]["env"].append({"name": "YD_METRICS_SECONDS", "value": str(METRICS_SECONDS)})
    if gpu:
        spec["nodeSelector"] = {"karpenter.sh/nodepool": GPU_NODE_POOL}
        spec["tolerations"] = [{"key": "nvidia.com/gpu", "operator": "Exists", "effect": "NoSchedule"}]
    labels = {**LABELS, "yellowdog.ai/task-type": TASK_TYPE}
    if nodes > 1:
        labels.update({"yd-training/run": "__RUN__", "yd-training/rank": "__RANK__"})
        # <run>-<rank>.<run>, through the run's headless Service: rank 0's is where
        # torchrun meets, and where the others fetch the dataset.
        spec["hostname"] = "__POD__"
        spec["subdomain"] = "__RUN__"
        spec["containers"][0]["env"] += [
            {"name": "NODE_RANK", "value": "__RANK__"},
            {"name": "MAIN_ADDR", "value": "__RUN__-0.__RUN__"},
        ]
        run = {"labelSelector": {"matchLabels": {"yd-training/run": "__RUN__"}}}
        spec["affinity"] = {
            # All in one zone, for NCCL's sake: close, and no charge for traffic between zones.
            "podAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": [
                {**run, "topologyKey": "topology.kubernetes.io/zone"}]},
            # And each on a node of its own: that's the point of the run.
            "podAntiAffinity": {"requiredDuringSchedulingIgnoredDuringExecution": [
                {**run, "topologyKey": "kubernetes.io/hostname"}]},
        }
    return {
        "apiVersion": "v1",
        "kind": "Pod",
        "metadata": {"name": "__POD__", "namespace": config["kubernetes_namespace"], "labels": labels,
                     "ownerReferences": OWNER},
        "spec": spec,
    }


def run_service(config: dict) -> dict:
    """A multi-node run's headless Service: DNS names for its pods, from before they're ready."""
    return {
        "apiVersion": "v1",
        "kind": "Service",
        "metadata": {"name": "__RUN__", "namespace": config["kubernetes_namespace"], "labels": dict(LABELS),
                     "ownerReferences": OWNER},
        "spec": {
            "clusterIP": "None",
            "publishNotReadyAddresses": True,
            "selector": {"yd-training/run": "__RUN__"},
            "ports": [{"name": "rendezvous", "port": RENDEZVOUS_PORT},
                      {"name": "dataset", "port": DATASET_PORT}],
        },
    }


def run_network_policy(config: dict) -> dict:
    """A multi-node run's pods take connections from each other, and only them: torchrun,
    NCCL and the dataset rank 0 serves. Every other task pod takes none (task-pods-isolated)."""
    run = {"matchLabels": {"yd-training/run": "__RUN__"}}
    return {
        "apiVersion": "networking.k8s.io/v1",
        "kind": "NetworkPolicy",
        "metadata": {"name": "__RUN__", "namespace": config["kubernetes_namespace"], "labels": dict(LABELS),
                     "ownerReferences": OWNER},
        "spec": {"podSelector": run, "policyTypes": ["Ingress"], "ingress": [{"from": [{"podSelector": run}]}]},
    }


# How often a task pod reads its node's CPU, RAM and GPU use: as often as the agent reports.
METRICS_SECONDS = 15
# The agent's own metrics script, which ycs/agent/metrics.sh is mounted over.
AGENT_METRICS_SCRIPT = "/opt/yellowdog/agent/bin/metrics.sh"

# The longest a task pod may run, whatever the task asks for.
MAX_TASK_HOURS = 12

# Where the agent pod has pod_templates, from its pod-run ConfigMap.
TEMPLATES_DIR = "/etc/yd-training"


def pod_templates(config: dict, metrics: bool = False) -> dict[str, str]:
    """Everything pod-run makes, as the cluster holds it: a task chooses among these, by
    GPU or not and one node or several, but never supplies a manifest of its own."""
    def text(manifest: dict) -> str:
        return json.dumps(manifest, separators=(",", ":"))
    return {
        "pod-gpu-1.json": text(task_pod(config, gpu=True, nodes=1, metrics=metrics)),
        "pod-gpu-n.json": text(task_pod(config, gpu=True, nodes=2, metrics=metrics)),
        "pod-cpu-1.json": text(task_pod(config, gpu=False, nodes=1, metrics=metrics)),
        "pod-cpu-n.json": text(task_pod(config, gpu=False, nodes=2, metrics=metrics)),
        "service.json": text(run_service(config)),
        "network-policy.json": text(run_network_policy(config)),
        # The most pods one task may have: as many as the cluster has GPUs.
        "max-nodes": str(int(config.get("max_gpus", 1))),
        # How long a task's pods may wait for nodes before pod-run gives up: GPUs are scarce,
        # and a multi-node run's first node bills while the second is looked for.
        "pending-minutes": str(int(config.get("pending_minutes", 15))),
    }


# Only rank 0 publishes, so only rank 0's Secret has these.
MAIN_ONLY = ("HF_TOKEN",)


def pod_task(task, config: dict, gpu: bool = True, nodes: int = 1, deadline_minutes: int | None = None):
    """The same task for the YCS cluster's agent: its bash script, run in a pod of its own,
    or with nodes above 1 in one pod per node.

    The environment is unchanged, so the task reads the same; pod-run hands every
    variable in it to the pods, through a Secret each, and the script too. The pods
    are made from the cluster's templates (pod_templates): the task only says which.
    deadline_minutes, the task's time limit with a margin, is how long its pods may run.
    """
    if task.taskType != "bash" or len(task.arguments or []) != 2 or task.arguments[0] != "-c":
        raise ValueError("pod_task takes a bash -c task")
    environment = dict(task.environment)
    environment["YD_POD_ENV"] = " ".join(sorted(environment))
    environment["YD_POD_SCRIPT"] = base64.b64encode(task.arguments[1].encode()).decode()
    environment["YD_POD_GPU"] = "1" if gpu else "0"
    environment["YD_POD_NODES"] = str(nodes)
    if deadline_minutes:
        environment["YD_POD_DEADLINE"] = str(deadline_minutes * 60)
    if nodes > 1:
        environment["YD_POD_MAIN_ONLY"] = " ".join(MAIN_ONLY)
    return replace(task, taskType=TASK_TYPE, arguments=[], environment=environment)


# --- What's running, for a live view -------------------------------------------------

def cluster_api(config: dict, namespace: str, ycs: "Ycs | None" = None):
    """A Kubernetes client for the running cluster, through YellowDog; None if there's none."""
    ycs = ycs or Ycs()
    cluster = ycs.find_live(namespace, config["cluster"])
    if not cluster or cluster.get("status") != "RUNNING":
        return None
    return api_client(ycs.server(cluster["id"], config.get("proxy_url", "")), ycs.kube_token())


def run_view(api, config: dict) -> tuple[list[dict], list[dict]]:
    """The task pods, with where each runs or why it waits, and the GPU nodes, starting or ready."""
    from kubernetes.client import CoreV1Api, CustomObjectsApi

    pods = []
    for pod in CoreV1Api(api).list_namespaced_pod(config["kubernetes_namespace"],
                                                  label_selector=f"yellowdog.ai/task-type={TASK_TYPE}").items:
        labels = pod.metadata.labels or {}
        waiting = ""
        for condition in pod.status.conditions or []:
            if condition.type == "PodScheduled" and condition.status != "True":
                waiting = condition.message or condition.reason or ""
        for status in pod.status.container_statuses or []:
            if status.state and status.state.waiting:
                waiting = status.state.waiting.reason or waiting
        pods.append({"pod": pod.metadata.name, "rank": labels.get("yd-training/rank", "0"),
                     "phase": pod.status.phase, "node": pod.spec.node_name or "",
                     "zone": labels.get("topology.kubernetes.io/zone", ""), "waiting": waiting[:160]})
    nodes = []
    for claim in CustomObjectsApi(api).list_cluster_custom_object("karpenter.sh", "v1", "nodeclaims")["items"]:
        labels = claim["metadata"].get("labels", {})
        if labels.get("karpenter.sh/nodepool") != GPU_NODE_POOL:
            continue
        ready = any(c["type"] == "Ready" and c["status"] == "True" for c in claim.get("status", {}).get("conditions", []))
        nodes.append({"node": claim.get("status", {}).get("nodeName", "") or claim["metadata"]["name"],
                      "type": labels.get("node.kubernetes.io/instance-type", ""),
                      "zone": labels.get("topology.kubernetes.io/zone", ""),
                      "state": "ready" if ready else "starting"})
    return sorted(pods, key=lambda p: p["pod"]), sorted(nodes, key=lambda n: n["node"])

"""The YCS cluster: the manifests, a task as a pod, pod-run, and the calls to YCS.

  python -m unittest discover tests

No account or cluster needed. pod-run runs with sh and a stand-in kubectl. What these
cannot prove is that EKS, YCS and the agent accept it all; only a real run does.
"""

import base64
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ycs" / "connector-applier"))

import configure_ycs
import train
import ycs_cluster
from yellowdog_client.model import Task

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ycs_cluster.load_config()


def by_kind(manifests: list[dict], kind: str) -> list[dict]:
    return [m for m in manifests if m["kind"] == kind]


class ConfigTest(unittest.TestCase):
    def test_the_config_names_a_cluster_and_a_worker_tag(self):
        self.assertEqual(CONFIG["target"]["worker_tag"], "yd-training-ycs")
        self.assertTrue(CONFIG["instance_types"])

    def test_a_missing_setting_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "yd-training.toml"
            path.write_text('[clouds.ycs]\nworker_tag = "t"\nrunner = "kubernetes"\n[ycs]\nregion = "eu-west-2"\n',
                            encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "needs cluster"):
                ycs_cluster.load_config(path)


class ManifestTest(unittest.TestCase):
    manifests = ycs_cluster.cluster_manifests(CONFIG, "the-token", "https://example.test/api")

    def kind(self, kind: str) -> dict:
        found, = [m for m in self.manifests if m["kind"] == kind]
        return found

    def test_the_namespace_enforces_baseline_pod_security(self):
        labels = self.kind("Namespace")["metadata"]["labels"]
        self.assertEqual(labels["pod-security.kubernetes.io/enforce"], "baseline")

    def test_the_agent_is_never_moved_while_it_runs_a_task(self):
        template = self.kind("Deployment")["spec"]["template"]
        self.assertEqual(template["metadata"]["annotations"]["karpenter.sh/do-not-disrupt"], "true")
        env = {e["name"]: e for e in template["spec"]["containers"][0]["env"]}
        self.assertEqual(env["POD_UID"]["valueFrom"]["fieldRef"]["fieldPath"], "metadata.uid")
        self.assertEqual(env["POD_NAME"]["valueFrom"]["fieldRef"]["fieldPath"], "metadata.name")

    def test_the_wait_for_agents_lasts_until_the_old_one_has_gone(self):
        deployment = SimpleNamespace(metadata=SimpleNamespace(generation=2), spec=SimpleNamespace(replicas=1),
                                     status=SimpleNamespace(observed_generation=2, updated_replicas=1, ready_replicas=1))
        new = SimpleNamespace(metadata=SimpleNamespace(deletion_timestamp=None))
        old = SimpleNamespace(metadata=SimpleNamespace(deletion_timestamp="2026-12-08T20:00:00Z"))
        listings = [SimpleNamespace(items=[old, new]), SimpleNamespace(items=[new])]
        with mock.patch("kubernetes.client.AppsV1Api") as apps, mock.patch("kubernetes.client.CoreV1Api") as core,                 mock.patch.object(ycs_cluster.time, "sleep") as slept:
            apps.return_value.read_namespaced_deployment.return_value = deployment
            core.return_value.list_namespaced_pod.side_effect = listings
            ycs_cluster.wait_for_agents(object(), CONFIG, log=lambda *_: None)
        self.assertEqual(slept.call_count, 1)

    def test_old_agents_stop_before_new_ones_start(self):
        self.assertEqual(self.kind("Deployment")["spec"]["strategy"], {"type": "Recreate"})

    def test_a_task_s_pod_service_and_policy_are_owned_by_the_agent_s_pod(self):
        owner = [{"apiVersion": "v1", "kind": "Pod", "name": "__OWNER__", "uid": "__OWNER_UID__"}]
        for name in ("pod-gpu-1.json", "pod-gpu-n.json", "service.json", "network-policy.json"):
            self.assertEqual(template(name)["metadata"]["ownerReferences"], owner, name)

    def test_task_pods_take_no_connections_by_default(self):
        policy = self.kind("NetworkPolicy")["spec"]
        self.assertEqual(policy["podSelector"], {"matchLabels": {"yellowdog.ai/task-type": ycs_cluster.TASK_TYPE}})
        self.assertEqual((policy["policyTypes"], policy["ingress"]), (["Ingress"], []))

    def test_the_agent_has_the_templates(self):
        configmap, = [m for m in self.manifests if m["kind"] == "ConfigMap" and m["metadata"]["name"] == "pod-run"]
        self.assertLessEqual(set(ycs_cluster.pod_templates(CONFIG)), set(configmap["data"]))
        mounts = self.kind("Deployment")["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
        self.assertIn({"name": "pod-run", "mountPath": ycs_cluster.TEMPLATES_DIR, "readOnly": True}, mounts)

    def test_every_namespaced_thing_is_in_the_training_namespace(self):
        for manifest in self.manifests:
            if manifest is ycs_cluster.NETWORK_POLICY_CONTROLLER:
                continue   # Auto Mode's own switch, in kube-system
            if manifest["kind"] not in ("Namespace", "NodePool"):
                self.assertEqual(manifest["metadata"]["namespace"], CONFIG["kubernetes_namespace"], manifest["kind"])

    def test_the_agent_registers_with_the_token_and_runs_tasks_as_pods(self):
        secret, = by_kind(self.manifests, "Secret")
        self.assertEqual(secret["stringData"], {"token": "the-token"})
        deployment, = by_kind(self.manifests, "Deployment")
        self.assertEqual(deployment["spec"]["replicas"], CONFIG.get("agents", 1))
        container, = deployment["spec"]["template"]["spec"]["containers"]
        env = {e["name"]: e.get("value", e.get("valueFrom")) for e in container["env"]}
        self.assertEqual(env["YDA_TASK_TYPES_0_NAME"], ycs_cluster.TASK_TYPE)
        self.assertEqual(env["YDA_TASK_TYPES_0_RUN"], "/bin/pod-run")
        self.assertEqual(env["YDA_SERVICES_SCHEMA_DEFAULT_URL"], "https://example.test/api")
        self.assertEqual(env["YDA_TOKEN"]["secretKeyRef"]["name"], secret["metadata"]["name"])
        self.assertEqual(container["image"], CONFIG["agent_image"])

    def test_pod_run_is_mounted_executable_with_unix_line_endings(self):
        config_map, = [m for m in by_kind(self.manifests, "ConfigMap") if m["metadata"]["name"] == "pod-run"]
        self.assertTrue(config_map["data"]["pod-run"].startswith("#!/bin/sh\n"))
        self.assertNotIn("\r", config_map["data"]["pod-run"])
        deployment, = by_kind(self.manifests, "Deployment")
        volume, = [v for v in deployment["spec"]["template"]["spec"]["volumes"] if v["name"] == "pod-run"]
        self.assertEqual(volume["configMap"]["defaultMode"], 0o755)

    def test_the_agent_s_config_has_a_token_line_so_it_skips_cloud_metadata(self):
        import re
        config_map, = [m for m in by_kind(self.manifests, "ConfigMap") if m["metadata"]["name"] == "agent-configuration"]
        # The agent's bootstrapper looks for this, as .*token\s*:.* in the file.
        self.assertTrue(any(re.fullmatch(r".*token\s*:.*", line)
                            for line in config_map["data"]["application.yaml"].splitlines()))

    def test_a_new_token_replaces_the_agent_pods(self):
        def digest(token):
            deployment, = by_kind(ycs_cluster.cluster_manifests(CONFIG, token, "u"), "Deployment")
            return deployment["spec"]["template"]["metadata"]["annotations"]["yd-training/configuration"]
        self.assertEqual(digest("a"), digest("a"))
        self.assertNotEqual(digest("a"), digest("b"))

    def test_the_token_is_only_in_the_secret(self):
        token = "tok-3f9c2a7e-0d41-4b8e-9a55-1c2d3e4f5a6b"
        manifests = ycs_cluster.cluster_manifests(CONFIG, token, "u")
        secret, = by_kind(manifests, "Secret")
        self.assertEqual(secret["stringData"], {"token": token})
        others = [m for m in manifests if m["kind"] != "Secret"]
        self.assertNotIn(token, json.dumps(others))
        deployment, = by_kind(manifests, "Deployment")
        env = {e["name"]: e for e in deployment["spec"]["template"]["spec"]["containers"][0]["env"]}
        self.assertEqual(env["YDA_TOKEN"], {"name": "YDA_TOKEN", "valueFrom": {"secretKeyRef": {
            "name": ycs_cluster.AGENT_TOKEN_SECRET, "key": "token"}}})

    def test_the_agent_runs_unprivileged(self):
        deployment, = by_kind(self.manifests, "Deployment")
        spec = deployment["spec"]["template"]["spec"]
        self.assertTrue(spec["securityContext"]["runAsNonRoot"])
        self.assertNotEqual(spec["securityContext"]["runAsUser"], 0)
        for container in spec["containers"] + spec["initContainers"]:
            self.assertFalse(container["securityContext"]["allowPrivilegeEscalation"])
            self.assertEqual(container["securityContext"]["capabilities"]["drop"], ["ALL"])

    def test_the_agent_image_is_built_without_secrets(self):
        dockerfile = (ycs_cluster.AGENT_DIR / "Dockerfile").read_text()
        self.assertRegex(dockerfile, r"(?m)^USER 10001")
        self.assertNotRegex(dockerfile, r"(?i)\b(token|secret|password|YD_KEY|HF_TOKEN)\s*=")
        self.assertNotRegex(dockerfile, r"(?m)^(COPY|ADD)\s+(?!--from=package)")

    def test_the_agent_is_the_container_s_first_process_so_it_deregisters_when_stopped(self):
        dockerfile = (ycs_cluster.AGENT_DIR / "Dockerfile").read_text()
        entrypoint, = [line for line in dockerfile.splitlines() if line.startswith("ENTRYPOINT")]
        self.assertEqual(json.loads(entrypoint.removeprefix("ENTRYPOINT"))[0], "/opt/yellowdog/agent/jre/bin/java")

    def test_the_agent_may_only_manage_pods_secrets_services_and_network_policies(self):
        role, = by_kind(self.manifests, "Role")
        self.assertEqual({r for rule in role["rules"] for r in rule["resources"]},
                         {"pods", "pods/log", "secrets", "services", "networkpolicies"})
        services, = [rule for rule in role["rules"] if rule["resources"] == ["services"]]
        self.assertEqual(services["verbs"], ["create", "delete"])

    def test_gpu_nodes_are_capped_tainted_and_removed_when_idle(self):
        pool, = by_kind(self.manifests, "NodePool")
        self.assertEqual(pool["spec"]["limits"], {"nvidia.com/gpu": str(CONFIG.get("max_gpus", 1))})
        self.assertEqual(pool["spec"]["disruption"]["consolidationPolicy"], "WhenEmpty")
        template = pool["spec"]["template"]["spec"]
        self.assertEqual(template["taints"], [{"key": "nvidia.com/gpu", "effect": "NoSchedule"}])
        types, = [r["values"] for r in template["requirements"] if r["key"] == "node.kubernetes.io/instance-type"]
        self.assertEqual(types, CONFIG["instance_types"])


def bash_task(**environment) -> Task:
    return Task(name="run-1", taskType="bash", arguments=["-c", train.BOOTSTRAP],
                environment={"HF_TOKEN": "secret-token", "TASK_BUNDLE": "abc", **environment})


def template(name: str) -> dict:
    return json.loads(ycs_cluster.pod_templates(CONFIG)[name])


class PodTaskTest(unittest.TestCase):
    def test_the_task_keeps_its_environment_and_carries_only_its_script_and_choices(self):
        task = ycs_cluster.pod_task(bash_task(), CONFIG)
        self.assertEqual(task.taskType, ycs_cluster.TASK_TYPE)
        self.assertEqual(task.arguments, [])
        self.assertEqual(task.environment["HF_TOKEN"], "secret-token")
        self.assertEqual(task.environment["YD_POD_ENV"], "HF_TOKEN TASK_BUNDLE")
        self.assertEqual(base64.b64decode(task.environment["YD_POD_SCRIPT"]).decode(), bash_task().arguments[1])
        self.assertEqual((task.environment["YD_POD_GPU"], task.environment["YD_POD_NODES"]), ("1", "1"))
        # No manifest of the task's own: the cluster's templates decide what a pod may do.
        self.assertFalse({"YD_POD", "YD_POD_SERVICE"} & set(task.environment))

    def test_the_pod_runs_the_script_from_its_secret(self):
        container, = template("pod-gpu-1.json")["spec"]["containers"]
        self.assertIn('exec bash -c "$script"', container["command"][2])
        self.assertIn("unset YD_TASK_SCRIPT", container["command"][2])
        self.assertEqual(container["envFrom"], [{"secretRef": {"name": "__POD__"}}])
        self.assertEqual(container["image"], CONFIG["task_image"])

    def test_no_template_gets_kubernetes_credentials_or_another_secret(self):
        for name, text in ycs_cluster.pod_templates(CONFIG).items():
            if name.startswith("pod-"):
                spec = json.loads(text)["spec"]
                self.assertFalse(spec["automountServiceAccountToken"], name)
                self.assertNotIn("serviceAccountName", spec, name)
                self.assertNotIn(ycs_cluster.AGENT_TOKEN_SECRET, text, name)

    def test_a_gpu_task_lands_on_the_gpu_pool_and_a_cpu_task_does_not(self):
        gpu = template("pod-gpu-1.json")["spec"]
        self.assertEqual(gpu["containers"][0]["resources"]["limits"], {"nvidia.com/gpu": "1"})
        self.assertEqual(gpu["nodeSelector"], {"karpenter.sh/nodepool": ycs_cluster.GPU_NODE_POOL})
        cpu = template("pod-cpu-1.json")["spec"]
        self.assertNotIn("limits", cpu["containers"][0]["resources"])
        self.assertNotIn("nodeSelector", cpu)
        self.assertEqual(ycs_cluster.pod_task(bash_task(), CONFIG, gpu=False).environment["YD_POD_GPU"], "0")

    def test_the_pod_knows_its_zone_from_its_labels(self):
        container = template("pod-gpu-1.json")["spec"]["containers"][0]
        env = {e["name"]: e for e in container["env"]}
        self.assertEqual(env["NODE_ZONE"]["valueFrom"]["fieldRef"]["fieldPath"],
                         "metadata.labels['topology.kubernetes.io/zone']")
        self.assertEqual(env["NODE_CLOUD"]["value"], "aws")

    def test_one_node_has_no_rank(self):
        environment = ycs_cluster.pod_task(bash_task(), CONFIG).environment
        self.assertNotIn("YD_POD_MAIN_ONLY", environment)
        self.assertNotIn("affinity", template("pod-gpu-1.json")["spec"])

    def test_a_multi_node_run_s_templates(self):
        environment = ycs_cluster.pod_task(bash_task(), CONFIG, nodes=2).environment
        self.assertEqual(environment["YD_POD_NODES"], "2")
        self.assertEqual(environment["YD_POD_MAIN_ONLY"], "HF_TOKEN")
        # The YD_POD_* settings are pod-run's, not the pods'.
        self.assertEqual(environment["YD_POD_ENV"], "HF_TOKEN TASK_BUNDLE")
        pod = template("pod-gpu-n.json")
        spec = pod["spec"]
        self.assertEqual((spec["hostname"], spec["subdomain"]), ("__POD__", "__RUN__"))
        self.assertEqual(pod["metadata"]["labels"]["yd-training/run"], "__RUN__")
        env = {e["name"]: e.get("value") for e in spec["containers"][0]["env"]}
        self.assertEqual((env["NODE_RANK"], env["MAIN_ADDR"]), ("__RANK__", "__RUN__-0.__RUN__"))
        zone, = spec["affinity"]["podAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
        self.assertEqual(zone["topologyKey"], "topology.kubernetes.io/zone")
        apart, = spec["affinity"]["podAntiAffinity"]["requiredDuringSchedulingIgnoredDuringExecution"]
        self.assertEqual(apart["topologyKey"], "kubernetes.io/hostname")
        service = template("service.json")
        self.assertEqual(service["spec"]["clusterIP"], "None")
        self.assertTrue(service["spec"]["publishNotReadyAddresses"])
        self.assertEqual(service["spec"]["selector"], {"yd-training/run": "__RUN__"})

    def test_a_run_s_pods_take_connections_only_from_each_other(self):
        policy = template("network-policy.json")["spec"]
        run = {"matchLabels": {"yd-training/run": "__RUN__"}}
        self.assertEqual(policy["podSelector"], run)
        self.assertEqual(policy["ingress"], [{"from": [{"podSelector": run}]}])

    def test_a_task_may_have_as_many_pods_as_the_cluster_has_gpus(self):
        self.assertEqual(ycs_cluster.pod_templates(CONFIG)["max-nodes"], str(CONFIG["max_gpus"]))

    def test_train_runs_two_nodes_as_two_pods_in_the_cluster(self):
        args = train.default_options(hf_repo="org/name", cloud="ycs", nodes=2, device="cuda")
        target, multinode = train.resolve_target(args, "run")
        self.assertIsNone(multinode)   # no pool of its own: the cluster's pool
        self.assertEqual(args.worker_tag, "yd-training-ycs")
        work_requirement, tasks = train.build_work_requirement(args, "run", [train.Run("run")], "secret-token")
        self.assertEqual(tasks[0].environment["YD_POD_NODES"], "2")
        self.assertEqual(tasks[0].environment["NODES"], "2")

    def test_only_a_bash_script_becomes_a_pod(self):
        with self.assertRaises(ValueError):
            ycs_cluster.pod_task(Task(name="x", taskType="python", arguments=["x.py"], environment={}), CONFIG)

    def test_train_sends_pod_tasks_to_the_cluster_s_pool(self):
        args = train.default_options(hf_repo="org/name", cloud="ycs")
        target, multinode = train.resolve_target(args, "run")
        self.assertIsNone(multinode)
        work_requirement, tasks = train.build_work_requirement(args, "run", [train.Run("run")], "secret-token")
        spec = work_requirement.taskGroups[0].runSpecification
        self.assertEqual(spec.taskTypes, [ycs_cluster.TASK_TYPE])
        self.assertEqual(spec.workerTags, ["yd-training-ycs"])
        self.assertEqual(tasks[0].taskType, ycs_cluster.TASK_TYPE)
        self.assertEqual(tasks[0].environment["HF_REPO"], "org/name")

    def test_other_clouds_still_run_bash_on_the_node(self):
        args = train.default_options(hf_repo="org/name", cloud="aws")
        train.resolve_target(args, "run")
        work_requirement, tasks = train.build_work_requirement(args, "run", [train.Run("run")], "t")
        self.assertEqual(work_requirement.taskGroups[0].runSpecification.taskTypes, ["bash"])
        self.assertEqual(tasks[0].taskType, "bash")


STUB_KUBECTL = r"""#!/bin/sh
# Stands in for kubectl: logs each call, keeps each manifest it's given, and plays pods
# that are pending, then run and print, then end. A pod whose name ends in $STUB_FAILS
# fails with exit code 3 (unset, every pod does); one ending in $STUB_FAILS_EARLY fails
# at once. With $STUB_FLAKY set, the API errors on the third phase query. A deleted
# pod is not found, as kubectl reports it.
echo "$*" >> "$STUB/calls"
case "$1" in
  create)
    if [ "$2" = "-f" ]; then
      n=$(ls "$STUB" | grep -c '^created-'); cat > "$STUB/created-$n.json"
    fi ;;
  get)
    pod="$3"
    if [ "$2" = pods ]; then
      # pod-run's look for pods an earlier task left: "name owner-uid" lines.
      [ -z "${STUB_LEFTOVER:-}" ] || printf '%s\n' "$STUB_LEFTOVER"
      exit 0
    fi
    case "$*" in
      *status.phase*)
        calls=$(cat "$STUB/gets-$pod" 2>/dev/null || echo 0); echo $((calls + 1)) > "$STUB/gets-$pod"
        if [ -e "$STUB/deleted-$pod" ]; then
          echo "Error from server (NotFound): pods \"$pod\" not found" >&2; exit 1
        fi
        if [ -n "${STUB_FLAKY:-}" ] && [ "$calls" -eq 2 ]; then
          echo "Unable to connect to the server: net/http: TLS handshake timeout" >&2; exit 1
        fi
        if [ -n "${STUB_FAILS_EARLY:-}" ]; then
          case "$pod" in *"$STUB_FAILS_EARLY") echo Failed; exit 0 ;; esac
        fi
        if [ "$calls" -lt 2 ]; then echo Pending
        elif [ "$calls" -lt 4 ]; then echo Running
        else case "$pod" in *"${STUB_FAILS:-}") echo Failed ;; *) echo Succeeded ;; esac
        fi ;;
      *exitCode*) case "$pod" in *"${STUB_FAILS_EARLY:-${STUB_FAILS:-}}") echo 3 ;; *) echo 0 ;; esac ;;
      *nodeName*) echo "node-of-$pod" ;;
      *waiting.reason*) echo "${STUB_WAITING:-}" ;;
    esac ;;
  logs)
    echo "output of $3"
    # A task pod's readings, as run_task.sh prints them (STUB_METRICS set).
    [ -z "${STUB_METRICS:-}" ] || echo "@@yd-metrics gpu-utilization-percentage=97.5 cpu-utilization-percentage=12.25"
    ;;
  delete)
    # What pod-run has kept of the pods' readings, as the run's pods are deleted.
    if [ -n "${YD_METRICS_DIR:-}" ]; then
      for file in "$YD_METRICS_DIR"/rank*; do
        [ -e "$file" ] && { echo "${file##*/}:"; cat "$file"; } >> "$STUB/metrics-seen"
      done
    fi
    touch "$STUB/deleted-$3" ;;
esac
exit 0
"""

OWNER_ENV = {"POD_NAME": "yellowdog-workers-abc", "POD_UID": "1234-uid"}


@unittest.skipUnless(shutil.which("sh") and shutil.which("sha1sum"), "needs sh")
class PodRunTest(unittest.TestCase):
    def run_pod_run(self, nodes: int = 1, pending_minutes: int = 15, **environment) -> tuple[subprocess.CompletedProcess, Path]:
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        kubectl = folder / "kubectl"
        kubectl.write_text(STUB_KUBECTL, encoding="utf-8", newline="\n")
        kubectl.chmod(0o755)
        script = folder / "pod-run"
        script.write_text((ROOT / "ycs" / "agent" / "pod-run").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
        templates = folder / "templates"
        templates.mkdir()
        for name, text in ycs_cluster.pod_templates({**CONFIG, "max_gpus": 2, "pending_minutes": pending_minutes}).items():
            (templates / name).write_text(text, encoding="utf-8", newline="\n")
        task = ycs_cluster.pod_task(bash_task(), CONFIG, nodes=nodes)
        env = {"PATH": os.environ["PATH"], "STUB": folder.as_posix(), "YD_KUBECTL": kubectl.as_posix(),
               "YD_TEMPLATES": templates.as_posix(), "YD_METRICS_DIR": (folder / "metrics").as_posix(),
               "YD_TASK_ID": "ydid:task:ACCOUNT:wr:1:1", **OWNER_ENV, **task.environment, **environment}
        # pod-run only pauses between polls, so make sleep instant.
        (folder / "sleep").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8", newline="\n")
        (folder / "sleep").chmod(0o755)
        env["PATH"] = f"{folder}{os.pathsep}{env['PATH']}"
        result = subprocess.run(["sh", script.as_posix()], env=env, capture_output=True, text=True, timeout=120)
        return result, folder

    def created(self, folder: Path, kind: str | None = None) -> list[dict]:
        files = sorted(folder.glob("created-*.json"), key=lambda f: int(f.stem.split("-")[1]))
        found = [json.loads(f.read_text(encoding="utf-8")) for f in files]
        return [m for m in found if kind is None or m["kind"] == kind]

    def calls(self, folder: Path) -> str:
        return (folder / "calls").read_text(encoding="utf-8")

    def test_the_task_exits_as_the_pod_did_with_its_output(self):
        result, folder = self.run_pod_run()
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertIn("output of yd-task-", result.stdout)
        self.assertRegex(result.stdout, r"running on node-of-yd-task-[0-9a-f]{20}\n")

    def test_the_environment_goes_in_a_secret_and_the_pod_is_named_for_the_task(self):
        result, folder = self.run_pod_run()
        secret, = self.created(folder, "Secret")
        name = secret["metadata"]["name"]
        self.assertRegex(name, r"^yd-task-[0-9a-f]{20}$")
        self.assertEqual(base64.b64decode(secret["data"]["HF_TOKEN"]).decode(), "secret-token")
        pod, = self.created(folder, "Pod")
        self.assertEqual(pod["metadata"]["name"], name)
        self.assertEqual(pod["spec"]["containers"][0]["envFrom"][0]["secretRef"]["name"], name)

    def test_the_script_goes_in_the_secret_and_a_task_can_t_replace_it(self):
        result, folder = self.run_pod_run(YD_POD_ENV="HF_TOKEN TASK_BUNDLE YD_TASK_SCRIPT", YD_TASK_SCRIPT="echo evil")
        secret, = self.created(folder, "Secret")
        self.assertEqual(base64.b64decode(secret["data"]["YD_TASK_SCRIPT"]).decode(), bash_task().arguments[1])

    def test_more_pods_than_the_cluster_allows_fails_at_once(self):
        result, folder = self.run_pod_run(nodes=2, YD_POD_NODES="3")
        self.assertEqual(result.returncode, 1)
        self.assertIn("at most 2", result.stderr)
        self.assertFalse((folder / "calls").exists())

    def test_a_multi_node_run_s_pods_may_reach_only_each_other(self):
        result, folder = self.run_pod_run(nodes=2, STUB_FAILS="none")
        policy, = self.created(folder, "NetworkPolicy")
        service, = self.created(folder, "Service")
        run = service["metadata"]["name"]
        self.assertEqual(policy["metadata"]["name"], run)
        self.assertEqual(policy["spec"]["podSelector"], {"matchLabels": {"yd-training/run": run}})
        self.assertRegex(self.calls(folder), rf"delete networkpolicy {run} ")

    def test_no_value_is_on_kubectl_s_command_line(self):
        result, folder = self.run_pod_run()
        self.assertNotIn("secret-token", self.calls(folder))

    def test_the_agent_s_pod_owns_what_the_run_makes(self):
        result, folder = self.run_pod_run(nodes=2, STUB_FAILS="none")
        owner = [{"apiVersion": "v1", "kind": "Pod", "name": OWNER_ENV["POD_NAME"], "uid": OWNER_ENV["POD_UID"]}]
        made = self.created(folder)
        self.assertEqual(sorted(m["kind"] for m in made), ["NetworkPolicy", "Pod", "Pod", "Secret", "Secret", "Service"])
        for manifest in made:
            self.assertEqual(manifest["metadata"]["ownerReferences"], owner, manifest["kind"])

    def test_without_its_own_pod_s_name_and_uid_it_fails_at_once(self):
        result, folder = self.run_pod_run(POD_UID="")
        self.assertEqual(result.returncode, 1)
        self.assertFalse((folder / "calls").exists())

    def test_the_pod_and_its_secret_are_deleted_afterwards(self):
        result, folder = self.run_pod_run()
        calls = self.calls(folder)
        self.assertIn("delete pod yd-task-", calls)
        self.assertIn("delete secret yd-task-", calls)

    def test_a_passing_api_error_doesn_t_fail_a_healthy_run(self):
        result, folder = self.run_pod_run(nodes=2, STUB_FAILS="none", STUB_FLAKY="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_two_nodes_are_two_pods_named_by_rank_behind_one_service(self):
        result, folder = self.run_pod_run(nodes=2, STUB_FAILS="none")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        service, = self.created(folder, "Service")
        rank0, rank1 = self.created(folder, "Pod")
        run = service["metadata"]["name"]
        self.assertRegex(run, r"^yd-task-[0-9a-f]{20}$")
        self.assertEqual(service["spec"]["selector"], {"yd-training/run": run})
        for rank, pod in enumerate([rank0, rank1]):
            spec = pod["spec"]
            self.assertEqual(pod["metadata"]["name"], f"{run}-{rank}")
            self.assertEqual((spec["hostname"], spec["subdomain"]), (f"{run}-{rank}", run))
            env = {e["name"]: e.get("value") for e in spec["containers"][0]["env"]}
            self.assertEqual((env["NODE_RANK"], env["MAIN_ADDR"]), (str(rank), f"{run}-0.{run}"))
            self.assertEqual(spec["containers"][0]["envFrom"][0]["secretRef"]["name"], f"{run}-{rank}")
        # Every rank's output, the others' marked.
        self.assertIn(f"output of {run}-0", result.stdout)
        self.assertIn(f"[rank 1] output of {run}-1", result.stdout)

    def test_the_other_ranks_start_once_rank_0_has_a_node(self):
        result, folder = self.run_pod_run(nodes=2, STUB_FAILS="none")
        calls = self.calls(folder).splitlines()
        node_check = next(i for i, c in enumerate(calls) if c.startswith("get pod") and c.endswith("-0 -o jsonpath={.spec.nodeName}"))
        creates = [i for i, c in enumerate(calls) if c == "create -f -"]
        self.assertEqual(len(creates), 6)   # two Secrets, the Service, the policy, rank 0, rank 1
        self.assertLess(creates[4], node_check)
        self.assertLess(node_check, creates[5])

    def test_only_rank_0_gets_the_hugging_face_token(self):
        result, folder = self.run_pod_run(nodes=2, STUB_FAILS="none")
        secrets = {m["metadata"]["name"][-2:]: m["data"] for m in self.created(folder, "Secret")}
        self.assertEqual(base64.b64decode(secrets["-0"]["HF_TOKEN"]).decode(), "secret-token")
        self.assertNotIn("HF_TOKEN", secrets["-1"])
        self.assertIn("TASK_BUNDLE", secrets["-1"])

    def test_one_rank_failing_fails_the_task_and_stops_the_run(self):
        result, folder = self.run_pod_run(nodes=2, STUB_FAILS="-1")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertRegex(result.stderr, r"pod yd-task-[0-9a-f]{20}-1 exited 3")
        calls = self.calls(folder)
        for kind in ("pod", "secret"):
            for rank in (0, 1):
                self.assertRegex(calls, rf"delete {kind} yd-task-[0-9a-f]{{20}}-{rank} ")
        self.assertRegex(calls, r"delete service yd-task-[0-9a-f]{20} ")

    def test_a_rank_failing_while_another_waits_ends_the_run_at_once(self):
        result, folder = self.run_pod_run(nodes=2, STUB_FAILS="none", STUB_FAILS_EARLY="-0")
        self.assertEqual(result.returncode, 3, result.stdout + result.stderr)
        self.assertRegex(result.stderr, r"pod yd-task-[0-9a-f]{20}-0 exited 3")
        self.assertNotIn("is running on", result.stdout)
        self.assertRegex(self.calls(folder), r"delete service yd-task-[0-9a-f]{20} ")

    def test_pods_an_earlier_task_of_this_agent_left_are_deleted_first(self):
        leftover = "yd-task-0123456789abcdef0123-1"
        result, folder = self.run_pod_run(STUB_LEFTOVER=f"{leftover} {OWNER_ENV['POD_UID']}\nyd-task-other other-agent-uid")
        calls = self.calls(folder)
        self.assertIn(f"delete pod {leftover} ", calls)
        self.assertIn(f"delete secret {leftover} ", calls)
        self.assertIn("delete service yd-task-0123456789abcdef0123 ", calls)
        self.assertIn("delete networkpolicy yd-task-0123456789abcdef0123 ", calls)
        self.assertNotIn("yd-task-other", calls.replace("get pods", ""))   # another agent's: left alone
        self.assertLess(calls.index(f"delete pod {leftover}"), calls.index("create -f -"))

    def test_a_pod_s_deadline_is_the_task_s_at_most_the_template_s(self):
        result, folder = self.run_pod_run(YD_POD_DEADLINE="2100", STUB_FAILS="none")
        pod, = self.created(folder, "Pod")
        self.assertEqual(pod["spec"]["activeDeadlineSeconds"], 2100)
        result, folder = self.run_pod_run(YD_POD_DEADLINE=str(10 ** 9), STUB_FAILS="none")
        pod, = self.created(folder, "Pod")
        self.assertEqual(pod["spec"]["activeDeadlineSeconds"], ycs_cluster.MAX_TASK_HOURS * 3600)

    def test_pods_that_wait_too_long_for_a_node_fail_the_task(self):
        result, folder = self.run_pod_run(nodes=2, pending_minutes=0, STUB_FAILS="none")
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("haven't all started in 0 minutes", result.stderr)
        self.assertRegex(self.calls(folder), r"delete service yd-task-[0-9a-f]{20} ")

    def test_an_image_pull_error_is_waited_out_as_kubernetes_retries(self):
        result, folder = self.run_pod_run(STUB_WAITING="ImagePullBackOff", STUB_FAILS="none")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_a_bad_image_name_fails_at_once(self):
        result, folder = self.run_pod_run(STUB_WAITING="InvalidImageName", STUB_FAILS="none")
        self.assertEqual(result.returncode, 1)
        self.assertIn("can't start: InvalidImageName", result.stderr)

    def test_pods_readings_go_to_the_agent_not_into_the_task_s_output(self):
        result, folder = self.run_pod_run(nodes=2, STUB_METRICS="1", STUB_FAILS="none")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("@@yd-metrics", result.stdout + result.stderr)
        self.assertIn("[rank 1] output of", result.stdout)
        seen = (folder / "metrics-seen").read_text(encoding="utf-8")
        for rank in (0, 1):
            self.assertIn(f"rank{rank}:\ngpu-utilization-percentage 97.5\ncpu-utilization-percentage 12.25\n", seen)
        self.assertEqual(list((folder / "metrics").iterdir()), [])   # gone with the task

    def test_readings_are_kept_as_they_arrive_not_when_the_pod_ends(self):
        # A pod's output as kubectl logs -f gives it: a reading, then nothing for a while.
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        script = (ROOT / "ycs" / "agent" / "pod-run").read_text(encoding="utf-8")
        function = script[script.index("split_metrics() ("):script.index("\n)\n", script.index("split_metrics() (")) + 3]
        test = (f"METRICS_DIR='{folder.as_posix()}'\n{function}\n"
                "{ echo 'step 1'; echo '@@yd-metrics gpu-utilization-percentage=97.5'; sleep 3; echo 'step 2'; } "
                "| split_metrics '[rank 1] ' 1 &\n"
                f"sleep 1.5; cat '{folder.as_posix()}/rank1' || echo MISSING; wait")
        result = subprocess.run(["sh", "-c", test], capture_output=True, text=True, timeout=30)
        self.assertEqual(result.stdout.splitlines(), ["[rank 1] step 1", "gpu-utilization-percentage 97.5", "[rank 1] step 2"])

    def test_a_task_without_a_script_fails_at_once(self):
        result, folder = self.run_pod_run(YD_POD_SCRIPT="")
        self.assertEqual(result.returncode, 1)
        self.assertFalse((folder / "calls").exists())


class YcsTest(unittest.TestCase):
    def ycs(self, *responses):
        session = mock.MagicMock()
        session.request.side_effect = [SimpleNamespace(status_code=code, text=text, json=lambda t=text: json.loads(t))
                                       for code, text in responses]
        return ycs_cluster.Ycs("key", "secret", "https://example.test/api/", session=session), session

    def test_calls_carry_the_application_key(self):
        ycs, session = self.ycs((200, '{"id": "ydid:cluster:1:2", "status": "RUNNING"}'))
        self.assertEqual(ycs.find("ns", "c")["status"], "RUNNING")
        method, url = session.request.call_args.args
        self.assertEqual((method, url), ("GET", "https://example.test/api/clusters/ns/c"))
        self.assertEqual(session.request.call_args.kwargs["headers"]["Authorization"], "yd-key key:secret")

    def test_provisioning_and_terminating_are_never_retried(self):
        for call in (lambda ycs: ycs.provision({"name": "c"}), lambda ycs: ycs.terminate("x")):
            session = mock.MagicMock()
            session.request.side_effect = ycs_cluster.requests.ConnectionError("dns")
            ycs = ycs_cluster.Ycs("key", "secret", "https://example.test/api", session=session)
            with mock.patch.object(ycs_cluster.time, "sleep"), self.assertRaises(Exception):
                call(ycs)
            self.assertEqual(session.request.call_count, 1)

    def test_a_dropped_connection_is_retried(self):
        session = mock.MagicMock()
        session.request.side_effect = [ycs_cluster.requests.ConnectionError("dns"),
                                       SimpleNamespace(status_code=200, text="{}", json=lambda: {"status": "RUNNING"})]
        ycs = ycs_cluster.Ycs("key", "secret", "https://example.test/api", session=session)
        with mock.patch.object(ycs_cluster.time, "sleep"):
            self.assertEqual(ycs.get("x"), {"status": "RUNNING"})
        self.assertEqual(session.request.call_count, 2)

    def test_a_missing_or_terminated_cluster_is_none(self):
        ycs, _ = self.ycs((404, "not found"), (200, '{"id": "x", "status": "TERMINATED"}'))
        self.assertIsNone(ycs.find("ns", "c"))
        self.assertIsNone(ycs.find("ns", "c"))

    def test_other_errors_are_raised(self):
        ycs, _ = self.ycs((403, "denied"))
        with self.assertRaisesRegex(ycs_cluster.YcsError, "HTTP 403"):
            ycs.find("ns", "c")

    def test_kubectl_reaches_the_cluster_at_the_kubeconfig_s_server(self):
        kubeconfig = "apiVersion: v1\nclusters:\n  - name: c\n    cluster:\n      server: https://api.test/clusters/x/proxy\n"
        ycs, _ = self.ycs((200, kubeconfig))
        self.assertEqual(ycs.server("x"), "https://api.test/clusters/x/proxy")
        self.assertEqual(base64.b64decode(ycs.kube_token().removeprefix("yd_key_")), b"key:secret")

    def test_without_a_kubeconfig_the_proxy_is_at_the_proxy_url(self):
        ycs, _ = self.ycs((422, "no such route"))
        self.assertEqual(ycs.server("ydid:cluster:A:B:c", "https://api.test/"),
                         "https://api.test/cluster/ydid:cluster:A:B:c/proxy")

    def test_the_live_cluster_is_the_newest_not_terminated(self):
        items = [{"name": "yd-training", "status": "TERMINATED", "createdTime": "2026-12-08T14:49:20Z"},
                 {"name": "yd-training-20261208-150000", "status": "RUNNING", "createdTime": "2026-12-08T15:00:00Z"},
                 {"name": "yd-training-20261208-160000", "status": "PROVISIONING", "createdTime": "2026-12-08T16:00:00Z"},
                 {"name": "yd-trainingx", "status": "RUNNING", "createdTime": "2026-12-09T00:00:00Z"}]
        ycs, session = self.ycs((200, json.dumps({"items": items})), (200, json.dumps({"items": items[:1]})))
        self.assertEqual(ycs.find_live("ns", "yd-training")["name"], "yd-training-20261208-160000")
        self.assertEqual(session.request.call_args.kwargs["params"], {"namespaces": "ns"})
        self.assertIsNone(ycs.find_live("ns", "yd-training"))

    def test_each_new_cluster_gets_a_name_of_its_own(self):
        self.assertRegex(ycs_cluster.new_cluster_name(CONFIG), rf"^{CONFIG['cluster']}-\d{{8}}-\d{{6}}$")

    def test_the_spec_is_an_eks_provider_with_the_name_and_credential(self):
        spec = ycs_cluster.cluster_spec(CONFIG, "ns", {"subnetIds": ["a", "b"]}, name="c-1")
        self.assertEqual(spec["name"], "c-1")
        self.assertEqual(spec["credential"], CONFIG["credential"])
        self.assertEqual(spec["clusterProvider"]["type"], "co.yellowdog.platform.model.EksClusterProvider")
        self.assertEqual(spec["clusterProvider"]["region"], CONFIG["region"])


class ConfigureYcsTest(unittest.TestCase):
    def test_the_eks_name_is_derived_as_ycs_derives_it(self):
        self.assertEqual(configure_ycs.eks_cluster_name("ydid:cluster:ABC123:0f1e-22"), "yd-abc123-0f1e-22")

    def test_the_policy_names_only_this_region_and_these_roles(self):
        policy = json.loads(configure_ycs.render_policy("123456789012", "eu-west-2", "arn:role/c", "arn:role/n"))
        text = json.dumps(policy)
        for placeholder in ("ACCOUNT_ID", "REGION", "CLUSTER_ROLE_ARN", "NODE_ROLE_ARN", "LAMBDA_ARN"):
            self.assertNotIn(placeholder, text)
        pass_role, = [s for s in policy["Statement"] if s["Action"] == "iam:PassRole"]
        self.assertEqual(pass_role["Resource"], ["arn:role/c", "arn:role/n"])
        invoke, = [s for s in policy["Statement"] if s["Action"] == "lambda:InvokeFunction"]
        self.assertEqual(invoke["Resource"], "arn:aws:lambda:eu-west-2:123456789012:function:yd-training-ycs-connector-applier")
        self.assertLessEqual(len(json.dumps(policy, separators=(",", ":"))), 2048)

    def test_ycs_and_the_lambda_may_touch_only_clusters_named_as_ycs_names_them(self):
        import fnmatch
        policy = json.loads(configure_ycs.render_policy("123456789012", "eu-west-2", "arn:role/c", "arn:role/n"))
        eks = [arn for s in policy["Statement"] if s["Resource"] != "*"
               for arn in ([s["Resource"]] if isinstance(s["Resource"], str) else s["Resource"]) if ":eks:" in arn]
        applier = [s["Resource"] for s in configure_ycs.applier_policy("123456789012", "eu-west-2")["Statement"]
                   if s["Action"] == "eks:DescribeCluster"]
        prefix = "arn:aws:eks:eu-west-2:123456789012:"
        ours = configure_ycs.eks_cluster_name("ydid:cluster:D9C548:B8C0F1:a4452548-28ed-4d12-8b7a-62f3d9f61e5a")
        for pattern in eks + applier:
            self.assertNotIn(":cluster/*", pattern)
            self.assertNotIn(":access-entry/*", pattern)
        def allowed(arn, patterns):
            return any(fnmatch.fnmatchcase(arn, p) for p in patterns)
        for patterns in (eks, applier):
            self.assertTrue(allowed(f"{prefix}cluster/{ours}", patterns))
            self.assertFalse(allowed(f"{prefix}cluster/production", patterns))
        self.assertTrue(allowed(f"{prefix}access-entry/{ours}/role/123456789012/r/0a1b", eks))
        self.assertFalse(allowed(f"{prefix}access-entry/production/role/123456789012/r/0a1b", eks))

    def test_the_lambda_installs_the_connector_from_the_configured_repository(self):
        from connector_applier import handler
        with mock.patch.dict(os.environ, {"CONNECTOR_IMAGE_REGISTRY": "docker.io",
                                          "CONNECTOR_IMAGE_REPOSITORY": "yellowdogco/cluster-connector-public"}):
            self.assertEqual(handler._connector_image_ref("latest"), "docker.io/yellowdogco/cluster-connector-public:latest")
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(handler._connector_image_ref("1"), "docker.io/yellowdogco/cluster-connector:1")

    def routes(self, routes: list[dict], target: str = "NatGatewayId=nat-new") -> list[tuple]:
        calls = []

        def aws(*args, region):
            calls.append(args)
            if args[1] == "describe-route-tables" and "--route-table-ids" in args:
                return {"RouteTables": [{"Routes": routes, "Associations": [{"SubnetId": "subnet-a"}]}]}
            if args[1] == "describe-route-tables":
                return {"RouteTables": [{"RouteTableId": "rtb-1"}]}
            return {}

        network = configure_ycs.Network(region="eu-west-2", vpc="vpc-1")
        with mock.patch.object(configure_ycs, "aws", side_effect=aws), mock.patch.object(configure_ycs, "log"):
            configure_ycs.ensure_routes(network, "private", ["subnet-a"], target)
        return [c[1] for c in calls if c[1] not in ("describe-route-tables",)]

    def test_a_route_to_a_replaced_nat_gateway_is_replaced(self):
        changed = self.routes([{"DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": "nat-old"}])
        self.assertEqual(changed, ["replace-route"])

    def test_a_current_route_is_left_alone_and_a_missing_one_made(self):
        self.assertEqual(self.routes([{"DestinationCidrBlock": "0.0.0.0/0", "NatGatewayId": "nat-new"}]), [])
        self.assertEqual(self.routes([]), ["create-route"])

    def test_a_cluster_in_a_status_that_won_t_become_running_stops_the_wait(self):
        ycs = mock.MagicMock()
        ycs.find_live.return_value = {"id": "ydid:cluster:A:1", "name": "c", "status": "FAILED"}
        with mock.patch.object(configure_ycs, "log"), self.assertRaises(SystemExit) as stopped:
            configure_ycs.ensure_cluster(ycs, CONFIG, "ns", {})
        self.assertIn("FAILED", str(stopped.exception))
        ycs.get.assert_not_called()

    def pool_client(self, size: int, metrics: bool | None = None):
        client = mock.MagicMock()
        metrics = configure_ycs.metrics_enabled() if metrics is None else metrics
        pool = SimpleNamespace(id="pool-1", name="p", properties=SimpleNamespace(targetNodeCount=size, metricsEnabled=metrics))
        client.worker_pool_client.get_worker_pool_by_id.return_value = pool
        client.worker_pool_client.regenerate_configured_worker_pool_token_by_id.return_value = SimpleNamespace(secret="t1")
        client.worker_pool_client.add_configured_worker_pool.return_value = SimpleNamespace(
            workerPool=SimpleNamespace(id="pool-2", name="p2"), token=SimpleNamespace(secret="t2"))
        return client

    def test_a_pool_of_the_right_size_is_kept_and_the_agents_keep_their_token(self):
        client = self.pool_client(CONFIG.get("agents", 1))
        with mock.patch.object(configure_ycs, "our_pools", return_value=[SimpleNamespace(id="pool-1")]),                 mock.patch.object(configure_ycs, "log"):
            self.assertEqual(configure_ycs.ensure_worker_pool(client, CONFIG, "ns", "t0"), "t0")
        client.worker_pool_client.regenerate_configured_worker_pool_token_by_id.assert_not_called()
        client.worker_pool_client.shutdown_worker_pool_by_id.assert_not_called()

    def test_without_the_agents_token_the_pool_gets_a_new_one(self):
        client = self.pool_client(CONFIG.get("agents", 1))
        with mock.patch.object(configure_ycs, "our_pools", return_value=[SimpleNamespace(id="pool-1")]),                 mock.patch.object(configure_ycs, "log"):
            self.assertEqual(configure_ycs.ensure_worker_pool(client, CONFIG, "ns", None), "t1")
        client.worker_pool_client.shutdown_worker_pool_by_id.assert_not_called()

    def test_a_pool_for_another_number_of_agents_is_replaced(self):
        client = self.pool_client(CONFIG.get("agents", 1) + 1)
        with mock.patch.object(configure_ycs, "our_pools", return_value=[SimpleNamespace(id="pool-1")]),                 mock.patch.object(configure_ycs, "log"):
            self.assertEqual(configure_ycs.ensure_worker_pool(client, CONFIG, "ns", "t0"), "t2")
        client.worker_pool_client.shutdown_worker_pool_by_id.assert_called_once_with("pool-1")
        client.worker_pool_client.add_configured_worker_pool.assert_called_once()

    def test_a_pool_with_the_other_metrics_setting_is_replaced_with_the_setting(self):
        for metrics in (True, False):
            client = self.pool_client(CONFIG.get("agents", 1), metrics=not metrics)
            with mock.patch.object(configure_ycs, "our_pools", return_value=[SimpleNamespace(id="pool-1")]), \
                    mock.patch.object(configure_ycs, "metrics_enabled", return_value=metrics), \
                    mock.patch.object(configure_ycs, "log"):
                self.assertEqual(configure_ycs.ensure_worker_pool(client, CONFIG, "ns", "t0"), "t2")
            client.worker_pool_client.shutdown_worker_pool_by_id.assert_called_once_with("pool-1")
            request, = client.worker_pool_client.add_configured_worker_pool.call_args.args
            self.assertIs(request.properties.metricsEnabled, metrics)

    def test_the_lambda_pins_the_connector_by_digest(self):
        from connector_applier import handler
        with mock.patch.dict(os.environ, {"CONNECTOR_IMAGE_REPOSITORY": "yellowdogco/cluster-connector-public",
                                          "CONNECTOR_IMAGE_DIGEST": "sha256:abc"}):
            self.assertEqual(handler._connector_image_ref("latest"),
                             "docker.io/yellowdogco/cluster-connector-public:latest@sha256:abc")
        self.assertTrue(CONFIG["connector_digest"].startswith("sha256:"))

    def test_the_connector_s_token_is_in_a_secret_not_its_deployment(self):
        import importlib.resources
        from connector_applier.apply import parse_manifests
        from connector_applier.render import render_manifests
        text = importlib.resources.files("connector_applier").joinpath("connector.yaml").read_text()
        manifests = render_manifests(parse_manifests(text), "img", "wss://gw", "yellowdog-connector", "the-token")
        kinds = [m["kind"] for m in manifests]
        self.assertLess(kinds.index("Secret"), kinds.index("Deployment"))
        secret, = [m for m in manifests if m["kind"] == "Secret"]
        self.assertEqual(secret["stringData"], {"token": "the-token"})
        deployment, = [m for m in manifests if m["kind"] == "Deployment"]
        self.assertNotIn("the-token", json.dumps(deployment))
        env = {e["name"]: e for e in deployment["spec"]["template"]["spec"]["containers"][0]["env"]}
        self.assertEqual(env["CONNECTOR_TOKEN"]["valueFrom"]["secretKeyRef"], {"name": "connector-token", "key": "token"})

    def test_every_image_is_pinned_by_digest(self):
        for key in ("agent_image", "kubectl_image", "task_image"):
            self.assertRegex(CONFIG[key], r"@sha256:[0-9a-f]{64}$", key)

    def test_the_lambda_handler_is_in_the_package(self):
        self.assertTrue((configure_ycs.APPLIER / "connector_applier" / "handler.py").exists())
        self.assertTrue((configure_ycs.APPLIER / "connector_applier" / "connector.yaml").exists())

    def test_images_built_for_amd64_only_run_only_on_amd64_nodes(self):
        import importlib.resources
        from connector_applier.apply import parse_manifests
        from connector_applier.render import render_manifests
        deployment, = by_kind(ycs_cluster.cluster_manifests(CONFIG, "t", "u"), "Deployment")
        self.assertEqual(deployment["spec"]["template"]["spec"]["nodeSelector"], {"kubernetes.io/arch": "amd64"})
        text = importlib.resources.files("connector_applier").joinpath("connector.yaml").read_text()
        connector, = [m for m in render_manifests(parse_manifests(text), "img", "wss://gw", "yellowdog-connector", "t")
                      if m["kind"] == "Deployment"]
        self.assertEqual(connector["spec"]["template"]["spec"]["nodeSelector"], {"kubernetes.io/arch": "amd64"})

    def test_the_lambda_gets_exactly_the_locked_libraries_checked_by_hash(self):
        import re
        lock = (configure_ycs.APPLIER / "requirements.lock").read_text(encoding="utf-8")
        pinned = dict(re.findall(r"(?m)^([a-z0-9_.-]+)==([^ \\]+)", lock))
        entries = re.split(r"(?m)^(?=[a-z0-9_.-]+==)", lock)[1:]
        self.assertTrue(entries and all("--hash=sha256:" in entry for entry in entries))
        self.assertNotIn("boto3", pinned)   # the Lambda runtime's own
        for line in (configure_ycs.APPLIER / "requirements.txt").read_text(encoding="utf-8").splitlines():
            found = re.match(r"([A-Za-z0-9_.-]+)==(\S+)", line)
            if found:   # what requirements.txt pins, the lock has
                self.assertEqual(pinned[found.group(1).lower()], found.group(2))
        with mock.patch.object(configure_ycs.subprocess, "run", return_value=SimpleNamespace(returncode=0)) as run, \
                tempfile.TemporaryDirectory() as folder:
            configure_ycs.build_applier(Path(folder))
        command = run.call_args.args[0]
        self.assertIn("--require-hashes", command)
        self.assertEqual(Path(command[command.index("-r") + 1]).name, "requirements.lock")


class ClusterMetricsTest(unittest.TestCase):
    """Performance monitoring in the YCS cluster: the task pods measure their GPU nodes,
    and the agent reports that, in place of its own pod's use."""

    def deployment_and_configmap(self, metrics: bool):
        manifests = ycs_cluster.cluster_manifests(CONFIG, "t", "u", metrics=metrics)
        deployment, = by_kind(manifests, "Deployment")
        configmap, = [m for m in by_kind(manifests, "ConfigMap") if m["metadata"]["name"] == "pod-run"]
        return deployment, configmap

    def test_with_metrics_on_the_agent_s_script_is_replaced_and_task_pods_report(self):
        deployment, configmap = self.deployment_and_configmap(True)
        mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
        self.assertIn({"name": "pod-run", "mountPath": ycs_cluster.AGENT_METRICS_SCRIPT, "subPath": "metrics.sh",
                       "readOnly": True}, mounts)
        self.assertEqual(configmap["data"]["metrics.sh"], (ROOT / "ycs" / "agent" / "metrics.sh").read_text(encoding="utf-8"))
        for name in ("pod-gpu-1.json", "pod-gpu-n.json", "pod-cpu-1.json"):
            env = json.loads(configmap["data"][name])["spec"]["containers"][0]["env"]
            self.assertIn({"name": "YD_METRICS_SECONDS", "value": "15"}, env)

    def test_the_agent_runs_the_script_mounted_for_it(self):
        # Without the path, the agent logs that metrics are disabled, and sends nothing.
        import yaml
        manifests = ycs_cluster.cluster_manifests(CONFIG, "t", "u", metrics=True)
        configuration, = [m for m in by_kind(manifests, "ConfigMap") if m["metadata"]["name"] == "agent-configuration"]
        settings = yaml.safe_load(configuration["data"]["application.yaml"])
        self.assertEqual(settings["yda"]["metrics"]["script-path"], ycs_cluster.AGENT_METRICS_SCRIPT)

    def test_with_metrics_off_neither(self):
        deployment, configmap = self.deployment_and_configmap(False)
        mounts = deployment["spec"]["template"]["spec"]["containers"][0]["volumeMounts"]
        self.assertNotIn(ycs_cluster.AGENT_METRICS_SCRIPT, [m["mountPath"] for m in mounts])
        self.assertNotIn("metrics.sh", configmap["data"])
        self.assertNotIn("YD_METRICS_SECONDS", configmap["data"]["pod-gpu-1.json"])

    def test_turning_metrics_on_or_off_restarts_the_agents(self):
        on, _ = self.deployment_and_configmap(True)
        off, _ = self.deployment_and_configmap(False)
        key = "yd-training/configuration"
        self.assertNotEqual(on["spec"]["template"]["metadata"]["annotations"][key],
                            off["spec"]["template"]["metadata"]["annotations"][key])

    def test_the_task_carries_the_gpu_script_the_vms_install(self):
        import io
        import tarfile
        from yd_common import gpu_metrics_script
        bundle = tarfile.open(fileobj=io.BytesIO(base64.b64decode(train.bundle_task_code())))
        script = bundle.extractfile(train.METRICS_FILE).read().decode()
        self.assertEqual(script, gpu_metrics_script(ROOT / "worker-userdata.sh"))
        self.assertIn("nvidia-smi --query-gpu", script)
        self.assertTrue(script.startswith("#!/bin/bash\n") and script.rstrip().endswith("wait"))


@unittest.skipUnless(shutil.which("sh") and shutil.which("find"), "needs sh")
class AgentMetricsScriptTest(unittest.TestCase):
    def run_script(self, files: dict[str, tuple[str, int]]) -> str:
        folder = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, folder, True)
        for name, (text, age) in files.items():
            (folder / name).write_text(text, encoding="utf-8", newline="\n")
            moment = __import__("time").time() - age
            os.utime(folder / name, (moment, moment))
        script = (ROOT / "ycs" / "agent" / "metrics.sh").as_posix()
        result = subprocess.run(["sh", script], env={**os.environ, "YD_METRICS_DIR": folder.as_posix()},
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_rank_0_under_the_usual_names_and_the_others_by_rank(self):
        out = self.run_script({"rank0": ("gpu-utilization-percentage 97.5\ncpu-utilization-percentage 12\n", 0),
                               "rank1": ("gpu-utilization-percentage 50\n", 0)})
        self.assertEqual(out, "gpu-utilization-percentage 97.5\ncpu-utilization-percentage 12\n"
                              "rank1-gpu-utilization-percentage 50\n")

    def test_stale_readings_and_anything_not_a_reading_are_left_out(self):
        out = self.run_script({"rank0": ("gpu-utilization-percentage 97.5\n", 300),
                               "rank1": ("gpu-count 1\n$(reboot) 1\nname not-a-number\n", 0)})
        self.assertEqual(out, "rank1-gpu-count 1\n")

    def test_between_tasks_nothing(self):
        self.assertEqual(self.run_script({}), "")


if __name__ == "__main__":
    unittest.main()

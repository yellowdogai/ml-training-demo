"""multinode.py, the cloud entries, and both setup scripts' templates: real SDK models, no cloud calls.

  python -m unittest discover tests
"""

import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import configure  # noqa: E402
import configure_gcp  # noqa: E402
import multinode  # noqa: E402
import yd_common  # noqa: E402
from yellowdog_client.common.json import Json  # noqa: E402

SETTINGS = {"nodes": 2, "idle_pool_minutes": 15, "node_boot_minutes": 20}
TARGET = {"name": "somecloud", "worker_tag": "yd-training-somecloud", "multinode_template": "yd-training-multinode-somecloud"}
RUN_ID = "yd-training-20261203-120000"

GCP = {
    "project": "demo-project",
    "region": "us-central1",
    "zones": ["us-central1-a", "us-central1-b"],
    "machine_type": "g2-standard-8",
    "image": "projects/deeplearning-platform-release/global/images/family/common-cu129-ubuntu-2404-nvidia-580",
    "provisioner": "yd-training-provisioner",
    "node_account": "yd-training-node",
    "credential": "kr/gcp",
    "multinode": SETTINGS,
    "target": {"worker_tag": "yd-training-gcp", "multinode_template": "yd-training-multinode-gcp"},
}


def pool_json(keys=None):
    keys = keys or multinode.RunKeys("PRIVATE", "ssh-ed25519 CLIENT", "HOSTPRIVATE", "ssh-ed25519 HOST")
    usage, properties = multinode.build_pool_request(SETTINGS, TARGET, "ns", RUN_ID, "ydid:crt:1", keys)
    # As the SDK sends it.
    return Json.dump({"requirementTemplateUsage": usage, "provisionedProperties": properties})


class CloudEntriesTest(unittest.TestCase):
    """yd-training.toml's [clouds.*]: all the client knows about any cloud."""

    def test_each_cloud_names_only_a_worker_tag_and_a_template(self):
        clouds = yd_common.clouds()
        self.assertEqual(sorted(clouds), ["aws", "gcp", "ycs"])
        for name in ("aws", "gcp"):
            self.assertEqual(sorted(clouds[name]), ["multinode_template", "worker_tag"], name)
        # A cluster: its agents run each task as a pod, and there are no VMs to place together.
        self.assertEqual(clouds["ycs"], {"worker_tag": "yd-training-ycs", "runner": "kubernetes"})

    def test_tags_dont_overlap_so_a_task_reaches_only_its_cloud(self):
        tags = [entry["worker_tag"] for entry in yd_common.clouds().values()]
        for tag in tags:
            self.assertFalse([t for t in tags if t != tag and t.startswith(f"{tag}-")], tag)

    def test_an_unknown_cloud_lists_the_known_ones(self):
        with self.assertRaisesRegex(SystemExit, "there is: aws, gcp, ycs"):
            yd_common.cloud("azure")

    def test_the_setup_scripts_name_things_as_the_entries_say(self):
        self.assertEqual(configure.load_config()["target"]["worker_tag"], yd_common.cloud("aws")["worker_tag"])
        self.assertEqual(configure.multinode_template_name(configure.load_config()),
                         yd_common.cloud("aws")["multinode_template"])
        self.assertEqual(configure_gcp.multinode_template_name(configure_gcp.load_config()),
                         yd_common.cloud("gcp")["multinode_template"])


class PoolTest(unittest.TestCase):
    def test_nothing_in_the_request_depends_on_the_cloud(self):
        body = pool_json()
        self.assertEqual(body["requirementTemplateUsage"]["templateId"], "ydid:crt:1")
        self.assertNotIn("imagesId", body["requirementTemplateUsage"], "the template names the image")
        self.assertNotIn("somecloud", json.dumps(body).replace(TARGET["worker_tag"], ""))

    def test_all_nodes_at_once_and_one_worker_on_main_only(self):
        body = pool_json()
        self.assertEqual(body["requirementTemplateUsage"]["targetInstanceCount"], 2)
        properties = body["provisionedProperties"]
        self.assertEqual(properties["createNodeWorkers"], {"targetType": "PER_NODE", "targetCount": 0})
        self.assertEqual(properties["nodeConfiguration"]["nodeTypes"],
                         [{"name": "main", "count": 1}, {"name": "secondary", "count": 1}])
        link, worker = properties["nodeConfiguration"]["nodeEvents"]["STARTUP_NODES_ADDED"]
        self.assertEqual(worker["actions"], [{"action": "CREATE_WORKERS", "totalWorkers": 1, "nodeTypes": ["main"]}])

    def test_secondary_gets_no_private_client_key_and_main_trusts_only_this_host_key(self):
        link = pool_json()["provisionedProperties"]["nodeConfiguration"]["nodeEvents"]["STARTUP_NODES_ADDED"][0]
        written = {(a["nodeTypes"][0], a["path"]): a.get("content") for a in link["actions"] if a["action"] == "WRITE_FILE"}
        self.assertEqual(written[("main", "mn-id")], "PRIVATE")
        self.assertNotIn("PRIVATE", [v for (t, _), v in written.items() if t == "secondary"])
        self.assertEqual(written[("main", "mn-known-hosts")],
                         "[{{nodesByType.secondary.0.details.privateIpAddress}}]:2222 ssh-ed25519 HOST\n")
        self.assertIn("MAIN_IP={{nodesByType.main.0.details.privateIpAddress}}\n", written[("main", "mn-peers")])

    def test_secondary_is_not_shut_down_as_idle_while_main_trains(self):
        properties = pool_json()["provisionedProperties"]
        self.assertEqual(properties["idleNodeShutdown"], {"enabled": False})
        self.assertTrue(properties["idlePoolShutdown"]["enabled"])

    def test_the_task_can_only_reach_this_runs_pool_and_teardown_finds_it(self):
        tag = pool_json()["provisionedProperties"]["workerTag"]
        self.assertEqual(tag, "yd-training-somecloud-20261203-120000")
        self.assertTrue(tag.startswith(TARGET["worker_tag"] + "-"))

    def test_user_data_unlocks_yd_agent_for_key_logins_only(self):
        user_data = pool_json()["requirementTemplateUsage"]["userData"]
        self.assertTrue(user_data.startswith("#!/bin/bash\n"))
        self.assertIn("usermod -s /bin/bash -p '*' yd-agent", user_data)
        self.assertNotIn("\r", user_data)

    def test_every_node_reports_metrics_with_the_gpu_script(self):
        body = pool_json()
        self.assertTrue(body["provisionedProperties"]["metricsEnabled"])
        self.assertIn("gpu-utilization-percentage", body["requirementTemplateUsage"]["userData"])

    def test_with_metrics_off_the_pool_has_none_and_no_gpu_script(self):
        keys = multinode.RunKeys("PRIVATE", "ssh-ed25519 CLIENT", "HOSTPRIVATE", "ssh-ed25519 HOST")
        usage, properties = multinode.build_pool_request(SETTINGS, TARGET, "ns", RUN_ID, "ydid:crt:1", keys,
                                                         metrics=False)
        self.assertFalse(properties.metricsEnabled)
        self.assertNotIn("gpu-utilization-percentage", usage.userData)
        self.assertIn("node ready", usage.userData)
        self.assertIn("usermod -s /bin/bash", usage.userData, "the multi-node part stays")

    def test_provision_looks_up_the_cloud_s_template_by_name(self):
        client = mock.MagicMock()
        client.compute_client.get_compute_requirement_template_by_name.return_value = mock.Mock(
            id="ydid:crt:9", description="2 x something, close together")
        client.worker_pool_client.provision_worker_pool.return_value = mock.Mock(id="ydid:wrkrpool:1")
        pool_id, what = multinode.provision(client, SETTINGS, TARGET, "ns", RUN_ID)
        client.compute_client.get_compute_requirement_template_by_name.assert_called_once_with(
            "ns", "yd-training-multinode-somecloud")
        self.assertEqual((pool_id, what), ("ydid:wrkrpool:1", "2 x something, close together"))

    def test_a_missing_template_says_to_run_the_setup_script(self):
        client = mock.MagicMock()
        client.compute_client.get_compute_requirement_template_by_name.side_effect = RuntimeError("404")
        with self.assertRaisesRegex(SystemExit, "setup script"):
            multinode.provision(client, SETTINGS, TARGET, "ns", RUN_ID)

    def test_secondary_sshd_takes_keys_only(self):
        self.assertIn("PasswordAuthentication no", multinode.SECONDARY_SSHD)
        self.assertIn("Port 2222", multinode.SECONDARY_SSHD)
        self.assertIn("/usr/sbin/sshd -t", multinode.SECONDARY_SSHD)

    def test_keys_are_openssh_ed25519_and_fresh_each_run(self):
        first, second = multinode.RunKeys.generate(), multinode.RunKeys.generate()
        self.assertTrue(first.client_private.startswith("-----BEGIN OPENSSH PRIVATE KEY-----"))
        self.assertTrue(first.host_public.startswith("ssh-ed25519 "))
        self.assertNotEqual(first.client_public, second.client_public)
        self.assertNotEqual(first.client_public, first.host_public)

    def test_only_two_nodes(self):
        with self.assertRaisesRegex(ValueError, "exactly 2"):
            multinode.node_configuration(multinode.RunKeys.generate(), 3)

    def test_settings_come_from_the_shared_section(self):
        self.assertEqual(multinode.settings()["nodes"], 2)


class AwsSetupTest(unittest.TestCase):
    def config(self):
        return configure.load_config()

    def regions(self):
        region = configure.Region("eu-west-2", ami="ami-1", ami_name="dlami 20261120", vpc="vpc-1",
                                  security_group="sg-plain", multinode_security_group="sg-multi")
        region.subnets = [configure.Subnet("subnet-a", "eu-west-2a", True), configure.Subnet("subnet-b", "eu-west-2b", False)]
        return [region]

    def test_the_config_is_the_aws_section_with_the_shared_ones(self):
        config = self.config()
        self.assertEqual(config["credential"], "yd-training/yd-training-aws")
        self.assertEqual(config["multinode"]["nodes"], 2)
        self.assertEqual(config["pool"]["max_nodes"], 1)

    def test_multinode_sources_launch_both_nodes_at_once_in_a_cluster_placement_group(self):
        *sources, template = configure.build_multinode_resources(self.regions(), self.config(), "ns")
        first = sources[0]["source"]
        self.assertTrue(first["createClusterPlacementGroup"])
        self.assertEqual((first["limit"], first["specifyMinimum"]), (2, True))
        self.assertEqual(first["securityGroupId"], "sg-multi")
        self.assertEqual(first["instanceTags"], configure.PROJECT_TAG)
        self.assertEqual(template["name"], "yd-training-multinode-aws")
        self.assertEqual([s["sourceTemplateId"] for s in template["sources"]],
                         ["ns/g5-xlarge-eu-west-2a-compact", "ns/g5-xlarge-eu-west-2b-compact"])

    def test_both_templates_name_the_image_family(self):
        resources = configure.all_resources(self.regions(), self.config(), "ns")
        templates = [r for r in resources if r["resource"] == "ComputeRequirementTemplate"]
        self.assertEqual(len(templates), 2)
        self.assertEqual({t["imagesId"] for t in templates}, {f"ns/{configure.IMAGE_FAMILY}"})

    def test_single_node_and_multinode_names_dont_clash(self):
        everything = configure.all_resources(self.regions(), self.config(), "ns")
        names = [r.get("name") or r["source"]["name"] for r in everything]
        self.assertEqual(len(names), len(set(names)))

    def test_the_security_group_admits_only_itself(self):
        calls = []

        def fake(*args, region=None):
            calls.append(args)
            return {"GroupId": "sg-new"}

        region = self.regions()[0]
        region.multinode_security_group = ""
        with mock.patch.object(configure, "aws", side_effect=fake), mock.patch("builtins.print"):
            configure.ensure_security_groups([region], multinode=True)
        ingress = [c for c in calls if c[1] == "authorize-security-group-ingress"]
        self.assertEqual(ingress, [("ec2", "authorize-security-group-ingress", "--group-id", "sg-new",
                                    "--ip-permissions", "IpProtocol=-1,UserIdGroupPairs=[{GroupId=sg-new}]")])
        self.assertEqual(region.multinode_security_group, "sg-new")

    def test_the_policy_allows_placement_groups_and_still_fits(self):
        with mock.patch.object(configure, "account_id", return_value="123456789012"):
            policy = configure.render_policy(self.config())
        self.assertIn("ec2:CreatePlacementGroup", policy)
        self.assertLessEqual(len(policy), 2048)


class GcpSetupTest(unittest.TestCase):
    def test_the_project_is_never_gcloud_default(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("GCP_PROJECT", None)
            with self.assertRaisesRegex(SystemExit, "name the Google Cloud project"):
                configure_gcp.project_of({k: v for k, v in GCP.items() if k != "project"})
            self.assertEqual(configure_gcp.project_of(GCP), "demo-project")
            with mock.patch.dict(os.environ, {"GCP_PROJECT": "from-env"}):
                self.assertEqual(configure_gcp.project_of(GCP), "from-env")

    def test_every_gcloud_call_names_the_project(self):
        gcloud = configure_gcp.Gcloud("demo-project")
        gcloud.path = "gcloud"
        result = mock.Mock(returncode=0, stdout="", stderr="")
        with mock.patch.object(configure_gcp.subprocess, "run", return_value=result) as run:
            self.assertEqual(gcloud("compute", "firewall-rules", "delete", "x"), {})
        self.assertIn("--project=demo-project", run.call_args.args[0])

    def resources(self):
        return configure_gcp.build_resources(GCP["zones"], GCP, "demo-project", "ns")

    def templates(self):
        return {r["name"]: r for r in self.resources() if r["resource"] == "ComputeRequirementTemplate"}

    def sources(self):
        return {r["source"]["name"]: r["source"] for r in self.resources() if r["resource"] == "ComputeSourceTemplate"}

    def test_a_single_node_template_and_a_multinode_one(self):
        templates = self.templates()
        self.assertEqual(sorted(templates), ["g2-standard-8-us-central1", "yd-training-multinode-gcp"])
        self.assertEqual([s["sourceTemplateId"] for s in templates["g2-standard-8-us-central1"]["sources"]],
                         ["ns/g2-standard-8-us-central1-a", "ns/g2-standard-8-us-central1-b"])
        for template in templates.values():
            self.assertEqual(template["strategyType"], "co.yellowdog.platform.model.WaterfallProvisionStrategy")

    def test_multinode_sources_ask_for_every_node_in_one_zone_in_a_compact_placement(self):
        first = self.sources()["g2-standard-8-us-central1-a-compact"]
        self.assertEqual(first["type"], "co.yellowdog.platform.model.GceInstancesComputeSource")
        self.assertTrue(first["createCompactPlacementPolicy"])
        self.assertEqual((first["limit"], first["specifyMinimum"]), (2, True))
        self.assertEqual(first["hostMaintenanceBehaviour"], "TERMINATE")
        self.assertEqual(first["serviceAccountEmail"], "yd-training-node@demo-project.iam.gserviceaccount.com")

    def test_single_node_sources_have_no_placement(self):
        single = self.sources()["g2-standard-8-us-central1-a"]
        self.assertNotIn("createCompactPlacementPolicy", single)
        self.assertNotIn("limit", single)
        self.assertEqual(single["hostMaintenanceBehaviour"], "TERMINATE")

    def test_the_toml_gcp_section_loads(self):
        config = configure_gcp.load_config()
        self.assertTrue(all(z.startswith(config["region"]) for z in config["zones"]))
        self.assertEqual(config["target"]["worker_tag"], "yd-training-gcp")
        json.dumps(config)


class TeardownTest(unittest.TestCase):
    def test_a_credential_leaves_the_keyring_while_another_cloud_uses_it(self):
        client = mock.MagicMock()
        keyring = mock.Mock(id="k1")
        keyring.name = "kr"  # name is Mock's own argument, so set it after
        client.keyring_client.find_all_keyrings.return_value = [keyring]
        other = mock.Mock(); other.name = "gcp"
        client.keyring_client.get_keyring.return_value = mock.Mock(credentials=[other])
        with mock.patch("builtins.print"):
            configure.remove_credential(client, "kr/aws")
        client.keyring_client.delete_credential_by_name.assert_called_once_with("kr", "aws")
        client.keyring_client.delete_keyring_by_name.assert_not_called()

        client.keyring_client.get_keyring.return_value = mock.Mock(credentials=[])
        with mock.patch("builtins.print"):
            configure.remove_credential(client, "kr/gcp")
        client.keyring_client.delete_keyring_by_name.assert_called_once_with("kr")

    def test_teardown_finds_the_standing_pool_and_each_run_s_pool(self):
        pools = {"p1": "yd-training-aws", "p2": "yd-training-aws-20261203-120000", "p3": "yd-training-gcp",
                 "p4": "yd-training-awsome"}
        client = mock.MagicMock()
        client.worker_pool_client.get_worker_pools.return_value.list_all.return_value = [
            mock.Mock(id=i, status=mock.Mock(**{"name": "EMPTY"})) for i in pools]
        client.worker_pool_client.get_worker_pool_by_id.side_effect = lambda i: mock.Mock(
            properties=mock.Mock(workerTag=pools[i]))
        with mock.patch("builtins.print"):
            configure.shut_down_pools(client, "ns", "yd-training-aws")
        shut = [c.args[0] for c in client.worker_pool_client.shutdown_worker_pool_by_id.call_args_list]
        self.assertEqual(sorted(shut), ["p1", "p2"])


if __name__ == "__main__":
    unittest.main()


class MetricsSettingTest(unittest.TestCase):
    def enabled(self, text: str):
        with mock.patch.object(Path, "read_text", return_value=text):
            return yd_common.metrics_enabled(Path("yd-training.toml"))

    def test_on_unless_set_false(self):
        self.assertTrue(self.enabled(""))
        self.assertTrue(self.enabled("[metrics]\n"))
        self.assertTrue(self.enabled("[metrics]\nenabled = true\n"))
        self.assertFalse(self.enabled("[metrics]\nenabled = false\n"))

    def test_anything_but_a_boolean_is_refused(self):
        with self.assertRaises(SystemExit):
            self.enabled('[metrics]\nenabled = "no"\n')

    def test_the_shipped_setting_is_on(self):
        self.assertIs(yd_common.metrics_enabled(), True)

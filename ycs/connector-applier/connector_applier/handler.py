"""Lambda entrypoint: render the bundled connector manifest for this invocation, and apply it.

YellowDog's cluster service invokes it once per new cluster, with the cluster's name, the
connector image version and the gateway URL to point the connector at. The invoker supplies only
the version tag, not the full image reference: the registry, repository and an optional digest
that pins the image are the Lambda's environment, which configure_ycs.py sets. Everything else
about the cluster (endpoint, CA, readiness) is looked up here with eks:DescribeCluster rather than
trusted from the event: see cluster.py. Where the manifests may land is fixed by the Lambda's
environment too (ALLOWED_NAMESPACE). No standing kubeconfig is kept.
"""

import importlib.resources
import os

from kubernetes.dynamic import DynamicClient

from .apply import apply_manifests, parse_manifests
from .client import build_api_client
from .cluster import describe_cluster
from .eks_token import get_eks_token
from .render import render_manifests

DEFAULT_ALLOWED_NAMESPACE = "yellowdog-connector"
DEFAULT_CONNECTOR_IMAGE_REGISTRY = "docker.io"

# The default repository; CONNECTOR_IMAGE_REGISTRY and CONNECTOR_IMAGE_REPOSITORY in the Lambda's
# environment override where it's pulled from, and the version comes with each invocation.
CONNECTOR_IMAGE_REPOSITORY = "yellowdogco/cluster-connector"


def _connector_image_ref(version: str) -> str:
    # rstrip: a registry override with a trailing slash (e.g. a pull-through-cache host pasted
    # straight from a URL) would otherwise double up into a `//` in the built ref.
    registry = os.environ.get("CONNECTOR_IMAGE_REGISTRY", DEFAULT_CONNECTOR_IMAGE_REGISTRY).rstrip("/")
    # yd-training: the repository can be overridden too, for a public copy of the image.
    repository = os.environ.get("CONNECTOR_IMAGE_REPOSITORY") or CONNECTOR_IMAGE_REPOSITORY
    # yd-training: a digest pins the image, so a moved tag can't change what runs as cluster-admin.
    digest = os.environ.get("CONNECTOR_IMAGE_DIGEST", "")
    return f"{registry}/{repository}:{version}" + (f"@{digest}" if digest else "")


def handler(event, context):
    cluster_name = event["cluster_name"]
    connector_image = _connector_image_ref(event["connector_image_version"])
    gateway_ws_url = event["gateway_ws_url"]
    # yd-training: optional, since a platform that predates connector tokens doesn't send one.
    connector_token = event.get("connector_token") or ""
    cluster = describe_cluster(cluster_name)

    allowed_namespace = os.environ.get("ALLOWED_NAMESPACE", DEFAULT_ALLOWED_NAMESPACE)

    token = get_eks_token(cluster_name)

    manifest_text = importlib.resources.files("connector_applier").joinpath("connector.yaml").read_text()
    manifests = render_manifests(parse_manifests(manifest_text), connector_image, gateway_ws_url, allowed_namespace, connector_token)

    # ApiClient owns a urllib3 connection pool - close it explicitly rather than leaking it across
    # warm-container re-invocations.
    with build_api_client(cluster.endpoint, cluster.ca_data, token) as api_client:
        dynamic_client = DynamicClient(api_client)
        apply_manifests(dynamic_client, manifests, allowed_namespace)

    return {"applied": len(manifests)}

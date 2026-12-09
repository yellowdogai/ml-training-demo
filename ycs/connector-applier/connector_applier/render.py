"""Patches the bundled manifest with per-deployment/per-invocation values.

The connector manifest ships inside this Lambda's own package (see `connector.yaml`) rather than
as a pulled, pre-rendered OCI bundle - so the image, gateway URL, and namespace that a real
Kustomize `images` transformer, a strategic-merge patch, and the `namespace:` field would inject
at render time are instead patched in here, structurally.
"""

CONNECTOR_CONTAINER_NAME = "connector"
GATEWAY_WS_URL_ENV_NAME = "GATEWAY_WS_URL"
CONNECTOR_TOKEN_ENV_NAME = "CONNECTOR_TOKEN"
# yd-training: the token goes in this Secret, which the Deployment reads, rather than in its spec,
# where anyone allowed to read Deployments could see it.
CONNECTOR_TOKEN_SECRET = "connector-token"


class ConnectorContainerNotFoundError(Exception):
    """Raised when a Deployment manifest has no container named `connector` to patch the image
    and GATEWAY_WS_URL into - silently applying an un-patched placeholder would be worse than
    failing loudly."""


def render_manifests(
    manifests: list[dict], connector_image: str, gateway_ws_url: str, namespace: str, connector_token: str,
) -> list[dict]:
    """Sets the connector container's image and GATEWAY_WS_URL env var on every Deployment
    manifest, and retargets every namespace-bearing field (the Namespace kind's own name,
    metadata.namespace, RBAC subjects' namespace) to `namespace` - mirroring what Kustomize's
    `namespace:` field does for a real rendered bundle, so `namespace` only has to be set in one
    place (the Lambda's ALLOWED_NAMESPACE) rather than kept in sync with the manifest by hand.
    yd-training: adds the Secret holding the connector's token."""
    for manifest in manifests:
        _retarget_namespace(manifest, namespace)
        if manifest.get("kind") != "Deployment":
            continue
        _patch_connector_container(manifest, connector_image, gateway_ws_url)
    # Before the Deployment, so the connector finds it when it starts.
    secret = {"apiVersion": "v1", "kind": "Secret", "type": "Opaque",
              "metadata": {"name": CONNECTOR_TOKEN_SECRET, "namespace": namespace},
              "stringData": {"token": connector_token}}
    first_deployment = next((i for i, m in enumerate(manifests) if m.get("kind") == "Deployment"), len(manifests))
    manifests.insert(first_deployment, secret)
    return manifests


def _retarget_namespace(manifest: dict, namespace: str) -> None:
    if manifest.get("kind") == "Namespace":
        manifest["metadata"]["name"] = namespace
    if "namespace" in manifest.get("metadata", {}):
        manifest["metadata"]["namespace"] = namespace
    for subject in manifest.get("subjects", []):
        if "namespace" in subject:
            subject["namespace"] = namespace


def _patch_connector_container(manifest: dict, connector_image: str, gateway_ws_url: str) -> None:
    containers = manifest["spec"]["template"]["spec"]["containers"]
    for container in containers:
        if container.get("name") != CONNECTOR_CONTAINER_NAME:
            continue
        container["image"] = connector_image
        _set_env(container, GATEWAY_WS_URL_ENV_NAME, gateway_ws_url)
        return
    raise ConnectorContainerNotFoundError(
        f"Deployment/{manifest.get('metadata', {}).get('name', '<unnamed>')} has no container "
        f"named {CONNECTOR_CONTAINER_NAME!r} to patch"
    )


def _set_env(container: dict, name: str, value: str) -> None:
    env = container.setdefault("env", [])
    for entry in env:
        if entry.get("name") == name:
            entry["value"] = value
            return
    env.append({"name": name, "value": value})

"""Applies the connector bundle's manifests - the `kubectl apply` half of the applier.

Uses the Kubernetes dynamic client's server-side apply, which does the same discovery-based
Kind -> REST resource mapping `kubectl` does, so arbitrary/CRD kinds in the bundle work without
this module needing to know about them. Never a bare create, so applying again is safe.
"""

import yaml

FIELD_MANAGER = "connector-applier"


class NamespaceViolationError(Exception):
    """Raised when a manifest targets a namespace other than the one the applier is scoped to."""


def parse_manifests(bundle_text: str) -> list[dict]:
    """Splits a multi-document YAML bundle into a list of manifest dicts, skipping empty docs."""
    return [doc for doc in yaml.safe_load_all(bundle_text) if doc]


def apply_manifests(dynamic_client, manifests: list[dict], allowed_namespace: str) -> None:
    """Server-side-applies each manifest. Cluster-scoped manifests are applied as-is; namespaced
    ones must target `allowed_namespace`. Refuses the whole batch - applying none of it - if any
    manifest violates that, rather than partially applying up to the offending one.

    Resolving "is this kind namespaced" requires a (read-only, side-effect-free) discovery call
    per kind, so that lookup happens for every manifest up front, before any apply call - that's
    what makes the all-or-nothing refusal possible without applying anything first."""
    resources = [
        dynamic_client.resources.get(api_version=manifest["apiVersion"], kind=manifest["kind"])
        for manifest in manifests
    ]
    _reject_disallowed_namespaces(manifests, resources, allowed_namespace)

    for manifest, resource in zip(manifests, resources):
        resource.server_side_apply(
            body=manifest,
            namespace=manifest.get("metadata", {}).get("namespace"),
            field_manager=FIELD_MANAGER,
            force_conflicts=True,
        )


def _reject_disallowed_namespaces(manifests: list[dict], resources: list, allowed_namespace: str) -> None:
    for manifest, resource in zip(manifests, resources):
        if not resource.namespaced:
            continue  # cluster-scoped kinds (ClusterRole, etc.) have no namespace to enforce

        namespace = manifest.get("metadata", {}).get("namespace")
        if namespace != allowed_namespace:
            name = manifest.get("metadata", {}).get("name", "<unnamed>")
            raise NamespaceViolationError(
                f"refusing to apply {manifest.get('kind')}/{name}: targets namespace "
                f"{namespace!r} - namespaced resources must target {allowed_namespace!r}"
            )

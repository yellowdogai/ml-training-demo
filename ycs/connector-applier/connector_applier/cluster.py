"""Looks up an EKS cluster's connection details directly from the EKS API."""

from dataclasses import dataclass

import boto3


class ClusterNotReadyError(Exception):
    """Raised when the cluster exists but isn't ACTIVE yet."""


@dataclass(frozen=True)
class ClusterInfo:
    endpoint: str
    ca_data: str


def describe_cluster(cluster_name: str, client=None) -> ClusterInfo:
    """Returns `cluster_name`'s endpoint and base64 CA data. Raises ClusterNotReadyError if the
    cluster isn't ACTIVE yet."""
    client = client or boto3.client("eks")
    cluster = client.describe_cluster(name=cluster_name)["cluster"]

    if cluster["status"] != "ACTIVE":
        raise ClusterNotReadyError(f"cluster {cluster_name!r} is {cluster['status']}, not ACTIVE yet")

    return ClusterInfo(
        endpoint=cluster["endpoint"],
        ca_data=cluster["certificateAuthority"]["data"],
    )

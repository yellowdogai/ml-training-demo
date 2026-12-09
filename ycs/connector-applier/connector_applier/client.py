"""Builds a Kubernetes API client from an EKS token."""

import base64

from kubernetes import client as k8s_client

_DEFAULT_CA_CERT_PATH = "/tmp/cluster-ca.pem"  # noqa: S108 - Lambda's only writable path


def build_api_client(
    endpoint: str,
    ca_data_b64: str,
    token: str,
    ca_cert_path: str = _DEFAULT_CA_CERT_PATH,
) -> k8s_client.ApiClient:
    """Returns an ApiClient configured to talk to `endpoint`, authenticating with `token` and
    trusting the cluster's own CA (`ca_data_b64`, base64-encoded - as returned by
    eks:DescribeCluster's certificateAuthority.data)."""
    with open(ca_cert_path, "wb") as ca_file:
        ca_file.write(base64.b64decode(ca_data_b64))

    configuration = k8s_client.Configuration()
    configuration.host = endpoint
    configuration.ssl_ca_cert = ca_cert_path
    configuration.api_key = {"authorization": f"Bearer {token}"}
    return k8s_client.ApiClient(configuration)

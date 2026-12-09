"""Generates an EKS cluster auth token without shelling out to `aws eks get-token`.

Replicates what `aws eks get-token` / `aws-iam-authenticator token` do: presign an STS
GetCallerIdentity request with an `x-k8s-aws-id` header naming the target cluster baked into the
SigV4 signature, then base64url-encode it. EKS's API server authentication webhook verifies the
signature and that header to authenticate the caller as whichever IAM principal generated it.
boto3/botocore are already present in the Lambda Python runtime,
so this needs no extra dependency.
"""

import base64
import os

import botocore.session
from botocore.signers import RequestSigner

TOKEN_PREFIX = "k8s-aws-v1."
CLUSTER_NAME_HEADER = "x-k8s-aws-id"
_STS_ACTION = "Action=GetCallerIdentity&Version=2011-06-15"
# EKS only checks that the token was generated recently (within ~1 minute of use), not that the
# presigned URL's own expiry window hasn't passed - a short window here is standard practice.
_PRESIGN_EXPIRES_IN = 60


def get_eks_token(cluster_name: str, session: botocore.session.Session | None = None) -> str:
    """Returns a bearer token that authenticates as the caller's IAM identity to `cluster_name`."""
    session = session or botocore.session.get_session()
    # session.get_config_variable("region") only ever resolves AWS_DEFAULT_REGION - the Lambda
    # runtime sets AWS_REGION instead, and nothing sets AWS_DEFAULT_REGION either, so
    # without this fallback every token would be signed for "sts.None.amazonaws.com".
    region = session.get_config_variable("region") or os.environ.get("AWS_REGION")

    signer = RequestSigner(
        service_id=session.get_service_model("sts").service_id,
        region_name=region,
        signing_name="sts",
        signature_version="v4",
        credentials=session.get_credentials(),
        event_emitter=session.get_component("event_emitter"),
    )
    signed_url = signer.generate_presigned_url(
        {
            "method": "GET",
            "url": f"https://sts.{region}.amazonaws.com/?{_STS_ACTION}",
            "body": {},
            "headers": {CLUSTER_NAME_HEADER: cluster_name},
            "context": {},
        },
        region_name=region,
        expires_in=_PRESIGN_EXPIRES_IN,
        operation_name="",
    )

    encoded = base64.urlsafe_b64encode(signed_url.encode("utf-8")).decode("utf-8").rstrip("=")
    return TOKEN_PREFIX + encoded

# connector-applier

The AWS Lambda that YellowDog's cluster service (YCS) invokes once a new EKS cluster is
active. It installs YellowDog's cluster connector in the cluster. The connector dials out
to YellowDog, so `kubectl` can reach a cluster whose API server has no public endpoint.

`configure_ycs.py` packages this folder, with the libraries in `requirements.txt`, and
deploys it to your account as `yd-training-ycs-connector-applier`. It runs in the
cluster's VPC, the only place with a route to the cluster's private API server.

Based on YellowDog's connector applier, with these changes, marked `yd-training:` in the
code: `connector_token` in the invocation event is optional, and goes in a Secret rather than
the connector's Deployment; the `CONNECTOR_IMAGE_REPOSITORY` environment variable can name
another repository, here the public `yellowdogco/cluster-connector-public`, and
`CONNECTOR_IMAGE_DIGEST` pins the image; and `requirements.txt` pins versions,
`python-dateutil` below 3 so the Lambda runtime's `botocore` still loads, and
`requirements.lock` pins every library with its hash; and the connector runs only on amd64
nodes, the one platform its image is built for.

Published here with YellowDog's permission, under this repository's
[Apache License 2.0](../../LICENSE).

| File | What it does |
|---|---|
| `connector_applier/handler.py` | The entrypoint. YCS sends the cluster's name, the connector version and the address to dial back to |
| `connector_applier/cluster.py` | Looks up the cluster's endpoint and CA with `eks:DescribeCluster` |
| `connector_applier/eks_token.py` | Makes an EKS token from the Lambda's own role, without the `aws` CLI |
| `connector_applier/render.py` | Puts the image and gateway address into `connector.yaml`, and the token in a Secret |
| `connector_applier/apply.py` | Server-side applies the manifests, only into `ALLOWED_NAMESPACE` |
| `connector_applier/connector.yaml` | The connector: a namespace, a service account bound to `cluster-admin`, and a deployment |

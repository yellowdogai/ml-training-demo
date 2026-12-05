# Training ML models in any Cloud with YellowDog and PyTorch

This example trains a PyTorch model on a cloud GPU and publishes it to Hugging Face,
using [YellowDog](https://yellowdog.ai) to find the GPU, in **AWS or Google Cloud**.
YellowDog tries a list of regions and zones in order and starts the instance in the
first one with capacity. When the run ends, the instance is terminated, so you pay
only while a task runs.

It can also train one model on **two GPU nodes at once** (PyTorch DDP), placed close
together for low latency between them: in an AWS cluster placement group, or a Google
Cloud compact placement policy. See [Multi-node](#multi-node-one-run-on-two-gpus-placed-close-together).

**You choose the cloud on each run, and the client is the same for both.** `train.py
--cloud aws` and `train.py --cloud gcp` run the same code. The cloud's name only picks
two YellowDog names from `yd-training.toml`: a worker tag and a compute requirement
template. Everything specific to a cloud lives in YellowDog, where that cloud's setup
script put it. See [How switching clouds works](#how-switching-clouds-works).

| Script | What it does | When to run it |
|---|---|---|
| `configure.py` | Sets up AWS and YellowDog: an IAM user, a keyring credential, the regions to try, templates and a worker pool | Once, to use AWS, and again after changing `yd-training.toml`. `--teardown` removes it all |
| `configure_gcp.py` | The same for Google Cloud: service accounts, a keyring credential, a firewall rule, templates and a worker pool | Once, to use Google Cloud. `--teardown` removes it all |
| `train.py --cloud aws\|gcp` | Submits the training task with the YellowDog Python SDK and follows it | Each time you want to train |

Set up one cloud or both. The steps below use AWS; [Or Google Cloud](#or-google-cloud)
covers the other.

`yd-training.ipynb` does the same in JupyterLab, in either cloud, with a live view of
YellowDog finding a GPU (see [The demo notebook, in JupyterLab](#the-demo-notebook-in-jupyterlab)).

On the GPU node, the task:

1. loads the dataset (California Housing: 20,640 rows, 8 numeric features), from the
   copy in this repository,
2. trains a small regression network,
3. exports it to ONNX and checks that the export matches the PyTorch model,
4. publishes the weights, ONNX file and a model card to Hugging Face,
5. downloads the published model again and runs a prediction to prove it loads.

```
your machine                YellowDog                              AWS, first region with capacity
train.py        ──task──▶  worker pool (0 nodes)  ──starts──▶  g5.xlarge: eu-west-2a? 2b? eu-west-3a? …
                            │                                       │ trains, publishes
                            └──── node idle 5 min → terminated ◀────┘          │
                                                                               ▼
                                                                     Hugging Face model repo
```

**In each region you only need a VPC with internet access.** Nodes need no storage
bucket, IAM role or open ports: `configure.py` adds only a security group with no inbound
rules, which is free. They make outbound connections only: to YellowDog, to
package indexes, and to Hugging Face. Hugging Face is the only storage. It holds
the dataset (copied there from `dataset/` by `train.py`), the model, and each run's
log.

## What you need

- **A YellowDog account** and an application key. The application needs permission
  to create image families, keyrings (an account-wide permission), compute source and
  compute requirement templates, worker pools and work requirements in your namespace.
- **An AWS account.** In each region you want to use:
  - a VPC whose subnets reach the internet. Each region's default VPC is used, so
    there's nothing to set up if you still have them. To use your own VPC, see step 2.
  - a quota for GPU instances. New accounts often start at 0 for **Running On-Demand G
    and VT instances**, and a `g5.xlarge` needs 4 vCPUs. Check it under **Service Quotas**.
- **A Hugging Face account** and a fine-grained access token with write access to the
  repository you'll publish to.
- **On your machine:** Windows, macOS or Linux, with `git`. The setup script in step 1
  installs Python 3.12, the AWS CLI and everything else.
- **For multi-node runs on AWS:** a G instance quota of at least 8 vCPUs in the
  regions you use, since a run starts two `g5.xlarge` at once.
- **For Google Cloud instead of, or as well as, AWS:** a project with billing, a quota
  for L4 GPUs in the region (two for multi-node runs), and the
  [gcloud CLI](https://cloud.google.com/sdk/docs/install), which the setup script
  doesn't install.

A run takes about 2 minutes on the GPU. A node also takes about 4 minutes to boot,
and stays up for 5 idle minutes after the task, so a run bills roughly 12 minutes of
a `g5.xlarge`, for example.

## 1. Set up the project

Clone the repository, then run the setup script for your platform from its folder:

```bash
git clone https://github.com/yellowdogai/ml-training-demo.git
cd ml-training-demo
./setup.sh                                              # macOS or Linux
powershell -ExecutionPolicy Bypass -File .\setup.ps1    # Windows
```

The script installs whatever is missing, and is safe to re-run:

- **Python 3.12**, through [uv](https://docs.astral.sh/uv/), for your user only;
- **the AWS CLI v2**: for your user on Linux, with Homebrew or the AWS installer on
  macOS, with winget on Windows (Windows asks for administrator approval);
- **`.venv`**, with everything in `requirements.txt`, including the YellowDog CLI;
- **`.env`**, copied from `.env.example`.

<details>
<summary>Or set up by hand</summary>

With Python 3.12 and the AWS CLI already installed:

```bash
python -m venv .venv
# activate it (below), then:
python -m pip install -r requirements.txt
cp .env.example .env        # copy .env.example .env on Windows
```

</details>

Activate the `.venv`. The rest of this guide assumes it's active, so `python` and
`jupyter` mean the `.venv`'s:

| Platform | Command |
|---|---|
| macOS or Linux | `source .venv/bin/activate` |
| Windows, PowerShell | `.venv\Scripts\Activate.ps1` |
| Windows, Command Prompt | `.venv\Scripts\activate.bat` |

Your prompt then starts with `(.venv)`. Activate it again in each new terminal. If
PowerShell refuses to run `Activate.ps1`, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

Sign in to AWS as someone who can create an IAM user, with `aws configure sso` or
`aws configure`. Then fill in `.env`:

| Setting | What it is |
|---|---|
| `YD_KEY`, `YD_SECRET` | The YellowDog application key |
| `YD_NAMESPACE` | The YellowDog namespace everything is created in, for example `yd-training` |
| `HF_REPO` | Where to publish, as `org/name`. It is created **private** unless you pass `--public` |
| `HF_TOKEN` | The Hugging Face write token |
| `AWS_PROFILE` | Optional: the AWS CLI profile to use, if not your default |
| `AWS_VPC` | Optional: your VPC's Name tag or ID, if not each region's default VPC |
| `GCP_PROJECT` | Google Cloud only: the project to use, or set `project` in `[gcp]` |

The scripts and the notebook read `.env`, and real environment variables override it.

To run the tests, which need no accounts, add CPU PyTorch:

```bash
python -m pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
python -m unittest discover tests
```

## 2. Configure AWS and YellowDog

`yd-training.toml` says where to train. Its `[aws]` section lists the regions in the
order YellowDog should try them. This example has 12, starting with London:

```toml
[clouds.aws]                                   # what train.py --cloud aws uses: YellowDog names only
worker_tag = "yd-training-aws"                 # single-node runs: the pool configure.py makes
multinode_template = "yd-training-multinode-aws"   # --nodes 2: a pool for each run, from this template

[pool]                   # single-node pools, in every cloud
max_nodes = 1            # the cost ceiling
idle_node_minutes = 5    # back to zero this long after the task

[multinode]              # --nodes 2, in every cloud
nodes = 2

[metrics]                # performance monitoring on every node, in every cloud
enabled = true           # false: no CPU, RAM or GPU metrics, and no GPU metrics script

[aws]
regions = [
  "eu-west-2",       # London
  "eu-west-3",       # Paris
  "eu-central-1",    # Frankfurt
  # ... eu-north-1, us-east-1, us-west-2, ca-central-1, sa-east-1,
  #     ap-south-1, ap-northeast-1, ap-northeast-2, ap-southeast-2
]
# vpc = "my-vpc"              # each region's default VPC unless set, here or as AWS_VPC in .env
instance_type = "g5.xlarge"   # 1 x NVIDIA A10G

iam_user = "yd-training-provisioner"         # the IAM user YellowDog launches instances as
credential = "yd-training/yd-training-aws"   # where its access key is kept: keyring/credential
```

Then:

```bash
python configure.py --dry-run   # look up each region and show the plan; changes nothing
python configure.py
```

`configure.py` is safe to re-run. Run it again after changing `yd-training.toml`, or
when AWS publishes a new AMI. It does four things:

**1. An IAM user for YellowDog.** YellowDog launches and terminates instances as the
user `yd-training-provisioner`, with the policy in `aws-policy.json`. The user can:

- launch instances only if they are tagged `Project=yd-training`, are of the
  configured `instance_type`, run in one of the configured regions, use an AMI that
  Amazon publishes, and use the project's security group;
- stop, start and terminate only instances with that tag;
- add tags only while launching, or to resources that already have the tag, and never
  change the `Project` tag itself;
- create and delete placement groups, for multi-node runs;
- read EC2.

`configure.py` fills the instance type and regions into the policy from
`yd-training.toml`. Every compute source sets the tag, so the user can't touch any
other instance in your account, and a leaked key can't launch other instance types
or use other regions. The user has no `iam:PassRole`, so nodes can never be given an
IAM role.

**2. A YellowDog keyring.** An access key for that user is stored in the keyring
`yd-training`. It goes from AWS to YellowDog in memory, and is never printed or saved
to a file. If the keyring is new, its password is printed **once**: save it in
a password manager, because YellowDog can't show it again. It isn't written to any
file, and the notebook shows it in a way that isn't saved with the notebook. `--rotate-key` replaces the
key, and deletes the old one.

**3. The regions.** For each region, the AWS CLI reads:

- **the AMI**: AWS's Deep Learning Base AMI (Ubuntu 24.04 with the NVIDIA driver),
  from its public SSM parameter. AMI IDs differ in every region.
- **the subnets**: those in zones that offer the instance type and have a route to the
  internet. A subnet behind an internet gateway gets a public IP; one behind a NAT
  gateway doesn't need one.
- **the security group**: `yd-training`, tagged `Project=yd-training`, which
  `configure.py` creates in each VPC if it's missing. It has no inbound rules, so
  nothing can connect to a node, and nodes share a network with nothing else in your
  account. A VPC's default group would let nodes and any other member of that group
  reach each other on every port.

For multi-node runs, `configure.py` also creates a second security group,
`yd-training-multinode`. It admits traffic only from its own members, so the two
nodes of a run can reach each other and nothing else can reach them.

The security groups are the only things created in AWS here. A region where something
is missing is reported and skipped. This example found:

```
eu-west-2       ami-0aee6a5fa45204d7c  zones a, b
eu-west-3       ami-0edeeca0fc0475589  zones a, b, c
...
ap-southeast-2  ami-05365228c116ea03c  zones a, c
template yd-training/g5-xlarge-multi-region: 31 sources
```

From these, it creates or updates YellowDog resources with the YellowDog CLI:

| YellowDog resource | Name | What it does |
|---|---|---|
| Image family | `ubuntu-24-nvidia` | One image per region. YellowDog picks the image for the region a node starts in |
| Compute source templates | `g5-xlarge-<zone>` | One per usable subnet: the region, zone, subnet, security group and instance type |
| Compute requirement template | `g5-xlarge-multi-region` | All the sources, tried in order (YellowDog's *waterfall* strategy), and the image family |
| Compute source templates | `g5-xlarge-<zone>-compact` | For multi-node runs: the same subnets, each launching both nodes of a run at once in a new cluster placement group |
| Compute requirement template | `yd-training-multinode-aws` | Those sources, tried in order, and the image family. Named by `multinode_template` in `[clouds.aws]`; `train.py --cloud aws --nodes 2` makes a pool from it for each run |

**4. The worker pool.** Its worker tag is `worker_tag` in `[clouds.aws]`, which is how
`train.py --cloud aws` finds it. The pool starts empty and starts a node only when a
task is waiting:

| Setting | Value | Why |
|---|---|---|
| Nodes at the start, `minNodes` | 0 | Nothing is billed until a task needs a node |
| `maxNodes` | 1 (`[pool] max_nodes`) | The cost ceiling |
| Idle node shutdown | 5 minutes (`[pool] idle_node_minutes`) | Back to zero after the task |
| Idle pool shutdown | **Disabled** | If left unset it defaults to 30 minutes, and an empty pool counts as idle, so the pool would shut down for good |
| Node boot timeout | 15 minutes (`[pool] node_boot_minutes`) | The platform's default of 10 minutes is tight for a large GPU image |
| Performance metrics, `metricsEnabled` | On (`[metrics] enabled`) | Each node's CPU, RAM and GPU use, for the notebook's chart |

Each node runs `worker-userdata.sh` when it boots, which installs the YellowDog agent
and adds GPU metrics to the agent's own (see [GPU metrics](#gpu-metrics-on-every-node)).

A pool copies its template and boot script when it is created. So each run of
`configure.py` replaces the pool with a new one, which is how your changes take
effect. A pool that is running a task is left alone. An empty pool costs nothing.

### Or Google Cloud

```bash
python configure_gcp.py --dry-run   # checks the project, zones, machine type and image; changes nothing
python configure_gcp.py             # safe to re-run
```

`configure_gcp.py` does for Google Cloud what `configure.py` does for AWS, from
`[gcp]` in `yd-training.toml`. The nodes are `g2-standard-8` VMs (one NVIDIA L4 each,
16 Gbps networking), in the zones listed there, tried in order.

- **Name your project** in `[gcp]` as `project`, or as `GCP_PROJECT` in `.env`.
  `configure_gcp.py` never uses gcloud's default project, so it can't make
  resources in the wrong one.
- **Sign in to gcloud** as someone who can manage service accounts, IAM and
  firewall rules in that project.
- **What it creates:**
  1. **Service accounts:** one YellowDog provisions with, and one the nodes run as,
     with no roles. The provisioning account has Compute Instance Admin, and can
     attach only the node account to VMs.
  2. **A keyring credential:** a key for the provisioning account, in the same
     `yd-training` keyring as the AWS one. It is never printed or kept on disk.
  3. **A firewall rule,** `yd-training-nodes`, that lets VMs running as the node
     account reach each other, for multi-node runs.
  4. **Two templates:** `g2-standard-8-us-central1` for single-node runs, and
     `yd-training-multinode-gcp` (`multinode_template` in `[clouds.gcp]`), whose
     sources ask for both nodes at once in a compact placement policy. The image
     is named in each source.
  5. **A worker pool** with tag `yd-training-gcp` (`worker_tag` in `[clouds.gcp]`),
     the same scale-to-zero pool as on AWS, with the same `[pool]` settings.

## 3. Train

```bash
python train.py --cloud aws --dry-run
python train.py --cloud aws        # or --cloud gcp: the same run, in Google Cloud
```

`--cloud` is required, and there is no default: each run says where it goes. The
choices are the entries under `[clouds]` in `yd-training.toml`.

`train.py` reports progress until the run ends:

```
submitted work requirement ydid:workreq:… (yd-training-20261123-141821)
14:18:21  RUNNING
no worker yet. A scale-to-zero pool takes some minutes to start a node; ...
14:22:41  COMPLETED
log: https://huggingface.co/your-org/california-housing/blob/logs/logs/yd-training-20261123-141821.txt
```

- **The task finds the pool through its worker tag**, from `[clouds.<name>]`:
  `yd-training-aws` or `yd-training-gcp`. The setup scripts give their pools the
  same tags.
- **The task's code travels inside the task**, as a compressed archive in its
  environment, so no object store is needed. A larger project would use a container
  image or task inputs instead.
- **The dataset comes from this repository.** `train.py` copies `dataset/cal_housing.tgz`
  to a `data` branch of your Hugging Face repository the first time, and nodes load it
  from there. scikit-learn's usual source, figshare, refuses some AWS regions (HTTP 403).
- **The task needs a GPU.** By default it fails rather than falling back to CPU, so a
  completed run proves a GPU was used. It installs the PyTorch build that matches the
  node's NVIDIA driver, which must support CUDA 12.6 or newer.
- **Every run's log goes to Hugging Face**, on the repository's `logs` branch as
  `logs/<run id>.txt`, whether the run succeeds or fails. `train.py` prints the
  link. The model on `main` is never touched.
- **Every run records where it trained.** `metrics.json` and the model card record the
  GPU, the instance type and the availability zone. These come from the instance
  metadata.
- **Stopping `train.py` doesn't cancel the task.** Use `yd wr cancel` for that.

### A busier workload: two minutes of training

The model is small, so by default it trains in seconds and the GPU is barely seen at
work in the [nodes' GPU metrics](#gpu-metrics-on-every-node). `--workload busy` keeps
the GPU working for two minutes instead:

```bash
python train.py --cloud aws --workload busy
python train.py --cloud aws --workload busy --nodes 2
```

- **What it changes:** a wider model (`hidden-sizes` 1024 × 1024 × 1024, `batch-size`
  2048), trained for `train-seconds` 120: as many epochs as fit in two minutes, so it
  lasts as long on any GPU. `--epochs` and `patience` don't apply; the best epoch on
  validation is still the one kept and published.
- **On two nodes,** each step all-reduces the wider model's gradients, about 8 MB,
  across the link between the nodes, so the link is busier too.
- **`--workload quick`**, the default, is the small model as before. Settings you give
  go on top of either, and a sweep's on top of those.

**What this looked like on AWS while writing this guide:** a busy 2-node run in
us-east-1c trained for 1,298 epochs in 120 s and kept epoch 169 (test RMSE 0.530).
Both nodes' metrics showed eight readings in a row at 97 to 98% GPU utilisation and
89 to 97 W, from about 59 W idle, then dropped back as training ended. The whole run,
boot included, took 6 minutes.

- **Busy isn't flat out.** `nvidia-smi`'s utilisation is the share of time a GPU
  kernel is running, not how much of the GPU each kernel uses. The A10G drew about
  95 W, well short of its power limit, and the CPUs ran at about 86%: this model's kernels are
  too small to fill the GPU, so launching them is the limit. A bigger model would
  draw more power, not show a higher percentage.

### A sweep: several runs at once

```bash
python train.py --cloud aws --sweep '[{"learning-rate": 0.0003}, {"learning-rate": 0.003}, {"hidden-sizes": [128, 128]}]'
```

A sweep submits one task per entry. Each task gets that entry's training settings on
top of the others, so `--epochs 60 --sweep ...` applies 60 epochs to all of them.

- **Branches, not `main`.** Each run publishes to its own branch of the repository,
  `sweep-<run id>`, so a sweep never replaces the model on `main`. `train.py` prints
  each run's log and model links.
- **One failure doesn't stop the rest.** A failed run doesn't stop the other runs.
- **Parallel runs need more nodes.** Runs only go side by side if the pool may start
  more than one node:
  1. set `[pool] max_nodes` to the number of runs;
  2. re-run `configure.py` (or `configure_gcp.py`).

  Each node then starts wherever YellowDog finds capacity, which can mean different
  regions for different runs. With `max_nodes = 1` the runs queue on one node.
- **Allowed settings:** `epochs`, `seed`, `patience`, `batch-size`, `learning-rate`,
  `hidden-sizes` and `train-seconds`.

### Multi-node: one run on two GPUs, placed close together

```bash
python train.py --cloud aws --nodes 2    # two g5.xlarge in an AWS cluster placement group
python train.py --cloud gcp --nodes 2    # two g2-standard-8 in a Google Cloud compact placement policy
```

One model, trained by PyTorch DDP on two nodes with one GPU each. Both nodes start in
the same zone, placed close together in the cloud's network for low latency between
them. It is still **one task**: YellowDog makes one node *main*, which gets the pool's
only worker and runs the task, and the other *secondary*, with no worker, which the
task drives over SSH. See [How the multi-node part works](#how-the-multi-node-part-works).

- **Set up by the same scripts.** `configure.py` and `configure_gcp.py` make each
  cloud's multi-node template, named by `multinode_template` in `[clouds.<name>]`.
- **A pool for each run.** `train.py` starts a pool of two nodes from that template
  for the run, and shuts it down when the run ends. If you stop following the run
  (or pass `--no-wait`), the pool shuts itself down after 15 idle minutes. The
  request is the same for both clouds; the template supplies the sources, the
  placement and the image.
- **All or nothing.** Each zone's compute source asks for both nodes in one request,
  and gets both or neither. YellowDog tries the zones in order and never splits a run
  across them.
- **What the placement buys.** Before training, the task times all-reduces between
  the nodes. The latency and bandwidth go in `metrics.json` and the model card, next
  to a `ping` round trip in the log.
- **Allowed settings:** the same as a single-node run. `--nodes 2` can't be combined
  with `--sweep`, and needs `--device cuda` (the default).
- **In the notebook:** choose **2 nodes, close together** in step 4.

The model is far too small to need two GPUs: this shows the mechanics, which are
the same for a model that does.

**What this looked like on AWS while writing this guide.**
- **Capacity:** in one run, every zone in London, Paris, Frankfurt and Stockholm
  refused a pair of `g5.xlarge`, so YellowDog moved on to N. Virginia. Both instances
  started in `us-east-1a`, in one placement group. A later run found a pair in
  Stockholm (`eu-north-1b`).
- **Between the nodes:** ping round trips averaged 0.12 to 0.15 ms, all-reduce
  latency was 113 to 255 µs, and bus bandwidth 8.9 Gbit/s. A `g5.xlarge` is rated
  "up to 10 Gbps".
- **The runs:** about 4 to 4½ minutes from submitting to finished, to a test RMSE of 0.527.

## 4. Use the model

Each run publishes one commit to `HF_REPO`:

| File | What it is |
|---|---|
| `model.onnx` | The whole network, including the input and output scaling: raw features in, a house value out |
| `model.safetensors`, `config.json` | Weights and architecture for PyTorch, plus the input schema and the ONNX interface |
| `metrics.json` | Test RMSE and R², where the model trained, and the checks on the ONNX export |
| `README.md` | Model card, with examples |

Each run also adds its log to the `logs` branch.

From PyTorch, with this repository's loader:

```bash
python task/predict.py --model your-org/california-housing
```

From ONNX, with no code from this repository:

```python
import numpy as np, onnxruntime
from huggingface_hub import hf_hub_download

session = onnxruntime.InferenceSession(hf_hub_download("your-org/california-housing", "model.onnx"))
row = np.array([[8.3252, 41.0, 6.9841, 1.0238, 322.0, 2.5556, 37.88, -122.23]], dtype=np.float32)
print(session.run(["output"], {"input": row})[0])   # about [[4.04]]: $404,000 in 1990 dollars
```

**Sharing the model with people who don't use Hugging Face.** Publish with
`python train.py --public` (or make the repository public on Hugging Face). Anyone can
then download it with the code above, or from the repository's web page, with no
account or token. `model.onnx` is a single file of about 20 KB, so it can also be
attached to an email or a release.

Because the ONNX file is self-contained, a standard model server can serve it. That
means Triton or MLServer, over the KServe v2 protocol:

```
POST /v2/models/<model name>/infer
{"inputs": [{"name": "input", "datatype": "FP32", "shape": [1, 8],
             "data": [8.3252, 41.0, 6.9841, 1.0238, 322.0, 2.5556, 37.88, -122.23]}]}
```

**The ONNX export is checked before anything is published.** The run fails, and
publishes nothing, if any of these fail:

- the ONNX checker;
- a match with PyTorch within 1e-4 on every test row;
- batch sizes of 1 and 1,000;
- a test RMSE that matches the PyTorch model's.

## The demo notebook, in JupyterLab

`yd-training.ipynb` does the whole demo from your browser, with buttons: choose a cloud,
check, set up, train, see the results. It shows YellowDog searching for a GPU, live, then
uses the published model. The notebook runs on your laptop and needs no GPU. Instead of
`configure.py`, `configure_gcp.py` and `train.py`, you can use it from step 1 onwards.

It works in AWS or Google Cloud, with no default: step 1 asks which. The set-up steps are
that cloud's (they do what `configure.py` or `configure_gcp.py` does), and training is
the same in both, as `train.py --cloud` is. It does single-node runs, 2-node runs and
sweeps.

### Start JupyterLab

Do step 1 above first: the notebook uses the same `.venv` and `.env`.

From the project folder, with the `.venv` active:

```bash
jupyter lab yd-training.ipynb
```

It opens in your browser with the notebook loaded. Start it from the project folder,
because the notebook reads `.env` and `yd-training.toml` from there.

### Use it

Click into each grey code cell and press **Shift+Enter**, top to bottom. Each step says
what to do. Running a cell never costs money or changes an account on its own: those
actions need a button click.

| Step | What you do | What happens |
|---|---|---|
| **1. Choose a cloud** | Click **AWS** or **Google Cloud** | The steps after this use that cloud. To switch, click the other and run them again |
| **2. Check** | Run the cell. Fix anything marked ❌ (the fix is shown next to it), then run it again | Checks `.env`, your sign-in to the cloud (the AWS CLI, or gcloud and the project), the YellowDog CLI, your YellowDog key and your Hugging Face token |
| **3. Set up** | Run the cell, read the plan and the yellow warnings, then click **Apply configuration** | Lists the usable AWS regions (on a map) or Google Cloud zones, and what will be created. Apply sets it up as the cloud's setup script does, multi-node templates included (about a minute). A new keyring's password is shown once: save it |
| **4. Train** | Choose the epochs, seed, **1 node** or **2 nodes, close together**, and a **Quick** or **Busy** workload (2 minutes of training, for a fuller GPU chart in step 5), then click **Start training** | 1 node: starts one GPU in the first region or zone with capacity; the view shows zones turning red as YellowDog finds them full, green where the GPU starts. About 10 minutes. 2 nodes: starts a worker pool for the run, trains on both GPUs, then shuts the pool down. About 5 minutes |
| **5. Results** | Run the cell once step 4 says COMPLETED | Shows test RMSE, R², the cloud, zone, GPU and number of nodes; for a 2-node run, the all-reduce latency and bandwidth between the nodes. Then scores the published `model.onnx` on unseen data, charts predictions against actual values and maps the errors. Opens the run's log, and charts each node's GPU and CPU use during the run, from YellowDog's metrics |
| **Optional: sweep** | Tick the variants, then click **Start sweep** | Trains each variant on its own GPU in the chosen cloud and ranks them. Each publishes to its own branch, not `main` |
| **Optional: clean up** | Tick the box, then click **Remove everything** | Removes everything step 3 set up in the chosen cloud, as `configure.py --teardown` or `configure_gcp.py --teardown` does |

- **Step 5 works on its own,** without choosing a cloud. It shows the latest model
  published to `main`.
- **Running variants side by side.** Set `max_nodes` under `[pool]` in
  `yd-training.toml` to the number of variants, then click Apply in step 3 again.
  Otherwise they run one after another.
- **Costs.** Each run or variant starts a node for about 10 minutes: a `g5.xlarge` at
  about $1.00 to $1.40 an hour on demand in AWS, depending on the region, or a
  `g2-standard-8` at about $0.85 in Google Cloud. A 2-node run starts two, for about 5.
- **Stopping the live view doesn't cancel the run.** Stopping step 4 (**Kernel >
  Interrupt**) only stops the view; the run carries on in the cloud. To cancel it,
  use `yd wr cancel`. A 2-node run's worker pool then shuts itself down 15 minutes
  after the run ends (`idle_pool_minutes` under `[multinode]`).

### Run it without JupyterLab

There are three ways, from least to most code.

**1. The command line.** `configure.py` (or `configure_gcp.py`) is step 3 and `train.py`
is step 4. `train.py` follows the run and prints the log link. `--nodes 2` is a 2-node
run, and `--sweep` is the sweep:

```bash
python configure.py
python train.py --cloud aws
python train.py --cloud aws --nodes 2
python train.py --cloud aws --epochs 60 --sweep '[{"learning-rate": 0.0003}, {"hidden-sizes": [128, 128]}]'
```

**2. The notebook, headless.** `nbconvert` runs the notebook without a browser.
`DEMO_CLOUD` chooses the cloud in step 1 (`aws` or `gcp`; it's required, as there's no
default). `DEMO_AUTO=1` clicks Apply and Start training for you, `DEMO_NODES=2` makes
that run a 2-node one, `DEMO_WORKLOAD=busy` makes it train for 2 minutes, and
`DEMO_SWEEP=1` also starts the sweep. Clean up is never
automatic.

```bash
# macOS or Linux
DEMO_CLOUD=aws DEMO_AUTO=1 jupyter nbconvert --to notebook --execute yd-training.ipynb --output yd-training-run.ipynb --ExecutePreprocessor.timeout=2400
```

```powershell
# Windows PowerShell
$env:DEMO_CLOUD = "aws"; $env:DEMO_AUTO = "1"; jupyter nbconvert --to notebook --execute yd-training.ipynb --output yd-training-run.ipynb --ExecutePreprocessor.timeout=2400
```

- **It fails if any step fails,** including the training run, so it suits a scheduled
  job or CI.
- **Allow time:** the timeout covers the whole run, so allow at least 40 minutes.
- **Output:** the outputs are saved in `yd-training-run.ipynb`.

**3. Your own Python.** The notebook calls functions in `train.py`, `multinode.py` and the setup scripts,
and a script can call them too:

```python
import os

import configure
import train
from yd_common import NAMESPACE, make_client  # also loads .env

client = make_client()
try:
    run_id = train.new_run_id()
    runs = train.plan_runs(run_id, {"epochs": 60}, sweep=[{"learning-rate": 0.0003}, {"learning-rate": 0.003}])
    options = train.default_options(cloud="aws")      # or "gcp"
    train.resolve_target(options, run_id)             # sets options.worker_tag from [clouds.aws]
    requirement, tasks = train.build_work_requirement(options, run_id, runs, os.environ["HF_TOKEN"])
    requirement_id = train.submit(client, requirement, tasks)

    def report(_):
        # Where each run is, and the zones YellowDog has tried so far.
        print([(t["run"], t["status"], t["region"]) for t in train.task_states(client, requirement_id)])
        print([s["source"] for s in configure.pool_sources(client, NAMESPACE, options.worker_tag) if s["status"] != "NEW"])

    status = train.follow(client, requirement_id, on_poll=report)  # 0 when every run completed
    for run in runs:
        print(run.run_id, run.log_url(os.environ["HF_REPO"]))
finally:
    client.close()
```

| Function | What it does |
|---|---|
| `train.plan_runs(run_id, settings, sweep=None)` | One run on `main`, or one run per sweep entry, each on its own branch |
| `train.resolve_target(options, run_id)` | Looks up `[clouds.<options.cloud>]` and sets `options.worker_tag` from it |
| `train.build_work_requirement(options, name, runs, hf_token)` | The YellowDog work requirement and one task per run |
| `train.submit(client, requirement, tasks)` | Copies the dataset to the Hub if needed, then submits. Returns the work requirement's ID |
| `train.follow(client, id, on_poll=None)` | Waits until the work finishes. It calls `on_poll` on each poll, and returns 0 if every run completed |
| `train.task_states(client, id)` | Each run's status, and the region and compute source of its node |
| `configure.pool_sources(client, namespace, tag)` | The pool's compute sources in waterfall order, with each one's status and failure reason |

### If something doesn't work

- **Step 1 can't find something:** follow the fix shown next to the ❌. After changing
  `.env`, restart the kernel (**Kernel > Restart Kernel**) and run the cells from the top.
- **`ModuleNotFoundError` on the first cell:** JupyterLab isn't using the `.venv`. Close
  it, activate the `.venv`, and start it again from the project folder. If you use a
  JupyterLab installed elsewhere, register the `.venv` as a kernel, then pick
  **ml-training-demo** under **Kernel > Change Kernel**:

  ```bash
  python -m pip install ipykernel
  python -m ipykernel install --user --name ml-training-demo
  ```

- **No buttons, just text such as `Button(...)`:** the widgets extension isn't loaded.
  Check that `requirements.txt` is installed in the `.venv`, then restart JupyterLab.
- **Step 4 stays at "looking for a GPU":** see [If no node starts](#if-no-node-starts).
  The table under the map shows each zone YellowDog tried, and why it failed.

## How the multi-region part works

1. The worker pool's compute requirement lists 31 compute sources: one per subnet
   across 12 regions.
2. When a task is waiting, YellowDog asks the first source for an instance. If that
   zone has no `g5.xlarge` capacity, or the region's quota is used up, it moves on to the
   next source. The next region is only tried after every zone in the current one.
3. The image family has an image for every region. The pool names the family rather
   than an AMI, so a node gets the right AMI for the region it starts in.
4. **What this looked like while writing this guide.** London, Paris and Frankfurt had no
   `g5.xlarge` capacity in any zone:
   - One run's node started in Stockholm (`eu-north-1b`), the ninth source.
   - Ten minutes later Stockholm and four zones of N. Virginia were full too. The next
     run trained in `us-east-1f`, the fifteenth source.
   - Nothing in the setup changed between them. That run trained in 11.7 seconds on an
     NVIDIA A10G, to a test RMSE of 0.525 against 1.155 for always predicting the mean.
5. Nothing regional is shared: the dataset and the model are both on Hugging Face. Any region in the list can therefore run the task.

To prefer a different region, put it first in `yd-training.toml` and re-run
`configure.py`. The compute requirement template also takes other
provisioning strategies, such as splitting nodes evenly across the sources. A dynamic
template is another option: it chooses sources by rules, such as price, instead of
from a fixed list.

## How switching clouds works

The client, meaning `train.py`, `multinode.py` and the task itself, has no code for any
one cloud. A cloud is an entry in `yd-training.toml` that names two things in
YellowDog:

```toml
[clouds.aws]
worker_tag = "yd-training-aws"                    # a standing, scale-to-zero worker pool
multinode_template = "yd-training-multinode-aws"  # a compute requirement template

[clouds.gcp]
worker_tag = "yd-training-gcp"
multinode_template = "yd-training-multinode-gcp"
```

- **Single-node runs** go to the pool with the cloud's worker tag. The task's run
  specification names only that tag.
- **Multi-node runs** get a pool from the cloud's template. The pool request is the
  same for every cloud: the template has the compute sources, the placement and the
  image.
- **The task** finds out where it is from the instance metadata service (EC2 or
  Compute Engine) and records it with the model. Nothing else on the node depends on
  the cloud.

Everything specific to a cloud lives in YellowDog: credentials, compute sources,
images, and the templates and pools built from them. `configure.py` and
`configure_gcp.py` are the cloud-specific half. Each reads its own section of
`yd-training.toml`, sets up its cloud, and gives the YellowDog resources the names its
entry says. The two clouds share a namespace and a keyring, and nothing else.

**To add a cloud, or another AWS account, region set or GPU type,** add an entry
under `[clouds]`. Then, by any means, make a pool with its worker tag and a template
with its name: a setup script, the YellowDog CLI, or the portal. `train.py --cloud
<name>` works straight away, because `--cloud` takes its choices from the file.

## How the multi-node part works

1. **The cluster.** Each zone gets a compute source that asks for both nodes with
   `limit = 2` and `specifyMinimum`, so a zone provides both or neither:
   - on AWS, `configure.py` sets `createClusterPlacementGroup` on one source per
     subnet;
   - on Google Cloud, `configure_gcp.py` sets `createCompactPlacementPolicy` on one
     source per zone.

   A waterfall template tries the zones in order.
2. **Node types.** The run's pool (see `multinode.py`) types one node as `main` and the
   other as `secondary`. It creates no workers by default.
3. **Node actions.** When both nodes have registered (`STARTUP_NODES_ADDED`), their
   YellowDog agents run node actions, as the `yd-agent` user:
   - **the secondary** gets a host key and the run's public key, and starts an
     `sshd` of its own on port 2222 that accepts only that key;
   - **main** gets the private key, the secondary's host key, and both nodes'
     private IPs, which YellowDog fills in as
     `{{nodesByType.secondary.0.details.privateIpAddress}}`;
   - then a last action creates **one worker on main**, so the task can start.
4. **The task.** On main, `task/run_task.sh`:
   1. copies the code to the secondary over SSH;
   2. builds both nodes' environments at the same time;
   3. downloads the dataset and copies it across;
   4. starts `torchrun` on both nodes: main is rank 0, the secondary rank 1.

   The secondary's output appears in main's log, marked `[secondary]`. Only main
   evaluates and publishes; the secondary never has the Hugging Face token.
5. **Between the nodes.** SSH, torchrun's rendezvous and NCCL run over the private
   network between the two nodes. Nothing else can reach those ports:
   - on AWS, the `yd-training-multinode` security group admits traffic only from its
     own members;
   - on Google Cloud, the `yd-training-nodes` firewall rule admits traffic only from
     VMs running as the node service account, and only to them.

## GPU metrics on every node

Every pool, single-node or multi-node and in either cloud, has YellowDog's performance
metrics turned on (`metricsEnabled`), unless you turn them off (see
[Turning monitoring off](#turning-monitoring-off) below). The YellowDog agent on each node then runs a
metrics script every 15 seconds, and sends each `<name> <value>` line it prints to
YellowDog. The agent's own script reports CPU and RAM. `worker-userdata.sh` keeps it,
as `metrics-stock.sh`, and puts a script in its place that also reports the GPUs,
from `nvidia-smi`:

| Metric | What it is |
|---|---|
| `cpu-utilization-percentage`, `ram-utilization-percentage` | The agent's own |
| `gpu-utilization-percentage` | How busy the GPUs are, averaged over the node's GPUs and four samples a quarter of a second apart |
| `gpu-memory-utilization-percentage` | GPU memory in use, averaged the same way |
| `gpu-power-watts` | The node's GPUs' power draw, in total |
| `gpu-temperature-celsius` | The GPUs' average temperature |
| `gpu-count` | The GPUs `nvidia-smi` reported |
| `gpu0-utilization-percentage`, `gpu0-memory-utilization-percentage`, ... | One per GPU, only on a node with more than one |

- **On a 2-node run,** both nodes report, so you can see the secondary's GPU at work
  too, though only the main node has a worker.
- **A reading the GPU doesn't support** (`[N/A]`) is left out rather than sent as 0.
  A node without a GPU, or whose GPU doesn't answer, reports only CPU and RAM.
- **To add your own,** print more lines from the script in `worker-userdata.sh`. Names
  follow YellowDog's rules: lowercase letters, digits, `-` and `_`, up to 60 characters.
- **The standing pools get it** when the setup script (or Apply in the notebook)
  replaces them. A multi-node run's pool always has it, since it is made per run.
- **Reading them back.** Each node's metrics are a *track* in YellowDog, tagged with
  its `node-id`, `instance-id`, `region` and `instance-type`. The Python SDK has no
  call for them, but the REST API does, with the same `yd-key` authentication:
  - `GET /metrics/tracks?namespaces=yd-training` lists the tracks;
  - `GET /metrics/tracks/{track id}/measurements?metrics=gpu-utilization-percentage&timestamp.min=...&timestamp.max=...`
    returns averages over time for each metric named (repeat `metrics=`), ISO 8601
    times, at least a second apart. Times without a reading come back with an
    `averageValue` of null.

  `node_metrics.py` does both, and step 5 of the notebook charts the results: each
  node of the run, main and secondary, by GPU utilisation, GPU memory, GPU power and
  CPU. The readings arrive in batches, so the last minute of a run can take a minute
  to appear; the chart has a Refresh button.

**What this looked like on AWS while writing this guide:** a 2-node run in
us-east-1 sent a reading every 15 seconds from both nodes. During the short training,
the GPUs reached 50% and 100% utilisation, about 3% of their memory and 62 to 66 W,
from about 59 W idle. Training this small model takes about 15 seconds, so only a
reading or two catches it.

### Turning monitoring off

Performance monitoring is optional, and on by default. To turn it off, set this in
`yd-training.toml`:

```toml
[metrics]
enabled = false
```

With it off, pools are made with `metricsEnabled` false, and `worker-userdata.sh`'s
GPU metrics part (between its `# >>> yd-training metrics` and
`# <<< yd-training metrics` lines) is left out of the boot script, so nodes send
nothing and the agent's own metrics script is left as it was. Step 5 of the notebook
says monitoring is off in place of the chart. Training is unaffected.

The setting is read each time a pool is made:

- **Multi-node runs** (`--nodes 2`) pick it up on the next run, since each run makes
  its own pool.
- **The standing single-node pools** pick it up when you re-run the cloud's setup
  script (`python configure.py` or `python configure_gcp.py`), or click Apply in the
  notebook, which replaces the pool.

Leaving the setting out is the same as `enabled = true`. Anything other than `true`
or `false` stops the scripts with an error.

## What's in here

```
setup.sh, setup.ps1  step 1: install Python 3.12, the AWS CLI, .venv and .env
configure.py         step 2, AWS: AWS and YellowDog, from yd-training.toml's [aws]; --teardown removes it
configure_gcp.py     step 2, Google Cloud: GCP and YellowDog, from [gcp]; --teardown removes it
train.py             step 3: submits the training task (or a sweep, or --nodes 2) to --cloud, and follows it
multinode.py         train.py --nodes 2: the run's pool, node types and node actions
node_metrics.py      reads nodes' CPU, RAM and GPU metrics back from YellowDog, for the notebook's chart
yd-training.ipynb    the whole demo in JupyterLab, with buttons and a live view of the region search
yd_training_ui.py    the notebook's buttons and views
yd-training.toml     [clouds.*]: what train.py uses in each cloud; [pool] and [multinode]: run
                     settings; [metrics]: performance monitoring on or off; [aws] and [gcp]:
                     what the setup scripts make
aws-policy.json      what YellowDog may do in your AWS account
worker-userdata.sh   node boot script: installs the YellowDog agent, and its GPU metrics script
yd_common.py         settings from .env, [clouds.*] and [metrics], and the YellowDog client
task/                what runs on the node:
  run_task.sh          installs uv, Python and PyTorch, trains, checks, pushes the log;
                       multi-node: drives the secondary over SSH, torchrun on both
  requirements.txt     the node's Python packages; requirements.lock pins them all, with hashes
  train_model.py       load the data, train (with DDP under torchrun), evaluate, export, publish
  dataset.py           loads the dataset from the copy below, checked against scikit-learn's checksum
  onnx_export.py       the ONNX export, and the checks that gate publishing
  tabular_model.py     the model, and saving and loading it
  predict.py           predict from Hugging Face or a local directory
dataset/             the California Housing dataset, as scikit-learn distributes it
tests/               the scripts against stubs, and the GPU metrics script against a stand-in
                     nvidia-smi; no accounts needed
```

## If no node starts

- **Worker tag:** the task and the pool must use exactly the same tag, in the same
  namespace. Both come from `[clouds.<name>]`: re-run that cloud's setup script after
  changing it.
- **Namespace limit:** a YellowDog namespace policy's `autoscalingMaxNodes` caps
  scaling, and a value of 0 blocks it.
- **Capacity or quota:** the worker pool's compute requirement in the YellowDog portal
  shows each source it tried, and why it failed. Add regions, or raise the G instance
  quota.
- **The task fails:** read its log on the repository's `logs` branch. `train.py`
  prints the link.
- **The node starts but never registers:** it couldn't install the agent. Check that the
  subnet really reaches the internet. The node's system log is in the EC2 console.
- **Multi-node runs:**
  - **No pair of nodes starts.** Zones often have room for one GPU instance but not
    two in one placement group. The run's compute requirement shows each zone's
    reason. Add regions or zones, or try again later.
  - **Both nodes start but the task never does.** The worker on main is only created
    once the node actions have linked the nodes. A failed action shows on the node in
    the portal, under the run's worker pool, with its output.
  - **The task fails at "SSH to the secondary".** Check that the nodes share the
    security group (AWS) or firewall rule (Google Cloud) that admits traffic between
    them.

## Cleaning up

An empty pool costs nothing, and neither do the templates, image family or keyring.
To remove everything `configure.py` made:

```bash
python configure.py --teardown
```

This removes:

- the worker pool, and any multi-node run's pool still running;
- the YellowDog templates and image family, including the multi-node ones;
- the `yd-training` and `yd-training-multinode` security groups (if a node is still
  shutting down, run it again a few minutes later);
- the AWS credential, and the keyring if no other cloud's credential is in it;
- the IAM user and its access key.

Your VPCs and the Hugging Face repository are not touched. Placement groups need no
clean-up: YellowDog deletes each one when its instances end.

To remove what `configure_gcp.py` made, run:

```bash
python configure_gcp.py --teardown
```

That removes the worker pools, the templates and compute sources, the firewall
rule, the credential (and the keyring, if the AWS one isn't in it) and both service
accounts.

## Security notes

- **`HF_TOKEN` is set as an environment variable on the task.** It is stored with the
  task, so anyone who can read your work requirements may be able to read it.
  - Use a fine-grained token with write access to the one repository, and rotate it.
  - A production setup should have the node fetch the token from a secret store.
  - Anything that only serves the model needs just a read token.
- **What the node installs is pinned, mostly with checksums.** It runs as root on a
  fresh instance, so:
  - uv is downloaded from its GitHub release and checked against its SHA-256;
  - every Python package, including each package's own dependencies, is installed from
    `task/requirements.lock` with `--require-hashes`, so a changed package fails the
    run. After editing `task/requirements.txt`, regenerate the lock with the command
    at its top;
  - PyTorch is pinned by version, from PyTorch's own index over HTTPS, but without a
    hash: its CUDA builds and dependencies differ from node to node;
  - the YellowDog agent installer is always the latest from YellowDog's GitHub, so
    agent fixes reach new nodes. For production, pin it to a commit, or build an AMI
    with the agent already installed.
- **Multi-node runs: SSH between the two nodes only.**
  - `train.py` makes a fresh ed25519 key pair for each run, plus a host key for the
    secondary.
  - They reach the nodes through the pool's node actions, so they are stored with the
    pool in YellowDog, like `HF_TOKEN` is with the task. They only open the
    secondary's port 2222, which only the other node can reach, and they end with the
    pool.
  - So that the secondary's sshd will accept key logins, boot gives `yd-agent` a shell
    and an unlocked account with no password.
  - On AWS, the multi-node security group admits nothing from outside the run's
    nodes, even though the nodes may have public IPs.
  - On Google Cloud's `default` network, Google's own `default-allow-ssh` rule leaves
    port 22 open to the internet on every VM with a public IP. Use a network without
    it, or set `public_ip = false` with Cloud NAT, for anything beyond a demo.
- **Placement groups in the AWS policy** aren't limited by tag: the provisioner can
  create and delete any placement group in the account. A placement group holds no
  data, and one that instances are using can't be deleted.
- **The GCP provisioning account** has Compute Instance Admin on the project and can
  attach only the node account to VMs. The node account has no roles.
- **Set a budget.** An AWS Budgets alert, or a Google Cloud budget, catches unexpected
  spend, whatever its cause.

## Licence

The code is licensed under the [Apache License 2.0](LICENSE). The California Housing
dataset in `dataset/` is from its original authors; see [dataset/README.md](dataset/README.md).

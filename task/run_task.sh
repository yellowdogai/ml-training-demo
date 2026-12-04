#!/usr/bin/env bash
# The task itself: build an environment in the task's working directory, train,
# publish, then prove the published model loads by predicting from the Hub.
#
# Takes its settings from the environment train.py (next to configure.py) sets on the task:
#   HF_REPO        org/name to publish to; empty trains without publishing
#   HF_TOKEN       write token for HF_REPO
#   HF_PUBLIC      "true" creates the repository as public
#   HF_REVISION    branch to publish to, "main" unless this is a sweep run
#   TORCH_DEVICE   "cuda" fails unless training can use a GPU; "cpu" is the default
#   RUN_ID         recorded with the model
#   TRAIN_ARGS     extra arguments for train_model.py
#   NODES          above 1, this is the main node of a multi-node pool (multinode.py):
#                  it starts the secondary's half over SSH, and torchrun on both
#
# Its output is also pushed to the Hugging Face repository's "logs" branch.
#
# It sets NODE_CLOUD, NODE_REGION, NODE_ZONE and NODE_INSTANCE_TYPE for train_model.py
# from the instance metadata, so the model records where it was trained.

set -euo pipefail

UV_VERSION=0.13.7
# SHA-256 of uv's release archives, from its GitHub release, so a tampered download fails.
declare -A UV_SHA256=(
  [x86_64]=c5221ff41b7892bfc223543883600125f6a47fe845093e0f5bdff4f359196d83
  [aarch64]=71279f8d3c67241e807b9d8db872d1bf541579fb9f08b7d1eb1682196d1e57dc
)
TORCH_VERSION=2.14.1
PYTHON_VERSION=3.12

export UV_INSTALL_DIR="$PWD/.uv/bin"
export UV_CACHE_DIR="$PWD/.uv/cache"
export UV_PYTHON_INSTALL_DIR="$PWD/.uv/python"
export UV_NO_MODIFY_PATH=1
export HF_HOME="$PWD/.hf"

TORCH_DEVICE="${TORCH_DEVICE:-cpu}"

# The newest PyTorch build this node's driver supports. Read from the driver
# because a CUDA build needs a driver at least as new, and images differ.
torch_index() {
  if [[ "$TORCH_DEVICE" != "cuda" ]]; then
    echo cpu
    return
  fi
  local cuda
  # "CUDA Version: 12.8" on older drivers, "CUDA UMD Version: 13.4" on newer ones.
  cuda="$(nvidia-smi | sed -n 's/.*CUDA[A-Za-z ]*Version: *\([0-9]*\)\.\([0-9]*\).*/\1 \2/p')"
  read -r major minor <<<"$cuda"
  local version=$((${major:-0} * 100 + ${minor:-0}))
  if ((version >= 1302)); then echo cu132
  elif ((version >= 1300)); then echo cu130
  elif ((version >= 1206)); then echo cu126
  else
    echo "driver reports CUDA '${cuda}'; PyTorch ${TORCH_VERSION} needs 12.6 or newer" >&2
    return 1
  fi
}

check_gpu() {
  if [[ "$TORCH_DEVICE" == "cuda" ]]; then
    echo "=== GPU"
    if ! command -v nvidia-smi >/dev/null; then
      echo "TORCH_DEVICE=cuda, but this node has no nvidia-smi: is it a GPU instance with a driver?" >&2
      exit 3
    fi
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
  fi
}

# Where this node is, from the cloud's instance metadata service, recorded with
# the model. EC2 (IMDSv2) or Compute Engine; empty elsewhere, which is fine.
node_location() {
  imds() {
    local token
    token="$(curl -fsS -m 2 -X PUT http://169.254.169.254/latest/api/token -H 'X-aws-ec2-metadata-token-ttl-seconds: 60' 2>/dev/null)" || return 0
    curl -fsS -m 2 -H "X-aws-ec2-metadata-token: $token" "http://169.254.169.254/latest/meta-data/$1" 2>/dev/null || true
  }
  gce() {
    # Values such as "projects/123/zones/us-central1-a": keep the last part.
    curl -fsS -m 2 -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/$1" 2>/dev/null | sed 's|.*/||' || true
  }
  if NODE_ZONE="$(gce zone)" && [[ -n "$NODE_ZONE" ]]; then
    export NODE_CLOUD=gcp NODE_ZONE NODE_REGION="${NODE_ZONE%-*}" NODE_INSTANCE_TYPE="$(gce machine-type)"
  else
    export NODE_CLOUD=aws NODE_REGION="$(imds placement/region)" NODE_ZONE="$(imds placement/availability-zone)"
    export NODE_INSTANCE_TYPE="$(imds instance-type)"
    [[ -n "$NODE_ZONE" ]] || NODE_CLOUD=""
  fi
  echo "=== Node: ${NODE_INSTANCE_TYPE:-unknown type} in ${NODE_ZONE:-an unknown zone}"
}

install_env() {
  local torch_index_name arch archive
  torch_index_name="$(torch_index)"
  echo "=== Installing uv ${UV_VERSION} and Python ${PYTHON_VERSION}"
  arch="$(uname -m)"
  archive="uv-${arch}-unknown-linux-gnu.tar.gz"
  mkdir -p "$UV_INSTALL_DIR"
  curl --proto '=https' --tlsv1.2 -fsSL -o "$archive" "https://github.com/astral-sh/uv/releases/download/${UV_VERSION}/${archive}"
  echo "${UV_SHA256[$arch]:?no checksum for $arch}  $archive" | sha256sum --check --quiet
  tar -xzf "$archive" -C "$UV_INSTALL_DIR" --strip-components 1
  rm "$archive"
  export PATH="$UV_INSTALL_DIR:$PATH"
  uv venv --python "$PYTHON_VERSION" .venv
  export VIRTUAL_ENV="$PWD/.venv"

  echo "=== Installing PyTorch ${TORCH_VERSION} (${torch_index_name}) and dependencies"
  uv pip install --quiet "torch==${TORCH_VERSION}" --index-url "https://download.pytorch.org/whl/${torch_index_name}"
  # Every package, and every package it needs, pinned with its hash: see requirements.lock.
  uv pip install --quiet --require-hashes -r requirements.lock
}

# --- Multi-node: this is the main node, and drives the secondary over SSH ----------
#
# multinode.py's node actions wrote the nodes' addresses, this run's SSH key and
# the secondary's host key to the YellowDog agent's actions directory, and started
# an sshd on the secondary that accepts only that key. The secondary gets no
# secrets: no Hugging Face token, only the code and the dataset.

ACTIONS_DIR=/var/opt/yellowdog/agent/data/actions
TORCHRUN_PORT=29500

secondary() {
  ssh -i "$ACTIONS_DIR/mn-id" -p "$SSH_PORT" -o IdentitiesOnly=yes -o BatchMode=yes \
    -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$ACTIONS_DIR/mn-known-hosts" \
    -o ServerAliveInterval=15 -o ConnectTimeout=20 "$SECONDARY_IP" "$@"
}

# The secondary's output, in this log, marked as its.
prefixed() { sed -u 's/^/[secondary] /'; }

connect_secondary() {
  if [[ ! -r "$ACTIONS_DIR/mn-peers" ]]; then
    echo "NODES=$NODES, but there is no $ACTIONS_DIR/mn-peers: is this a multi-node pool?" >&2
    exit 4
  fi
  # shellcheck source=/dev/null
  source "$ACTIONS_DIR/mn-peers"
  echo "=== Nodes: main $MAIN_IP, secondary $SECONDARY_IP"
  ping -c 20 -i 0.2 -q "$SECONDARY_IP" | tail -1 | sed 's/^/round trip to the secondary: /' || true
  REMOTE_DIR="/var/opt/yellowdog/agent/data/multinode/${RUN_ID:-local}"
  secondary "mkdir -p '$REMOTE_DIR'"
  echo "SSH to the secondary: ok, working in $REMOTE_DIR"
}

# Files to the secondary's working directory, as a tar stream over SSH.
send_to_secondary() {
  tar -czf - "$@" | secondary "tar -xzf - -C '$REMOTE_DIR'"
}

stop_secondary() {
  # A remote torchrun outlives a dropped SSH connection, so stop it by its run ID.
  secondary "pkill -f -- '--run-id ${RUN_ID:-local}' || true" >/dev/null 2>&1 || true
}

# One node's share: torchrun starts its process, which meets the others at main.
torchrun_node() {
  local rank="$1" main_ip="$2"
  shift 2
  .venv/bin/torchrun --nnodes "$NODES" --nproc-per-node 1 --node-rank "$rank" \
    --master-addr "$main_ip" --master-port "$TORCHRUN_PORT" \
    train_model.py --run-id "${RUN_ID:-local}" --device cuda --archive cal_housing.tgz "$@"
}

train_multinode() {
  local remote
  # The same code as here; the secondary builds its environment while this node builds its own.
  send_to_secondary run_task.sh ./*.py requirements.lock
  secondary "cd '$REMOTE_DIR' && TORCH_DEVICE=cuda bash run_task.sh --secondary-install" </dev/null 2>&1 | prefixed &
  remote=$!
  install_env
  wait "$remote" || { echo "the secondary's environment failed: see [secondary] above" >&2; return 1; }

  # Fetched once, here, with the token; the secondary only gets the file.
  .venv/bin/python -c 'import shutil, sys; from dataset import find_archive; shutil.copy(find_archive(sys.argv[1] or None), "cal_housing.tgz")' "${HF_REPO:-}"
  send_to_secondary cal_housing.tgz

  echo "=== Training on ${NODES} nodes"
  trap stop_secondary EXIT
  # TRAIN_ARGS is numbers only (train.py checks), so it is safe in the remote command line.
  secondary "cd '$REMOTE_DIR' && bash run_task.sh --secondary-train $NODES $MAIN_IP ${RUN_ID:-local} ${TRAIN_ARGS:-}" </dev/null 2>&1 | prefixed &
  remote=$!
  torchrun_node 0 "$MAIN_IP" "$@"
  wait "$remote" || { echo "the secondary's training failed: see [secondary] above" >&2; return 1; }
  trap - EXIT
}

run_all() {
  set -euo pipefail
  NODES="${NODES:-1}"
  check_gpu
  node_location

  publish_args=()
  if [[ -n "${HF_REPO:-}" ]]; then
    publish_args+=(--hf-repo "$HF_REPO" --hf-revision "${HF_REVISION:-main}")
    [[ "${HF_PUBLIC:-}" == "true" ]] && publish_args+=(--public)
  fi
  # TRAIN_ARGS is built by train.py from numeric options and is split on purpose.
  if ((NODES > 1)); then
    connect_secondary
    # shellcheck disable=SC2086
    train_multinode "${publish_args[@]}" ${TRAIN_ARGS:-}
  else
    install_env
    echo "=== Training"
    # shellcheck disable=SC2086
    .venv/bin/python train_model.py --run-id "${RUN_ID:-local}" --device "$TORCH_DEVICE" "${publish_args[@]}" ${TRAIN_ARGS:-}
  fi

  echo "=== Checking the result with a prediction"
  .venv/bin/python predict.py --model "${HF_REPO:-model-output}" --revision "${HF_REVISION:-main}"

  echo "=== Done"
}

# The secondary's entry points, which the main node runs over SSH. No log upload
# here: the main node's log carries this output.
case "${1:-}" in
  --secondary-install)
    check_gpu
    install_env
    exit 0
    ;;
  --secondary-train)
    NODES="$2"
    main_ip="$3"
    RUN_ID="$4"
    shift 4
    torchrun_node 1 "$main_ip" "$@"
    exit 0
    ;;
esac

# Every run's output goes to the repository's "logs" branch, as logs/<run id>.txt,
# whether it succeeds or fails. main, which holds the model, is never touched.
# Hugging Face is the only storage the task uses, so this needs no bucket. Plain
# curl, because a failed run may never have installed Python.
upload_log() {
  [[ -n "${HF_REPO:-}" && -n "${HF_TOKEN:-}" ]] || return 0
  local api="https://huggingface.co/api/models/$HF_REPO" auth="Authorization: Bearer $HF_TOKEN"
  # The repository may not exist if the run failed before publishing; then there's nowhere to put it.
  curl -fsS -m 30 -H "$auth" "$api" >/dev/null || return 1
  # 409 means the branch already exists, which is fine.
  curl -sS -m 30 -o /dev/null -X POST -H "$auth" -H "Content-Type: application/json" -d '{}' "$api/branch/logs"
  {
    printf '{"key":"header","value":{"summary":"Log of %s (exit %s)"}}\n' "${RUN_ID:-local}" "$1"
    printf '{"key":"file","value":{"path":"logs/%s.txt","encoding":"base64","content":"%s"}}\n' \
      "${RUN_ID:-local}" "$(base64 -w0 "$LOG")"
  } | curl -fsS -m 60 -o /dev/null -X POST -H "$auth" -H "Content-Type: application/x-ndjson" \
      --data-binary @- "$api/commit/logs"
}

LOG="$PWD/run.log"
# The pipeline runs run_all with errexit on; its status is the task's.
set +e
run_all 2>&1 | tee "$LOG"
status="${PIPESTATUS[0]}"
set -e
if upload_log "$status"; then
  [[ -n "${HF_REPO:-}" ]] && echo "log: https://huggingface.co/$HF_REPO/blob/logs/logs/${RUN_ID:-local}.txt"
else
  echo "could not upload the log to Hugging Face" >&2
fi
exit "$status"

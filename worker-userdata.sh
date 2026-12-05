#!/bin/bash
# Run as root on each node at boot, in whichever region it starts. Installs the
# YellowDog agent and makes sure it has the 'bash' task type. The node needs
# outbound internet access and nothing else: no IAM role, storage or open ports.

set -euo pipefail

# YellowDog's agent installer, always the latest version.
RESOURCES="https://raw.githubusercontent.com/yellowdog/resources/main/agent-install/linux"
YD_AGENT_HOME="/opt/yellowdog/agent"

SCRIPT="$(mktemp)"
trap 'rm -f "$SCRIPT"' EXIT
curl -fLsS --retry 5 --retry-connrefused -o "$SCRIPT" "$RESOURCES/yd-agent-installer.sh"
bash "$SCRIPT"

# The installer's default configuration includes 'bash'; add it if that changes.
if ! grep -q '"bash"' "$YD_AGENT_HOME/application.yaml"; then
  sed -i '/^yda.taskTypes:/a\  - name: "bash"\n    run: "/bin/bash"' "$YD_AGENT_HOME/application.yaml"
fi

# >>> yd-training metrics
# Left out when yd-training.toml has [metrics] enabled = false.
# GPU metrics, next to the agent's own CPU and RAM ones. In a pool with
# metricsEnabled, the agent runs its metrics script every 15 seconds and sends
# each "<name> <value>" line it prints to YellowDog. The agent's script is kept,
# and this one adds a line per GPU measure, averaged over the node's GPUs and a
# second of samples; with more than one GPU, also one per GPU (gpu0-..., gpu1-...).
# The agent runs it afresh each time, so no restart is needed.
METRICS="$YD_AGENT_HOME/bin/metrics.sh"
if [[ -f $METRICS && ! -f $YD_AGENT_HOME/bin/metrics-stock.sh ]]; then
  cp -p "$METRICS" "$YD_AGENT_HOME/bin/metrics-stock.sh"
fi
cat > "$METRICS.new" <<'YD_METRICS'
#!/bin/bash
# yd-training: the agent's CPU and RAM metrics, then the GPUs'.
STOCK="$(dirname "$0")/metrics-stock.sh"
[ -x "$STOCK" ] && "$STOCK" &
if command -v nvidia-smi >/dev/null 2>&1; then
  for _ in 1 2 3 4; do
    nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total,power.draw,temperature.gpu \
      --format=csv,noheader,nounits 2>/dev/null
    sleep 0.25
  done | awk -F', *' '
    function out(name, value) { if (value != "") printf "%s %.3f\n", name, value }
    $2 ~ /^[0-9.]+$/ {
      i = $1; n[i]++; util[i] += $2
      if ($4 > 0) mem[i] += 100 * $3 / $4
      if ($5 ~ /^[0-9.]+$/) power[i] += $5
      if ($6 ~ /^[0-9.]+$/) temp[i] += $6
    }
    END {
      for (i in n) {
        gpus++; tu += util[i] / n[i]; tm += mem[i] / n[i]; tp += power[i] / n[i]; tt += temp[i] / n[i]
      }
      if (!gpus) exit
      out("gpu-utilization-percentage", tu / gpus)
      out("gpu-memory-utilization-percentage", tm / gpus)
      out("gpu-power-watts", tp)
      out("gpu-temperature-celsius", tt / gpus)
      out("gpu-count", gpus)
      if (gpus > 1) for (i in n) {
        out("gpu" i "-utilization-percentage", util[i] / n[i])
        out("gpu" i "-memory-utilization-percentage", mem[i] / n[i])
      }
    }'
fi
wait
YD_METRICS
chmod 755 "$METRICS.new"
mv -f "$METRICS.new" "$METRICS"   # in one step: the agent may be about to run it
# <<< yd-training metrics

echo "*** yd-training: node ready"

# No agent restart here: the installer has already started it, and a node can
# claim a task within seconds, which a restart would kill.

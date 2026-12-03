#!/bin/bash
# One benchmark run on a Google Cloud GPU VM: create the VM, upload the sources, run
# scripts/run_gpu_benchmarks.sh, download results/<TAG>/, delete the VM (also on failure or Ctrl-C).
#
#   bash scripts/gcp_run.sh                    # 1x A100 40GB (a2-highgpu-1g), tag a100, native toolchain of the VM image
#   SPOT=1 bash scripts/gcp_run.sh             # Spot VM (cheaper; restarted and resumed if Google stops it)
#   MACHINE=a2-ultragpu-1g TAG=a100_80gb bash scripts/gcp_run.sh
#   MACHINE=a2-highgpu-2g  TAG=a100x2 STAGES=multigpu bash scripts/gcp_run.sh   # real 2-GPU rows
#   MACHINE=a3-highgpu-1g  ARCH=sm_90 TAG=h100 bash scripts/gcp_run.sh
#
# Full run (GPU stages and every CPU-side stage of scripts/cloud/stages.sh) inside the repository's Docker image
# (CUDA 12.9.1, GCC 13.3, LAPACK 3.12.1, OpenBLAS 0.3.34, Eigen 3.4.0; the image is built on the VM, ~10 minutes):
#
#   SPOT=1 MODE=docker TAG=a100_full STAGES=tests,dense,sweep,storage,ea,multigpu,rigor,timer,all_cloud bash scripts/gcp_run.sh
#
# CPU-only machine (no GPU stages; for the CPU scaling rows on a larger server CPU):
#   MACHINE=c3-standard-44 GPU=0 MODE=docker TAG=cpu_c3 STAGES=tools,cpu,cpuscale,cpupipe bash scripts/gcp_run.sh
#
# Needs: gcloud logged in with a default project (gcloud init), billing on, Compute Engine API
# enabled, and GPU quota in the zone's region. KEEP=1 leaves the VM running for inspection
# (delete it yourself afterwards; it bills by the second while it exists).
# MAX_RUN=2h makes Google DELETE the VM after that time even if this script or the machine running it dies.
# A Spot VM with MAX_RUN is also deleted, not stopped, when preempted (rerun it). The results of every finished stage are copied
# back to results/<TAG>/ at once, so a failure later in the run loses nothing that finished.
set -euo pipefail
# winget installs the SDK per user on Windows; shells opened before the install don't have it on PATH.
if ! command -v gcloud >/dev/null && [ -n "${LOCALAPPDATA:-}" ]; then
  PATH="$(cygpath -u "$LOCALAPPDATA")/Google/Cloud SDK/google-cloud-sdk/bin:$PATH"
fi
MACHINE=${MACHINE:-a2-highgpu-1g}
TAG=${TAG:-a100}
ARCH=${ARCH:-sm_80}
STAGES=${STAGES:-tests,dense,sweep,ea,multigpu}
ZONES=${ZONES:-us-central1-a us-central1-b us-central1-c us-central1-f}
NAME=${NAME:-bdc-bench-$(date +%m%d-%H%M)}
KEEP=${KEEP:-0}
SPOT=${SPOT:-0}
MAX_RUN=${MAX_RUN:-}     # e.g. 2h: hard limit on the VM's lifetime (termination action DELETE)
ACCEL=${ACCEL:-}         # extra accelerator for N1 machines, e.g. nvidia-tesla-t4 or nvidia-tesla-v100 (a2/g2 machines include theirs)
CUDA_IMAGE=${CUDA_IMAGE:-} # Docker base image of another CUDA toolkit, e.g. nvidia/cuda:13.5.0-devel-ubuntu24.04
GPU=${GPU:-1}            # 0: CPU-only machine (plain Ubuntu image, no GPU stages, no driver)
MODE=${MODE:-native}     # native: toolchain of the image; docker: the repository's Dockerfile
ROOT=$(cd "$(dirname "$0")/.." && pwd)
WORK=$(mktemp -d)
mkdir -p "$ROOT/results/$TAG"
echo "$(date -u +%FT%TZ) start $NAME $MACHINE spot=$SPOT mode=$MODE stages=$STAGES" >> "$ROOT/results/$TAG/vm_times.txt"

if [ "$GPU" = 1 ]; then
  # Newest Deep Learning VM image with the CUDA 12 toolkit and the NVIDIA driver installer.
  FAMILY=${FAMILY:-$(gcloud compute images list --project deeplearning-platform-release --no-standard-images \
    --filter="family~^common-cu12.*ubuntu" --sort-by=~creationTimestamp --limit=1 --format="value(family)")}
  [ -n "$FAMILY" ] || { echo "no common-cu12 Deep Learning VM image family found; set FAMILY"; exit 1; }
  echo "image family: $FAMILY"
  IMG="--image-project deeplearning-platform-release --image-family $FAMILY"
  META="--metadata install-nvidia-driver=True"
  MAINT="--maintenance-policy TERMINATE"
else
  IMG="--image-project ubuntu-os-cloud --image-family ubuntu-2404-lts-amd64"
  META=""
  MAINT=""
fi

ZONE=""
cleanup() {
  rm -rf "$WORK"
  if [ -n "$ZONE" ] && [ "$KEEP" != 1 ]; then
    echo "deleting VM $NAME"
    gcloud compute instances delete "$NAME" --zone "$ZONE" --quiet || \
      echo "!! delete failed: remove $NAME in zone $ZONE by hand (it keeps billing)"
    echo "$(date -u +%FT%TZ) deleted $NAME" >> "$ROOT/results/$TAG/vm_times.txt"
  fi
}
trap cleanup EXIT

SPOT_FLAGS=""
[ "$SPOT" = 1 ] && SPOT_FLAGS="--provisioning-model SPOT --instance-termination-action STOP"
if [ -n "$MAX_RUN" ]; then
  SPOT_FLAGS="--instance-termination-action DELETE --max-run-duration $MAX_RUN"
  [ "$SPOT" = 1 ] && SPOT_FLAGS="--provisioning-model SPOT $SPOT_FLAGS"
fi
for z in $ZONES; do
  echo "creating $NAME ($MACHINE, spot=$SPOT) in $z"
  if gcloud compute instances create "$NAME" --zone "$z" --machine-type "$MACHINE" ${ACCEL:+--accelerator type=$ACCEL,count=1} \
       $IMG --boot-disk-size ${DISK:-150GB} --boot-disk-type pd-ssd $MAINT $SPOT_FLAGS $META; then
    ZONE=$z; break
  fi
  echo "no capacity or quota in $z, trying the next zone"
done
[ -n "$ZONE" ] || { echo "could not create the VM in any of: $ZONES"; exit 1; }
echo "$(date -u +%FT%TZ) created $NAME in $ZONE" >> "$ROOT/results/$TAG/vm_times.txt"

ssh_vm() { gcloud compute ssh "$NAME" --zone "$ZONE" --quiet --strict-host-key-checking=no --command "$1"; }
vm_status() { gcloud compute instances describe "$NAME" --zone "$ZONE" --format="value(status)"; }

wait_ready() {
  echo "waiting for the VM (and, with a GPU, the NVIDIA driver; the first boot installs it, a few minutes)"
  for i in $(seq 1 40); do
    if [ "$GPU" = 1 ]; then ssh_vm "nvidia-smi -L" 2>/dev/null && return 0
    else ssh_vm "true" 2>/dev/null && return 0; fi
    sleep 30
  done
  echo "the machine did not come up"; return 1
}

# A Spot VM can be stopped by Google at any time. It stops (disk kept), so finished stages
# survive: restart it and continue with the stage that was running.
recover() {
  echo "VM is $(vm_status); restarting it"
  echo "$(date -u +%FT%TZ) preempted/stopped, restarting" >> "$ROOT/results/$TAG/vm_times.txt"
  for i in $(seq 1 20); do
    gcloud compute instances start "$NAME" --zone "$ZONE" && wait_ready && return 0
    echo "no capacity to restart yet, retrying in 3 minutes"; sleep 180
  done
  return 1
}

VMENV="MODE=$MODE TAG=$TAG ARCH=$ARCH GPU=$GPU"

pull_results() {
  ssh_vm "cd bdc && cp -f build.log results/$TAG/ 2>/dev/null; sudo tar -czf ~/results.tgz results/$TAG 2>/dev/null; sudo chown \$(id -u):\$(id -g) ~/results.tgz" \
    && gcloud compute scp --quiet --strict-host-key-checking=no "$NAME:results.tgz" "$WORK/results.tgz" --zone "$ZONE" \
    && tar -C "$ROOT" -xzf "$WORK/results.tgz" && echo "results of $TAG copied to $ROOT/results/$TAG"
}

wait_ready
sh "$ROOT/scripts/cloud/pack_src.sh" "$WORK/src.tgz"
gcloud compute scp --quiet --strict-host-key-checking=no "$WORK/src.tgz" "$NAME:src.tgz" --zone "$ZONE"
ssh_vm "rm -rf bdc && mkdir bdc && tar -C bdc -xzf src.tgz && find bdc -name '*.sh' -exec sed -i 's/\r\$//' {} +"

if [ "$MODE" = docker ]; then
  # Docker and, with a GPU, the NVIDIA container toolkit (the Deep Learning VM images usually have both)
  ssh_vm "cd bdc && env GPU=$GPU sh scripts/cloud/vm_setup_docker.sh" || { echo "docker setup failed"; exit 1; }
  echo "building the Docker image on the VM"
  ssh_vm "cd bdc && sudo docker image inspect batched-dgeev >/dev/null 2>&1 || sudo docker build ${CUDA_IMAGE:+--build-arg CUDA_IMAGE=$CUDA_IMAGE} -t batched-dgeev . > ../docker_build.log 2>&1; tail -3 ../docker_build.log 2>/dev/null; sudo docker image inspect batched-dgeev --format '{{.Id}}'" \
    || { echo "docker build failed; see docker_build.log on the VM (KEEP=1 to inspect)"; exit 1; }
  if [ "$GPU" = 1 ]; then
    ssh_vm "sudo docker run --rm --gpus all batched-dgeev nvidia-smi -L" || { echo "no GPU inside the container"; exit 1; }
  fi
fi

if [ "$GPU" = 1 ]; then
  ssh_vm "cd bdc && env $VMENV sh scripts/cloud/vm_stage.sh build > build.log 2>&1; tail -n 3 build.log; test -x build/linux/bench_multigpu"     || { echo "build failed; see build.log on the VM (KEEP=1 to inspect)"; exit 1; }
fi

# One stage at a time, each in the background on the VM; poll instead of holding an SSH
# session open for the whole run.
for st in $(echo "$STAGES" | tr ',' ' '); do
  while :; do
    ssh_vm "cd bdc && rm -f stage_$st.exit && (nohup sh -c 'env $VMENV sh scripts/cloud/vm_stage.sh $st > run_$st.log 2>&1; echo \$? > stage_$st.exit' >/dev/null 2>&1 &)"       || { recover || exit 1; continue; }
    while :; do
      sleep 90
      if [ "$(vm_status)" != RUNNING ]; then st_state=PREEMPTED; break; fi
      st_state=$(ssh_vm "cat bdc/stage_$st.exit 2>/dev/null || tail -n 1 bdc/results/$TAG/raw/progress.log" 2>/dev/null || echo "?")
      echo "[$st] $st_state"
      case "$st_state" in [0-9]*) break ;; esac
    done
    [ "$st_state" = PREEMPTED ] && { echo "[$st] preempted"; recover || exit 1; continue; }
    break
  done
  ssh_vm "cd bdc && cp -f run_$st.log results/$TAG/ 2>/dev/null; true"
  pull_results || echo "!! copying the results of stage $st failed (they stay on the VM)"
done

pull_results
echo "results in $ROOT/results/$TAG"

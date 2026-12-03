#!/bin/sh
# Runs on the cloud VM (host side), called by scripts/gcp_run.sh:   sh scripts/cloud/vm_stage.sh build|STAGE
# Environment: MODE (native|docker), TAG, ARCH, GPU (1|0). The source tree is ~/bdc.
cd "$HOME/bdc" || exit 1
MODE=${MODE:-native}; TAG=${TAG:-a100}; ARCH=${ARCH:-sm_80}; GPU=${GPU:-1}
if [ "$1" = build ]; then
  CMD="sh scripts/build_linux.sh $ARCH build/linux"
elif [ "$1" = manycore ] || [ "$1" = gpubit ] || [ "$1" = laqr0_full ] || [ "${1#mcdiag}" != "$1" ]; then
  # mcdiag_nb0, mcdiag1p_nb0: automatic NUMA balancing off for the whole VM from here on (run them last; the stage records the value)
  # manycore too: with automatic NUMA balancing on, the unpinned pool threads of a long-lived process stay on the NUMA node of
  # the main thread and the other socket is idle (results/cpu_n2_128/raw/mcdiag1p*)
  case "$1" in *_nb0|manycore) sudo sysctl -w kernel.numa_balancing=0 ;; esac
  CMD="bash scripts/cloud/stages.sh $TAG $1"   # comparison stages of scripts/cloud/stages.sh
elif [ "${1#hp_}" != "$1" ]; then
  CMD="bash scripts/cloud/hostapi.sh $TAG $1"   # host-interface job stages
elif [ "${1#sar_}" != "$1" ]; then
  CMD="bash scripts/cloud/sar_stages.sh $TAG $1"   # vendor-baseline stages (scripts/cloud/VENDOR_RUNS.md)
elif [ "${1#pf_}" != "$1" ]; then
  CMD="bash scripts/profile/run_profile.sh $TAG ${1#pf_}"   # profiling-job stages (setup ncu anomaly anomaly2 plan phase energy mkl)
else
  CMD="sh scripts/run_gpu_benchmarks.sh $TAG $1"
fi
if [ "$MODE" = docker ]; then
  GPUARG=""
  if [ "$GPU" = 1 ]; then
    # A systemd reload on the host (unattended upgrades) can take the GPU away from a running container unless the
    # device nodes are passed explicitly as well; the apt timers are also stopped for the life of the VM.
    sudo systemctl stop apt-daily.timer apt-daily-upgrade.timer unattended-upgrades >/dev/null 2>&1
    GPUARG="--gpus all"
    for d in /dev/nvidia0 /dev/nvidia1 /dev/nvidiactl /dev/nvidia-uvm /dev/nvidia-uvm-tools; do
      [ -e "$d" ] && GPUARG="$GPUARG --device $d"
    done
  fi
  exec sudo docker run --rm $GPUARG --cap-add=SYS_ADMIN -e ARCH="$ARCH" -e NOGPU=$([ "$GPU" = 1 ] && echo 0 || echo 1) -v "$HOME/bdc:/work/batched-dgeev-cuda" -w /work/batched-dgeev-cuda batched-dgeev $CMD
else
  PATH=/usr/local/cuda/bin:$PATH
  NOGPU=$([ "$GPU" = 1 ] && echo 0 || echo 1)
  export PATH ARCH NOGPU
  command -v g++ >/dev/null || { sudo apt-get update -qq >/dev/null 2>&1; sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq g++ >/dev/null 2>&1; }
  exec $CMD
fi

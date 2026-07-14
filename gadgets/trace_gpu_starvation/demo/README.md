# GPU-starvation demo workload

A frame-by-frame video-inference workload that reproduces **GPU
starvation** — a process holds GPU memory while the GPU sits idle because
a CPU thread is stuck doing preprocessing. It exercises both
[`trace_gpu_starvation`](../README.md) and
[`profile_cpu --gpu-idle-only`](../../profile_cpu/README.md).

`video_frame_inference.py` has three modes:

| Mode | Behaviour | What the gadget shows |
|---|---|---|
| `bad` | Sequential: CPU preprocess → GPU infer, one frame at a time. GPU idle ~320 ms/frame. | Fires; stack points at `cv2.resize` / numpy. |
| `good` | Pipelined with a CUDA stream: CPU preps frame N+1 while GPU runs frame N. | Stays quiet (control case). |
| `threaded` | A prep thread feeds an inference thread via a queue. | Two stacks: the blocking `queue.get` (inference thread) and `cv2.resize` (prep thread, the real bottleneck). |

`N_FRAMES` (env var) sets how many frames to process; `0` loops forever so
the gadget has time to observe the workload. The pod manifests default to
`0`.

## Build and push the image

The workload needs a GPU-enabled node, so it is packaged as a container
image and run on the cluster. Set `CONTAINER_REPO` to your registry, then
build and push:

```bash
export CONTAINER_REPO=your-registry.example.com   # e.g. an ACR or ghcr namespace
docker build -t $CONTAINER_REPO/workload/gpu-starvation-demo:latest \
    gadgets/trace_gpu_starvation/demo
docker push $CONTAINER_REPO/workload/gpu-starvation-demo:latest
```

## Run on the cluster

The pod manifest references the image as
`$CONTAINER_REPO/workload/gpu-starvation-demo:latest`. Substitute your
registry (Kubernetes does not expand environment variables in manifests)
and apply:

```bash
envsubst < gadgets/trace_gpu_starvation/demo/video-frame-inference.yaml | kubectl apply -f -
```

This starts three pods (`gpu-starvation-bad`, `gpu-starvation-good`,
`gpu-starvation-threaded`), each requesting one GPU and looping forever.
Run only the one you need by editing the manifest, or apply all three and
compare. Follow a pod's per-frame timing with:

```bash
kubectl logs -f gpu-starvation-bad
```

Clean up when finished:

```bash
kubectl delete -f gadgets/trace_gpu_starvation/demo/video-frame-inference.yaml
```

## Observe with the gadgets

With Inspektor Gadget deployed on the cluster (see
[ig-gpu-instructions](https://github.com/inspektor-gadget/ig-gpu-instructions)),
watch the starving thread and its stack:

```bash
# Tracer: one event per stall window
kubectl gadget run trace_gpu_starvation:latest \
    --collect-ustack --collect-otel-stack --symbolizers otel-ebpf-profiler

# Profiler: duration-weighted flamegraph to Pyroscope/Grafana
kubectl gadget run profile_cpu:latest --gpu-idle-only \
    --collect-ustack --collect-otel-stack --symbolizers otel-ebpf-profiler
```

Against `gpu-starvation-bad` the gadgets attribute the wasted CPU to the
`cv2.resize` / numpy preprocessing path; against `gpu-starvation-good`
they stay quiet because the GPU is kept busy. Python source lines from both
`trace_gpu_starvation` and `profile_cpu --gpu-idle-only` require
`--collect-otel-stack --symbolizers otel-ebpf-profiler` and the IG DaemonSet
running with `hostPID=true`; without those flags they still resolve native
(C/C++, numpy) frames from symbol tables.

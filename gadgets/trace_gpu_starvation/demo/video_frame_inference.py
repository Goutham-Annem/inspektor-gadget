#!/usr/bin/env python3
"""
GPU starvation demo: frame-by-frame video inference.

Usage:
  python video_frame_inference.py bad       # sequential (GPU starves)
  python video_frame_inference.py good      # pipelined (GPU + CPU overlap)
  python video_frame_inference.py threaded  # bad, 2-thread version

All modes print a periodic timing report (windowed average of per-frame CPU
preprocessing time and GPU inference time) so the stall-duration assumptions
can be validated. Environment variables:
  N_FRAMES      number of frames to process (0 = loop forever; default 60)
  REPORT_EVERY  print the timing report every N frames (0 = only final; default 20)

Requires: torch, torchvision, numpy, opencv-python (cv2)
A GPU is NOT required: in no-GPU mode, replace .cuda() with .cpu()
and the demo still shows the scheduling pattern.
"""
import sys
import time
import threading
import queue
import os
import itertools

import cv2
import numpy as np
import torch
import torchvision.models as models

FRAME_W, FRAME_H = 1920, 1080      # Full HD — makes CPU work realistically heavy
BATCH = 1
# Number of frames to process. Overridable via the N_FRAMES env var so the
# containerized demo can run long enough to be observed (0 = loop forever).
N_FRAMES = int(os.environ.get("N_FRAMES", "60"))
# How often (in frames) to print the running CPU/GPU timing report. Set to 0
# to disable periodic reports (only the final summary is printed).
REPORT_EVERY = int(os.environ.get("REPORT_EVERY", "20"))
INPUT_SIZE = 224

model = models.resnet50(weights=None)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device).eval()

# ── helpers ──────────────────────────────────────────────────────────────────

def frame_range(n):
    """range(n), or an endless counter when n == 0 (containerized demo)."""
    return itertools.count() if n == 0 else range(n)

class Stats:
    """Accumulates per-frame CPU-preprocess and GPU-infer times and prints a
    windowed running average, so timing can be validated even when the demo
    loops forever (N_FRAMES=0). Call add() per frame and report() at the end."""

    def __init__(self, label):
        self.label = label
        self.n = 0
        self._cpu_ms = []
        self._gpu_ms = []

    def add(self, cpu_ms, gpu_ms):
        self.n += 1
        self._cpu_ms.append(cpu_ms)
        self._gpu_ms.append(gpu_ms)
        if REPORT_EVERY and self.n % REPORT_EVERY == 0:
            self.report()

    def report(self):
        if not self._cpu_ms:
            return
        cpu = sum(self._cpu_ms) / len(self._cpu_ms)
        gpu = sum(self._gpu_ms) / len(self._gpu_ms)
        window = len(self._cpu_ms)
        print(f"  [{self.label}] frame {self.n} "
              f"(avg over last {window}): "
              f"CPU preprocess {cpu:.1f}ms | GPU infer {gpu:.1f}ms | "
              f"GPU idle ~{cpu:.0f}ms/frame", flush=True)
        # Windowed average: drop the samples we just reported.
        self._cpu_ms.clear()
        self._gpu_ms.clear()

def gpu_events():
    """A (start, end) CUDA event pair for accurate GPU timing, or (None, None)
    when running CPU-only."""
    if device == "cuda":
        return (torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True))
    return None, None

def gpu_elapsed_ms(start_ev, end_ev, wall_start):
    """Elapsed GPU time in ms: CUDA-event based on GPU, wall-clock fallback
    otherwise. wall_start is a time.perf_counter() taken before the CPU-only
    run so the fallback can measure it."""
    if device == "cuda":
        return start_ev.elapsed_time(end_ev)
    return (time.perf_counter() - wall_start) * 1000

def fake_decode():
    """Simulate decoding one frame from a video stream."""
    return np.random.randint(0, 256, (FRAME_H, FRAME_W, 3), dtype=np.uint8)

def cpu_preprocess(frame: np.ndarray) -> np.ndarray:
    """
    Heavy CPU preprocessing: multi-step resize + color convert + normalize.
    Intentionally realistic: cv2.resize on a full-HD frame + float conversion
    + per-channel normalization takes ~200-500 ms on a single CPU thread.
    """
    # Resize to model input
    small = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE),
                       interpolation=cv2.INTER_LANCZOS4)
    # BGR → RGB, float32, normalize
    rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    return ((rgb - mean) / std).transpose(2, 0, 1)   # CHW

def to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr).unsqueeze(0).to(device)

# ── bad: sequential ───────────────────────────────────────────────────────────

def bad_sequential(n=N_FRAMES):
    """
    Anti-pattern: CPU preprocessing blocks next GPU kernel launch.
    The GPU sits idle while the CPU preprocesses each frame.
    trace_gpu_starvation will fire here: stack points at cv2.resize / numpy.

    Prints per-frame timing so we can verify stall duration matches expectations
    (must be >> 320ms to be detectable by the gadget with default settings).
    """
    print("[BAD] Sequential: CPU preprocess → GPU infer, one frame at a time")
    stats = Stats("bad")
    for i in frame_range(n):
        raw = fake_decode()

        # === GPU is IDLE here — this is what the gadget detects ===
        t0 = time.perf_counter()
        arr = cpu_preprocess(raw)
        cpu_ms = (time.perf_counter() - t0) * 1000
        # ===========================================================

        tensor = to_tensor(arr)
        start_ev, end_ev = gpu_events()
        gpu_wall = time.perf_counter()
        if device == "cuda":
            start_ev.record()
        with torch.no_grad():
            _ = model(tensor)
        if device == "cuda":
            end_ev.record()
            torch.cuda.synchronize()
        gpu_ms = gpu_elapsed_ms(start_ev, end_ev, gpu_wall)

        stats.add(cpu_ms, gpu_ms)
    stats.report()

# ── bad: two-thread version (scenario 2) ─────────────────────────────────────

def bad_threaded(n=N_FRAMES):
    """
    Anti-pattern: inference thread (which holds GPU memory) blocks on a queue
    while the prep thread does CPU work. Two distinct stacks appear:
      - inference thread: futex_wait / queue.get  (blocking)
      - prep thread:      cv2.resize / numpy       (actual bottleneck)
    """
    print("[BAD] Threaded: prep thread feeds inference thread via queue")
    stats = Stats("threaded")
    q = queue.Queue(maxsize=2)

    def prep_worker():
        for _ in frame_range(n):
            # Time the CPU preprocessing in the prep thread and hand the
            # measurement to the consumer alongside the tensor.
            t0 = time.perf_counter()
            arr = cpu_preprocess(fake_decode())
            cpu_ms = (time.perf_counter() - t0) * 1000
            q.put((arr, cpu_ms))
        q.put(None)

    t = threading.Thread(target=prep_worker, daemon=True)
    t.start()

    while True:
        item = q.get()    # ← inference thread blocks here (futex)
        if item is None:
            break
        arr, cpu_ms = item
        tensor = to_tensor(arr)
        start_ev, end_ev = gpu_events()
        gpu_wall = time.perf_counter()
        if device == "cuda":
            start_ev.record()
        with torch.no_grad():
            _ = model(tensor)
        if device == "cuda":
            end_ev.record()
            torch.cuda.synchronize()
        gpu_ms = gpu_elapsed_ms(start_ev, end_ev, gpu_wall)
        stats.add(cpu_ms, gpu_ms)
    t.join()
    stats.report()

# ── good: pipelined ───────────────────────────────────────────────────────────

def good_pipelined(n=N_FRAMES):
    """
    Best practice: GPU processes frame N while CPU preprocesses frame N+1.
    Uses a CUDA stream so cudaLaunchKernel is async.
    trace_gpu_starvation should NOT fire: GPU is busy while CPU preps.
    """
    print("[GOOD] Pipelined: GPU and CPU work in parallel across frames")
    if device != "cuda":
        print("  (no CUDA — running CPU-only pipeline; overlap not demonstrated)")
        bad_sequential(n)
        return

    stats = Stats("good")
    stream = torch.cuda.Stream()
    frames = iter(frame_range(n))

    # Prime: preprocess first frame
    current = to_tensor(cpu_preprocess(fake_decode()))

    for _ in frames:
        # Start GPU on current frame (async). CUDA events recorded on the
        # stream measure pure GPU compute time without serializing the overlap.
        start_ev, end_ev = gpu_events()
        with torch.cuda.stream(stream):
            start_ev.record(stream)
            with torch.no_grad():
                _ = model(current)
            end_ev.record(stream)

        # CPU preps NEXT frame while GPU runs (overlap!)
        t0 = time.perf_counter()
        nxt = to_tensor(cpu_preprocess(fake_decode()))
        cpu_ms = (time.perf_counter() - t0) * 1000

        # Wait for GPU result before advancing
        stream.synchronize()
        gpu_ms = start_ev.elapsed_time(end_ev)
        stats.add(cpu_ms, gpu_ms)
        current = nxt
    stats.report()

# ── main ──────────────────────────────────────────────────────────────────────

MODES = {"bad": bad_sequential, "good": good_pipelined, "threaded": bad_threaded}

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "bad"
    if mode not in MODES:
        print(f"Usage: {sys.argv[0]} {'|'.join(MODES)}")
        sys.exit(1)
    t0 = time.time()
    MODES[mode]()
    print(f"Done in {time.time()-t0:.1f}s")

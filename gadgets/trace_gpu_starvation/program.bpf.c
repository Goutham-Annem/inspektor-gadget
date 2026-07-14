// SPDX-License-Identifier: GPL-2.0
/* Copyright (c) 2026 The Inspektor Gadget authors */

/*
 * trace_gpu_starvation: detect threads that burn CPU while the GPU their
 * process owns sits idle.
 *
 * Hook: kprobe/finish_task_switch. This scheduler function runs just after
 * a context switch, in the context of the INCOMING task (current == next),
 * and receives the outgoing task (prev) as its first argument.
 *
 * Why a kprobe and not the sched_switch tracepoint: the whole point of this
 * gadget is to symbolize Python (and other high-level) user stacks via IG's
 * OTel eBPF-profiler integration. That integration reaches the OTel unwinder
 * through a bpf_tail_call into a BPF_PROG_TYPE_KPROBE program, and
 * bpf_tail_call requires the caller and callee to share the same program
 * type. Only kprobe-family programs (kprobe/kretprobe/uprobe/uretprobe) can
 * therefore obtain OTel stacks; perf_event and tracepoint/tp_btf programs
 * cannot. finish_task_switch is a plain (non-NOKPROBE) kernel function, so a
 * kprobe on it gives us both scheduler visibility and OTel-capable stacks.
 *
 * Because OTel always symbolizes `current`, and at finish_task_switch that is
 * the incoming task, we capture the user stack at schedule-IN (when the
 * thread is current, so the unwind is valid) and accumulate its on-CPU
 * duration at schedule-OUT (when the same thread later reappears as prev).
 * The stack captured at schedule-in is the resume PC of exactly the slice we
 * then measure -- for an involuntarily-preempted CPU-bound loop this is the
 * hot loop, which is what we want to attribute.
 *
 * struct gpu_pid_metrics_aggregated / struct gpu_meta are copied verbatim
 * from include/gadget/gpu_types.h (GPU_SCHEMA_VERSION 1). Consumers reference
 * the bridge's pinned maps with __uint(pinning, LIBBPF_PIN_BY_NAME).
 */

#include <vmlinux.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_core_read.h>
#include <bpf/bpf_tracing.h>

#include <gadget/types.h>
#include <gadget/common.h>
#include <gadget/filter.h>
#include <gadget/macros.h>
#include <gadget/buffer.h>
#include <gadget/user_stack_map.h>
#include <gadget/kernel_stack_map.h>

/* ---- bridge schema + pinned maps (shared with the other GPU gadgets) ---- */

#define GPU_BRIDGE_WANT_PER_PID
#define GPU_BRIDGE_WANT_META
#include <gadget/gpu_bridge_maps.h>

/* ---- params ---- */

const volatile __u64 min_idle_ms = 200;
GADGET_PARAM(min_idle_ms);

const volatile __u64 min_gpu_mem_bytes = 1;
GADGET_PARAM(min_gpu_mem_bytes);

const volatile __u64 stale_threshold_ms = 300;
GADGET_PARAM(stale_threshold_ms);

const volatile bool collect_kstack = false;
GADGET_PARAM(collect_kstack);

/* collect_ustack is declared by <gadget/user_stack_map.h>. */

/* Emit at most one event per second per thread. */
#define EMIT_WINDOW_NS (1000ULL * 1000ULL * 1000ULL)

/* ---- gadget state ---- */

struct oncpu_info {
	__u64 start_ns; /* schedule-in timestamp (CLOCK_BOOTTIME) */
	__u8 gated; /* 1 if proc+ustack below were captured */
	__u8 _pad[7];
	struct gadget_process proc;
	struct gadget_user_stack ustack;
};

struct thread_accum {
	__u64 window_start_ns;
	__u64 cpu_time_ns;
	__u32 hit_count;
};

struct event {
	gadget_timestamp timestamp_raw;
	struct gadget_process proc;

	struct gadget_user_stack ustack;
	gadget_kernel_stack kstack_raw;

	__u64 cpu_time_ns; /* on-CPU time accumulated while GPU idle, this window */
	__u64 idle_ns; /* GPU idle duration for this PID at emit time */
	__u32 hit_count; /* context-switch hits in this window */
};

/* Per-CPU scratch for struct oncpu_info: it is far too large for the 512-byte
 * BPF stack, and gadget_get_user_stack() calls a noinline tail-call helper
 * that tightens the per-frame limit further. Build the value here, then copy
 * into the oncpu map. See profile_cuda/program.bpf.c for the same pattern.
 */
struct {
	__uint(type, BPF_MAP_TYPE_PERCPU_ARRAY);
	__uint(max_entries, 1);
	__type(key, __u32);
	__type(value, struct oncpu_info);
} tmp_oncpu SEC(".maps");

/* Per-thread on-CPU state, keyed by thread pid. LRU_HASH so leaked entries
 * (thread died mid-slice, before its schedule-out) are eventually evicted;
 * a sched_process_exit cleanup handles the common case promptly.
 */
struct {
	__uint(type, BPF_MAP_TYPE_LRU_HASH);
	__uint(max_entries, 16384);
	__type(key, __u32); /* thread pid */
	__type(value, struct oncpu_info);
} oncpu SEC(".maps");

/* Per-thread emit gate, keyed by thread pid. */
struct {
	__uint(type, BPF_MAP_TYPE_LRU_HASH);
	__uint(max_entries, 16384);
	__type(key, __u32); /* thread pid */
	__type(value, struct thread_accum);
} accum SEC(".maps");

GADGET_TRACER_MAP(events, 1024 * 256);
GADGET_TRACER(gpu_starvation, events, event);

/* Does tgid currently hold at least min_gpu_mem_bytes of GPU memory, with
 * fresh bridge data? Fills *gm_out and *idle_out when true.
 */
static __always_inline bool
gpu_holder(__u32 tgid, __u64 now, struct gpu_pid_metrics_aggregated **gm_out,
	   __u64 *idle_out)
{
	struct gpu_pid_metrics_aggregated *gm =
		gpu_pid_holder(tgid, min_gpu_mem_bytes);
	if (!gm)
		return false;

	struct gpu_meta *meta = gpu_meta_fresh(now, stale_threshold_ms);
	if (!meta)
		return false;

	/* Convert the NVML wall-clock (CLOCK_REALTIME) last-active timestamp to
	 * CLOCK_BOOTTIME. clock_offset_ns = realtime - boottime is always > 0,
	 * so the (u64) cast is safe two's-complement subtraction and avoids the
	 * u64/s64 promotion pitfall. If the PID was never seen active,
	 * last_active_realtime_ns is 0 and idle spans the whole uptime.
	 */
	__u64 last_active_boot =
		gm->last_active_realtime_ns - (__u64)meta->clock_offset_ns;
	if (gm->last_active_realtime_ns == 0)
		last_active_boot = 0;

	*gm_out = gm;
	*idle_out = now - last_active_boot;
	return true;
}

SEC("kprobe/finish_task_switch")
int BPF_KPROBE(ig_finish_task_switch, struct task_struct *prev)
{
	__u64 now = bpf_ktime_get_boot_ns();
	__u32 zero = 0;

	/* ---- (A) schedule-OUT: account the slice prev just ran ---- */
	__u32 prev_pid = BPF_CORE_READ(prev, pid);
	struct oncpu_info *oi = bpf_map_lookup_elem(&oncpu, &prev_pid);
	if (oi) {
		__u64 duration = now - oi->start_ns;
		__u32 prev_tgid = BPF_CORE_READ(prev, tgid);

		struct gpu_pid_metrics_aggregated *gm;
		__u64 idle_ns;
		if (oi->gated && gpu_holder(prev_tgid, now, &gm, &idle_ns) &&
		    idle_ns >= min_idle_ms * 1000000ULL) {
			/* Starvation confirmed for this slice. Accumulate into
			 * the per-thread window and emit at most 1/s.
			 */
			struct thread_accum *ta =
				bpf_map_lookup_elem(&accum, &prev_pid);
			if (!ta) {
				struct thread_accum init = {
					.window_start_ns = now,
					.cpu_time_ns = duration,
					.hit_count = 1,
				};
				bpf_map_update_elem(&accum, &prev_pid, &init,
						    BPF_ANY);
			} else {
				ta->cpu_time_ns += duration;
				ta->hit_count += 1;

				if (now - ta->window_start_ns >=
				    EMIT_WINDOW_NS) {
					struct event *ev = gadget_reserve_buf(
						&events, sizeof(*ev));
					if (ev) {
						ev->timestamp_raw = now;
						ev->proc = oi->proc;
						ev->ustack = oi->ustack;
						ev->kstack_raw =
							collect_kstack ?
								gadget_get_kernel_stack(
									ctx) :
								-1;
						ev->cpu_time_ns =
							ta->cpu_time_ns;
						ev->idle_ns = idle_ns;
						ev->hit_count = ta->hit_count;
						gadget_submit_buf(ctx, &events,
								  ev,
								  sizeof(*ev));
					}
					/* Reset the window. */
					ta->window_start_ns = now;
					ta->cpu_time_ns = 0;
					ta->hit_count = 0;
				}
			}
		}
		bpf_map_delete_elem(&oncpu, &prev_pid);
	}

	/* ---- (B) schedule-IN: current == next ---- */
	__u64 pid_tgid = bpf_get_current_pid_tgid();
	__u32 next_pid = (__u32)pid_tgid;
	__u32 next_tgid = pid_tgid >> 32;
	if (next_pid == 0) /* swapper/idle */
		return 0;

	struct oncpu_info *ni = bpf_map_lookup_elem(&tmp_oncpu, &zero);
	if (!ni)
		return 0;
	ni->start_ns = now;
	ni->gated = 0;

	/* Capture the stack for any GPU-holding thread with fresh data. The
	 * idle threshold is deliberately NOT required here: it is re-checked at
	 * schedule-out (idle only grows), so capturing unconditionally for GPU
	 * holders avoids missing a thread whose GPU went idle mid-slice. GPU
	 * holders are few, so this is cheap.
	 */
	struct gpu_pid_metrics_aggregated *gm;
	__u64 idle_ns;
	if (!gadget_should_discard_data_current() &&
	    gpu_holder(next_tgid, now, &gm, &idle_ns)) {
		ni->gated = 1;
		gadget_process_populate(&ni->proc);
		gadget_get_user_stack(ctx, &ni->ustack);
	}

	bpf_map_update_elem(&oncpu, &next_pid, ni, BPF_ANY);
	return 0;
}

/* Clean up per-thread state promptly on thread exit (LRU eviction is the
 * backstop for the rare case a thread dies between schedule-in and its next
 * schedule-out).
 */
SEC("tracepoint/sched/sched_process_exit")
int trace_sched_process_exit(void *ctx)
{
	__u32 pid = (__u32)bpf_get_current_pid_tgid();
	bpf_map_delete_elem(&oncpu, &pid);
	bpf_map_delete_elem(&accum, &pid);
	return 0;
}

char LICENSE[] SEC("license") = "GPL";

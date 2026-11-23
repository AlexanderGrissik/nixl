# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""BF16 zero-copy correctness: thresholds, borrowed slots and retained graphs.

Launch one invocation per node with node-level WORLD_SIZE/RANK and MASTER_ADDR/MASTER_PORT,
with one worker per selected GPU. Hardware discovery determines the NVLink domains.
A multi-domain allocation additionally checks direct/hybrid graph reuse.
"""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist
from buffer_setup import rank_coordinates
from test_elastic_ep import (
    Case,
    GraphCase,
    check_dispatch,
    init_test_environment,
)

from nixl.runtime.ep import ElasticBuffer
from nixl.runtime.ep.utils.nixl_bootstrap import NixlBootstrap


class ZeroCopyCase(Case):
    def __init__(self, buffer, args, counts, slot=0, one_receiver=False):
        super().__init__(buffer, args)
        self.counts, self.slot, self.one_receiver = counts, slot, one_receiver

    def num_tokens_of(self, world_rank):
        return self.counts[world_rank]

    def dispatch_kwargs(self, do_cpu_sync):
        return dict(super().dispatch_kwargs(do_cpu_sync), zero_copy_slot=self.slot)

    def routing(self, phase_idx, world_rank, phase):
        indices, weights = super().routing(phase_idx, world_rank, phase)
        if self.one_receiver:
            indices[:] = (
                torch.arange(self.num_topk) + phase[0] * self.buffer.num_experts_per_rank
            )
            weights.fill_(1 / self.num_topk)
        return indices, weights


def dispatch_checked(case, phase_idx, phase):
    indices, weights = case.routing(phase_idx, case.buffer.world_rank, phase)
    result = case.buffer.dispatch(
        case.payload(case.payload_indices(case.buffer.world_rank)),
        indices,
        weights,
        **case.dispatch_kwargs(do_cpu_sync=True),
    )
    torch.cuda.synchronize()
    expected = case.expected_receive(phase, lambda src: case.routing(phase_idx, src, phase))
    check_dispatch(case, phase, expected, *result[:4], "zero-copy eager", do_cpu_sync=True)
    return result[:4]


def combine_checked(case, result, phase):
    _, indices, _, handle = result
    x = case.combine_input(handle.recv_src_metadata[:, 0], indices)
    combined, _ = case.buffer.combine(x, handle)
    torch.cuda.synchronize()
    assert torch.equal(
        combined, case.combine_reference(phase, handle.topk_idx)
    ), "combine mismatch"


@torch.inference_mode()
def worker(local_rank, num_local_ranks, args):
    num_nodes = int(os.getenv("WORLD_SIZE", "1"))
    node_rank = int(os.getenv("RANK", "0"))
    assert num_nodes > 0 and 0 <= node_rank < num_nodes
    rank = node_rank * num_local_ranks + local_rank
    size = num_nodes * num_local_ranks
    init_test_environment(local_rank, rank, args.seed)
    store = dist.TCPStore(
        os.getenv("MASTER_ADDR", "127.0.0.1"),
        int(os.getenv("MASTER_PORT", "8361")),
        world_size=size,
        is_master=rank == 0,
        timeout=timedelta(seconds=args.store_timeout_secs),
    )
    cohort = NixlBootstrap(store, rank, size, timeout_seconds=args.store_timeout_secs)

    def barrier():
        torch.cuda.synchronize()
        cohort.barrier("zero-copy")

    args.num_experts = 2 * size
    buffer = ElasticBuffer(
        world_rank=rank,
        max_num_scaleout_ranks=cohort.num_scaleout_ranks,
        max_num_scaleup_ranks=cohort.num_scaleup_ranks,
        store=store,
        num_max_tokens_per_rank=args.num_tokens,
        hidden=args.hidden,
        num_topk=args.num_topk,
        num_experts_per_rank=2,
        num_launch_sms=args.num_sms,
        num_zero_copy_slots=2,
        explicitly_destroy=True,
        num_cpu_timeout_secs=args.num_cpu_timeout_secs,
        num_gpu_timeout_secs=args.num_gpu_timeout_secs,
    )
    full = list(cohort.world_ranks)
    buffer.connect_ranks(cohort.peers, timeout_secs=args.store_timeout_secs)
    barrier()
    buffer.set_active_ranks(full)
    barrier()
    direct = [
        r for r in full
        if rank_coordinates(buffer, r)[0] == rank_coordinates(buffer)[0]
    ]

    def activate(phase):
        buffer.barrier(with_cpu_sync=True)
        barrier()
        buffer.set_active_ranks(phase)
        barrier()

    activate(direct)
    assert buffer._get_mode() == "direct"
    for batch in (1024, 1025, 4096):
        case = ZeroCopyCase(buffer, args, {r: batch for r in full})
        first = dispatch_checked(case, 0, direct)
        combine_checked(case, first, direct)
        first_tensors = (*first[:3], first[3].recv_src_metadata)
        snapshots = [tensor.clone() for tensor in first_tensors]

        case.slot = 1
        second = dispatch_checked(case, 1, direct)
        combine_checked(case, second, direct)
        assert first[0].data_ptr() != second[0].data_ptr(), "output slots alias"
        for tensor, snapshot in zip(first_tensors, snapshots):
            assert torch.equal(tensor, snapshot), "slot 1 overwrote a live slot 0 value"
        combine_checked(case, first, direct)

        case.slot = 0
        third = dispatch_checked(case, 2, direct)
        combine_checked(case, third, direct)
        assert (third[0].data_ptr() == first[0].data_ptr()) == (
            batch > 1024
        ), "wrong slot eligibility"
        barrier()

    # Mixed input lengths fall back collectively; the second case has zero-token sources and receivers.
    for short_batch, one_receiver in ((1024, False), (0, True)):
        counts = {
            r: (1025 if rank_coordinates(buffer, r)[1] % 2 == 0 else short_batch)
            for r in full
        }
        case = ZeroCopyCase(buffer, args, counts, one_receiver=one_receiver)
        result = dispatch_checked(case, 3, direct)
        combine_checked(case, result, direct)
        if one_receiver and buffer.world_rank != direct[0]:
            assert result[3].num_recv_tokens == 0
        barrier()

    capture_phases = {r: full for r in full}
    graphs = []
    for slot in (0, 1):
        case = ZeroCopyCase(buffer, args, {r: 1025 for r in full}, slot=slot)
        graph = GraphCase(case, full, capture_phases, barrier)
        graph.capture()
        graphs.append(graph)
    phases = [direct, full, direct] if cohort.num_scaleout_ranks > 1 else [direct]
    for phase in phases:
        activate(phase)
        for slot, graph in enumerate(graphs):
            graph.replay_and_check(phase, f"slot {slot}, {buffer._get_mode()}")
        graphs[0].check(phase, "slot 0 after slot 1 replay", num_replays=2)
        barrier()
    for graph in graphs:
        graph.release()

    if cohort.num_scaleout_ranks > 1:
        activate(full)
        graph = GraphCase(
            ZeroCopyCase(buffer, args, {r: 1025 for r in full}),
            full,
            capture_phases,
            barrier,
        )
        graph.capture()
        graph.replay_and_check(full, "hybrid capture")
        activate(direct)
        graph.replay_and_check(direct, "hybrid capture replayed direct")
        graph.release()

    activate(full)
    buffer.destroy()
    barrier()
    if rank == 0:
        print(
            f"Zero-copy correctness passed on {size} GPUs / {cohort.num_scaleout_ranks} domains",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-processes", type=int, default=4)
    parser.add_argument("--num-sms", type=int, default=24)
    parser.add_argument("--store-timeout-secs", type=int, default=300)
    parser.add_argument("--num-cpu-timeout-secs", type=int, default=100)
    parser.add_argument("--num-gpu-timeout-secs", type=int, default=100)
    parser.set_defaults(
        num_tokens=4096,
        hidden=256,
        num_topk=2,
        seed=0,
        hot_rank_fraction=0.0,
        dtype="bf16",
    )
    args = parser.parse_args()
    torch.multiprocessing.spawn(
        worker, args=(args.num_processes, args), nprocs=args.num_processes
    )

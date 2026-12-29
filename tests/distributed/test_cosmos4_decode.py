# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run the four-kernel pipeline on actual NVLink TP groups."""

from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp


def _worker(rank: int, tp: int, rendezvous: str) -> None:
    from tests.kernels.cosmos4_inputs import experts
    from vllm.models.cosmos4.nvidia.specialized_decode.runtime import Pipeline
    from vllm.models.cosmos4.nvidia.specialized_decode.shapes import LayerInputs
    from vllm.models.cosmos4.nvidia.specialized_decode.weights import (
        AttentionWeights,
        LayerWeights,
        front_weights,
    )

    torch.accelerator.set_device_index(rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=tp)
    try:
        with torch.device("cuda"):
            query, shared = 8192 // tp, 1536 // tp
            bf = torch.bfloat16
            # Attention is zero. K2 must gather all latent shards and break
            # 512 equal routing scores by ascending expert id.
            gamma = torch.ones(4096, dtype=bf)
            norm = torch.ones(128, dtype=bf)
            attention = AttentionWeights(
                torch.zeros(query + 256, 4096, dtype=bf),
                gamma,
                norm,
                norm,
                torch.zeros(query // 128),
                True,
            )
            lat = torch.eye(2048, 4096, dtype=bf)
            up = torch.eye(shared, 4096, dtype=bf)
            fw = front_weights(torch.zeros(512, 4096, dtype=bf), lat, up, up, rank, tp)
            o = torch.zeros(4096, query, dtype=bf)
            bias = torch.zeros(512)
            latent_up = lat.T.chunk(tp, dim=1)[rank].contiguous()
            # Put the shared projection in its own hidden channels.
            down = torch.zeros(4096, shared, dtype=bf)
            down[2048 + rank * shared : 2048 + (rank + 1) * shared].fill_diagonal_(1)
            w = LayerWeights(
                attention,
                (o, fw, gamma, bias),
                experts(tp),
                gamma[:2048],
                latent_up,
                down,
            )
            pipeline = Pipeline([w], dist.group.WORLD, rank)
            for q in (1, 8):
                shape = (1, q)
                positions = torch.arange(q)
                kv = torch.zeros(1, 32, 2, 128, dtype=bf)
                data = LayerInputs(
                    positions,
                    kv,
                    torch.zeros(1, 1, dtype=torch.int32),
                    torch.tensor([q], dtype=torch.int32),
                    positions,
                )
                x = torch.ones(q, 4096, dtype=bf)
                pipeline.prepare(shape)
                pipeline(x, shape, [data])
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = pipeline(x, shape, [data])
                layer = pipeline.graphs[shape][0]
                case = layer.front.case if q == 1 else layer.case
                # Cross more than one full cycle of scratch and multicast slots.
                for i in range(12):
                    start = 16 * (i % 2)
                    bias.zero_()
                    if start:
                        bias[16:32] = 1
                    graph.replay()
                    ids = torch.arange(start, start + 16, dtype=torch.int32)
                    assert torch.equal(case[2].view(q, 16), ids.expand(q, -1))
                    assert torch.all(case[3] == 2.5 / 16)
                    assert torch.all(case[0].view(torch.float8_e4m3fn).float() == 256)
                    assert torch.all(case[1] == 1 / 256)
                    expected = x.clone()
                    expected[:, :2048] += -1 if start else 1
                    expected[:, 2048:3584] += torch.nn.functional.silu(x[:, 2048:3584])
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tp", [4, 8])
def test_ultra_replay(tmp_path: Path, tp: int) -> None:
    if (
        not torch.cuda.is_available()
        or torch.accelerator.device_count() < tp
        or torch.cuda.get_device_capability()
        not in (
            (10, 0),
            (10, 3),
        )
    ):
        pytest.skip("Requires a Blackwell NVLink multicast group")
    mp.spawn(_worker, args=(tp, (tmp_path / "rdzv").as_uri()), nprocs=tp)

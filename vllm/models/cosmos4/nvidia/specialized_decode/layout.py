# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP mailbox layout. Offsets are in 32-bit words unless converted to bytes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

Mailbox = tuple[
    "torch.Tensor", int, Any
]  # Local storage, multicast pointer, rendezvous handle.

EMPTY = -(
    2**31
)  # Two BF16 zeros, the high one negative. Publishers canonicalize signed zero.
# Two scratch banks and three multicast slots repeat every six launches.
# K2 retains high digits so the harness can count graph replays.
TP_SLOTS = 3
EPOCH_CYCLE = 2 * TP_SLOTS
EPOCH_PERIOD = EPOCH_CYCLE * 1_000_000


class MailboxLayout:
    """Per-token strides. Separate latent gather and per-rank reduction slices."""

    def __init__(self, tp: int) -> None:
        if tp not in (4, 8):
            raise ValueError("Ultra decode requires TP4 or TP8")
        self.hidden_slot = tp * 2048
        self.routed_slot = tp * 1024
        self.o = TP_SLOTS * self.hidden_slot
        self.routed = TP_SLOTS * self.routed_slot
        self.inbox = self.o + TP_SLOTS * 2048
        self.tail = self.routed + TP_SLOTS * self.hidden_slot
        self.layer = self.inbox + self.tail


def slice_buffer(buf: Mailbox, offset: int, size: int) -> Mailbox:
    """Keep the rendezvous handle alive and advance the multicast address in bytes."""
    data, mc, handle = buf
    return data[offset : offset + size], mc + offset * 4, handle


def layer_buffers(buf: Mailbox, idx: int, tp: int) -> tuple[Mailbox, Mailbox]:
    layout = MailboxLayout(tp)
    start = idx * layout.layer
    return slice_buffer(buf, start, layout.inbox), slice_buffer(
        buf, start + layout.inbox, layout.tail
    )

"""Synthetic PP4 autograd/packed-loss research contract; CPU/Gloo only.

Each rank owns one sequential stage.  The original graph-bearing multimodal
embedding and a 13-element auxiliary-loss vector travel with the hidden state.
Explicit reverse P2P messages return all three gradients.  This is a serial
microbatch demonstration, not a production schedule, an actual Qwen model, an
EP implementation, or a recoverable training adapter.
"""
import argparse
import copy
import os
from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F

D, T, VOCAB, QSA = 3, 10, 13, 13
DTYPE = torch.float64


@dataclass(frozen=True)
class Batch:
    ids: torch.Tensor
    pixels: torch.Tensor
    image_mask: torch.Tensor
    labels: torch.Tensor
    mask: torch.Tensor
    lengths: tuple[int, ...]
    valid: tuple[int, ...]


def batches():
    result = []
    for index, (lengths, valid) in enumerate((((5, 4, 1), (5, 4, 0)),
                                              ((4, 4, 2), (4, 4, 0)))):
        ids = (torch.arange(T, dtype=torch.int64) + 2 * index) % VOCAB
        labels = (ids * 3 + 1) % VOCAB
        image_mask = torch.zeros(T, dtype=torch.bool)
        image_mask[1] = True
        image_mask[lengths[0] + 1] = True
        pixel = (torch.arange(T * 2, dtype=DTYPE).reshape(T, 2) + index) / 20
        mask = torch.tensor([0, 1, 0, 1, 1, 0, 1, 1, 0, 0], dtype=torch.bool)
        # Padding is explicit, not truncated. Segments cover the physical shape.
        offset = 0
        for size, n in zip(lengths, valid, strict=True):
            mask[offset + n:offset + size] = False
            offset += size
        result.append(Batch(ids, pixel, image_mask, labels, mask, lengths, valid))
    return result


def shift(tensor, batch):
    """MTP left shift inside each valid document, zeroing segment endings."""
    pieces, offset = [], 0
    for physical, valid in zip(batch.lengths, batch.valid, strict=True):
        pairs = max(0, valid - 1)
        tail = (physical - pairs, *tensor.shape[1:])
        pieces.append(torch.cat((tensor[offset + 1:offset + 1 + pairs], tensor.new_zeros(tail))))
        offset += physical
    return torch.cat(pieces)


def query_mask(batch, *, mtp=False):
    out = torch.zeros(T, dtype=torch.bool)
    offset = 0
    for physical, valid in zip(batch.lengths, batch.valid, strict=True):
        start = min(valid, 4 if mtp else 3)
        out[offset + start:offset + valid] = True
        offset += physical
    return out


def counts(items):
    ce = sum(int(b.mask.sum()) for b in items)
    mtp = sum(int(shift(b.mask, b).sum()) for b in items)
    q = sum(int(query_mask(b).sum()) for b in items)
    mq = sum(int(query_mask(b, mtp=True).sum()) for b in items)
    return (ce, mtp, *([q] * 12), mq)


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, D, dtype=DTYPE)
        self.vision = nn.Linear(2, D, bias=False, dtype=DTYPE)
        self.stage = nn.ModuleList([nn.Linear(D, D, dtype=DTYPE) for _ in range(4)])
        self.indexer = nn.ModuleList([nn.Linear(D, 4, bias=False, dtype=DTYPE) for _ in range(QSA)])
        self.mtp = nn.Linear(2 * D, D, dtype=DTYPE)
        self.head = nn.Linear(D, VOCAB, dtype=DTYPE)

    def input(self, batch, pixels):
        return torch.where(batch.image_mask[:, None], self.vision(pixels), self.embedding(batch.ids))

    def layer(self, rank, h, batch):
        h = torch.tanh(self.stage[rank](h))
        terms = [self.kl(i, h, query_mask(batch)) for i in range(rank * 3, rank * 3 + 3)]
        zeros = h.new_zeros(())
        k = torch.stack([terms[i - 3 * rank] if 3 * rank <= i < 3 * rank + 3 else zeros
                         for i in range(QSA)])
        return h, k

    def kl(self, i, h, mask):
        student = self.indexer[i](h)
        # Frozen teacher branch mimics the stop-gradient property only; this is
        # not the true QSA attention/indexer implementation.
        teacher = torch.softmax(torch.cat((h.detach(), h.detach()[:, :1]), -1), -1)
        per_query = F.kl_div(F.log_softmax(student, -1), teacher, reduction='none').sum(-1)
        return (per_query * mask).sum()

    def final(self, h, embedding, k, batch, denominator):
        mtp_h = torch.tanh(self.mtp(torch.cat((h, shift(embedding, batch)), -1)))
        k = k + torch.stack([h.new_zeros(()) for _ in range(12)] +
                            [self.kl(12, mtp_h, query_mask(batch, mtp=True))])
        ce = (F.cross_entropy(self.head(h), batch.labels, reduction='none') * batch.mask).sum()
        mtp_mask = shift(batch.mask, batch)
        mtp_ce = (F.cross_entropy(self.head(mtp_h), shift(batch.labels, batch), reduction='none') * mtp_mask).sum()
        # Equivalent to current mixed_loss_numerator divided once by the global
        # CE count. Zero-denominator terms contribute zero, not NaN.
        C, M, *K = denominator
        loss = ce / C + (0.1 * mtp_ce / M if M else mtp_ce * 0)
        for value, count in zip(k, K, strict=True):
            loss = loss + (0.01 / QSA * value / count if count else value * 0)
        return loss, k


def reference(model, items, denominator):
    pixels, losses, kl_values = [], [], []
    for batch in items:
        p = batch.pixels.clone().requires_grad_()
        pixels.append(p)
        e = model.input(batch, p)
        h, k = e, e.new_zeros(QSA)
        for rank in range(4):
            h, extra = model.layer(rank, h, batch)
            k = k + extra
        loss, kvals = model.final(h, e, k, batch, denominator)
        losses.append(loss.detach().clone())
        kl_values.append(kvals.detach().clone())
        loss.backward()
    return pixels, losses, kl_values


def owned(model, rank):
    modules = [model.stage[rank], *list(model.indexer[3 * rank:3 * rank + 3])]
    if rank == 0:
        modules += [model.embedding, model.vision]
    if rank == 3:
        modules += [model.indexer[12], model.mtp, model.head]
    return [p for module in modules for p in module.parameters()]


def send(tensors, destination):
    for tensor in tensors:
        dist.send(tensor.detach().contiguous(), dst=destination)


def recv(source):
    values = [torch.empty((T, D), dtype=DTYPE), torch.empty((T, D), dtype=DTYPE),
              torch.empty((QSA,), dtype=DTYPE)]
    for value in values:
        dist.recv(value, src=source)
    return [v.requires_grad_() for v in values]


def close(a, b):
    return a is not None and b is not None and torch.allclose(a, b, rtol=1e-12, atol=1e-12)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--fault', choices=('none', 'embedding', 'kl', 'denominator'), default='none')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    torch.set_num_threads(1)
    dist.init_process_group('gloo')
    rank = dist.get_rank()
    if dist.get_world_size() != 4:
        raise RuntimeError('research contract requires PP4/WORLD4 and no DP replicas')
    torch.manual_seed(1234)
    model = TinyModel()
    ref = copy.deepcopy(model)
    ref2 = copy.deepcopy(model)
    items = batches()
    expected_counts = counts(items)
    if expected_counts[0] == 0 or expected_counts[-1] == 0:
        raise RuntimeError('invalid synthetic geometry')
    # Only stage0 contributes per-update denominators. WORLD broadcast shares
    # them with the stage chain; summing WORLD would incorrectly count 4 times.
    wire = torch.tensor(expected_counts if rank == 0 else (0,) * 15, dtype=torch.int64)
    dist.broadcast(wire, src=0)
    if args.fault == 'denominator' and rank == 2:
        wire[-1] += 1
    invalid = torch.tensor(int(tuple(wire.tolist()) != expected_counts), dtype=torch.int32)
    dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    if int(invalid):
        if args.fault != 'denominator':
            raise RuntimeError('denominator preflight failed')
        print(f'rank {rank}: denominator mismatch rejected before P2P PASS', flush=True)
        dist.destroy_process_group()
        return
    if args.fault == 'denominator':
        raise RuntimeError('denominator mismatch was not caught')
    denominator = tuple(wire.tolist())
    rpixels, ref_losses, ref_kl = reference(ref, items, denominator)
    rpixels2, ref_losses2, ref_kl2 = reference(ref2, items, denominator)
    aa_ok = (all(close(a, b) for a, b in zip(ref_losses, ref_losses2, strict=True))
             and all(close(a, b) for a, b in zip(ref_kl, ref_kl2, strict=True))
             and all(close(a.grad, b.grad) for a, b in zip(rpixels, rpixels2, strict=True))
             and all(close(a.grad, b.grad) for a, b in zip(ref.parameters(), ref2.parameters(), strict=True)))
    aa_fail = torch.tensor(int(not aa_ok), dtype=torch.int32)
    dist.all_reduce(aa_fail, op=dist.ReduceOp.MAX)
    if int(aa_fail):
        raise RuntimeError('single-process baseline A/A mismatch')
    pixels, losses, kvals = [], [], []
    for batch in items:
        if rank == 0:
            p = batch.pixels.clone().requires_grad_()
            pixels.append(p)
            e = model.input(batch, p)
            h_in, incoming_e, incoming_k = e, e, e.new_zeros(QSA)
        else:
            h_in, incoming_e, incoming_k = recv(rank - 1)
        h_out, local_k = model.layer(rank, h_in, batch)
        if args.fault == 'kl' and rank == 2:
            local_k = local_k.detach()
        k_out = incoming_k + local_k
        skip = incoming_e
        if args.fault == 'embedding' and rank == 0:
            skip = incoming_e.detach().requires_grad_()
        if rank < 3:
            send((h_out, skip, k_out), rank + 1)
            gh, ge, gk = recv(rank + 1)
            torch.autograd.backward((h_out, skip, k_out), (gh, ge, gk))
        else:
            loss, q = model.final(h_out, skip, k_out, batch, denominator)
            losses.append(loss.detach().clone())
            kvals.append(q.detach().clone())
            loss.backward()
        if rank:
            send((h_in.grad, incoming_e.grad, incoming_k.grad), rank - 1)
    errors = []
    for i, (parameter, target) in enumerate(zip(owned(model, rank), owned(ref, rank), strict=True)):
        if not close(parameter.grad, target.grad):
            errors.append(f'owned gradient {i}')
    if rank == 0:
        for i, (actual, expected) in enumerate(zip(pixels, rpixels, strict=True)):
            if not close(actual.grad, expected.grad):
                errors.append(f'image input gradient {i}')
            if not bool((expected.grad[items[i].image_mask].abs().sum(-1) > 0).all()):
                errors.append(f'image input reference gradient is zero {i}')
    if rank == 3:
        for i, (loss, expected, q, eq) in enumerate(zip(losses, ref_losses, kvals, ref_kl, strict=True)):
            if not close(loss, expected) or not close(q, eq):
                errors.append(f'loss or 13 KL {i}')
    mismatch = torch.tensor(int(bool(errors)), dtype=torch.int32)
    dist.all_reduce(mismatch, op=dist.ReduceOp.MAX)
    if args.fault != 'none':
        if not int(mismatch):
            raise RuntimeError(f'fault {args.fault} unexpectedly passed')
        print(f'rank {rank}: {args.fault} gradient fault detected PASS', flush=True)
        dist.destroy_process_group()
        return
    if int(mismatch):
        diagnostics = [None] * 4
        dist.all_gather_object(diagnostics, errors)
        raise RuntimeError(f'reference mismatch: {diagnostics}')
    # Compute a once-per-parameter norm and clip before an identical FP64
    # AdamW update. Stage ownership is disjoint, including the shared head.
    local_sq = sum((p.grad.square().sum() for p in owned(model, rank)), torch.tensor(0., dtype=DTYPE))
    dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
    norm = local_sq.sqrt()
    ref_sq = sum((p.grad.square().sum() for p in ref.parameters()), torch.tensor(0., dtype=DTYPE))
    if not close(norm, ref_sq.sqrt()):
        raise RuntimeError('global norm counts parameters more or less than once')
    scale = min(1., 0.05 / (float(norm) + 1e-6))
    ref_scale = min(1., 0.05 / (float(ref_sq.sqrt()) + 1e-6))
    for p in owned(model, rank):
        p.grad.mul_(scale)
    for p in ref.parameters():
        p.grad.mul_(ref_scale)
    candidate_opt = torch.optim.AdamW(owned(model, rank), lr=0.002)
    ref_opt = torch.optim.AdamW(ref.parameters(), lr=0.002)
    candidate_opt.step()
    ref_opt.step()
    update_errors = []
    for i, (a, b) in enumerate(zip(owned(model, rank), owned(ref, rank), strict=True)):
        if not close(a, b):
            update_errors.append(f'parameter {i}')
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            if not close(candidate_opt.state[a][key], ref_opt.state[b][key]):
                update_errors.append(f'optimizer {i}/{key}')
    votes = [None] * 4
    dist.all_gather_object(votes, update_errors)
    if any(votes):
        raise RuntimeError(f'optimizer update mismatch: {votes}')
    print(f'rank {rank}: PP4 MTP/KL gradient and update contract PASS counts={denominator}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()

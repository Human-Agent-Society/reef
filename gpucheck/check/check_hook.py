"""--custom-megatron-init-path check_hook.install: dumps each step's reduced gradient, loss, time and row placement."""
import json, os, time
import torch

def install(args):
    import torch.distributed as dist
    from megatron.core import mpu
    from slime.backends.megatron_utils import model as m
    out = os.environ["CHECK_OUT"]; os.makedirs(out, exist_ok=True)
    rank = dist.get_rank(); state = {"on": False, "rows": [], "grads": None}
    finalize, step, batch = m.megatron_finalize_model_grads, m.train_one_step, m.get_batch

    def finalize_and_copy(model, *a, **k):
        result = finalize(model, *a, **k)
        if state["rollout"] != 0:
            return result
        group = mpu.get_data_parallel_group(with_context_parallel=True); size = dist.get_world_size(group); me = dist.get_rank(group)
        for chunk in model:
            for bg in chunk.bucket_groups:
                for bucket in bg.buckets:
                    # Reduce-scatter leaves each rank its own shard of the reduced gradient.
                    flat = bucket.grad_data.view(-1); n = flat.numel() // size
                    flat[: me * n].zero_(); flat[(me + 1) * n :].zero_()
                    dist.all_reduce(flat, group=group)
            state["grads"] = {name: p.main_grad.detach().float().cpu().clone() for name, p in chunk.module.named_parameters()}
        return result

    def recorded_batch(iterator, *a, **k):
        b = batch(iterator, *a, **k)
        if state["on"]:
            state["rows"] += [f"{int(t.sum())}-{len(t)}-{int(r)}" for t, r in zip(b["unconcat_tokens"], b["response_lengths"])]
        return b

    def recorded_step(a, rollout_id, step_id, *rest, **k):
        state.update(on=True, rows=[], grads=None, rollout=rollout_id)
        torch.cuda.synchronize(); start = time.perf_counter()
        losses, norm = step(a, rollout_id, step_id, *rest, **k)
        torch.cuda.synchronize(); seconds = time.perf_counter() - start; state["on"] = False
        with open(f"{out}/steps-{rank}.jsonl", "a") as f:
            f.write(json.dumps({"rollout": rollout_id, "step": step_id, "seconds": seconds, "grad_norm": float(norm), "rows": state["rows"],
                                "losses": {n: float(v) for n, v in losses.items()}, "peak_gb": torch.cuda.max_memory_allocated() / 2**30}) + "\n")
        if rank == 0 and state["grads"] is not None:
            torch.save(state["grads"], f"{out}/grads-{step_id}.pt")
        return losses, norm

    m.megatron_finalize_model_grads, m.train_one_step, m.get_batch = finalize_and_copy, recorded_step, recorded_batch

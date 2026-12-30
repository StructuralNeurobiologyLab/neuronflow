"""What all training scripts share: processes, optimizer steps, logs, checkpoints."""

import argparse
import json
import os
import time

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks

from neuronflow.model import run_path


def init_distributed():
    dist.init_process_group("nccl")
    rank, dev = dist.get_rank(), torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(dev)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(rank)
    return rank, dist.get_world_size(), dev


def parser(description, **defaults):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    add_run_options(p, **defaults)
    return p


def add_run_options(p, hours, warmup=0, workers=6, val_every=500):
    p.add_argument(
        "--run",
        required=True,
        help="run folder (a relative path is relative to NF_ROOT); a run resumes from its last.pt",
    )
    p.add_argument("--hours", type=float, default=hours, help="stop after this time")
    p.add_argument("--max_steps", type=int, default=0, help="stop after this many steps (0: only --hours)")
    p.add_argument("--warmup", type=int, default=warmup, help="steps of the linear learning-rate warm-up")
    p.add_argument("--workers", type=int, default=workers, help="data loader processes per GPU")
    p.add_argument("--val_every", type=int, default=val_every, help="steps between validations")
    p.add_argument("--ckpt_min", type=float, default=30, help="minutes between checkpoints")


class Run:
    def __init__(self, args, dev, state, log_every=50, add_earlier_hours=False, **config):
        self.args, self.dev, self.rank, self.state, self.log_every = args, dev, dist.get_rank(), state, log_every
        self.path = args.run = run_path(args.run)
        self.start = self.saved = time.time()
        self.step, self.values = 0, []
        self.learning_rates = [group["lr"] for group in state["opt"].param_groups]
        if self.rank == 0:
            os.makedirs(self.path, exist_ok=True)
            json.dump(dict(args=vars(args), **config), open(f"{self.path}/config.json", "w"), indent=1)
        if os.path.exists(f"{self.path}/last.pt"):
            last = torch.load(f"{self.path}/last.pt", map_location=dev)
            for name, x in state.items():
                x.load_state_dict(last[name])
            self.step = last["step"]
            self.say(f"resumed at step {self.step}")
            if add_earlier_hours:
                self.start -= 3600 * last["hours"]

    def say(self, message):
        if self.rank == 0:
            print(message, flush=True)
            with open(f"{self.path}/log.txt", "a") as f:
                f.write(message + "\n")

    def hours(self):
        return (time.time() - self.start) / 3600

    def log(self, values):
        self.values.append(torch.stack([torch.as_tensor(v, device=self.dev).detach().float() for v in values.values()]))
        if self.step % self.log_every == 0:
            mean = torch.stack(self.values).mean(0)
            dist.all_reduce(mean)
            self.values = []
            text = " ".join(f"{k} {v:.4f}" for k, v in zip(values, (mean / dist.get_world_size()).tolist()))
            self.say(f"step {self.step} {text} | {self.hours():.2f} h")

    def poll(self):
        now, a = time.time(), self.args
        done = self.hours() > a.hours or (a.max_steps and self.step >= a.max_steps)
        flags = torch.tensor([done, done or now - self.saved > a.ckpt_min * 60], device=self.dev, dtype=torch.int32)
        dist.broadcast(flags, 0)
        if flags[1]:
            self.saved = now
        return bool(flags[0]), bool(flags[1])

    def save(self, name, **content):
        if self.rank == 0:
            torch.save(dict(content, step=self.step), f"{self.path}/{name}.tmp")
            os.replace(f"{self.path}/{name}.tmp", f"{self.path}/{name}")

    def train(self, step, validate=None, export=None, schedule=None):
        opt, done = self.state["opt"], False
        schedule = schedule or (lambda n: min(1, (n + 1) / self.args.warmup))
        while not done:
            for group, lr in zip(opt.param_groups, self.learning_rates):
                group["lr"] = lr * schedule(self.step)
            values = step()
            self.step += 1
            self.log(values)
            done, save = self.poll()
            if validate and self.rank == 0 and (self.step % self.args.val_every == 0 or done):
                self.say(f"step {self.step} held-out: {validate()}")
            if save:
                if hasattr(opt, "consolidate_state_dict"):
                    opt.consolidate_state_dict(0)
                if self.rank == 0:
                    self.save("last.pt", hours=self.hours(), **{name: x.state_dict() for name, x in self.state.items()})
                    if export:
                        export()
            dist.barrier()
        dist.destroy_process_group()


def ddp(module, dev):
    m = torch.nn.parallel.DistributedDataParallel(module, device_ids=[dev.index], gradient_as_bucket_view=True)
    m.register_comm_hook(None, default_hooks.bf16_compress_hook)
    return m


def optimize(opt, loss, parameters, max_norm=1.0):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(parameters, max_norm)
    opt.step()


@torch.no_grad()
def update_ema(ema, model, decay, step):
    torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - min(decay, (1 + step) / (10 + step)))


def worker_rng(offset=0):
    worker = torch.utils.data.get_worker_info()
    return np.random.default_rng(10_000 * int(os.environ["RANK"]) + offset + worker.id + int(time.time()) % 1000)


def make_loader(dataset, batch, workers, prefetch=4):
    return iter(
        torch.utils.data.DataLoader(
            dataset,
            batch_size=batch,
            num_workers=workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=prefetch,
            multiprocessing_context="fork",
        )
    )

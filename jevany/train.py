# Modified for JevAny by Tianxin Wei, 2026.
# Derived from Kev by Jared Palmer under Apache-2.0. See NOTICE.
"""Fine-tune a pointer or direct-token decision model on labelled requests.

    python -m jevany.train --data examples/train.jsonl --out runs/sft
    uv run python -m jevany.train --data data/rlcr.jsonl --init_from runs/sft --rlcr --out runs/rlcr

Batch size is small (variable-length records with custom masks) and gradients are accumulated over --accum micro-batches.
"""
import argparse, contextlib, inspect, json, math, os, random, resource, sys, time
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from .api import MAX_OPTIONS
from .checkpoint import Checkpoint, Meta, write_meta
from .device import allocated_bytes, default_device, empty_cache
from .data import EVAL_ONLY, augment, load_records, materialize, none_pair, source_seed
from .suite import ENCODING, digest, load_split, read_manifest, validate_training, write_json
from .model import (MAX_BRANCH, MAX_PACKED, MAX_STATE, ContextLengthError, DecisionModel,
                    decision_verbalizers, load_preprocessor, tokenizer_of)


# --- losses -----------------------------------------------------------------------------------------------------------

def question_loss(z, q, dev):
    """Cross-entropy against a hard label or a supplied soft target."""
    if q.get("target") is not None:
        t = torch.tensor(q["target"], device=dev, dtype=z.dtype)
        return -(t * F.log_softmax(z, -1)).sum()
    y = torch.tensor([q["label"]], device=dev)
    return F.cross_entropy(z[None], y)


def lm_token_loss(vocabulary_logits, q, verbalizer_ids, dev):
    """Next-token CE over the complete vocabulary at the decision marker.

    Candidate positions are represented by frozen, distinct single-token
    verbalizers. Keeping the full-vocabulary denominator makes training match
    ordinary language-model token prediction; inference renormalizes only the
    candidates present in the request.
    """
    candidate_ids = torch.tensor(verbalizer_ids[:len(q["options"])], device=dev)
    if q.get("target") is not None:
        target = torch.tensor(q["target"], device=dev, dtype=vocabulary_logits.dtype)
    else:
        target = F.one_hot(torch.tensor(q["label"], device=dev), len(candidate_ids)).to(vocabulary_logits.dtype)
    selected_log_probs = F.log_softmax(vocabulary_logits, -1).index_select(0, candidate_ids)
    return -(target * selected_log_probs).sum()


def rlcr_reward(correctness, confidence):
    """The bounded correctness-plus-Brier reward from Damani et al.: c - (q - c)^2."""
    return correctness - (confidence - correctness).square()


def gaussian_location_log_probability(proposals, location, sigma):
    """Log density up to constants for isotropic Gaussian pointer proposals."""
    return -((proposals - location.unsqueeze(0)).square().sum(-1) / (2 * sigma ** 2))


def rlcr_question_loss(z, q, dev, group_size, sigma, policy_weight, ce_weight):
    """Group-relative policy gradient over noisy pointer logits, with the selected option probability as confidence."""
    if q.get("target") is not None:
        target = torch.tensor(q["target"], device=dev, dtype=z.dtype)
    else:
        target = F.one_hot(torch.tensor(q["label"], device=dev), len(z)).to(z.dtype)
    noise = torch.randn((group_size, len(z)), device=dev, dtype=z.dtype) * sigma
    noise = noise - noise.mean(-1, keepdim=True)
    proposals = z.detach().unsqueeze(0) + noise
    probabilities = F.softmax(proposals, -1)
    actions = probabilities.argmax(-1)
    confidence = probabilities.gather(-1, actions[:, None]).squeeze(-1)
    correctness = target[actions]
    reward = rlcr_reward(correctness, confidence)
    advantage = reward - reward.mean()
    # Isotropic Gaussian location log probability. Sum over option dimensions;
    # averaging here would suppress the policy gradient as the choice count grows.
    log_probability = gaussian_location_log_probability(proposals, z, sigma)
    policy_loss = -(advantage.detach() * log_probability).mean()
    ce = question_loss(z, q, dev)
    return (policy_weight * policy_loss + ce_weight * ce, ce, policy_loss, reward.mean(),
            (confidence - correctness).square().mean(), correctness.mean())


def accumulation_records(n, batch, accum, microbatch):
    start = (microbatch // accum) * accum * batch
    return min(accum * batch, n - start)


def evaluation_due(step, total_steps, interval, before_start=False):
    """Whether to evaluate at this optimizer step. The final step is always included when interval evaluation is on."""
    if step == 0:
        return before_start
    return interval > 0 and (step % interval == 0 or step == total_steps)


def early_stop_update(value, best, stale_evals, maximize=True, min_delta=0.0):
    """Return the updated best value, stale-evaluation count, and improvement flag."""
    if not math.isfinite(value):
        raise ValueError("early-stop metric must be finite")
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("early-stop min_delta must be finite and non-negative")
    if best is not None and not math.isfinite(best):
        raise ValueError("early-stop best value must be finite")
    improved = best is None or (value > best + min_delta if maximize else value < best - min_delta)
    return (value, 0, True) if improved else (best, stale_evals + 1, False)


def limit_complete_groups(records, limit):
    """Take the groups represented by the first `limit` rows, including every later sibling in those groups."""
    if not limit or len(records) <= limit:
        return records
    groups = {record["_meta"]["group_id"] for record in records[:limit]}
    return [record for record in records if record["_meta"]["group_id"] in groups]


def distributed_slice(records, rank, world_size):
    """Return one equal-sized DDP shard, padding like DistributedSampler when needed."""
    if world_size == 1:
        return records, 0
    per_rank = math.ceil(len(records) / world_size)
    padding = per_rank * world_size - len(records)
    padded = records + [records[index % len(records)] for index in range(padding)]
    return padded[rank::world_size], padding


def learning_rate_schedule(optimizer, max_lrs, steps):
    """Keep warmup nondegenerate for short user runs; preserve long-run settings."""
    steps = max(steps, 1)
    warmup = max(0.1, 2 / steps) if steps > 2 else 0.0
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=max_lrs, total_steps=steps, pct_start=warmup,
    )


def distributed_group_slice(records, rank, world_size):
    """Shard evaluation records without separating contrastive or permutation siblings."""
    slots = {}
    for record in records:
        group = record["_meta"]["group_id"]
        if group not in slots:
            slots[group] = len(slots) % world_size
    return [record for record in records if slots[record["_meta"]["group_id"]] == rank]


def reduce_counter(values, device):
    """Sum the per-rank training counters; a no-op outside a process group."""
    keys = ("objective", "ce", "rlcr_policy", "rlcr_reward", "rlcr_brier", "rlcr_correct",
            "rlcr_n", "grad_norm", "n", "tokens")
    tensor = torch.tensor([values[key] for key in keys], dtype=torch.float64, device=device)
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return Counter(dict(zip(keys, tensor.cpu().tolist())))


def accumulate_metrics(target, values):
    """Add signed metrics without Counter.__iadd__ dropping nonpositive values."""
    for key, value in values.items():
        target[key] += value


def reduce_max(value, device):
    tensor = torch.tensor(value, dtype=torch.int64, device=device)
    if dist.is_initialized():
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return int(tensor.item())


# --- data -------------------------------------------------------------------------------------------------------------

def _validate_training_sources(records: list[dict], manifest: dict | None) -> None:
    """Check forbidden sources; custom data need not appear in a suite's allowlist."""
    eval_only = set(EVAL_ONLY)
    if manifest:
        eval_only |= set(manifest.get("eval_only_sources", [])) | set(manifest.get("holdout_sources", []))
    forbidden = {record["_meta"]["source"] for record in records} & eval_only
    if forbidden:
        raise ValueError(f"training data contains eval-only sources: {sorted(forbidden)}")


def training_requests(a, tok, manifest, model, inputs=None):
    """Return admitted records and a record-level admission report."""
    # the suite's rules (declared trainable sources, no held-out structures) apply to every record taken from it
    inputs = inputs or {}
    if a.data:
        reqs = inputs["data"] if "data" in inputs else load_records(a.data)
        if a.replay:
            pool = inputs["suite"] if "suite" in inputs else load_split(a.suite, "train")
            replay = random.Random(f"replay:{a.seed}").sample(pool, min(a.replay, len(pool)))
            validate_training(replay, manifest)
            print(f"replay: {len(replay)} of {len(pool)} suite training records mixed with {len(reqs)} from {a.data}", flush=True)
            reqs = reqs + replay
    elif manifest:
        reqs = inputs["suite"] if "suite" in inputs else load_split(a.suite, "train")
        validate_training(reqs, manifest)
    else:
        raise ValueError("pass --data or --suite")
    requested = len(reqs)
    rejected = []
    if not manifest or a.data:
        # Custom records have not passed suite admission, so apply the same context rule before strict encoding.
        kept = []
        for request in reqs:
            try:
                encoding = model.encode(tok, materialize(request), max_state=a.max_state,
                                        max_branch=a.max_branch, strict=True)
                if len(encoding["ids"]) > a.max_packed:
                    raise ContextLengthError(f"record exceeds {a.max_packed} packed tokens: {len(encoding['ids'])}")
                kept.append(request)
            except ContextLengthError as error:
                rejected.append({"id": request["_meta"]["id"], "reason": str(error)})
        if len(kept) < len(reqs):
            print(f"dropped {len(reqs) - len(kept)} of {len(reqs)} records that exceed the training context "
                  f"({a.max_state} state / {a.max_branch} branch / {a.max_packed} packed tokens)", flush=True)
        reqs = kept
    if not reqs:
        raise ValueError("empty training set")
    _validate_training_sources(reqs, manifest)
    return reqs, {"requested_records": requested, "admitted_records": len(reqs),
                  "rejected_records": len(rejected), "rejected": rejected}


@dataclass
class Variant:
    """One augmented and encoded training example."""
    rec: dict
    enc: dict

    @property
    def tokens(self):
        return len(self.enc["ids"])


def encode_batch(model, tok, a, chunk, epoch):
    """Encode requests, retaining only augmentations that fit the context limits."""
    def encode_variant(request):
        rec = materialize(request)
        enc = model.encode(tok, rec, max_state=a.max_state, max_branch=a.max_branch, strict=True)
        if len(enc["ids"]) > a.max_packed:
            raise ContextLengthError(f"training request exceeds {a.max_packed} packed tokens")
        return Variant(rec, enc)

    out = []
    max_options = len(model.verbalizers) if model.decision_mode == "lm_token" else MAX_OPTIONS
    for req in chunk:
        item_rng = random.Random(source_seed(a.seed, f"{epoch}:{req['_meta']['id']}"))
        augmented = augment(req, item_rng, p_none=a.p_none, p_none_distract=a.p_none_distract,
                            p_distract=a.p_distract, max_options=max_options)
        pair = []
        if a.p_none_pair > 0 and item_rng.random() < a.p_none_pair:
            pair = none_pair(req, item_rng, max_options=max_options)
        try:
            out.append(encode_variant(augmented))
        except ContextLengthError:
            out.append(encode_variant(req))
        try:
            encoded_pair = [encode_variant(variant) for variant in pair]
        except ContextLengthError:
            encoded_pair = []
        out.extend(encoded_pair)
    return out


class DistributedBatchForward(torch.nn.Module):
    """Expose the model's batched forward through DDP."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, encodings):
        return self.model.forward_batch(encodings)


def distributed_model(model: torch.nn.Module, device_index: int | None) -> DistributedDataParallel:
    """Wrap batched inference for DDP, including the supported PyTorch 2.6 API."""
    kwargs = {"broadcast_buffers": False}
    if getattr(getattr(model, "adapter", None), "conditional_parameters", False):
        kwargs["find_unused_parameters"] = True
    if device_index is not None:
        kwargs.update(device_ids=[device_index], output_device=device_index)
    if "init_sync" in inspect.signature(DistributedDataParallel).parameters:
        # Newer PyTorch can avoid broadcasting the identical frozen base.
        for parameter in model.parameters():
            if parameter.requires_grad:
                dist.broadcast(parameter.data, src=0)
        kwargs["init_sync"] = False
    # PyTorch 2.6 uses the normal initial synchronization of the whole model.
    return DistributedDataParallel(DistributedBatchForward(model), **kwargs)


def batch_loss(model, a, batch, dev, autocast, distributed_forward=None, rlcr_sigma=None):
    """Return the summed SFT or RLCR objective and its logging terms."""
    terms = Counter()
    with autocast:
        encodings = [v.enc for v in batch]
        if distributed_forward is None:
            logits_b = model.forward_batch(encodings)
        else:
            logits_b = distributed_forward(encodings)
    loss = 0.0
    for v, logits in zip(batch, logits_b):
        if a.rlcr:
            scored = [rlcr_question_loss(z.float(), q, dev, a.rlcr_group_size, rlcr_sigma,
                                         a.rlcr_policy_w, a.rlcr_ce_w)
                      for z, q in zip(logits, v.rec["questions"])]
            objective = sum(item[0] for item in scored) / len(scored)
            ce = sum(item[1] for item in scored) / len(scored)
            policy = sum(item[2] for item in scored) / len(scored)
            terms["objective"] += objective.item()
            terms["rlcr_policy"] += policy.item()
            terms["rlcr_reward"] += sum(item[3].item() for item in scored) / len(scored)
            terms["rlcr_brier"] += sum(item[4].item() for item in scored) / len(scored)
            terms["rlcr_correct"] += sum(item[5].item() for item in scored) / len(scored)
            terms["rlcr_n"] += 1
            terms["ce"] += ce.item(); loss = loss + objective
        else:
            loss_fn = (lambda z, q: lm_token_loss(z.float(), q, model.verbalizer_ids, dev)) \
                if model.decision_mode == "lm_token" else (lambda z, q: question_loss(z.float(), q, dev))
            ce = sum(loss_fn(z, q)
                     for z, q in zip(logits, v.rec["questions"])) / len(logits)
            terms["objective"] += ce.item(); terms["ce"] += ce.item(); loss = loss + ce
    if not torch.isfinite(loss):
        raise ValueError("non-finite training loss")
    return loss, terms


# --- run --------------------------------------------------------------------------------------------------------------

def parse_args(argv=None, *, parser_class=argparse.ArgumentParser):
    ap = parser_class()
    ap.add_argument("--config", help="flat TOML recipe; CLI flags override recipe values")
    ap.add_argument("--dry-run", action="store_true", help="validate configuration and labelled data without loading weights")
    ap.add_argument("--base", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--backbone_adapter", default="auto", help="auto, a built-in adapter name, or an installed module:Class")
    ap.add_argument("--branch_mode", choices=["auto", "packed", "rows"], default="auto",
                    help="auto uses packed masks where supported and independent causal rows elsewhere")
    ap.add_argument("--lora_target_modules", default="",
                    help="comma-separated linear module names; overrides the lora_targets preset")
    ap.add_argument("--base_load_path", default="",
                    help="optional node-local mirror used for weight I/O while checkpoint provenance keeps --base")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--head_lr", type=float, default=0.0, help="separate learning rate for the pointer head (0 = same as --lr); the head trains from scratch")
    ap.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay on LoRA and head parameters")
    ap.add_argument("--lora", type=int, default=16)
    ap.add_argument("--decision_mode", choices=("pointer", "lm_token"), default="pointer",
                    help="pointer head or next-token prediction through the frozen original LM head")
    ap.add_argument("--rlcr", action=argparse.BooleanOptionalAction, default=False,
                    help="optimize correctness plus Brier reward over noisy pointer distributions")
    ap.add_argument("--rlcr_group_size", type=int, default=32, help="noisy answer-confidence candidates per question")
    ap.add_argument("--rlcr_sigma_start", type=float, default=0.4, help="initial standard deviation of pointer-logit exploration")
    ap.add_argument("--rlcr_sigma_end", type=float, default=0.1, help="final standard deviation of pointer-logit exploration")
    ap.add_argument("--rlcr_policy_w", type=float, default=1.0, help="weight on the Gaussian score-function policy loss")
    ap.add_argument("--rlcr_ce_w", type=float, default=0.25, help="supervised CE retained beside the RLCR policy loss")
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--suite", help="frozen suite directory; train only on its training partition")
    ap.add_argument("--device", choices=["cpu", "mps", "cuda"], default=None)
    ap.add_argument("--batch", type=int, default=1, help="records per forward pass (padded batch); optimizer step every --accum micro-batches")
    ap.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32", help="bf16 = autocast forward with fp32 master weights (CUDA only)")
    ap.add_argument("--weights_dtype", choices=["fp32", "bf16"], default="fp32", help="dtype of the frozen backbone weights. bf16 halves memory and is required by the fused MoE experts "
                                                                                        "(torch._grouped_mm wants bf16); LoRA and head stay fp32 (peft upcasts adapters). The checkpoint records it and is loaded the same way.")
    ap.add_argument("--checkpointing", type=int, choices=[0, 1], default=0)
    ap.add_argument("--option_isolation", type=int, choices=[0, 1], default=0, help="option spans are isolated sub-branches with shared positions (exact permutation invariance)")
    ap.add_argument("--special_embeddings", type=int, choices=[0, 1], default=0,
                    help="also train existing delimiter embeddings; newly added delimiters are always trained")
    ap.add_argument("--multimodal", action=argparse.BooleanOptionalAction, default=False,
                    help="use the base model's native media adapter")
    ap.add_argument("--max_state", type=int, default=MAX_STATE, help="maximum state tokens admitted for training")
    ap.add_argument("--max_branch", type=int, default=MAX_BRANCH, help="maximum tokens in one state-plus-question branch")
    ap.add_argument("--max_packed", type=int, default=MAX_PACKED, help="maximum tokens in one packed training record")
    ap.add_argument("--head_dim", type=int, default=256, help="pointer head dimension")
    ap.add_argument("--head_residual_dim", type=int, default=0,
                    help="hidden size of a zero-output-initialized residual MLP over pointer features")
    ap.add_argument("--lora_targets", choices=["all", "dense", "attn", "qv"], default="all", help="LoRA module set; fewer modules = less drift from the base; dense = all minus the DeltaNet projections on hybrid bases")
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--base_revision", default="", help="pin the base commit when the suite manifest does not pin this base")
    ap.add_argument("--p_none", type=float, default=0.1)
    ap.add_argument("--p_none_distract", type=float, default=0.12)
    ap.add_argument("--p_distract", type=float, default=0.15)
    ap.add_argument("--p_none_pair", type=float, default=0.0, help="fraction of Choice records that additionally emit a none-present/none-absent minimal pair")
    ap.add_argument("--out", default="runs/sft")
    ap.add_argument("--data", default="", help="your own labelled requests, one JSON object per line (see jevany.data.load_records); an alternative to --suite for fine-tuning, or combined with --suite and --replay")
    ap.add_argument("--replay", type=int, default=0, help="with --data and --suite: mix in this many records sampled (by --seed) from the suite's training partition, so a delta fine-tune does not forget the released recipe")
    ap.add_argument("--init_from", default="", help="delta mode: warm-start LoRA and the pointer head from an existing run "
                                                   "(local directory or hub id) instead of starting from the base model; keeps the "
                                                   "released model's in-domain skill while adapting to a new domain")
    ap.add_argument("--resume", default="", help="continue a local training checkpoint's schedule and optimizer state; "
                                               "use --out for a new output directory")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimizer steps; 0 runs the full schedule")
    ap.add_argument("--eval_before_start", action=argparse.BooleanOptionalAction, default=False,
                    help="score the evaluation suite before the first optimizer step")
    ap.add_argument("--eval_every_steps", type=int, default=0, help="score after every N optimizer steps and at the final step; 0 disables periodic evaluation")
    ap.add_argument("--eval_records", type=int, default=0, help="deterministic record limit per evaluation split; 0 uses the full split")
    ap.add_argument("--eval_suite", default="", help="suite to score during training; defaults to --suite")
    ap.add_argument("--eval_data", default="", help="labelled validation JSONL, evaluated without temperature fitting")
    ap.add_argument("--eval_transfer_suite", default="", help="optional out-of-domain suite whose development split is scored with the fitted temperature")
    ap.add_argument("--allow_eval_overlap", action=argparse.BooleanOptionalAction, default=False,
                    help="allow training requests in evaluation for optimization diagnostics; results are not held-out")
    ap.add_argument("--checkpoint_every_steps", type=int, default=0, help="save every N optimizer steps, independently of evaluation; 0 saves only the final model")
    ap.add_argument("--early_stop_patience", type=int, default=0, help="stop after this many consecutive periodic evaluations without improvement; 0 disables")
    ap.add_argument("--early_stop_metric", choices=("development_acc", "development_nll", "transfer_acc", "transfer_nll"), default="development_acc")
    ap.add_argument("--early_stop_min_delta", type=float, default=0.0)
    ap.add_argument("--wandb_project", default="", help="log training and periodic evaluation metrics to this W&B project")
    ap.add_argument("--wandb_name", default="")
    ap.add_argument("--wandb_group", default="")
    ap.add_argument("--wandb_entity", default="")
    ap.add_argument("--wandb_mode", choices=["online", "offline", "disabled"], default="online")
    from .training import configure_parser
    a = configure_parser(ap, argv)
    if a.resume:
        from .resume import read_resume_config, validate_resume_settings
        saved = read_resume_config(a.resume)["args"]
        known = {action.dest for action in ap._actions}
        if set(saved) - known:
            ap.error("resume checkpoint contains unsupported training settings")
        ap.set_defaults(**{key: value for key, value in saved.items()
                           if key not in ("config", "dry_run", "out", "resume")})
        a = configure_parser(ap, argv)
        validate_resume_settings(vars(a), saved)
    if any(isinstance(value, float) and not math.isfinite(value) for value in vars(a).values()):
        ap.error("numeric training settings must be finite")
    if min(a.epochs, a.accum, a.lora, a.batch) < 1:
        ap.error("epochs, accum, lora and batch must be positive")
    if a.decision_mode == "pointer" and a.head_dim < 1:
        ap.error("pointer head dimension must be positive")
    if not 0 <= a.seed < 2**32:
        ap.error("--seed must be in 0..4294967295")
    if a.head_residual_dim < 0 or not math.isfinite(a.lora_dropout) or not 0 <= a.lora_dropout < 1:
        ap.error("invalid residual-head dimension or LoRA dropout")
    if a.decision_mode == "lm_token" and (a.rlcr or a.head_lr or a.head_residual_dim):
        ap.error("lm-token mode supports supervised training without a specialized head")
    if a.dtype == "bf16" and a.device != "cuda":
        ap.error("--dtype bf16 requires --device cuda")
    if any(not math.isfinite(value) for value in (a.lr, a.head_lr, a.weight_decay)) or a.lr <= 0 or a.head_lr < 0 or a.weight_decay < 0:
        ap.error("invalid learning rate or weight decay")
    if a.replay < 0:
        ap.error("--replay must be nonnegative")
    if a.replay and not (a.data and a.suite):
        ap.error("--replay needs both --data and --suite")
    if min(a.max_steps, a.eval_every_steps, a.eval_records, a.checkpoint_every_steps,
           a.early_stop_patience, a.early_stop_min_delta) < 0:
        ap.error("step, evaluation, checkpoint and early-stop values must be nonnegative")
    if not math.isfinite(a.early_stop_min_delta):
        ap.error("--early_stop_min_delta must be finite")
    if a.eval_data and a.eval_suite:
        ap.error("choose --eval_data or --eval_suite")
    if (a.eval_before_start or a.eval_every_steps) and not (a.eval_data or a.eval_suite or a.suite):
        ap.error("training-time evaluation needs --eval_data, --eval_suite or --suite")
    if a.early_stop_patience and not a.eval_every_steps:
        ap.error("--early_stop_patience requires --eval_every_steps")
    if a.early_stop_patience and a.early_stop_metric.startswith("transfer_") and not a.eval_transfer_suite:
        ap.error("transfer early stopping requires --eval_transfer_suite")
    if (a.rlcr_group_size < 2 or min(a.rlcr_sigma_start, a.rlcr_sigma_end) <= 0
            or min(a.rlcr_policy_w, a.rlcr_ce_w) < 0):
        ap.error("RLCR needs group_size >= 2, positive sigmas and nonnegative loss weights")
    if a.rlcr and a.rlcr_policy_w == a.rlcr_ce_w == 0:
        ap.error("RLCR policy and CE weights cannot both be zero")
    if min(a.max_state, a.max_branch, a.max_packed) < 1:
        ap.error("training context limits must be positive")
    if max(a.max_state, a.max_branch) > a.max_packed:
        ap.error("state and branch limits cannot exceed the packed limit")
    probabilities = (a.p_none, a.p_none_distract, a.p_distract, a.p_none_pair)
    if any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities) or sum(probabilities[:3]) > 1:
        ap.error("augmentation probabilities must be in [0, 1]; none/distractor probabilities must sum to at most 1")
    if not a.data and not a.suite:
        ap.error("pass --data or --suite, directly or in --config")
    output = Path(a.out)
    if (output.exists() or output.is_symlink()) and int(os.environ.get("RANK", "0")) == 0:
        ap.error(f"refusing to overwrite an existing run: {output}; choose a new output directory")
    return a


def start_wandb(a, out_dir):
    if not a.wandb_project or a.wandb_mode == "disabled":
        return None
    try:
        import wandb
    except ImportError as error:
        raise RuntimeError("--wandb_project requires the wandb package") from error
    run = wandb.init(project=a.wandb_project, entity=a.wandb_entity or None, group=a.wandb_group or None,
                     name=a.wandb_name or Path(a.out).name, mode=a.wandb_mode, dir=str(out_dir), config=vars(a))
    run.define_metric("optimizer_step")
    run.define_metric("train/*", step_metric="optimizer_step")
    run.define_metric("eval/*", step_metric="optimizer_step")
    return run


def distributed_evaluate_records(records, predictor, evaluation, name, temperature, heldout_sources,
                                 skip_overlong=False):
    """Run model inference on group-preserving rank shards, then let rank 0 write the canonical benchmark report."""
    from .benchmark import evaluate_records

    rank, world_size = dist.get_rank(), dist.get_world_size()
    shard_dir = Path(evaluation) / "_distributed" / name
    if rank == 0:
        shard_dir.mkdir(parents=True, exist_ok=False)
    dist.barrier()
    shard = distributed_group_slice(records, rank, world_size)
    with (shard_dir / f"rank-{rank:03d}.jsonl").open("w", encoding=ENCODING, newline="\n") as output:
        for record in shard:
            try:
                item = {"prediction": predictor(record)}
            except ContextLengthError as error:
                if not skip_overlong:
                    raise
                item = {"context_error": str(error)}
            output.write(json.dumps({"id": record["_meta"]["id"], **item}, allow_nan=False) + "\n")
    dist.barrier()
    report = rows = None
    if rank == 0:
        predictions = {}
        for path in sorted(shard_dir.glob("rank-*.jsonl")):
            with path.open(encoding=ENCODING) as source:
                for line in source:
                    item = json.loads(line)
                    if item["id"] in predictions:
                        raise ValueError(f"duplicate distributed evaluation record: {item['id']}")
                    predictions[item["id"]] = item
        expected = {record["_meta"]["id"] for record in records}
        if predictions.keys() != expected:
            raise ValueError(f"distributed evaluation coverage mismatch: {len(predictions)}/{len(expected)}")

        class CachedPredictor:
            def __init__(self, values, inference_temperature):
                self.values, self.temperature = values, inference_temperature

            def __call__(self, record):
                item = self.values[record["_meta"]["id"]]
                if "context_error" in item:
                    raise ContextLengthError(item["context_error"])
                return item["prediction"]

        report, rows = evaluate_records(records, CachedPredictor(predictions, predictor.temperature),
                                        Path(evaluation) / name, temperature, heldout_sources,
                                        skip_overlong=skip_overlong)
    dist.barrier()
    return report, rows


def evaluate_during_training(model, tok, dev, suite, out_dir, step, record_limit=0, transfer_suite=None,
                             eval_data=None):
    """Score held-out data, fitting temperature only on a separate suite calibration split."""
    from .benchmark import evaluate_records
    from .metrics import fit_temperature
    from .predictors import ModelPredictor

    evaluation = Path(out_dir) / "training_eval" / f"step-{step:06d}"
    records = ({"development": load_records(eval_data)} if eval_data else
               {split: load_split(suite, split) for split in ("calibration", "development")})
    heldout = () if eval_data else tuple(read_manifest(suite).get("holdout_sources", []))
    if record_limit:
        records = {split: limit_complete_groups(rows, record_limit) for split, rows in records.items()}
    was_training = model.training
    cuda = str(dev).startswith("cuda")
    if cuda:
        cuda_flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                      torch.backends.cuda.flash_sdp_enabled(), torch.backends.cuda.mem_efficient_sdp_enabled())
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(False); torch.backends.cuda.enable_mem_efficient_sdp(False)
    model.eval()
    predictor = ModelPredictor(model, tok, dev)
    try:
        temperature = 1.0
        if "calibration" in records:
            if dist.is_initialized():
                _, calibration_rows = distributed_evaluate_records(records["calibration"], predictor, evaluation, "calibration", 1.0, ())
                values = [fit_temperature(calibration_rows, aggregation="micro") if dist.get_rank() == 0 else None]
                dist.broadcast_object_list(values, src=0)
                temperature = values[0]
            else:
                _, calibration_rows = evaluate_records(records["calibration"], predictor, evaluation / "calibration")
                temperature = fit_temperature(calibration_rows, aggregation="micro")
        if dist.is_initialized():
            report, _ = distributed_evaluate_records(records["development"], predictor, evaluation, "development", temperature,
                                                       heldout, skip_overlong=bool(eval_data))
        else:
            report, _ = evaluate_records(records["development"], predictor, evaluation / "development", temperature,
                                         heldout_sources=heldout, skip_overlong=bool(eval_data))
        transfer = None
        if transfer_suite:
            transfer_records = load_split(transfer_suite, "development")
            if record_limit: transfer_records = limit_complete_groups(transfer_records, record_limit)
            heldout = tuple(read_manifest(transfer_suite).get("holdout_sources", []))
            if dist.is_initialized():
                transfer, _ = distributed_evaluate_records(transfer_records, predictor, evaluation, "transfer", temperature, heldout)
            else:
                transfer, _ = evaluate_records(transfer_records, predictor, evaluation / "transfer", temperature,
                                               heldout_sources=heldout)
    finally:
        model.train(was_training)
        if cuda:
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = cuda_flags[:2]
            torch.backends.cuda.enable_flash_sdp(cuda_flags[2]); torch.backends.cuda.enable_mem_efficient_sdp(cuda_flags[3])
    summary = None
    if not dist.is_initialized() or dist.get_rank() == 0:
        summary = {"optimizer_step": step, "temperature": temperature, "record_limit": record_limit,
                   "calibration_fitted": "calibration" in records,
                   "objective": report["objective"], "clean": report["clean"], "calibrated_clean": report["calibrated_clean"],
                   "coverage": report["coverage"], "transfer": transfer}
        write_json(evaluation / "summary.json", summary)
        history = Path(out_dir) / "training_eval" / "history.jsonl"
        with history.open("a", encoding=ENCODING, newline="\n") as output:
            output.write(json.dumps(summary, allow_nan=False) + "\n")
    if dist.is_initialized():
        dist.barrier()
    return summary


def wandb_eval_metrics(summary):
    metrics = {"optimizer_step": summary["optimizer_step"], "eval/objective": summary["objective"],
               "eval/temperature": summary["temperature"]}
    for prefix in ("clean", "calibrated_clean"):
        for name in ("acc", "nll", "ece", "brier", "confident_error_rate", "coverage_at_5pct_error"):
            metrics[f"eval/{prefix}/{name}"] = summary[prefix][name]
    if summary.get("transfer"):
        for prefix in ("clean", "calibrated_clean"):
            for name in ("acc", "nll", "ece", "brier", "confident_error_rate", "coverage_at_5pct_error"):
                metrics[f"eval/transfer/{prefix}/{name}"] = summary["transfer"][prefix][name]
    return metrics


def pinned_revision(a, manifest):
    """The base commit this run trains against: the suite's pin, or --base_revision when the suite has none."""
    revision = manifest.get("base_revisions", {}).get(a.base) if manifest else None
    if a.base_revision:
        if revision and revision != a.base_revision: raise ValueError("--base_revision conflicts with the suite's pinned revision")
        revision = a.base_revision
    if manifest and not revision:
        raise ValueError("base not pinned by the suite; pass --base_revision")
    return revision


def preflight(a):
    """Check local inputs before loading weights or reserving an output directory."""
    if a.base_load_path and not Path(a.base_load_path).is_dir():
        raise ValueError(f"base load path does not exist: {a.base_load_path}")
    manifest = read_manifest(a.suite) if a.suite else None
    pinned_revision(a, manifest)
    inputs = {}
    if a.data:
        from .data import _dataset_summary
        inputs["data"] = load_records(a.data)
        _validate_training_sources(inputs["data"], manifest)
        data_summary = _dataset_summary(inputs["data"], a.data)
    else:
        data_summary = None
    if a.suite:
        inputs["suite"] = load_split(a.suite, "train")
        validate_training(inputs["suite"], manifest)
    if not a.allow_eval_overlap and (a.eval_data or a.eval_before_start or a.eval_every_steps):
        from .suite import semantic_hash
        training = inputs["data"] if a.data else inputs["suite"]
        training_keys = {semantic_hash(record) for record in training}
        if a.replay:
            training_keys.update(semantic_hash(record) for record in inputs["suite"])
    if a.eval_data:
        from .data import _dataset_summary
        validation = load_records(a.eval_data)
        _dataset_summary(validation, a.eval_data)
        if not a.allow_eval_overlap and any(semantic_hash(record) in training_keys for record in validation):
            raise ValueError("--eval_data overlaps training data; use a separate held-out JSONL file")
    if a.eval_before_start or a.eval_every_steps:
        for directory, splits in ((None if a.eval_data else a.eval_suite or a.suite, ("calibration", "development")),
                                  (a.eval_transfer_suite, ("development",))):
            if not directory:
                continue
            if not Path(directory).is_dir():
                raise ValueError(f"evaluation suite must be a directory containing manifest.json: {directory}")
            for split in splits:
                records = load_split(directory, split)
                if not records:
                    raise ValueError(f"empty evaluation partition: {directory}/{split}.jsonl")
                if not a.allow_eval_overlap and any(semantic_hash(record) in training_keys for record in records):
                    raise ValueError(f"{Path(directory) / f'{split}.jsonl'} overlaps training data; "
                                     "use a separate held-out evaluation partition")
    return manifest, data_summary, inputs


def main(argv=None, *, parser_class=argparse.ArgumentParser):
    a = parse_args(argv, parser_class=parser_class)
    manifest, data_summary, inputs = preflight(a)
    if a.dry_run:
        print(json.dumps({"config": vars(a), "data": data_summary,
                          "note": "Token admission and backbone compatibility are checked when training starts."}, indent=2))
        return Path(a.out)
    dev = a.device or default_device()
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        if dev != "cuda":
            raise ValueError("distributed training requires CUDA")
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        if not 0 <= local_rank < torch.cuda.device_count():
            raise ValueError(f"LOCAL_RANK={local_rank} has no CUDA device; launch at most one process per visible GPU")
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda", local_rank))
        rank, world_size = dist.get_rank(), dist.get_world_size()
    else:
        rank = 0
    if dev == "cuda":
        print(json.dumps({"rank": rank, "local_rank": int(os.environ.get("LOCAL_RANK", "0")),
                          "world_size": world_size, "visible_gpus": torch.cuda.device_count(),
                          "cuda_device": torch.cuda.current_device(),
                          "device_name": torch.cuda.get_device_name(),
                          "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")}), flush=True)
    main_process = rank == 0
    out_dir = Path(a.out)
    import numpy as np
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed); rng = random.Random(a.seed)
    if dev == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if a.dtype == "bf16" else contextlib.nullcontext()
    revision = pinned_revision(a, manifest)
    holdout = manifest.get("holdout_sources", []) if manifest else []
    model_source = a.base_load_path or a.base
    load_revision = None if a.base_load_path else revision
    initial_checkpoint = Checkpoint(a.resume or a.init_from) if a.resume or a.init_from else None
    saved_tokenizer = initial_checkpoint is not None and initial_checkpoint.meta.tokenizer_saved
    from .backbones import get_backbone_adapter
    adapter_name = a.backbone_adapter
    if adapter_name == "auto":
        adapter_name = get_backbone_adapter("auto", multimodal=a.multimodal,
                                           source=model_source, revision=load_revision).name
    if saved_tokenizer and not initial_checkpoint.file("tokenizer_config.json").is_file():
        raise ValueError(f"{initial_checkpoint.path}: missing saved tokenizer_config.json")
    tok = load_preprocessor(initial_checkpoint.path if saved_tokenizer else model_source,
                            revision=None if saved_tokenizer else load_revision, multimodal=a.multimodal,
                            backbone_adapter=adapter_name)
    verbalizers = decision_verbalizers(tokenizer_of(tok)) if a.decision_mode == "lm_token" else None
    model = DecisionModel(model_source, tok, dev, lora=a.lora, revision=load_revision,
                          head_dim=a.head_dim, head_residual_dim=a.head_residual_dim,
                          lora_targets=a.lora_targets, lora_dropout=a.lora_dropout,
                          option_isolation=bool(a.option_isolation), special_embeddings=bool(a.special_embeddings),
                          dtype=torch.bfloat16 if a.weights_dtype == "bf16" else torch.float32,
                          multimodal=a.multimodal, backbone_adapter=adapter_name,
                          branch_mode=a.branch_mode, lora_target_modules=a.lora_target_modules,
                          decision_mode=a.decision_mode, verbalizers=verbalizers)
    for adapter_config in getattr(model.lm, "peft_config", {}).values():
        adapter_config.base_model_name_or_path = a.base
    if a.checkpointing:
        model.lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.lm.config.use_cache = False
    # what this run will save as head.pt; also the architecture a warm start must match
    meta = Meta(base=a.base, base_revision=revision, lora=a.lora, head_dim=a.head_dim,
                head_residual_dim=a.head_residual_dim,
                head_type="residual" if a.head_residual_dim else "linear",
                option_isolation=bool(a.option_isolation),
                special_embeddings=model.special_embeddings, multimodal=a.multimodal,
                backbone_adapter=model.backbone_adapter, branch_mode=model.branch_mode, tokenizer_saved=True,
                weights_dtype=a.weights_dtype, holdout=holdout,
                decision_mode=a.decision_mode, verbalizers=model.verbalizers)
    init_source = None
    if initial_checkpoint is not None:
        # Start from an already trained adapter and pointer head for the RLCR or domain-adaptation stage.
        init_source = initial_checkpoint.warm_start(model, meta)
        if main_process:
            print(f"{'resume' if a.resume else 'delta'}: loaded {init_source['resolved']}: "
                  f"{init_source['adapter_tensors']} adapter tensors and the decision readout", flush=True)
    if main_process:
        print(f"device={dev} world_size={world_size} trainable params={sum(p.numel() for p in model.trainable_parameters())/1e6:.1f}M", flush=True)

    reqs, admission = training_requests(a, tok, manifest, model, inputs)
    del inputs
    suite_hash = digest(Path(a.suite) / "manifest.json") if manifest else None
    _, padding_per_epoch = distributed_slice(reqs, rank, world_size)
    per_rank_records = math.ceil(len(reqs) / world_size)
    micro_per_epoch = math.ceil(per_rank_records / a.batch)
    planned_steps = a.epochs * math.ceil(micro_per_epoch / a.accum)
    steps = min(planned_steps, a.max_steps) if a.max_steps else planned_steps
    global_batch = a.batch * a.accum * world_size
    from .resume import capture_rng, dataset_fingerprint, load_trainer_state, restore_rng, save_trainer_state
    data_fingerprint = dataset_fingerprint(reqs)
    resume_state = load_trainer_state(a.resume, vars(a), data_fingerprint, world_size, dev) if a.resume else None
    if resume_state:
        if resume_state["total_steps"] != steps:
            raise ValueError("--resume must retain the original optimizer schedule length")
        if (resume_state["optimizer_step"] >= steps or
                (a.early_stop_patience and resume_state["stale_evals"] >= a.early_stop_patience)):
            raise ValueError("this training schedule has already finished; use --init-from for further training")
        best_checkpoint = resume_state["best_checkpoint"]
        if best_checkpoint and not Path(best_checkpoint).is_dir():
            raise ValueError(f"resume's selected checkpoint is missing: {best_checkpoint}")
    if main_process:
        out_dir.mkdir(parents=True)
    if distributed:
        dist.barrier()
    tracker = start_wandb(a, out_dir) if main_process else None
    if main_process:
        write_json(out_dir / "data_admission.json", admission)
        write_json(out_dir / "training_config.json", {"args": vars(a), "suite_sha256": suite_hash, "base_revision": revision,
                   "init_source": init_source, "holdout": holdout, "dataset_sha256": data_fingerprint,
                   "resume_from": str(Path(a.resume).resolve()) if a.resume else None,
                   "distributed": {"world_size": world_size, "global_effective_batch": global_batch,
                                   "per_rank_records": per_rank_records, "padding_records_per_epoch": padding_per_epoch}})
        print(f"{len(reqs)} training requests (holdout={holdout}), questions by type "
              f"{dict(Counter(q['qtype'] for r in reqs for q in materialize(r)['questions']))}")
        print(f"world_size={world_size} local_batch={a.batch} accum={a.accum} global_effective_batch={global_batch} "
              f"optimizer_steps={steps}/{planned_steps}", flush=True)
        if tracker:
            tracker.config.update({"world_size": world_size, "global_effective_batch": global_batch,
                                   "planned_optimizer_steps": planned_steps})

    head_params = list(model.head.parameters()) if model.head is not None else []
    head_ids = {id(p) for p in head_params}
    groups = [{"params": [p for p in model.trainable_parameters() if id(p) not in head_ids], "lr": a.lr}]
    if head_params:
        groups.append({"params": head_params, "lr": a.head_lr or a.lr})
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.weight_decay)
    sched = learning_rate_schedule(opt, [group["lr"] for group in groups], steps)
    distributed_forward = None
    if distributed:
        device_index = torch.cuda.current_device()
        distributed_forward = distributed_model(model, device_index)
        torch.manual_seed(a.seed + rank)
    eval_suite = a.eval_suite or a.suite
    model.train(); t0 = time.time(); run = Counter(); step_run = Counter(); step = seen = tokens_seen = peak_mem = 0
    last_eval_step = None
    best_eval_metric = best_eval_step = None
    best_checkpoint = None
    stale_evals = 0
    early_stopped = False
    saved_checkpoint_steps = set()
    order = list(range(len(reqs)))
    cursor_epoch = cursor_microbatch = 0
    if resume_state:
        opt.load_state_dict(resume_state["optimizer"])
        sched.load_state_dict(resume_state["scheduler"])
        step = resume_state["optimizer_step"]
        seen, tokens_seen, peak_mem = (resume_state[key] for key in ("records_seen", "tokens_seen", "peak_mem"))
        peak_mem = resume_state["rank_rng"][rank].get("peak_mem", peak_mem)
        run = Counter(resume_state["run"])
        last_eval_step = resume_state["last_eval_step"]
        best_eval_metric, best_eval_step, best_checkpoint, stale_evals = (
            resume_state[key] for key in ("best_eval_metric", "best_eval_step", "best_checkpoint", "stale_evals"))
        cursor_epoch, cursor_microbatch = resume_state["epoch"], resume_state["next_microbatch"]
        order = resume_state["order"].tolist()
        if len(order) != len(reqs) or sorted(order) != list(range(len(reqs))):
            raise ValueError("resume checkpoint has an invalid training record order")
        restore_rng(resume_state["rank_rng"][rank], rng, dev)
        t0 -= resume_state["elapsed_seconds"]

    def selected_checkpoint():
        if best_checkpoint is None:
            return None
        selected = Path(best_checkpoint)
        return str(selected.relative_to(out_dir.resolve())) if selected.is_relative_to(out_dir.resolve()) else str(selected)

    def save_checkpoint(directory, checkpoint_step):
        directory = Path(directory)
        if main_process:
            directory.mkdir(parents=True, exist_ok=directory == out_dir)
        if distributed:
            dist.barrier()
        if main_process:
            model.lm.save_pretrained(directory, save_embedding_layers=False)
        if main_process:
            checkpoint_meta = replace(meta, head=model.head.state_dict() if model.head is not None else None,
                                      extra={"args": vars(a), "suite_sha256": suite_hash, "init_source": init_source,
                                             "resume_from": str(Path(a.resume).resolve()) if a.resume else None,
                                             "optimizer_step": checkpoint_step})
            write_meta(directory, checkpoint_meta)
            tok.save_pretrained(directory)
        rank_rng = [None] * world_size if main_process else None
        local_rng = capture_rng(rng, dev)
        local_rng["peak_mem"] = peak_mem
        if distributed:
            dist.gather_object(local_rng, rank_rng, dst=0)
        else:
            rank_rng = [local_rng]
        if main_process:
            save_trainer_state(directory, {
                "args": vars(a), "dataset_sha256": data_fingerprint, "world_size": world_size, "device": dev,
                "optimizer_step": checkpoint_step, "total_steps": steps,
                "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "epoch": cursor_epoch, "next_microbatch": cursor_microbatch,
                "order": torch.tensor(order, dtype=torch.int64), "rank_rng": rank_rng,
                "records_seen": seen, "tokens_seen": tokens_seen, "peak_mem": peak_mem,
                "elapsed_seconds": time.time() - t0, "run": dict(run), "last_eval_step": last_eval_step,
                "best_eval_metric": best_eval_metric, "best_eval_step": best_eval_step,
                "best_checkpoint": best_checkpoint, "stale_evals": stale_evals,
            })
        if distributed:
            dist.barrier()
        if directory != out_dir:
            saved_checkpoint_steps.add(checkpoint_step)

    def run_evaluation():
        nonlocal last_eval_step, best_eval_metric, best_eval_step, best_checkpoint, stale_evals
        summary = evaluate_during_training(model, tok, dev, eval_suite, out_dir, step, a.eval_records,
                                           a.eval_transfer_suite or None, a.eval_data or None)
        if main_process:
            stop = improved = False
            metric_value = None
            if a.early_stop_patience:
                split_name, metric_name = a.early_stop_metric.split("_", 1)
                metric_report = summary["clean"] if split_name == "development" else summary["transfer"]["clean"]
                metric_value = float(metric_report[metric_name])
                best_eval_metric, stale_evals, improved = early_stop_update(
                    metric_value, best_eval_metric, stale_evals,
                    maximize=metric_name == "acc", min_delta=a.early_stop_min_delta,
                )
                if improved:
                    best_eval_step = step
                stop = step > 0 and stale_evals >= a.early_stop_patience
            print(f"eval step {step}/{steps} acc {summary['clean']['acc']:.3f} nll {summary['clean']['nll']:.3f} "
                  f"cal_nll {summary['calibrated_clean']['nll']:.3f} T {summary['temperature']:.3f}", flush=True)
            if tracker:
                metrics = wandb_eval_metrics(summary)
                if a.early_stop_patience:
                    metrics.update({"eval/early_stop_stale_evaluations": stale_evals,
                                    "eval/early_stop_best": best_eval_metric})
                tracker.log(metrics)
        else:
            stop = improved = False
            metric_value = None
        if distributed:
            state = [stop, improved, metric_value, best_eval_metric, best_eval_step, stale_evals]
            dist.broadcast_object_list(state, src=0)
            stop, improved, metric_value, best_eval_metric, best_eval_step, stale_evals = state
        last_eval_step = step
        if improved:
            checkpoint = out_dir / "checkpoints" / f"step-{step:06d}"
            best_checkpoint = str(checkpoint.resolve())
            save_checkpoint(checkpoint, step)
        if main_process and a.early_stop_patience:
            selected = selected_checkpoint()
            state = {
                "metric": a.early_stop_metric, "patience": a.early_stop_patience,
                "min_delta": a.early_stop_min_delta, "best": best_eval_metric,
                "best_step": best_eval_step, "selected_checkpoint": selected,
                "stale_evaluations": stale_evals, "last_step": step,
                "last_value": metric_value, "stop": stop,
            }
            write_json(out_dir / "early_stopping.json", state)
            write_json(out_dir / "selection.json", {
                "selected_checkpoint": selected, "metric": a.early_stop_metric,
                "value": best_eval_metric, "step": best_eval_step,
                "root_checkpoint_semantics": "final training weights",
            })
        if distributed:
            dist.barrier()
        return stop

    if not resume_state and evaluation_due(0, steps, a.eval_every_steps, a.eval_before_start):
        run_evaluation()
    start_epoch, start_microbatch = cursor_epoch, cursor_microbatch
    for ep in range(start_epoch, a.epochs):
        first_microbatch = start_microbatch if ep == start_epoch else 0
        if first_microbatch == 0:
            rng.shuffle(order)
        epoch_reqs, _ = distributed_slice([reqs[index] for index in order], rank, world_size)
        for mb in range(first_microbatch, micro_per_epoch):
            chunk = epoch_reqs[mb * a.batch : (mb + 1) * a.batch]
            batch = encode_batch(model, tok, a, chunk, ep)
            sync_now = (mb + 1) % a.accum == 0 or mb + 1 == micro_per_epoch
            sync_module = distributed_forward
            sync_context = sync_module.no_sync() if sync_module is not None and not sync_now else contextlib.nullcontext()
            progress = step / max(steps - 1, 1)
            rlcr_sigma = a.rlcr_sigma_start + progress * (a.rlcr_sigma_end - a.rlcr_sigma_start)
            with sync_context:
                loss, terms = batch_loss(model, a, batch, dev, autocast, distributed_forward,
                                         rlcr_sigma=rlcr_sigma)
                # Weight by source records in the local accumulation group. DDP averages these equal-sized rank means.
                group_records = accumulation_records(len(epoch_reqs), a.batch, a.accum, mb) * (len(batch) / len(chunk))
                (loss / group_records).backward()
            accumulate_metrics(step_run, terms)
            step_run["n"] += len(batch); step_run["tokens"] += sum(v.tokens for v in batch)
            peak_mem = max(peak_mem, allocated_bytes(dev))
            if sync_now:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                step_run["grad_norm"] = float(grad_norm)
                opt.step(); sched.step(); opt.zero_grad(); step += 1
                cursor_epoch, cursor_microbatch = ((ep + 1, 0) if mb + 1 == micro_per_epoch else (ep, mb + 1))
                if dev == "mps": empty_cache(dev)   # MPS only: per-step cache release keeps the unified-memory footprint down; on CUDA it would just slow the step
                reduced = reduce_counter(step_run, dev)
                accumulate_metrics(run, reduced)
                seen += int(reduced["n"]); tokens_seen += int(reduced["tokens"])
                if tracker:
                    tracker.log({"optimizer_step": step, "train/epoch": ep,
                                 "train/objective": reduced["objective"] / reduced["n"],
                                 "train/ce": reduced["ce"] / reduced["n"],
                                 "train/rlcr_policy": reduced["rlcr_policy"] / max(reduced["rlcr_n"], 1),
                                 "train/rlcr_policy_weighted": (a.rlcr_policy_w * reduced["rlcr_policy"]
                                                               / max(reduced["rlcr_n"], 1)),
                                 "train/rlcr_reward": reduced["rlcr_reward"] / max(reduced["rlcr_n"], 1),
                                 "train/rlcr_brier": reduced["rlcr_brier"] / max(reduced["rlcr_n"], 1),
                                 "train/rlcr_correct": reduced["rlcr_correct"] / max(reduced["rlcr_n"], 1),
                                 "train/rlcr_sigma": rlcr_sigma,
                                 "train/grad_norm_pre_clip": reduced["grad_norm"] / world_size,
                                 "train/lr": sched.get_last_lr()[0], "train/records_seen": seen,
                                 "train/forward_tokens": tokens_seen, "train/seconds_per_record": (time.time() - t0) / seen})
                step_run = Counter()
                if step % 10 == 0 and main_process:
                    print(f"ep{ep} step {step}/{steps} objective {run['objective']/run['n']:.3f} "
                          f"ce {run['ce']/run['n']:.3f} policy_raw {run['rlcr_policy']/max(run['rlcr_n'],1):.3f} "
                          f"reward {run['rlcr_reward']/max(run['rlcr_n'],1):.3f} "
                          f"grad_norm {reduced['grad_norm']/world_size:.3f} {(time.time()-t0)/seen:.3f}s/rec", flush=True)
                    run = Counter()
                if evaluation_due(step, steps, a.eval_every_steps):
                    early_stopped = run_evaluation()
                if (a.checkpoint_every_steps and (step % a.checkpoint_every_steps == 0 or step == steps)
                        and step not in saved_checkpoint_steps):
                    checkpoint = out_dir / "checkpoints" / f"step-{step:06d}"
                    save_checkpoint(checkpoint, step)
                    if main_process:
                        print(f"checkpoint step {step}: {checkpoint}", flush=True)
                if early_stopped and main_process:
                    print(f"early stop at step {step}: {a.early_stop_metric} did not improve for "
                          f"{stale_evals} evaluations", flush=True)
                if step >= steps or early_stopped:
                    break
        if step >= steps or early_stopped:
            break

    if a.eval_every_steps and last_eval_step != step:
        run_evaluation()

    peak_mem = reduce_max(peak_mem, dev)
    peak_rss = reduce_max(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024), dev)
    save_checkpoint(out_dir, step)
    if main_process:
        write_json(out_dir / "training_metrics.json", {"wall_seconds": time.time() - t0, "records_seen": seen,
                   "requested_records": a.epochs * admission["requested_records"],
                   "input_records": admission["requested_records"], "admitted_records": admission["admitted_records"],
                   "distributed_padding_records": a.epochs * padding_per_epoch,
                   "truncated_records": 0, "rejected_records": admission["rejected_records"],
                   "optimizer_steps": step,
                   "planned_optimizer_steps": planned_steps, "forward_tokens": tokens_seen,
                   "early_stopped": early_stopped, "early_stop_metric": a.early_stop_metric,
                   "early_stop_best": best_eval_metric, "early_stop_best_step": best_eval_step,
                   "selected_checkpoint": selected_checkpoint(),
                   "early_stop_stale_evaluations": stale_evals,
                   "peak_device_bytes": peak_mem, "device": dev, "dtype": a.dtype, "batch": a.batch,
                   "world_size": world_size, "global_effective_batch": global_batch, "peak_rss_bytes": peak_rss})
        if tracker:
            write_json(out_dir / "wandb.json", {"id": tracker.id, "name": tracker.name, "project": tracker.project,
                                                 "entity": tracker.entity, "url": tracker.url})
            tracker.finish()
        print("saved", a.out, flush=True)
    if distributed:
        # NCCL teardown can create a CUDA context on another local device.
        # Release cached training buffers on every rank before that happens.
        empty_cache(dev)
        dist.barrier()
        dist.destroy_process_group()
    return out_dir


if __name__ == "__main__":
    main()

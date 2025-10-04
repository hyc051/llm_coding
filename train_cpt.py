import os
import json
import math
import time
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    get_linear_schedule_with_warmup
)
from tqdm import tqdm

from quantilization import (
    replace_linear_with_quant,
    add_all_lora_variants,
    activate_lora_for_bitwidth_config,
    apply_bits_by_suffix,
    BW_CONFIGS,
    calibrate_activation_stats,
    print_model_config,
    QuantLinear,
    lock_all_activation_ema,
)

class CPTScheduler:
    """
    半周期余弦 CPT 调度，每个 cycle 从最低位宽升到最高位宽，周期末重启：
    B_t = B_min + (B_max - B_min) * 0.5 * (1 - cos(pi * t/T)),  t ∈ [0, T)
    """
    def __init__(self, total_steps, cycle_length=200, min_config="bw4", max_config="bw8"):
        self.cycle_length = cycle_length
        self.total_steps = total_steps
        self.min_config = min_config
        self.max_config = max_config

        self.config_to_bits = {"bw16": 16, "bw8": 8, "bw6": 6, "bw4": 4, "mixed": 5}
        self.bits_to_configs = {16: "bw16", 8: "bw8", 6: "bw6", 5: "mixed", 4: "bw4"}

        self.min_bits = self.config_to_bits[min_config]
        self.max_bits = self.config_to_bits[max_config]
        self.available_bits = [4, 5, 6, 8, 16]

    def get_precision_at_step(self, step):
        # 归一化到 [0,1)
        t = ((step - 1) % self.cycle_length) / self.cycle_length
        # 半周期余弦：min -> max
        cos_part = (1 - math.cos(math.pi * t)) / 2.0  # [0,1]
        current_bits = self.min_bits + (self.max_bits - self.min_bits) * cos_part
        nearest = min(self.available_bits, key=lambda x: abs(x - current_bits))
        return current_bits, self.bits_to_configs[nearest]

    def get_config(self, step):
        _, cfg = self.get_precision_at_step(step)
        return cfg

    def get_schedule_info(self, step):
        bits, cfg = self.get_precision_at_step(step)
        pos = (step - 1) % self.cycle_length
        cyc = (step - 1) // self.cycle_length + 1
        phase = pos / self.cycle_length
        return {
            "continuous_bits": bits,
            "quantized_config": cfg,
            "cycle": cyc,
            "position_in_cycle": pos,
            "phase": phase
        }

    def visualize_schedule(self, steps=None, writer=None):
        if steps is None:
            steps = min(self.cycle_length, self.total_steps)
        w = writer or print
        w("\nCPT Schedule (min->max, restart each cycle):")
        w("=" * 60)
        stride = max(1, steps // 20)
        for i in range(1, steps + 1, stride):
            bits, cfg = self.get_precision_at_step(i)
            bar = "█" * int(bits * 2)
            w(f"Step {i:4d}: {bar:<32} {bits:4.1f} bits -> {cfg}")


# dataset
def build_squad_dataset(tokenizer, split="train", max_len=384, num_samples=None):
    ds = load_dataset("squad", split=split)
    if num_samples is not None:
        ds = ds.select(range(min(num_samples, len(ds))))

    def _process_example(ex):
        context = ex["context"]
        question = ex["question"]
        answer = ex["answers"]["text"][0] if ex["answers"]["text"] else ""

        prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
        enc_prompt = tokenizer(prompt, add_special_tokens=False, truncation=True, max_length=max_len - 50)
        enc_answer = tokenizer(" " + answer.strip(), add_special_tokens=False, truncation=True, max_length=50)

        input_ids = enc_prompt["input_ids"] + enc_answer["input_ids"]
        labels = [-100] * len(enc_prompt["input_ids"]) + enc_answer["input_ids"]

        input_ids = input_ids[:max_len]
        labels = labels[:max_len]
        attention_mask = [1] * len(input_ids)

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    ds = ds.map(_process_example, remove_columns=ds.column_names, desc="Tokenizing SQuAD")
    return ds


def collate_pad(batch, pad_id):
    maxlen = max(len(x["input_ids"]) for x in batch)
    input_ids, attn, labels = [], [], []
    for ex in batch:
        l = len(ex["input_ids"])
        pad_len = maxlen - l
        input_ids.append(ex["input_ids"] + [pad_id] * pad_len)
        attn.append(ex["attention_mask"] + [0] * pad_len)
        labels.append(ex["labels"] + [-100] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


@torch.no_grad()
def evaluate_model(model, dataloader, device, max_batches=50):
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        valid_tokens = (batch["labels"] != -100).sum().item()
        total_loss += outputs.loss.item() * valid_tokens
        total_tokens += valid_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    model.train()
    return {"loss": avg_loss, "perplexity": perplexity}


# train
def train_cpt(
    model_id="openai-community/gpt2",
    batch_size=8,
    learning_rate=1e-4,
    total_steps=1000,
    warmup_ratio=0.1,
    lora_r=32,
    lora_alpha=16.0,
    lora_dropout=0.0,
    eval_every=100,
    save_every=500,
    output_dir="ckpts_cpt",
    seed=42,
    use_mixed_precision=False,
    cycle_length=200,
    min_config="bw4",
    max_config="bw16",
    enable_cycle_ema_refresh=False,  
    ema_refresh_steps=20,
):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    print("Training method: CPT")
    print(f"  Cycle length: {cycle_length}")
    print(f"  Precision range: {min_config} -> {max_config}")

    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision and device == "cuda" else None

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_id)
    replace_linear_with_quant(model, default_bits=(None, None))
    add_all_lora_variants(model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout)

    for p in model.parameters():
        p.requires_grad = False
    for n, p in model.named_parameters():
        if ".loras." in n:
            p.requires_grad = True
    model.to(device)

    print_model_config(model)

    train_ds = build_squad_dataset(tokenizer, split="train", max_len=384)
    val_ds = build_squad_dataset(tokenizer, split="validation", max_len=384, num_samples=1000)

    import platform
    num_workers = 0 if platform.system() == "Windows" else 2

    train_loader = DataLoader(
        train_ds.shuffle(seed=seed),
        batch_size=batch_size,
        collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id),
        drop_last=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id),
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    train_iter = iter(train_loader)

    # calibrate
    apply_bits_by_suffix(model, max_config)
    activate_lora_for_bitwidth_config(model, max_config)
    calibrate_activation_stats(model, train_loader, steps=min(200, len(train_loader)), device=device)
    lock_all_activation_ema(model, True)

    # optimizer
    lora_params = [p for n, p in model.named_parameters() if ".loras." in n and p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=learning_rate, weight_decay=0.01)
    warmup_steps = int(warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps)

    print("\nValidating configurations:")
    tags = list(BW_CONFIGS.keys())
    for tag in tags:
        apply_bits_by_suffix(model, tag)
        active = activate_lora_for_bitwidth_config(model, tag)
        print(f"  Config '{tag}': {active} LoRA layers activated")

    cpt_scheduler = CPTScheduler(
        total_steps=total_steps, cycle_length=cycle_length, min_config=min_config, max_config=max_config
    )

    pbar = tqdm(total=total_steps, desc="CPT Training", dynamic_ncols=True, leave=True)

    def log(msg=""):
        try:
            pbar.write(str(msg))
        except Exception:
            print(str(msg))

    cpt_scheduler.visualize_schedule(steps=cycle_length, writer=log)

    print(f"\nStarting CPT training for {total_steps} steps")
    model.train()
    train_stats = defaultdict(list)
    best_val_loss = float("inf")
    prev_config = None

    os.makedirs(output_dir, exist_ok=True)

    bit_map = {"bw4": 4, "mixed": 5, "bw6": 6, "bw8": 8, "bw16": 16}

    for step in range(1, total_steps + 1):
        schedule_info = cpt_scheduler.get_schedule_info(step)
        config = schedule_info["quantized_config"]

        if config != prev_config:
            log(f"\n[Step {step}] cycle={schedule_info['cycle']} "
                f"phase={schedule_info['phase']:.2f} "
                f"bits={schedule_info['continuous_bits']:.1f} -> {config}")
            prev_config = config

            if enable_cycle_ema_refresh and ((step - 1) % cycle_length == 0):
                log(f"[Step {step}] short EMA refresh at high precision ({max_config}) for {ema_refresh_steps} steps")
                lock_all_activation_ema(model, False)
                apply_bits_by_suffix(model, max_config)
                activate_lora_for_bitwidth_config(model, max_config)
                model.eval()
                with torch.no_grad():
                    for _ in range(min(ema_refresh_steps, len(train_loader))):
                        try:
                            b = next(train_iter)
                        except StopIteration:
                            train_iter = iter(train_loader)
                            b = next(train_iter)
                        _ = model(**{k: v.to(device) for k, v in b.items()})
                model.train()
                lock_all_activation_ema(model, True)
                apply_bits_by_suffix(model, config)
                activate_lora_for_bitwidth_config(model, config)
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        batch = {k: v.to(device) for k, v in batch.items()}
        apply_bits_by_suffix(model, config)
        activate_lora_for_bitwidth_config(model, config)

        # change lr optimization
        cur_bits = bit_map[config]
        lr_scale = (cur_bits / 16.0) ** 2  
        for g in optimizer.param_groups:
            g["lr"] = learning_rate * lr_scale

        # forward & backward
        optimizer.zero_grad(set_to_none=True)
        if use_mixed_precision and scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(**batch)
                loss = outputs.loss
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            outputs = model(**batch)
            loss = outputs.loss
            if not loss.requires_grad:
                raise RuntimeError("Loss doesn't have gradients")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
            optimizer.step()

        scheduler.step()

        # record
        train_stats[f"loss_{config}"].append(loss.item())
        train_stats["continuous_bits"].append(schedule_info["continuous_bits"])
        train_stats["config_sequence"].append(config)
        train_stats["lr"].append(scheduler.get_last_lr()[0])

        # progress bar
        pbar.update(1)
        pbar.set_postfix({
            "bits": f"{schedule_info['continuous_bits']:.1f}",
            "config": config,
            "loss": f"{loss.item():.4f}",
            "lr": f"{scheduler.get_last_lr()[0]:.2e}"
        })

        # eval
        if step % eval_every == 0:
            lines = [f"\n[Step {step}] Evaluating all configurations..."]
            eval_results = {}
            for eval_tag in tags:
                apply_bits_by_suffix(model, eval_tag)
                activate_lora_for_bitwidth_config(model, eval_tag)
                metrics = evaluate_model(model, val_loader, device, max_batches=30)
                eval_results[eval_tag] = metrics
                lines.append(f"  {eval_tag}: loss={metrics['loss']:.4f}, ppl={metrics['perplexity']:.2f}")
            log("\n".join(lines))

            avg_val_loss = sum(m["loss"] for m in eval_results.values()) / len(eval_results)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    "step": step,
                    "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items() if ".loras." in k},
                    "eval_results": eval_results,
                    "training_method": "CPT",
                    "cycle_length": cycle_length,
                }, os.path.join(output_dir, "best_model_cosine_cpt.pt"))
                log(f"  New best model saved! (avg_loss={avg_val_loss:.4f})")

            apply_bits_by_suffix(model, config)
            activate_lora_for_bitwidth_config(model, config)
            model.train()

        if step % save_every == 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint_cpt_step_{step}.pt")
            torch.save({
                "step": step,
                "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items() if ".loras." in k},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_stats": dict(train_stats),
                "training_method": "CPT",
            }, checkpoint_path)
            log(f"\nCheckpoint saved to {checkpoint_path}")

    pbar.close()
    print("Final Evaluation")
    final_results = {}
    for tag in tags:
        apply_bits_by_suffix(model, tag)
        activate_lora_for_bitwidth_config(model, tag)
        metrics = evaluate_model(model, val_loader, device, max_batches=100)
        final_results[tag] = metrics
        print(f"{tag}: loss={metrics['loss']:.4f}, perplexity={metrics['perplexity']:.2f}")

    final_model_path = os.path.join(output_dir, "final_model_cpt.pt")
    torch.save({
        "model_state_dict": {k: v.cpu() for k, v in model.state_dict().items() if ".loras." in k},
        "final_results": final_results,
        "config": {
            "model_id": model_id,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "total_steps": total_steps,
            "training_method": "CPT",
            "cycle_length": cycle_length,
        }
    }, final_model_path)
    print(f"\nFinal model saved to {final_model_path}")

    return model, final_results


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Train GPT-2 with CPT on SQuAD")
    parser.add_argument("--model_id", type=str, default="openai-community/gpt2")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--total_steps", type=int, default=1000)
    parser.add_argument("--lora_r", type=int, default=32)
    parser.add_argument("--lora_alpha", type=float, default=16.0)
    parser.add_argument("--eval_every", type=int, default=100)
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--output_dir", type=str, default="ckpts_cpt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mixed_precision", action="store_true")
    parser.add_argument("--cycle_length", type=int, default=200)
    parser.add_argument("--min_config", type=str, default="bw4")
    parser.add_argument("--max_config", type=str, default="bw16")
    parser.add_argument("--enable_cycle_ema_refresh", action="store_true")
    parser.add_argument("--ema_refresh_steps", type=int, default=20)

    args = parser.parse_args()

    print("Configuration:")
    for k, v in vars(args).items():
        print(f"  {k}: {v}")

    train_cpt(
        model_id=args.model_id,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        total_steps=args.total_steps,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        eval_every=args.eval_every,
        save_every=args.save_every,
        output_dir=args.output_dir,
        seed=args.seed,
        use_mixed_precision=args.mixed_precision,
        cycle_length=args.cycle_length,
        min_config=args.min_config,
        max_config=args.max_config,
        enable_cycle_ema_refresh=args.enable_cycle_ema_refresh,
        ema_refresh_steps=args.ema_refresh_steps,
    )

    print("\n" + "=" * 50)
    print("Training Complete!")
    print("=" * 50)


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    main()

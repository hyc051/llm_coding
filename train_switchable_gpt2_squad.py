
import os
import json
import time
from itertools import cycle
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
    count_lora_params,
    count_quantized_layers,
    calibrate_activation_stats,
    print_model_config,
    QuantLinear,
    lock_all_activation_ema,
)

# dataset config
def build_squad_dataset(tokenizer, split="train", max_len=384, num_samples=None):

    ds = load_dataset("squad", split=split)
    
    if num_samples is not None:
        ds = ds.select(range(min(num_samples, len(ds))))
    
    def _process_example(ex):
        context = ex["context"]
        question = ex["question"]
        
        if ex["answers"]["text"] and len(ex["answers"]["text"]) > 0:
            answer = ex["answers"]["text"][0]
        else:
            answer = ""
        
        # prompt+answer
        prompt = f"Context: {context}\nQuestion: {question}\nAnswer:"
        enc_prompt = tokenizer(
            prompt, 
            add_special_tokens=False, 
            truncation=True, 
            max_length=max_len - 50  
        )
        
        enc_answer = tokenizer(
            " " + answer.strip(), 
            add_special_tokens=False, 
            truncation=True, 
            max_length=50  
        )
        
        input_ids = enc_prompt["input_ids"] + enc_answer["input_ids"]
        
        # conpute loss only on answer part
        labels = [-100] * len(enc_prompt["input_ids"]) + enc_answer["input_ids"]
        
        input_ids = input_ids[:max_len]
        labels = labels[:max_len]
        
        attention_mask = [1] * len(input_ids)
        
        return {
            "input_ids": input_ids, 
            "attention_mask": attention_mask, 
            "labels": labels
        }
    
    ds = ds.map(_process_example, remove_columns=ds.column_names, desc="Tokenizing SQuAD")
    return ds

def collate_pad(batch, pad_id):
    # padding to the max length in the batch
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

# evaluation 
@torch.no_grad()
def evaluate_model(model, dataloader, device, max_batches=50):
    model.eval()
    total_loss = 0
    total_tokens = 0
    
    for i, batch in enumerate(dataloader):
        if i >= max_batches:
            break
        
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        
        # total loss and token count
        valid_tokens = (batch["labels"] != -100).sum().item()
        total_loss += outputs.loss.item() * valid_tokens
        total_tokens += valid_tokens
    
    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    model.train()
    return {"loss": avg_loss, "perplexity": perplexity}

# train 
def train_switchable_precision(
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
    output_dir="ckpts",
    seed=42,
    use_mixed_precision=False
):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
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
    
    #datasets loading
    train_ds = build_squad_dataset(tokenizer, split="train", max_len=384)
    val_ds = build_squad_dataset(tokenizer, split="validation", max_len=384, num_samples=1000)
    
    import platform
    num_workers = 0 if platform.system() == 'Windows' else 2
    
    train_loader = DataLoader(
        train_ds.shuffle(seed=seed),
        batch_size=batch_size,
        collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id),
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True if device == "cuda" else False
    )
    
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        collate_fn=lambda b: collate_pad(b, tokenizer.pad_token_id),
        num_workers=num_workers,
        pin_memory=True if device == "cuda" else False
    )
    
    train_iter = iter(train_loader)
    apply_bits_by_suffix(model, "bw16")
    activate_lora_for_bitwidth_config(model, "bw16")  
    calibrate_activation_stats(model, train_loader, steps=min(200, len(train_loader)), device=device)
    lock_all_activation_ema(model, True)
    
    lora_params = [p for n, p in model.named_parameters() if ".loras." in n and p.requires_grad]
    optimizer = torch.optim.AdamW(lora_params, lr=learning_rate, weight_decay=0.01)
    
    warmup_steps = int(warmup_ratio * total_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=warmup_steps, 
        num_training_steps=total_steps
    )
    
    print("\nValidating configurations:")
    tags = list(BW_CONFIGS.keys())
    
    for tag in tags:
        apply_bits_by_suffix(model, tag)
        active = activate_lora_for_bitwidth_config(model, tag)
        print(f"  Config '{tag}': {active} LoRA layers activated")
        if active == 0:
            raise RuntimeError(f"No LoRA layers activated for config '{tag}'")
    
    print(f"\nStarting training for {total_steps} steps")
    
    model.train()
    # stats
    train_stats = defaultdict(list)
    best_val_loss = float('inf')
    
    os.makedirs(output_dir, exist_ok=True)
    pbar = tqdm(total=total_steps, desc="Training")
    
    for step, tag in zip(range(1, total_steps + 1), cycle(tags)):
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)
        
        batch = {k: v.to(device) for k, v in batch.items()}
        
        # activate lora
        apply_bits_by_suffix(model, tag)
        active_layers = activate_lora_for_bitwidth_config(model, tag)
        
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
        
        train_stats[f"loss_{tag}"].append(loss.item())
        train_stats["lr"].append(scheduler.get_last_lr()[0])
        
        pbar.update(1)
        pbar.set_postfix({
            "config": tag,
            "loss": f"{loss.item():.4f}",
            "lr": f"{scheduler.get_last_lr()[0]:.2e}"
        })
        
        if step % eval_every == 0:
            print(f"\n[Step {step}] Evaluating...")
            eval_results = {}
            
            for eval_tag in tags:
                apply_bits_by_suffix(model, eval_tag)
                activate_lora_for_bitwidth_config(model, eval_tag)
                metrics = evaluate_model(model, val_loader, device, max_batches=30)
                eval_results[eval_tag] = metrics
                print(f"  {eval_tag}: loss={metrics['loss']:.4f}, ppl={metrics['perplexity']:.2f}")
            
            avg_val_loss = sum(m['loss'] for m in eval_results.values()) / len(eval_results)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save({
                    'step': step,
                    'model_state_dict': {k: v.cpu() for k, v in model.state_dict().items() if ".loras." in k},
                    'eval_results': eval_results,
                }, os.path.join(output_dir, "best_model.pt"))
                print(f"  New best model saved! (avg_loss={avg_val_loss:.4f})")
            
            model.train()
        
        # checkpointing
        if step % save_every == 0:
            checkpoint_path = os.path.join(output_dir, f"checkpoint_step_{step}.pt")
            torch.save({
                'step': step,
                'model_state_dict': {k: v.cpu() for k, v in model.state_dict().items() if ".loras." in k},
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'train_stats': dict(train_stats),
            }, checkpoint_path)
            print(f"\nCheckpoint saved to {checkpoint_path}")
    
    pbar.close()
    
    print("Final Evaluation on All Configurations:")
    
    final_results = {}
    for tag in tags:
        apply_bits_by_suffix(model, tag)
        activate_lora_for_bitwidth_config(model, tag)
        metrics = evaluate_model(model, val_loader, device, max_batches=100)
        final_results[tag] = metrics
        print(f"{tag}: loss={metrics['loss']:.4f}, perplexity={metrics['perplexity']:.2f}")
    
    final_model_path = os.path.join(output_dir, "final_model.pt")
    torch.save({
        'model_state_dict': {k: v.cpu() for k, v in model.state_dict().items() if ".loras." in k},
        'final_results': final_results,
        'config': {
            'model_id': model_id,
            'lora_r': lora_r,
            'lora_alpha': lora_alpha,
            'total_steps': total_steps,
        }
    }, final_model_path)
    print(f"\nFinal model saved to {final_model_path}")
    
    print("\n" + "="*50)
    print("Some Test")
    print("="*50)
    
    model.eval()
    test_prompts = [
        "Context: The Eiffel Tower is located in Paris, France. It was built in 1889.\nQuestion: When was the Eiffel Tower built?\nAnswer:",
        "Context: Python is a high-level programming language. It was created by Guido van Rossum.\nQuestion: Who created Python?\nAnswer:",
    ]
    
    for prompt in test_prompts:
        print(f"\nPrompt: {prompt[:100]}...")
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        
        for tag in tags:
            apply_bits_by_suffix(model, tag)
            activate_lora_for_bitwidth_config(model, tag)
            
            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=30,
                    do_sample=False,
                    temperature=1.0,
                    pad_token_id=tokenizer.eos_token_id,
                    repetition_penalty=1.1,
                )
            
            generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            answer = generated[len(prompt):].strip()
            print(f"  [{tag}]: {answer}")

    return model, final_results


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Train GPT-2 with switchable precision on SQuAD")
    parser.add_argument("--model_id", type=str, default="openai-community/gpt2", help="Model ID")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--total_steps", type=int, default=1000, help="Total training steps")
    parser.add_argument("--lora_r", type=int, default=32, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=float, default=16.0, help="LoRA alpha")
    parser.add_argument("--eval_every", type=int, default=100, help="Evaluation frequency")
    parser.add_argument("--save_every", type=int, default=500, help="Save frequency")
    parser.add_argument("--output_dir", type=str, default="ckpts", help="Output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--mixed_precision", action="store_true", help="Use mixed precision training")
    
    args = parser.parse_args()
    
    print("="*50)
    print("Quant+Lora GPT-2 Training on SQuAD")
    print("="*50)
    print(f"Configuration:")
    for key, value in vars(args).items():
        print(f"  {key}: {value}")
    print("="*50)
    
    model, results = train_switchable_precision(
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
        use_mixed_precision=args.mixed_precision
    )
    
    
    print("\n" + "="*50)
    print("Training Complete!")
    print("="*50)

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    
    main()
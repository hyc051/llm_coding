# robust_rps_eval.py  — clean print, single-pass eval

import os, json, random, argparse
from collections import Counter
from typing import List, Dict, Tuple

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM

# === import your quantization utilities ===
from quantilization import (
    apply_bits_by_suffix,
    activate_lora_for_bitwidth_config,
)

# ---------------- simple QA formatting ----------------
def make_prompt(ctx: str, q: str) -> str:
    return f"Context: {ctx}\nQuestion: {q}\nAnswer:"

# ---------------- adversarial transforms ----------------
_keyboard_adj = {
    "a": "qwsz","b":"vghn","c":"xdfv","d":"ersfcx","e":"wsdr","f":"rtgdvc",
    "g":"tyfhvb","h":"yugjnb","i":"ujko","j":"uikhmn","k":"ijolmn","l":"kop",
    "m":"njk","n":"bhjm","o":"iklp","p":"ol","q":"wa","r":"edft","s":"wedxz",
    "t":"rfgy","u":"yhji","v":"cfgb","w":"qes","x":"zsdc","y":"tugh","z":"asx",
}
_homoglyph = {"o":"0","l":"1","i":"l","e":"3","a":"@","s":"$"}
_synonyms_small = {
    "big":["large","huge"], "small":["little","tiny"], "good":["great","nice"],
    "bad":["poor","awful"], "city":["town","municipality"], "built":["constructed","erected"],
    "created":["made","developed"], "located":["situated","positioned"],
    "man":["person","individual"], "woman":["person","individual"],
}

def attack_typo(text: str, rate: float=0.02) -> str:
    out = []
    for ch in text:
        if ch.isalpha() and random.random() < rate:
            cand = _keyboard_adj.get(ch.lower(), "")
            out.append(random.choice(cand) if cand else ch)
        else:
            out.append(ch)
    return "".join(out)

def attack_homoglyph(text: str, rate: float=0.10) -> str:
    out = []
    for ch in text:
        low = ch.lower()
        if low in _homoglyph and random.random() < rate:
            rep = _homoglyph[low]
            out.append(rep.upper() if ch.isupper() else rep)
        else:
            out.append(ch)
    return "".join(out)

def attack_synonym(text: str, rate: float=0.10) -> str:
    words = text.split()
    for i,w in enumerate(words):
        low = w.lower().strip(".,!?;:'\"()[]")
        if low in _synonyms_small and random.random() < rate:
            words[i] = random.choice(_synonyms_small[low])
    return " ".join(words)

ATTACKS = {
    "typo": attack_typo,
    "homoglyph": attack_homoglyph,
    "synonym": attack_synonym,
}

# ---------------- EM / F1 ----------------
def normalize_answer(s: str) -> str:
    import re, string
    def remove_articles(text): return re.sub(r"\b(a|an|the)\b", " ", text)
    def white_space_fix(text): return " ".join(text.split())
    def remove_punc(text): return "".join(ch for ch in text if ch not in set(string.punctuation))
    def lower(text): return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gt_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gt_tokens)
    num_same = sum(common.values())
    if len(pred_tokens) == 0 or len(gt_tokens) == 0:
        return float(pred_tokens == gt_tokens)
    if num_same == 0:
        return 0.0
    precision = 1.0 * num_same / len(pred_tokens)
    recall = 1.0 * num_same / len(gt_tokens)
    return 2 * precision * recall / (precision + recall)

def exact_match_score(prediction: str, ground_truth: str) -> float:
    return float(normalize_answer(prediction) == normalize_answer(ground_truth))

# ---------------- data ----------------
def load_squad_subset(tokenizer, n: int = 200, seed: int = 42):
    ds = load_dataset("squad", split="validation")
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    # keep raw text; we will format prompts on the fly
    return ds

# ---------------- generation helpers ----------------
@torch.no_grad()
def generate_answer(
    model, tokenizer, prompt: str, device: str,
    max_new_tokens: int = 32
) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    outputs = model.generate(
        **inputs, max_new_tokens=max_new_tokens,
        do_sample=False, temperature=1.0,
        pad_token_id=tokenizer.eos_token_id,
    )
    full = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return full[len(prompt):].strip()

def majority_vote(strings: List[str]) -> str:
    # normalize for voting; break ties by longest text
    votes = Counter([normalize_answer(s) for s in strings])
    if not votes:
        return ""
    best_norm, _ = max(votes.items(), key=lambda kv: (kv[1], len(kv[0])))
    # pick a representative original with that normalization (longest)
    cands = [s for s in strings if normalize_answer(s) == best_norm]
    return max(cands, key=len) if cands else strings[0]

# ---------------- evaluation core ----------------
def eval_one_split(
    model, tokenizer, ds, device: str,
    quant_tag: str, attacks: List[str] = None,
    rps_tags: List[str] = None, rps_probs: List[float] = None, votes: int = 3
) -> Dict[str, Dict[str, float]]:
    """
    Returns:
      results = {
        "CLEAN": {"EM": xx, "F1": yy},
        "typo":  {...}, ...
      }
    """
    def do_eval(on_context) -> Tuple[float,float]:
        em_sum, f1_sum = 0.0, 0.0
        for ex in ds:
            ctx, q = ex["context"], ex["question"]
            ans = ex["answers"]["text"][0] if ex["answers"]["text"] else ""
            prompt = make_prompt(on_context(ctx), q)

            if rps_tags:  # RPS: random precision ensemble at inference
                preds = []
                for _ in range(votes):
                    tag = random.choices(rps_tags, weights=rps_probs, k=1)[0]
                    apply_bits_by_suffix(model, tag)
                    activate_lora_for_bitwidth_config(model, tag)
                    preds.append(generate_answer(model, tokenizer, prompt, device))
                pred = majority_vote(preds)
            else:  # single precision baseline
                apply_bits_by_suffix(model, quant_tag)
                activate_lora_for_bitwidth_config(model, quant_tag)
                pred = generate_answer(model, tokenizer, prompt, device)

            em_sum += exact_match_score(pred, ans)
            f1_sum += f1_score(pred, ans)
        n = len(ds)
        return 100.0 * em_sum / n, 100.0 * f1_sum / n

    results = {}
    # Clean
    em, f1 = do_eval(lambda x: x)
    results["CLEAN"] = {"EM": em, "F1": f1}

    # Attacks
    if attacks:
        for atk in attacks:
            fn = ATTACKS[atk]
            em, f1 = do_eval(lambda x, fn=fn: fn(x))
            results[atk] = {"EM": em, "F1": f1}
    return results

# ---------------- main ----------------
def main():
    parser = argparse.ArgumentParser(description="Random Precision Switch (RPS) Robustness Eval on SQuAD")
    parser.add_argument("--model_id", type=str, default="openai-community/gpt2")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--subset", type=int, default=200)
    parser.add_argument("--baseline", type=str, default="bw8")

    parser.add_argument("--rps_tags", type=str, default="bw6,bw8,bw16")
    parser.add_argument("--rps_probs", type=str, default="uniform")  # or "0.2,0.6,0.2"
    parser.add_argument("--votes", type=int, default=3)

    parser.add_argument("--attacks", type=str, default="typo,homoglyph,synonym")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out_dir", type=str, default="robust_logs")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    # banner — print once
    print("="*70)
    print("Random Precision Switch (RPS) Robustness Eval on SQuAD")
    print("="*70)
    print(f"Model: {args.model_id} | Device: {args.device}")
    print(f"Subset: {args.subset} | Baseline: {args.baseline}")

    rps_tags = [t.strip() for t in args.rps_tags.split(",") if t.strip()]
    if args.rps_probs == "uniform":
        rps_probs = [1.0/len(rps_tags)] * len(rps_tags)
    else:
        rps_probs = [float(x) for x in args.rps_probs.split(",")]
        s = sum(rps_probs); rps_probs = [p/s for p in rps_probs]

    print(f"RPS tags: {rps_tags} | probs: {rps_probs} | votes: {args.votes}")
    attacks = [a.strip() for a in args.attacks.split(",") if a.strip()]
    print(f"Attacks: {attacks}")
    print("="*70)

    # load
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_id).to(args.device)
    model.eval()

    ds = load_squad_subset(tokenizer, n=args.subset, seed=args.seed)

    # Baseline (single precision)
    base = eval_one_split(
        model, tokenizer, ds, args.device,
        quant_tag=args.baseline, attacks=attacks,
        rps_tags=None
    )

    # RPS (random precision switch + majority vote)
    rps = eval_one_split(
        model, tokenizer, ds, args.device,
        quant_tag=args.baseline, attacks=attacks,
        rps_tags=rps_tags, rps_probs=rps_probs, votes=args.votes
    )

    # print once
    print("\n================== RESULTS (%, subset) ==================")
    print("CLEAN:")
    print(f"  Baseline({args.baseline}): EM={base['CLEAN']['EM']:.1f}  F1={base['CLEAN']['F1']:.1f}")
    print(f"  RPS({'+'.join(rps_tags)}, votes={args.votes}): EM={rps['CLEAN']['EM']:.1f}  F1={rps['CLEAN']['F1']:.1f}\n")

    print("ADVERSARIAL:")
    for atk in attacks:
        b_em, b_f1 = base[atk]["EM"], base[atk]["F1"]
        r_em, r_f1 = rps[atk]["EM"], rps[atk]["F1"]
        print(f"  {atk:<10} | Baseline: EM={b_em:.1f}  F1={b_f1:.1f}    "
              f"RPS: EM={r_em:.1f}  F1={r_f1:.1f}    ΔF1={(r_f1-b_f1):+0.1f}")

    # save
    os.makedirs(args.out_dir, exist_ok=True)
    out_path = os.path.join(args.out_dir, "rps_squad_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "baseline": base, "rps": rps}, f, indent=2)
    print(f"\nSaved results to {out_path}")

if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    
    main()

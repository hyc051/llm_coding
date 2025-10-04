# 
import math
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

# quantization functions
def _scale_symmetric(t, bits, eps=1e-8):
    max_abs = t.detach().abs().max()
    qmax = 2**(bits-1) - 1
    return max_abs / (qmax + eps) if max_abs > 0 else torch.tensor(1.0, device=t.device)

def _fake_quant_sym(t, bits):
    if bits is None or bits >= 32:
        return t
    s = _scale_symmetric(t, bits)
    q = (t / (s + 1e-8)).round().clamp(-(2**(bits-1)), 2**(bits-1)-1)
    return q * s

# LoRA Adapter
class LoRAAdapter(nn.Module):
    def __init__(self, in_f, out_f, r: int, alpha: float = 1.0, dropout: float = 0.0):
        super().__init__()
        assert r > 0, f"LoRA rank must be positive, got {r}"
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.lora_A = nn.Linear(in_f, r, bias=False)
        self.lora_B = nn.Linear(r, out_f, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.lora_B(self.lora_A(self.dropout(x))) * self.scaling

# QuantLinear
class QuantLinear(nn.Linear):
    def __init__(self, in_f, out_f, bias=True, w_bits=None, a_bits=None, ema_momentum: float = 0.99):
        super().__init__(in_f, out_f, bias=bias)
        self.w_bits = w_bits
        self.a_bits = a_bits
        
        self.register_buffer("act_ema", torch.tensor(1.0))
        self.register_buffer("ema_initialized", torch.tensor(False))
        self.momentum = ema_momentum
        
        self.loras = nn.ModuleDict()
        self.active_loras = []

        self.lock_act_stats = False

    def lock_activation_ema(self, lock: bool = True):
        self.lock_act_stats = lock

    def set_bits(self, w_bits=None, a_bits=None):
        if w_bits is not None: 
            self.w_bits = w_bits
        if a_bits is not None: 
            self.a_bits = a_bits

    def _quant_act(self, x):
        if self.a_bits is None or self.a_bits >= 32:
            return x
            
        with torch.no_grad():
            cur_max = x.detach().abs().max()
            if not self.ema_initialized:
                self.act_ema = cur_max
                self.ema_initialized = torch.tensor(True)
            elif not self.lock_act_stats:
                self.act_ema = self.momentum * self.act_ema + (1 - self.momentum) * cur_max
        
        s = self.act_ema / (2**(self.a_bits - 1) - 1 + 1e-8)
        q = (x / (s + 1e-8)).round().clamp(-(2**(self.a_bits-1)), 2**(self.a_bits-1)-1)
        return q * s

    def add_lora(self, name: str, r: int, alpha: float = 16.0, dropout: float = 0.0, overwrite: bool = False):
        if (not overwrite) and (name in self.loras):
            raise ValueError(f"LoRA '{name}' already exists in this layer")
        self.loras[name] = LoRAAdapter(self.in_features, self.out_features, r=r, alpha=alpha, dropout=dropout)

    def set_active_loras(self, names):
        if names is None:
            self.active_loras = []
            return
        if isinstance(names, str):
            names = [names]
        self.active_loras = [n for n in names if n in self.loras]

    def forward(self, x):
        if self.w_bits is not None and self.w_bits < 32:
            wq = _fake_quant_sym(self.weight, self.w_bits)
        else:
            wq = self.weight
            
        xq = self._quant_act(x) if self.a_bits is not None else x
        y = F.linear(xq, wq, self.bias)
        if self.active_loras:
            for name in self.active_loras:
                if name in self.loras:
                    y = y + self.loras[name](x)
        
        return y

try:
    from transformers.models.gpt2.modeling_gpt2 import Conv1D
except Exception:
    Conv1D = None

def _match_target(name: str, target_keywords):
    parts = name.split(".")
    for kw in target_keywords:
        if name.endswith(kw) or kw in parts or kw in name:
            return True
    return False

def replace_linear_with_quant(module: nn.Module, default_bits=(None, None), target_modules=None):
    """
    replace linear to quantized linear
    """
    target_keywords = ["c_attn", "c_proj", "c_fc"] if target_modules is None else target_keywords

    layers_to_replace = []
    for name, submodule in module.named_modules():
        is_linear = isinstance(submodule, nn.Linear)
        is_conv1d = (Conv1D is not None) and isinstance(submodule, Conv1D)
        if (is_linear or is_conv1d) and _match_target(name, target_keywords):
            layers_to_replace.append(name)

    print(f"Found {len(layers_to_replace)} layers to replace")

    w_bits, a_bits = default_bits
    replaced = 0

    for layer_name in layers_to_replace:
        parts = layer_name.split(".")
        parent = module
        for p in parts[:-1]:
            parent = getattr(parent, p)
        old_layer = getattr(parent, parts[-1])

        if (Conv1D is not None) and isinstance(old_layer, Conv1D):
            in_f  = old_layer.weight.shape[0]  # nx
            out_f = old_layer.weight.shape[1]  # nf
            new_layer = QuantLinear(
                in_f, out_f,
                bias=(old_layer.bias is not None),
                w_bits=w_bits, a_bits=a_bits
            )
            new_layer.weight.data.copy_(old_layer.weight.data.t().contiguous())
            if old_layer.bias is not None:
                new_layer.bias.data.copy_(old_layer.bias.data)
            assert new_layer.weight.shape == (out_f, in_f)
        else:
            in_f  = old_layer.in_features
            out_f = old_layer.out_features
            new_layer = QuantLinear(
                in_f, out_f,
                bias=(old_layer.bias is not None),
                w_bits=w_bits, a_bits=a_bits
            )
            new_layer.weight.data.copy_(old_layer.weight.data)
            if old_layer.bias is not None:
                new_layer.bias.data.copy_(old_layer.bias.data)
            assert new_layer.weight.shape == (out_f, in_f)

        setattr(parent, parts[-1], new_layer)
        replaced += 1

    print(f"Successfully replaced {replaced} linear/conv1d layers with QuantLinear")
    return module

# config settings
BW_CONFIGS = {
    "bw16": {
        "c_attn": (16, 16),
        "c_proj": (16, 16),
        "c_fc": (16, 16),
    },
    "bw8": {
        "c_attn": (8, 8),
        "c_proj": (8, 8),
        "c_fc": (8, 8),
    },
    "bw6": {
        "c_attn": (8, 6),
        "c_proj": (6, 6),
        "c_fc": (6, 6),
    },
    "bw4": {
        "c_attn": (6, 6),
        "c_proj": (4, 4),
        "c_fc": (4, 4),
    },
    "mixed": {
        "c_attn": (8, 8),
        "c_proj": (6, 6),
        "c_fc": (4, 4),
    },
    "attn8_proj6_fc6to4": {
        "c_attn": (8, 8),
        "c_proj": (6, 6),
        "c_fc":   (6, 4),
    },
    "attn8_proj8_fc4": {
        "c_attn": (8, 8),
        "c_proj": (8, 8),
        "c_fc":   (4, 4),
    },
    "attn86_proj6_fc4": {
        "c_attn": (8, 6),
        "c_proj": (6, 6),
        "c_fc":   (4, 4),
    },
}

SUFFIXES = ["c_attn", "c_proj", "c_fc"]

def apply_bits_by_suffix(model, tag):
    if tag not in BW_CONFIGS:
        raise ValueError(f"Unknown config tag: {tag}")
    
    cfg = BW_CONFIGS[tag]
    applied_count = 0
    
    for name, m in model.named_modules():
        if isinstance(m, QuantLinear):
            for key, (wb, ab) in cfg.items():
                if key in name:
                    m.set_bits(wb, ab)
                    applied_count += 1
                    break
    
    return applied_count

def apply_bits_by_layer_type(model, tag):
    return apply_bits_by_suffix(model, tag)

BITPAIR_TO_LORA = {
    (16, 16): "lora_16",
    (8, 8): "lora_88",
    (8, 6): "lora_86",
    (6, 6): "lora_66",
    (6, 4): "lora_64",
    (4, 4): "lora_44",
}

def add_all_lora_variants(model, r=16, alpha=16.0, dropout=0.0):
    added_count = 0
    layer_count = 0
    
    for name, m in model.named_modules():
        if isinstance(m, QuantLinear):
            layer_count += 1
            # 为每种位宽配置添加对应的LoRA
            for lname in set(BITPAIR_TO_LORA.values()):
                m.add_lora(lname, r=r, alpha=alpha, dropout=dropout, overwrite=True)
                added_count += 1
    
    print(f"Added {added_count} LoRA modules to {layer_count} QuantLinear layers")
    return added_count

def activate_lora_for_bitwidth_config(model, tag):
    if tag not in BW_CONFIGS:
        raise ValueError(f"Unknown config tag: {tag}")
    
    cfg = BW_CONFIGS[tag]
    active_layers = 0
    
    for name, m in model.named_modules():
        if isinstance(m, QuantLinear):
            wb, ab = m.w_bits, m.a_bits
            if wb is not None and ab is not None:
                lora_name = BITPAIR_TO_LORA.get((wb, ab), None)
                if lora_name:
                    m.set_active_loras([lora_name])
                    active_layers += 1
                else:
                    m.set_active_loras([])
            else:
                m.set_active_loras([])
    
    return active_layers

def count_lora_params(model):
    return sum(p.numel() for n, p in model.named_parameters() if ".loras." in n)

def count_quantized_layers(model):
    count = 0
    for name, m in model.named_modules():
        if isinstance(m, QuantLinear):
            count += 1
    return count

def print_quantized_layers(model, max_display=10):
    print("\nQuantized Layers:")
    print("-" * 60)
    count = 0
    for name, m in model.named_modules():
        if isinstance(m, QuantLinear):
            print(f"{name}: w_bits={m.w_bits}, a_bits={m.a_bits}, "
                  f"active_loras={m.active_loras}")
            count += 1
            if count >= max_display:
                remaining = count_quantized_layers(model) - max_display
                if remaining > 0:
                    print(f"... and {remaining} more layers")
                break
    print("-" * 60)

@torch.no_grad()
def calibrate_activation_stats(model, dataloader, steps=200, device="cuda"):
    was_training = model.training
    model.eval()
    
    print(f"Calibrating activation statistics for {steps} steps")
    it = iter(dataloader)
    
    for step in range(steps):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dataloader)
            batch = next(it)
        if isinstance(batch, dict):
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
        try:
            _ = model(**batch)
        except Exception as e:
            print(f"Error during calibration: {e}")
            break
        if (step + 1) % 50 == 0:
            print(f"  Calibration step {step + 1}/{steps}")
    
    print("Calibration completed")
    
    if was_training:
        model.train()

def print_model_config(model):
    quant_layers = count_quantized_layers(model)
    lora_params = count_lora_params(model)
    total_params = sum(p.numel() for p in model.parameters())
    
    print("Model Configuration Summary:")
    print(f"Total parameters: {total_params:,}")
    print(f"LoRA parameters: {lora_params:,} ({lora_params/total_params*100:.2f}%)")
    print(f"Quantized layers: {quant_layers}")
    
    # 添加共享LoRA信息
    print(f"LoRA mode: SHARED (all configs use same LoRA)")
    
    print_quantized_layers(model, max_display=5)
    print("="*50 + "\n")

def lock_all_activation_ema(model: nn.Module, lock: bool = True):
    # EMA
    for m in model.modules():
        if isinstance(m, QuantLinear):
            m.lock_activation_ema(lock)

def apply_bits_from_config(model, cfg: dict, default=(None, None)):
    for name, m in model.named_modules():
        if isinstance(m, QuantLinear):
            wb, ab = default
            for pat, bits in cfg.items():
                if re.search(pat, name):
                    wb, ab = bits
                    break
            m.set_bits(wb, ab)
"""
Character-level GPT on Tiny Shakespeare, the PyTorch way.

Same algorithm as microgpt.py, but on tensors instead of scalar Values, so we can
afford a model ~50x larger. Train, then sample:

    python shakespeare_pytorch.py                  # trains, saves checkpoints/shakespeare.pt
    python generate.py "ROMEO:"                    # samples from the checkpoint
    python shakespeare_pytorch.py --help           # every knob
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F

DATA_URL = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
DATA_PATH = Path(__file__).with_name('shakespeare.txt')
DEFAULT_CKPT = Path(__file__).with_name('checkpoints') / 'shakespeare.pt'


# ---------------------------------------------------------------------------
# 1. Data and tokenizer

def load_text(path: Path = DATA_PATH) -> str:
    if not path.exists():
        print(f"downloading Tiny Shakespeare to {path}", file=sys.stderr)
        urllib.request.urlretrieve(DATA_URL, path)
    return path.read_text(encoding='utf-8')


class CharTokenizer:
    """Every unique character in the corpus becomes a token id 0..vocab_size-1."""

    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {ch: i for i, ch in enumerate(chars)}

    @classmethod
    def from_text(cls, text: str) -> CharTokenizer:
        return cls(sorted(set(text)))

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids: list[int]) -> str:
        return ''.join(self.chars[i] for i in ids)


# ---------------------------------------------------------------------------
# 2. Model

@dataclass
class GPTConfig:
    vocab_size: int = 65
    block_size: int = 64  # maximum context length
    n_embd: int = 64
    n_head: int = 4
    n_layer: int = 4
    dropout: float = 0.0
    pos: str = 'learned'  # 'learned' absolute embeddings or 'rope' (rotary, arXiv 2104.09864)
    norm: str = 'layer'  # 'layer' (LayerNorm) or 'rms' (RMSNorm, arXiv 1910.07467)
    qk_norm: bool = False  # RMS-normalize q and k per head before attention
    mlp_act: str = 'relu'  # 'relu' or 'relu2' (squared ReLU, used in the nanoGPT speedrun)


class RMSNorm(nn.Module):
    """LayerNorm without the mean subtraction or bias. Hand-rolled so torch<2.4 still works."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def make_norm(cfg: GPTConfig) -> nn.Module:
    return RMSNorm(cfg.n_embd) if cfg.norm == 'rms' else nn.LayerNorm(cfg.n_embd)


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Rotate pairs (x1, x2) of each head's channels by a position-dependent angle."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class CausalSelfAttention(nn.Module):
    """All heads at once: one matmul makes q, k, v for every head, then a fused attention kernel.

    Mathematically the same as a list of independent Head modules concatenated together,
    just without the Python loop over heads.
    """

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = cfg.dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        self.qk_norm = cfg.qk_norm
        self.rope = cfg.pos == 'rope'
        if self.rope:
            hs = cfg.n_embd // cfg.n_head
            assert hs % 2 == 0, 'rope needs an even head size'
            inv_freq = 1.0 / (10000 ** (torch.arange(0, hs, 2).float() / hs))
            angles = torch.outer(torch.arange(cfg.block_size).float(), inv_freq)  # (block_size, hs/2)
            self.register_buffer('cos', angles.cos(), persistent=False)
            self.register_buffer('sin', angles.sin(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # (B, T, C) -> (B, n_head, T, head_size)
        q, k, v = (t.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) for t in (q, k, v))
        if self.qk_norm:
            q, k = rms(q), rms(k)
        if self.rope:
            cos, sin = self.cos[:T].to(q.dtype), self.sin[:T].to(q.dtype)
            q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # softmax(q @ k^T / sqrt(head_size)) @ v, with future positions masked out
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # re-assemble all heads side by side
        return self.resid_dropout(self.proj(y))


class ReLU2(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x).square()


class FeedForward(nn.Module):
    """A simple two-layer MLP applied to every position independently."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            ReLU2() if cfg.mlp_act == 'relu2' else nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class Block(nn.Module):
    """Transformer block: communication (attention) followed by computation (MLP)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = make_norm(cfg)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = make_norm(cfg)
        self.ffwd = FeedForward(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        if cfg.pos == 'learned':  # with rope, position lives inside attention instead
            self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = make_norm(cfg)  # final layer norm
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        x = self.token_embedding_table(idx)  # (B,T,C)
        if self.cfg.pos == 'learned':
            x = x + self.position_embedding_table(torch.arange(T, device=idx.device))  # (T,C)
        x = self.blocks(x)  # (B,T,C)
        logits = self.lm_head(self.ln_f(x))  # (B,T,vocab_size)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(logits.view(B * T, -1).float(), targets.view(B * T))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None):
        """Yield one sampled token id at a time, so callers can stream output."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])
            logits = logits[:, -1, :] / temperature
            if top_k is not None:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float('-inf'))
            idx_next = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
            yield idx_next.item()


# ---------------------------------------------------------------------------
# 3. Optimizer: Muon (github.com/KellerJordan/Muon, arXiv 2502.16982)

def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Approximately orthogonalize G (push its singular values toward 1) with a quintic Newton-Schulz
    iteration. Coefficients are the ones from Keller Jordan's reference implementation."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = X.size(-2) > X.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return (X.mT if transposed else X).to(G.dtype)


class Muon(torch.optim.Optimizer):
    """SGD-momentum whose update for each 2D weight is replaced by its nearest orthogonal matrix.
    Only for hidden matrices: embeddings, lm_head, biases and norm gains stay on AdamW."""

    def __init__(self, params, lr: float = 0.02, momentum: float = 0.95, nesterov: bool = True,
                 ns_steps: int = 5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                g = p.grad
                buf = self.state[p].setdefault('momentum_buffer', torch.zeros_like(g))
                buf.mul_(group['momentum']).add_(g)
                g = g.add(buf, alpha=group['momentum']) if group['nesterov'] else buf
                update = zeropower_via_newtonschulz5(g, group['ns_steps'])
                scale = max(1.0, p.size(0) / p.size(1)) ** 0.5
                p.add_(update, alpha=-group['lr'] * scale)


def build_optimizers(model: nn.Module, tc: TrainConfig) -> list[torch.optim.Optimizer]:
    """Each param group remembers its peak lr in 'base_lr' so one schedule can drive all of them."""
    if tc.optimizer == 'adamw':
        opts = [torch.optim.AdamW(model.parameters(), lr=tc.learning_rate)]
    else:
        hidden = [p for n, p in model.named_parameters() if p.ndim == 2 and n.startswith('blocks.')]
        hidden_ids = {id(p) for p in hidden}
        rest = [p for p in model.parameters() if id(p) not in hidden_ids]
        opts = [Muon(hidden, lr=tc.muon_lr), torch.optim.AdamW(rest, lr=tc.learning_rate)]
    for opt in opts:
        for group in opt.param_groups:
            group['base_lr'] = group['lr']
    return opts


# ---------------------------------------------------------------------------
# 4. Training

@dataclass
class TrainConfig:
    batch_size: int = 32
    max_iters: int = 1000
    eval_interval: int = 100
    eval_iters: int = 50  # batches used to estimate train loss (val loss is exact, see below)
    learning_rate: float = 1e-2  # 10x the original 1e-3: a 200K-param model at 1000 steps is badly undertrained
    lr_schedule: str = 'cosine'  # 'cosine' or 'constant'
    warmup_iters: int = 100
    min_lr_ratio: float = 0.1  # cosine decays to learning_rate * min_lr_ratio
    grad_clip: float = 1.0  # 0 disables clipping
    optimizer: str = 'adamw'  # 'adamw' or 'muon' (Muon on hidden matrices, AdamW on the rest)
    muon_lr: float = 0.02  # peak lr for the Muon group; follows the same warmup/decay schedule
    dtype: str = 'fp32'  # 'fp32' or 'bf16' (autocast; CUDA only, A100/L4/H100)
    compile: bool = False  # torch.compile the model (GPU; first steps pay the compile cost)
    test_frac: float = 0.0  # carve a held-out test split off the end; report it once, never tune on it
    seed: int = 1337
    device: str = 'auto'


def resolve_device(name: str) -> str:
    if name != 'auto':
        return name
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def lr_mult(it: int, tc: TrainConfig) -> float:
    """Linear warmup, then either hold (constant) or cosine-decay down to min_lr_ratio. Returns a
    multiplier on each param group's peak lr."""
    if it < tc.warmup_iters:
        return (it + 1) / tc.warmup_iters
    if tc.lr_schedule == 'constant':
        return 1.0
    progress = (it - tc.warmup_iters) / max(1, tc.max_iters - tc.warmup_iters)
    return tc.min_lr_ratio + 0.5 * (1 - tc.min_lr_ratio) * (1 + math.cos(math.pi * progress))


def get_lr(it: int, tc: TrainConfig) -> float:
    return tc.learning_rate * lr_mult(it, tc)


@dataclass
class Data:
    tokenizer: CharTokenizer
    train: torch.Tensor
    val: torch.Tensor
    test: torch.Tensor | None = None


def prepare_data(text: str | None = None, val_frac: float = 0.1, test_frac: float = 0.0) -> Data:
    """First 90% trains, last 10% validates. With test_frac > 0 the test split is taken from the very
    end of the corpus, *out of the training split*, so val stays byte-identical to the original
    benchmark and old bench/*.json targets remain valid."""
    text = load_text() if text is None else text
    tok = CharTokenizer.from_text(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int((1 - val_frac) * len(data))
    train, val = data[:n], data[n:]
    test = None
    if test_frac > 0:
        m = int(test_frac * len(data))
        train, test = train[:-m], train[-m:]
    return Data(tok, train, val, test)


def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str,
              generator: torch.Generator | None = None):
    ix = torch.randint(len(data) - block_size, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def autocast(tc: TrainConfig, device: str):
    enabled = tc.dtype == 'bf16' and device == 'cuda'
    return torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=enabled)


@torch.no_grad()
def split_loss(model: nn.Module, split: torch.Tensor, block_size: int, tc: TrainConfig, device: str) -> float:
    """Mean loss over every non-overlapping block of a split (deterministic)."""
    n = (len(split) - 1) // block_size
    xs = split[:n * block_size].view(n, block_size)
    ys = split[1:n * block_size + 1].view(n, block_size)
    total = 0.0
    for i in range(0, n, 256):
        with autocast(tc, device):
            _, loss = model(xs[i:i + 256].to(device), ys[i:i + 256].to(device))
        total += loss.item() * len(xs[i:i + 256])
    return total / n


@torch.no_grad()
def evaluate(model: nn.Module, data: Data, tc: TrainConfig, device: str, block_size: int) -> dict[str, float]:
    """Val loss over the *entire* val split (deterministic, so runs are comparable).
    Train loss over a fixed set of random batches (same batches every call)."""
    model.eval()
    val = split_loss(model, data.val, block_size, tc, device)
    g = torch.Generator().manual_seed(0)
    train = 0.0
    for _ in range(tc.eval_iters):
        with autocast(tc, device):
            train += model(*get_batch(data.train, tc.batch_size, block_size, device, g))[1].item()
    model.train()
    return {'train': train / tc.eval_iters, 'val': val}


def train(mc: GPTConfig, tc: TrainConfig, data: Data, log=print) -> tuple[GPT, dict]:
    """Train a fresh model. Returns the model and a history dict of eval points."""
    torch.manual_seed(tc.seed)
    device = resolve_device(tc.device)
    if device == 'cuda':
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    mc.vocab_size = data.tokenizer.vocab_size
    model = GPT(mc).to(device)
    log(f"device {device} | vocab {mc.vocab_size} | params {sum(p.numel() for p in model.parameters()):,}"
        f" | optimizer {tc.optimizer} | dtype {tc.dtype}")
    fwd = torch.compile(model) if tc.compile else model

    optimizers = build_optimizers(model, tc)
    history = {'step': [], 'train': [], 'val': [], 'time': []}
    t0 = time.perf_counter()
    train_time = 0.0  # excludes eval, so speedups are measured on training alone

    for it in range(tc.max_iters + 1):
        if it % tc.eval_interval == 0 or it == tc.max_iters:
            losses = evaluate(fwd, data, tc, device, mc.block_size)
            for k, v in (('step', it), ('train', losses['train']), ('val', losses['val']), ('time', train_time)):
                history[k].append(v)
            log(f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {train_time:6.1f}s")
        if it == tc.max_iters:
            break

        t_step = time.perf_counter()
        mult = lr_mult(it, tc)
        for opt in optimizers:
            for group in opt.param_groups:
                group['lr'] = group['base_lr'] * mult
        xb, yb = get_batch(data.train, tc.batch_size, mc.block_size, device)
        with autocast(tc, device):
            _, loss = fwd(xb, yb)  # forward: build the graph up to the loss
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)
        loss.backward()  # backward: chain rule through the graph, exactly like Value.backward()
        if tc.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        for opt in optimizers:
            opt.step()  # update: nudge every parameter against its gradient
        if device == 'cuda':
            torch.cuda.synchronize()
        train_time += time.perf_counter() - t_step

    if data.test is not None:  # reported once at the end; never used for picking configs
        history['test'] = split_loss(model.eval(), data.test, mc.block_size, tc, device)
        model.train()
        log(f"test {history['test']:.4f}")
    history['wall_time'] = time.perf_counter() - t0
    return model, history


# ---------------------------------------------------------------------------
# 5. Checkpoints

def save_checkpoint(path: Path, model: GPT, tok: CharTokenizer, tc: TrainConfig, history: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        'model_config': asdict(model.cfg),
        'train_config': asdict(tc),
        'chars': tok.chars,
        'state_dict': model.state_dict(),
        'history': history,
    }, path)


def load_checkpoint(path: Path, device: str = 'auto') -> tuple[GPT, CharTokenizer]:
    ckpt = torch.load(path, map_location='cpu', weights_only=True)
    model = GPT(GPTConfig(**ckpt['model_config']))
    model.load_state_dict(ckpt['state_dict'])
    model.to(resolve_device(device)).eval()
    return model, CharTokenizer(ckpt['chars'])


# ---------------------------------------------------------------------------
# 6. CLI

CHOICES = {
    'lr_schedule': ['cosine', 'constant'],
    'pos': ['learned', 'rope'],
    'norm': ['layer', 'rms'],
    'mlp_act': ['relu', 'relu2'],
    'optimizer': ['adamw', 'muon'],
    'dtype': ['fp32', 'bf16'],
}


def add_config_args(p: argparse.ArgumentParser) -> None:
    """Expose every GPTConfig/TrainConfig field as --kebab-case flag."""
    for cls in (GPTConfig, TrainConfig):
        for name, default in asdict(cls()).items():
            if name == 'vocab_size':
                continue  # derived from the data
            flag = '--' + name.replace('_', '-')
            if isinstance(default, bool):
                p.add_argument(flag, action=argparse.BooleanOptionalAction, default=default)
            else:
                kw = {'choices': CHOICES[name]} if name in CHOICES else {}
                p.add_argument(flag, type=type(default), default=default, metavar=name.upper(), **kw)


def configs_from_args(args: argparse.Namespace) -> tuple[GPTConfig, TrainConfig]:
    pick = lambda cls: cls(**{k: getattr(args, k) for k in asdict(cls()) if hasattr(args, k)})
    return pick(GPTConfig), pick(TrainConfig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(p)
    p.add_argument('--out', type=Path, default=DEFAULT_CKPT, help='checkpoint path (default: %(default)s)')
    p.add_argument('--no-save', action='store_true', help="don't write a checkpoint")
    p.add_argument('--sample-tokens', type=int, default=400, help='chars to sample after training (0 to skip)')
    args = p.parse_args()

    mc, tc = configs_from_args(args)
    data = prepare_data(test_frac=tc.test_frac)
    model, history = train(mc, tc, data)

    if not args.no_save:
        save_checkpoint(args.out, model, data.tokenizer, tc, history)
        print(f"saved checkpoint to {args.out}")

    if args.sample_tokens > 0:
        print("\n--- inference (babbled Shakespeare) ---")
        context = torch.tensor([data.tokenizer.encode('\n')], device=next(model.parameters()).device)
        for t in model.generate(context, args.sample_tokens):
            print(data.tokenizer.decode([t]), end='', flush=True)
        print()
    return 0


if __name__ == '__main__':
    sys.exit(main())

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def stable_rank_exp1(A):
    frob = (A ** 2).sum(dim=(-1, -2))
    row_max = A.abs().amax(dim=-1)
    spectral = row_max.amax(dim=-1) ** 2 + 1e-8
    return (frob / spectral).mean().item()


class FusedMultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        attn_weights = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        attn_weights = F.softmax(attn_weights, dim=-1)
        out = attn.transpose(1, 2).contiguous().reshape(B, T, C)
        out = self.proj(out)
        return out, attn_weights


class FusedMTGMultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd)
        self.eps = 1e-5

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        wei = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        wei = wei - wei.mean(dim=-1, keepdim=True)
        var = wei.var(dim=-1, keepdim=True, unbiased=False)
        wei = wei / torch.sqrt(var + self.eps)
        wei = F.softmax(wei, dim=-1)
        out = (wei @ v).transpose(1, 2).contiguous().reshape(B, T, C)
        out = self.proj(out)
        return out, wei


class MTGHead(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.eps = 1e-5

    def forward(self, x):
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
        wei = wei - wei.mean(dim=-1, keepdim=True)
        var = wei.var(dim=-1, keepdim=True, unbiased=False)
        wei = wei / torch.sqrt(var + self.eps)
        wei = F.softmax(wei, dim=-1)
        out = wei @ v
        return out, wei


class MTGMultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([MTGHead(n_embd, head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        outs, attns = zip(*[h(x) for h in self.heads])
        out = torch.cat(outs, dim=-1)
        out = self.proj(out)
        attn = torch.stack(attns, dim=1)
        return out, attn


class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
        )

    def forward(self, x):
        return self.net(x)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, n_embd, mult=4):
        super().__init__()
        hidden = mult * n_embd
        self.w1 = nn.Linear(n_embd, hidden)
        self.w2 = nn.Linear(n_embd, hidden)
        self.w3 = nn.Linear(hidden, n_embd)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        x = x / rms
        return self.weight * x


def lambda_init_fn(layer_idx_1based):
    return 0.8 - 0.6 * math.exp(-0.3 * (layer_idx_1based - 1))


class DifferentialMultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, layer_idx_1based):
        super().__init__()
        self.n_embd = n_embd
        self.n_head = n_head
        self.head_dim = n_embd // n_head

        self.q1 = nn.Linear(n_embd, n_embd, bias=False)
        self.q2 = nn.Linear(n_embd, n_embd, bias=False)
        self.k1 = nn.Linear(n_embd, n_embd, bias=False)
        self.k2 = nn.Linear(n_embd, n_embd, bias=False)
        self.v = nn.Linear(n_embd, n_embd, bias=False)
        self.proj = nn.Linear(n_embd, n_embd, bias=False)

        self.lambda_q1 = nn.Parameter(torch.randn(self.head_dim) * 0.02)
        self.lambda_k1 = nn.Parameter(torch.randn(self.head_dim) * 0.02)
        self.lambda_q2 = nn.Parameter(torch.randn(self.head_dim) * 0.02)
        self.lambda_k2 = nn.Parameter(torch.randn(self.head_dim) * 0.02)

        self.lambda_init = lambda_init_fn(layer_idx_1based)
        self.head_norm = RMSNorm(self.head_dim)

    def compute_lambda(self):
        lam1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1))
        lam2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2))
        return lam1 - lam2 + self.lambda_init

    def forward(self, x):
        B, T, C = x.shape
        q1 = self.q1(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        q2 = self.q2(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k1 = self.k1(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k2 = self.k2(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        scale = self.head_dim ** -0.5
        attn1 = (q1 @ k1.transpose(-2, -1)) * scale
        attn2 = (q2 @ k2.transpose(-2, -1)) * scale
        attn1 = F.softmax(attn1, dim=-1)
        attn2 = F.softmax(attn2, dim=-1)

        lam = self.compute_lambda()
        diff_attn = attn1 - lam * attn2
        out = diff_attn @ v
        out = self.head_norm(out)
        out = out * (1.0 - self.lambda_init)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        return out, diff_attn


class VanillaBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = FusedMultiHeadAttention(n_embd, n_head)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x, attn = self.sa(x)
        sr = stable_rank_exp1(attn)
        x = self.ffwd(x)
        return x, sr


class LNBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = FusedMultiHeadAttention(n_embd, n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        out, attn = self.sa(self.ln1(x))
        x = x + out
        x = x + self.ffwd(self.ln2(x))
        return x, attn


class DiffBlock(nn.Module):
    def __init__(self, n_embd, n_head, layer_idx_1based):
        super().__init__()
        self.norm1 = RMSNorm(n_embd)
        self.norm2 = RMSNorm(n_embd)
        self.attn = DifferentialMultiHeadAttention(n_embd, n_head, layer_idx_1based)
        self.ffn = SwiGLUFeedForward(n_embd)

    def forward(self, x):
        attn_out, attn_map = self.attn(self.norm1(x))
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, attn_map


class MTGLNBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = FusedMTGMultiHeadAttention(n_embd, n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        out, attn = self.sa(self.ln1(x))
        x = x + out
        x = x + self.ffwd(self.ln2(x))
        return x, attn


class TextTransformerVanilla(nn.Module):
    def __init__(self, vocab_size, n_embd=512, n_head=8, n_layer=4, max_seq_len=128, num_classes=3):
        super().__init__()
        self.n_layer = n_layer
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(max_seq_len, n_embd)
        self.blocks = nn.ModuleList([VanillaBlock(n_embd, n_head) for _ in range(n_layer)])
        self.head = nn.Linear(n_embd, num_classes)

    def forward(self, x, compute_sr=True):
        B, T = x.shape
        tok_emb = self.token_emb(x)
        pos = torch.arange(0, T, device=x.device).unsqueeze(0)
        x = tok_emb + self.pos_emb(pos)
        layer_srs = []
        for block in self.blocks:
            x, sr = block(x)
            layer_srs.append(sr)
        x = x.mean(dim=1)
        logits = self.head(x)
        return logits, layer_srs


class TextTransformerLN(nn.Module):
    def __init__(self, vocab_size, n_embd=512, n_head=8, n_layer=4, max_seq_len=128, num_classes=3):
        super().__init__()
        self.n_layer = n_layer
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(max_seq_len, n_embd)
        self.blocks = nn.ModuleList([LNBlock(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, num_classes)

    def forward(self, x, compute_sr=False):
        B, T = x.shape
        tok_emb = self.token_emb(x)
        pos = torch.arange(0, T, device=x.device).unsqueeze(0)
        x = tok_emb + self.pos_emb(pos)
        layer_srs = []
        for block in self.blocks:
            x, attn = block(x)
            if compute_sr:
                layer_srs.append(stable_rank_exp1(attn))
        x = self.ln_f(x)
        x = x.mean(dim=1)
        logits = self.head(x)
        return logits, layer_srs


class TextTransformerDiff(nn.Module):
    def __init__(self, vocab_size, n_embd=512, n_head=8, n_layer=4, max_seq_len=128, num_classes=3):
        super().__init__()
        self.n_layer = n_layer
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(max_seq_len, n_embd)
        self.blocks = nn.ModuleList([
            DiffBlock(n_embd, n_head, layer_idx_1based=i + 1) for i in range(n_layer)
        ])
        self.norm_f = RMSNorm(n_embd)
        self.head = nn.Linear(n_embd, num_classes)

    def forward(self, x, compute_sr=False):
        B, T = x.shape
        tok_emb = self.token_emb(x)
        pos = torch.arange(0, T, device=x.device).unsqueeze(0)
        x = tok_emb + self.pos_emb(pos)
        layer_srs = []
        for block in self.blocks:
            x, attn = block(x)
            if compute_sr:
                layer_srs.append(stable_rank_exp1(attn))
        x = self.norm_f(x)
        x = x.mean(dim=1)
        logits = self.head(x)
        return logits, layer_srs


class TextTransformerMTG(nn.Module):
    def __init__(self, vocab_size, n_embd=512, n_head=8, n_layer=4, max_seq_len=128, num_classes=3):
        super().__init__()
        self.n_layer = n_layer
        self.token_emb = nn.Embedding(vocab_size, n_embd)
        self.pos_emb = nn.Embedding(max_seq_len, n_embd)
        self.blocks = nn.ModuleList([MTGLNBlock(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, num_classes)

    def forward(self, x, compute_sr=False):
        B, T = x.shape
        tok_emb = self.token_emb(x)
        pos = torch.arange(0, T, device=x.device).unsqueeze(0)
        x = tok_emb + self.pos_emb(pos)
        layer_srs = []
        for block in self.blocks:
            x, attn = block(x)
            if compute_sr:
                layer_srs.append(stable_rank_exp1(attn))
        x = self.ln_f(x)
        x = x.mean(dim=1)
        logits = self.head(x)
        return logits, layer_srs


EXPERIMENT_MODELS = {
    1: TextTransformerVanilla,
    2: TextTransformerLN,
    3: TextTransformerDiff,
    4: TextTransformerMTG,
}


def create_text_model(experiment_type, vocab_size, n_embd=512, n_head=8, n_layer=4, max_seq_len=128, num_classes=3):
    cls = EXPERIMENT_MODELS.get(experiment_type)
    if cls is None:
        raise ValueError(f"Invalid experiment_type: {experiment_type}. Must be 1-4.")
    return cls(vocab_size=vocab_size, n_embd=n_embd, n_head=n_head, n_layer=n_layer, max_seq_len=max_seq_len, num_classes=num_classes)

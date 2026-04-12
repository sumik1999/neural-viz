import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def grad_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_norm += p.grad.data.norm(2).item() ** 2
    return total_norm ** 0.5


def stable_rank_exp1(A):
    frob = torch.norm(A, dim=(-2, -1)) ** 2
    spectral = torch.linalg.norm(A, ord=2, dim=(-2, -1)) ** 2 + 1e-8
    return (frob / spectral).mean().item()


def stable_rank_svd(A):
    with torch.no_grad():
        A = A[:, :2, :, :]
        B, H, T, _ = A.shape
        A = A.reshape(B * H, T, T)
        S = torch.linalg.svdvals(A.cpu())
        sr = (S ** 2).sum(dim=-1) / (S[:, 0] ** 2 + 1e-8)
        return sr.mean().item()


class PatchEmbedding(nn.Module):
    def __init__(self, img_size=32, patch_size=4, embed_dim=128):
        super().__init__()
        self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.n_patches = (img_size // patch_size) ** 2

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2)
        x = x.transpose(1, 2)
        return x


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).sqrt()
        x = x / rms
        return self.weight * x


class Head(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)

    def forward(self, x):
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        wei = q @ k.transpose(-2, -1) * (k.size(-1) ** -0.5)
        wei = F.softmax(wei, dim=-1)
        out = wei @ v
        return out, wei


class MultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd // n_head
        self.heads = nn.ModuleList([Head(n_embd, head_size) for _ in range(n_head)])
        self.proj = nn.Linear(n_embd, n_embd)

    def forward(self, x):
        outs, attns = zip(*[h(x) for h in self.heads])
        out = torch.cat(outs, dim=-1)
        out = self.proj(out)
        attn = torch.stack(attns, dim=1)
        return out, attn


class MTGHead(nn.Module):
    def __init__(self, n_embd, head_size):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.eps = 1e-5

    def forward(self, x):
        B, T, C = x.shape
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


def lambda_init_fn(layer_idx_1based):
    return 0.8 - 0.6 * math.exp(-0.3 * (layer_idx_1based - 1))


class DifferentialMultiHeadAttention(nn.Module):
    def __init__(self, n_embd, n_head, layer_idx_1based):
        super().__init__()
        assert n_embd % n_head == 0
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
        self.sa = MultiHeadAttention(n_embd, n_head)
        self.ffwd = FeedForward(n_embd)

    def forward(self, x):
        x, attn = self.sa(x)
        sr = stable_rank_exp1(attn)
        x = self.ffwd(x)
        return x, sr


class LNBlock(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_embd, n_head)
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
        self.sa = MTGMultiHeadAttention(n_embd, n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):
        out, attn = self.sa(self.ln1(x))
        x = x + out
        x = x + self.ffwd(self.ln2(x))
        return x, attn


class ViTVanilla(nn.Module):
    def __init__(self, n_embd=128, n_head=4, n_layer=6, patch_size=4, num_classes=10):
        super().__init__()
        self.n_layer = n_layer
        self.patch_embed = PatchEmbedding(patch_size=patch_size, embed_dim=n_embd)
        num_patches = self.patch_embed.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, n_embd))
        self.blocks = nn.ModuleList([VanillaBlock(n_embd, n_head) for _ in range(n_layer)])
        self.head = nn.Linear(n_embd, num_classes)

    def forward(self, x, compute_sr=True):
        B = x.size(0)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        layer_srs = []
        for block in self.blocks:
            x, sr = block(x)
            layer_srs.append(sr)
        cls_token = x[:, 0]
        logits = self.head(cls_token)
        return logits, layer_srs


class ViTLN(nn.Module):
    def __init__(self, n_embd=128, n_head=4, n_layer=6, patch_size=4, num_classes=10):
        super().__init__()
        self.n_layer = n_layer
        self.patch_embed = PatchEmbedding(patch_size=patch_size, embed_dim=n_embd)
        num_patches = self.patch_embed.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, n_embd))
        self.blocks = nn.ModuleList([LNBlock(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, num_classes)

    def forward(self, x, compute_sr=False):
        B = x.size(0)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        layer_srs = []
        for block in self.blocks:
            x, attn = block(x)
            if compute_sr:
                sr = stable_rank_svd(attn)
                layer_srs.append(sr)
        x = self.ln_f(x)
        cls_token = x[:, 0]
        logits = self.head(cls_token)
        return logits, layer_srs


class ViTDiff(nn.Module):
    def __init__(self, n_embd=128, n_head=4, n_layer=6, patch_size=4, num_classes=10):
        super().__init__()
        self.n_layer = n_layer
        self.patch_embed = PatchEmbedding(patch_size=patch_size, embed_dim=n_embd)
        num_patches = self.patch_embed.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, n_embd))
        self.blocks = nn.ModuleList([
            DiffBlock(n_embd, n_head, layer_idx_1based=i + 1) for i in range(n_layer)
        ])
        self.norm_f = RMSNorm(n_embd)
        self.head = nn.Linear(n_embd, num_classes)

    def forward(self, x, compute_sr=False):
        B = x.size(0)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        layer_srs = []
        for block in self.blocks:
            x, attn = block(x)
            if compute_sr:
                layer_srs.append(stable_rank_svd(attn))
        x = self.norm_f(x)
        cls_token = x[:, 0]
        logits = self.head(cls_token)
        return logits, layer_srs


class ViTMTG(nn.Module):
    def __init__(self, n_embd=128, n_head=4, n_layer=4, patch_size=4, num_classes=10):
        super().__init__()
        self.n_layer = n_layer
        self.patch_embed = PatchEmbedding(patch_size=patch_size, embed_dim=n_embd)
        num_patches = self.patch_embed.n_patches
        self.cls_token = nn.Parameter(torch.zeros(1, 1, n_embd))
        self.pos_embed = nn.Parameter(torch.randn(1, num_patches + 1, n_embd))
        self.blocks = nn.ModuleList([MTGLNBlock(n_embd, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, num_classes)

    def forward(self, x, compute_sr=False):
        B = x.size(0)
        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = x + self.pos_embed
        layer_srs = []
        for block in self.blocks:
            x, attn = block(x)
            if compute_sr:
                sr = stable_rank_svd(attn)
                layer_srs.append(sr)
        x = self.ln_f(x)
        cls_token = x[:, 0]
        logits = self.head(cls_token)
        return logits, layer_srs


EXPERIMENT_MODELS = {
    1: ViTVanilla,
    2: ViTLN,
    3: ViTDiff,
    4: ViTMTG,
}

EXPERIMENT_NAMES = {
    1: "Vanilla Transformer (no residual, no LayerNorm)",
    2: "Residual + LayerNorm Transformer",
    3: "Differential Transformer",
    4: "MTG-inspired Attention Transformer",
}


def create_vit_model(experiment_type, n_embd=128, n_head=4, n_layer=6, patch_size=4, num_classes=10):
    cls = EXPERIMENT_MODELS.get(experiment_type)
    if cls is None:
        raise ValueError(f"Invalid experiment_type: {experiment_type}. Must be 1-4.")
    return cls(n_embd=n_embd, n_head=n_head, n_layer=n_layer, patch_size=patch_size, num_classes=num_classes)

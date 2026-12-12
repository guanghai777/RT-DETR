"""Method-2 LRSA with Dynamic Position Bias (DPB).

The query/key-value pooling and residual/FFN path are inherited from the
project's LRSA encoder. DPB is evaluated on continuous feature-map coordinates
so it remains valid for adaptive pooling grids and non-square feature maps.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .transformer import TransformerEncoderLayer_LRSA as _LRSAEncoder
from .transformer import LRSA as _LRSA


class DynamicPosBias(nn.Module):
    """MLP that maps 2-D relative offsets to per-head attention biases."""

    def __init__(self, dim, num_heads):
        super().__init__()
        hidden = max(dim // 4, 16)
        self.pos_proj = nn.Linear(2, hidden)
        self.pos1 = nn.Sequential(nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.pos2 = nn.Sequential(nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Linear(hidden, hidden))
        self.pos3 = nn.Sequential(nn.LayerNorm(hidden), nn.ReLU(inplace=True), nn.Linear(hidden, num_heads))

    def forward(self, relative_coords):
        x = self.pos_proj(relative_coords)
        x = x + self.pos1(x)
        x = x + self.pos2(x)
        return self.pos3(x)


def _adaptive_pool_centers(input_size, output_size, device, dtype):
    """Return centers of PyTorch adaptive_avg_pool bins in normalized [0, 1] coords."""
    starts = torch.div(torch.arange(output_size, device=device) * input_size,
                       output_size, rounding_mode="floor")
    ends = torch.div((torch.arange(output_size, device=device) + 1) * input_size + output_size - 1,
                     output_size, rounding_mode="floor")
    centers = (starts.to(torch.float32) + ends.to(torch.float32) - 1.0) * 0.5
    denom = max(input_size - 1, 1)
    return (centers / denom).to(dtype=dtype)


def _grid_coordinates(input_hw, output_hw, device, dtype):
    h, w = input_hw
    oh, ow = output_hw
    cy = _adaptive_pool_centers(h, oh, device, dtype)
    cx = _adaptive_pool_centers(w, ow, device, dtype)
    yy, xx = torch.meshgrid(cy, cx, indexing="ij")
    return torch.stack((yy.reshape(-1), xx.reshape(-1)), dim=-1)


class LRSAWithDPB(_LRSA):
    """LRSA attention augmented with continuous dynamic relative position bias."""

    def __init__(self, dim, num_heads=4, qkv_bias=False, qk_scale=None, attn_drop=0.0,
                 proj_drop=0.0, pooled_sizes=(11, 8, 6, 4), q_pooled_size=16, q_conv=False):
        super().__init__(dim, num_heads, qkv_bias, qk_scale, attn_drop, proj_drop,
                         list(pooled_sizes), q_pooled_size, q_conv)
        self.dynamic_pos_bias = DynamicPosBias(dim, num_heads)

    def forward(self, x):
        b, c, h, w = x.shape
        eps = self.eps
        x_tokens = x.flatten(2).transpose(1, 2)

        if self.q_pooled_size > 1:
            q_hw = ((self.q_pooled_size,
                     round(w * float(self.q_pooled_size) / h + eps)) if w >= h else
                    (round(h * float(self.q_pooled_size) / w + eps),
                     self.q_pooled_size))
            q_map = F.adaptive_avg_pool2d(x, q_hw)
            qh, qw = q_map.shape[-2:]
            if self.q_conv is not None:
                q_map = q_map + self.q_conv(q_map)
                q_tokens = self.q_norm(q_map.flatten(2).transpose(1, 2))
            else:
                q_tokens = q_map.flatten(2).transpose(1, 2)
            q = self.q(q_tokens).reshape(b, -1, self.num_heads, c // self.num_heads)
            q = q.permute(0, 2, 1, 3).contiguous()
        else:
            qh, qw = h, w
            if self.q_conv is not None:
                q_map = x + self.q_conv(x)
                q_tokens = self.q_norm(q_map.flatten(2).transpose(1, 2))
            else:
                q_tokens = x_tokens
            q = self.q(q_tokens).reshape(b, -1, self.num_heads, c // self.num_heads)
            q = q.permute(0, 2, 1, 3).contiguous()

        pooled_maps = []
        key_coords = []
        for pooled_size, depthwise_conv in zip(self.pooled_sizes, self.d_convs):
            pool_hw = ((pooled_size, round(w * pooled_size / h + eps)) if w >= h else
                       (round(h * pooled_size / w + eps), pooled_size))
            pooled = F.adaptive_avg_pool2d(x, pool_hw)
            pooled = pooled + depthwise_conv(pooled)
            pooled_maps.append(pooled.flatten(2))
            key_coords.append(_grid_coordinates((h, w), pool_hw, x.device, x.dtype))

        pooled_tokens = torch.cat(pooled_maps, dim=2).transpose(1, 2)
        pooled_tokens = self.norm(pooled_tokens)
        kv = self.kv(pooled_tokens).reshape(b, -1, 2, self.num_heads, c // self.num_heads)
        kv = kv.permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]

        query_coords = _grid_coordinates((h, w), (qh, qw), x.device, x.dtype)
        all_key_coords = torch.cat(key_coords, dim=0)
        relative_coords = query_coords[:, None, :] - all_key_coords[None, :, :]
        position_bias = self.dynamic_pos_bias(relative_coords).permute(2, 0, 1).unsqueeze(0)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = (attn + position_bias.to(dtype=attn.dtype)).softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(b, -1, c)
        out = self.proj(out)
        out = self.proj_drop(out)
        out = out.transpose(1, 2).reshape(b, c, qh, qw)
        if self.q_pooled_size > 1:
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
        return out


class TransformerEncoderLayer_LRSA(nn.Module):
    """LRSA encoder optionally augmented with Dynamic Position Bias.

    Args are deliberately compact for YAML parser compatibility:
      [cm, num_heads, use_dpb]
    """

    def __init__(self, c1, cm=2048, num_heads=8, use_dpb=False):
        super().__init__()
        self.use_dpb = bool(use_dpb)
        if self.use_dpb:
            self.attn = LRSAWithDPB(c1, num_heads=num_heads)
        else:
            self.attn = _LRSA(c1, num_heads=num_heads)

        self.fc1 = nn.Conv2d(c1, cm, 1)
        self.fc2 = nn.Conv2d(cm, c1, 1)
        from .transformer import LayerNorm
        self.norm1 = LayerNorm(c1)
        self.norm2 = LayerNorm(c1)
        self.dropout = nn.Dropout(0.0)
        self.dropout1 = nn.Dropout(0.0)
        self.dropout2 = nn.Dropout(0.0)
        self.act = nn.GELU()

    def forward(self, src, src_mask=None, src_key_padding_mask=None, pos=None):
        src2 = self.attn(src)
        src = self.norm1(src + self.dropout1(src2))
        src2 = self.fc2(self.dropout(self.act(self.fc1(src))))
        return self.norm2(src + self.dropout2(src2))


# Explicit alias keeps the intent clear in YAML and in audit scripts.
TransformerEncoderLayer_LRSA_DPB = TransformerEncoderLayer_LRSA

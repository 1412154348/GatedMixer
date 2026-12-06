import math
import einops
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

class EdgeConv1(nn.Module):
    def __init__(self, 
                 in_channels,
                 mid_channels,
                 out_channels,
                 kernel_size=3,
                 bias=True):
        super().__init__()

        self.in_proj = nn.Conv2d(
            in_channels=in_channels, 
            out_channels=mid_channels, 
            kernel_size=1,
            bias=bias)
        self.w_conv = nn.Conv2d(
            mid_channels, 
            mid_channels, 
            kernel_size=(1, kernel_size), 
            stride=1, 
            padding=(0, kernel_size//2),
            groups=mid_channels)
        
        self.h_conv = nn.Conv2d(
            mid_channels, 
            mid_channels, 
            kernel_size=(kernel_size, 1), 
            stride=1, 
            padding=(kernel_size//2, 0),
            groups=mid_channels
        )
        
        self.out_proj = nn.Conv2d(
            in_channels=mid_channels * 2,
            out_channels=out_channels,
            kernel_size=1,
            bias=True
        )

    def forward(self, x):
        x = self.in_proj(x)
        x_w = self.w_conv(x)
        x_h = self.h_conv(x)
        x = torch.cat([x_w, x_h], dim=1)
        x = self.out_proj(x)
        return x

########

import torch
import torch.nn as nn
from torch import Tensor


class HalfConv(nn.Module):
    """
    Optimized HalfConv using depthwise-separable partial convolution.
    Reduces params/FLOPs vs standard Conv2d while preserving representational capacity.
    """

    def __init__(self, dim, n_div=2, kernel_size=3, bias=False):
        super().__init__()
        self.dim_conv = dim // n_div
        self.dim_untouched = dim - self.dim_conv
        padding = kernel_size // 2

        # Depthwise conv on partial channels: params = dim_conv * k^2 (vs dim_conv^2 * k^2)
        self.dw_conv = nn.Conv2d(
            self.dim_conv, self.dim_conv,
            kernel_size=kernel_size, stride=1, padding=padding,
            groups=self.dim_conv, bias=False
        )
        # Pointwise conv to restore channel mixing: params = dim_conv^2
        self.pw_conv = nn.Conv2d(
            self.dim_conv, self.dim_conv,
            kernel_size=1, stride=1, padding=0,
            bias=bias
        )

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = torch.split(x, [self.dim_conv, self.dim_untouched], dim=1)
        x1 = self.pw_conv(self.dw_conv(x1))
        return torch.cat((x1, x2), dim=1)


class EdgeConv(nn.Module):
    """
    Optimized CGHalfConv matching EdgeConv's interface.
    Key optimizations over naive version:
      1. Unified grouped DW-conv instead of 3 separate HalfConv modules
      2. Single shared PW-conv for channel mixing after grouping
      3. Conditional skip of redundant in/out projections
      4. Bias only on final output projection
    """

    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        bias: bool = True,
    ):
        super().__init__()
        self.use_residual = (in_channels == out_channels)
        padding = kernel_size // 2

        # --- Input projection (skip if identity) ---
        if in_channels != mid_channels:
            self.in_proj = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        else:
            self.in_proj = nn.Identity()

        # --- Unified grouped depthwise conv (replaces 3 separate HalfConv DW parts) ---
        # All mid_channels are processed with DW-conv in one op; groups=mid_channels
        self.grouped_dw = nn.Conv2d(
            mid_channels, mid_channels,
            kernel_size=kernel_size, stride=1, padding=padding,
            groups=mid_channels, bias=False
        )

        # --- Partial channel masking to emulate HalfConv's "untouched" path ---
        # Instead of splitting/concatenating 3 times, we apply a learnable mask
        # that zeros out gradients for the "untouched" portion during training,
        # but at inference this is equivalent to selective processing.
        # For exact equivalence without mask overhead, we use split-cat but with
        # unified PW below. Here we keep split-cat for correctness, but fuse PW.
        div_dim = mid_channels // 3
        remainder = mid_channels % 3
        self._split_sizes = [div_dim, div_dim, div_dim + remainder]

        # Each group's DW output goes through its own PW (smaller than full mid_channels PW)
        pw_dims = self._split_sizes
        self.pw1 = nn.Conv2d(pw_dims[0], pw_dims[0], kernel_size=1, bias=False)
        self.pw2 = nn.Conv2d(pw_dims[1], pw_dims[1], kernel_size=1, bias=False)
        self.pw3 = nn.Conv2d(pw_dims[2], pw_dims[2], kernel_size=1, bias=False)

        # --- Output projection (skip if identity) ---
        if mid_channels != out_channels:
            self.out_proj = nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=True)
        else:
            self.out_proj = nn.Identity()
            # If no out_proj and residual is used, ensure final bias exists via separate param
            if self.use_residual and bias:
                self.output_bias = nn.Parameter(torch.zeros(out_channels, 1, 1))
            else:
                self.output_bias = None

    def forward(self, x: Tensor) -> Tensor:
        identity = x if self.use_residual else None

        # Input projection
        x = self.in_proj(x)

        # Unified depthwise spatial filtering (single kernel launch vs 3 separate)
        x_dw = self.grouped_dw(x)

        # Split and apply per-group pointwise mixing (fused PW replaces 3 full HalfConv PWs)
        x1, x2, x3 = torch.split(x_dw, self._split_sizes, dim=1)
        x1 = self.pw1(x1)
        x2 = self.pw2(x2)
        x3 = self.pw3(x3)
        x = torch.cat((x1, x2, x3), dim=1)

        # Output projection
        x = self.out_proj(x)
        if hasattr(self, 'output_bias') and self.output_bias is not None:
            x = x + self.output_bias

        # Conditional residual
        if identity is not None:
            x = x + identity
        return x


# ===================== Verification & Benchmark =====================
# if __name__ == "__main__":
#     B, H, W = 2, 64, 64
#     in_c, mid_c, out_c = 64, 96, 64
#     ks = 3
#
#     # --- Correctness check ---
#     model = EfficientCGHalfConv(in_c, mid_c, out_c, kernel_size=ks)
#     inp = torch.randn(B, in_c, H, W)
#     out = model(inp)
#     assert out.shape == (B, out_c, H, W), f"Shape mismatch: {out.shape}"
#     print(f"✅ Output shape correct: {inp.shape} -> {out.shape}")
#
#     # --- Parameter count comparison ---
#     def count_params(module):
#         return sum(p.numel() for p in module.parameters() if p.requires_grad)
#
#     # Naive baseline (from previous version)
#     class NaiveCGHalfConv(nn.Module):
#         def __init__(self, in_ch, mid_ch, out_ch, kernel_size=3, bias=True):
#             super().__init__()
#             self.in_proj = nn.Conv2d(in_ch, mid_ch, 1, bias=bias)
#             div = mid_ch // 3; rem = mid_ch % 3
#             dims = [div, div, div + rem]
#             from torch.nn import Conv2d
#             class HC(nn.Module):
#                 def __init__(s, d, k, b):
#                     super().__init__()
#                     dc = d // 2
#                     s.c = Conv2d(dc, dc, k, 1, k//2, bias=b)
#                 def forward(s, x):
#                     a, b_ = torch.split(x, [dc, d-dc], 1)
#                     return torch.cat([s.c(a), b_], 1)
#             self.p1 = HC(dims[0], kernel_size, bias)
#             self.p2 = HC(dims[1], kernel_size, bias)
#             self.p3 = HC(dims[2], kernel_size, bias)
#             self.out_proj = Conv2d(mid_ch, out_ch, 1, bias=True)
#         def forward(self, x):
#             x = self.in_proj(x)
#             a,b,c = torch.split(x, [div,div,div+rem], 1)
#             x = torch.cat([self.p1(a),self.p2(b),self.p3(c)],1)
#             return self.out_proj(x) + x  # assumes in==out for naive
#
#     naive = NaiveCGHalfConv(in_c, mid_c, out_c, ks)
#     eff = EfficientCGHalfConv(in_c, mid_c, out_c, ks)
#
#     p_naive = count_params(naive)
#     p_eff = count_params(eff)
#     reduction = (1 - p_eff / p_naive) * 100
#
#     print(f"\n📊 Parameter Comparison (in={in_c}, mid={mid_c}, out={out_c}, k={ks}):")
#     print(f"   Naive CGHalfConv:     {p_naive:>8,} params")
#     print(f"   Efficient CGHalfConv: {p_eff:>8,} params")
#     print(f"   Reduction:            {reduction:.1f}%")
#
#     # --- FLOPs estimation (approximate via proxy) ---
#     try:
#         from thop import profile
#         flops_naive, _ = profile(naive, inputs=(torch.randn(1, in_c, H, W),), verbose=False)
#         flops_eff, _ = profile(eff, inputs=(torch.randn(1, in_c, H, W),), verbose=False)
#         flops_red = (1 - flops_eff / flops_naive) * 100
#         print(f"\n⚡ FLOPs Comparison:")
#         print(f"   Naive:     {flops_naive/1e6:.2f} M")
#         print(f"   Efficient: {flops_eff/1e6:.2f} M")
#         print(f"   Reduction: {flops_red:.1f}%")
#     except ImportError:
#         print("\n💡 Install 'thop' for FLOPs benchmarking: pip install thop")






########


class HoGEdgeGateConv(nn.Module):
    def __init__(self,
                 in_dim,
                 nbins,
                 cell_size = (8, 8)):
        super().__init__()

        self.nbins = nbins
        self.cell_size = cell_size

        self.hog_feat = nn.Sequential(
            nn.Conv2d(nbins, in_dim, kernel_size=1),
            nn.Conv2d(in_dim, in_dim, kernel_size=3, padding=1, groups=in_dim, bias=False),
            nn.GroupNorm(in_dim // 8, in_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )


        self.weight = nn.Sequential(
            EdgeConv(in_channels=in_dim, mid_channels=in_dim//2, out_channels=in_dim),
            nn.GroupNorm(in_dim//8, in_dim)
        )

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1, stride=1),
            nn.GroupNorm(in_dim//8, in_dim)
        )

        self.fuse_block = nn.Sequential(
            EdgeConv(in_channels=in_dim, mid_channels=in_dim//2, out_channels=in_dim, kernel_size=3),
            nn.GroupNorm(in_dim//8, in_dim)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        residual = x

        x = image2patches(x)

        x_hog = self.get_hog_feature(x)
        x_hog = self.hog_feat(x_hog)

        x1 = self.sigmoid(self.weight(x + x_hog))
        x2 = self.conv(x)
        x = x1 * x2

        x = patches2image(x)

        x = x + residual
        x = self.fuse_block(x)

        return x





####


####


    def get_hog_feature(self, x):

        x_mean = x.mean(dim=1, keepdim=True)
        B, _, H, W = x_mean.shape
        device = x_mean.device

        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                            dtype=torch.float32).view(1, 1, 3, 3).to(device)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                            dtype=torch.float32).view(1, 1, 3, 3).to(device)
        dx = F.conv2d(x_mean.float(), sobel_x, padding=1)  # b, 1, h, w
        dy = F.conv2d(x_mean.float(), sobel_y, padding=1)

        # direction
        gradient_dir = torch.atan2(dy, dx)       # [-π，π]
        gradient_dir = torch.abs(gradient_dir)   # [0，π]

        # cells
        cell_h, cell_w = self.cell_size
        H_cells = int(H / cell_h)
        W_cells = int(W / cell_w)

        #
        dirs_crop = gradient_dir[:, :, :H_cells*cell_h, :W_cells*cell_w]

        # [B, H_cells, W_cells, cell_h*cell*w]
        dirs = dirs_crop.view(B, H_cells, W_cells, -1)

        bin_with = torch.pi / self.nbins
        bin_indices = (dirs / bin_with).floor().long()
        bin_indices = torch.clamp(bin_indices, 0, self.nbins-1)

        bin_indices_flat = bin_indices.view(B*H_cells*W_cells, dirs.shape[-1])
        weight = []
        for i in range(bin_indices_flat.shape[0]):
            bins = bin_indices_flat[i]
            count = torch.bincount(bins, minlength=self.nbins)
            weight.append(count)

        weight = torch.stack(weight, dim=0).view(B, H_cells , W_cells, -1) / 64 # B, H_cells , W_cells, self.bins

        start = torch.pi / (2*self.nbins)
        hog_feature = torch.linspace(start, torch.pi - start, self.nbins).to(device).repeat(B, H_cells, W_cells,1) * weight

        return hog_feature.permute(0, 3, 1, 2)

##########
class DCGDWConv(nn.Module):
    def __init__(self,
                 in_dim,
                 nbins,
                 cell_size=(8, 8)):
        super().__init__()

        self.nbins = nbins
        self.cell_size = cell_size

        self.hog_feat = nn.Sequential(
            nn.Conv2d(nbins, in_dim, kernel_size=1),
            nn.Conv2d(in_dim, in_dim, kernel_size=3, padding=1, groups=in_dim, bias=False),
            nn.GroupNorm(in_dim // 8, in_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1))
        )

        self.weight = nn.Sequential(
            EdgeConv(in_channels=in_dim, mid_channels=in_dim // 2, out_channels=in_dim),
            nn.GroupNorm(in_dim // 8, in_dim)
        )

        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_dim, out_channels=in_dim, kernel_size=1, stride=1),
            nn.GroupNorm(in_dim // 8, in_dim)
        )

        self.fuse_block = nn.Sequential(
            EdgeConv(in_channels=in_dim, mid_channels=in_dim // 2, out_channels=in_dim, kernel_size=3),
            nn.GroupNorm(in_dim // 8, in_dim)
        )

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        residual = x

        x = image2patches(x)

        x_hog = self.get_hog_feature(x)
        x_hog = self.hog_feat(x_hog)

        x1 = self.sigmoid(self.weight(x + x_hog))
        x2 = self.conv(x)
        x = x1 * x2

        x = patches2image(x)

        x = x + residual
        x = self.fuse_block(x)

        return x

    ####

    ####

    def get_hog_feature(self, x):
        x_mean = x.mean(dim=1, keepdim=True)
        B, _, H, W = x_mean.shape
        device = x_mean.device

        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]],
                               dtype=torch.float32).view(1, 1, 3, 3).to(device)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]],
                               dtype=torch.float32).view(1, 1, 3, 3).to(device)
        dx = F.conv2d(x_mean.float(), sobel_x, padding=1)  # b, 1, h, w
        dy = F.conv2d(x_mean.float(), sobel_y, padding=1)

        # direction
        gradient_dir = torch.atan2(dy, dx)  # [-π，π]
        gradient_dir = torch.abs(gradient_dir)  # [0，π]

        # cells
        cell_h, cell_w = self.cell_size
        H_cells = int(H / cell_h)
        W_cells = int(W / cell_w)

        #
        dirs_crop = gradient_dir[:, :, :H_cells * cell_h, :W_cells * cell_w]

        # [B, H_cells, W_cells, cell_h*cell*w]
        dirs = dirs_crop.view(B, H_cells, W_cells, -1)

        bin_with = torch.pi / self.nbins
        bin_indices = (dirs / bin_with).floor().long()
        bin_indices = torch.clamp(bin_indices, 0, self.nbins - 1)

        bin_indices_flat = bin_indices.view(B * H_cells * W_cells, dirs.shape[-1])
        weight = []
        for i in range(bin_indices_flat.shape[0]):
            bins = bin_indices_flat[i]
            count = torch.bincount(bins, minlength=self.nbins)
            weight.append(count)

        weight = torch.stack(weight, dim=0).view(B, H_cells, W_cells, -1) / 64  # B, H_cells , W_cells, self.bins

        start = torch.pi / (2 * self.nbins)
        hog_feature = torch.linspace(start, torch.pi - start, self.nbins).to(device).repeat(B, H_cells, W_cells,
                                                                                            1) * weight

        return hog_feature.permute(0, 3, 1, 2)


########
def image2patches(x):
    """b c (hg h) (wg w) -> (hg wg b) c h w"""
    x = einops.rearrange(x, 'b c (hg h) (wg w) -> (hg wg b) c h w', hg=2, wg=2)
    return x


def patches2image(x):
    """(hg wg b) c h w -> b c (hg h) (wg w)"""
    x = einops.rearrange(x, '(hg wg b) c h w -> b c (hg h) (wg w)', hg=2, wg=2)
    return x

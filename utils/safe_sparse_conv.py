"""
安全稀疏卷积工具 - 避免触发 spconv 底层 bug
"""

import torch
from typing import Tuple


def is_safe_sparse_conv_config(spatial_shape: Tuple[int, int, int],
                                num_indices: int,
                                kernel_size: int = 3,
                                stride: int = 2,
                                padding: int = 1) -> Tuple[bool, str]:
    """
    检查稀疏卷积配置是否安全（不会触发 spconv bug）

    基于 spconv 错误日志分析，触发错误的配置特征：
    - 某个维度 < kernel_size
    - 多个维度都 < 8
    - 卷积后的尺寸 < 2

    Args:
        spatial_shape: (D, H, W) 空间形状
        num_indices: 稀疏点数量
        kernel_size: 卷积核大小（默认 3）
        stride: 步长（默认 2）
        padding: 填充（默认 1）

    Returns:
        (is_safe, reason): 是否安全及原因
    """
    D, H, W = spatial_shape

    # 检查1: 任何维度不能小于 kernel_size
    if min(D, H, W) < kernel_size:
        return False, f"Dimension < kernel_size: {spatial_shape} < {kernel_size}"

    # 检查2: 至少有两个维度要 >= 8
    small_dims = sum([d < 8 for d in [D, H, W]])
    if small_dims >= 2:
        return False, f"Multiple dimensions < 8: {spatial_shape}"

    # 检查3: 索引数量不能太少（避免空卷积）
    if num_indices < 10:
        return False, f"Too few indices: {num_indices}"

    # 检查4: 卷积后的尺寸不能太小
    D_out = (D + 2 * padding - (kernel_size - 1) - 1) // stride + 1
    H_out = (H + 2 * padding - (kernel_size - 1) - 1) // stride + 1
    W_out = (W + 2 * padding - (kernel_size - 1) - 1) // stride + 1

    if min(D_out, H_out, W_out) < 2:
        return False, f"Output size too small: ({D_out}, {H_out}, {W_out})"

    return True, "Safe"


def validate_and_skip_unsafe_conv(sparse_conv_fn, x, conv_name="sparse_conv"):
    """
    包装稀疏卷积函数，自动检查并跳过不安全的配置

    Args:
        sparse_conv_fn: 稀疏卷积函数
        x: SparseConvTensor 输入
        conv_name: 卷积层名称（用于日志）

    Returns:
        SparseConvTensor: 卷积结果或输入（如果跳过）
    """
    is_safe, reason = is_safe_sparse_conv_config(
        x.spatial_shape,
        x.indices.shape[0]
    )

    if not is_safe:
        print(f"[SkipUnsafeConv] {conv_name}: {reason}")
        print(f"[SkipUnsafeConv] spatial_shape: {x.spatial_shape}, indices: {x.indices.shape}")
        # 跳过卷积，直接返回输入（identity）
        return x

    # 执行正常的稀疏卷积
    try:
        return sparse_conv_fn(x)
    except Exception as e:
        print(f"[SparseConvError] {conv_name}: {e}")
        print(f"[SparseConvError] spatial_shape: {x.spatial_shape}, indices: {x.indices.shape}")
        # 发生错误时返回输入
        return x


if __name__ == "__main__":
    # 测试安全配置检查
    test_cases = [
        ((2, 2, 6), 1000),      # ❌ 不安全：多个维度太小
        ((6, 2, 6), 500),       # ❌ 不安全：多个维度太小
        ((120, 40, 12), 5000), # ✅ 安全
        ((48, 96, 96), 8000),  # ✅ 安全
        ((28, 2, 4), 1000),    # ❌ 不安全：某维度太小
    ]

    print("稀疏卷积安全配置检查测试：")
    print("=" * 60)

    for spatial_shape, num_indices in test_cases:
        is_safe, reason = is_safe_sparse_conv_config(spatial_shape, num_indices)
        status = "✅ 安全" if is_safe else "❌ 不安全"
        print(f"{status} - {spatial_shape} (n={num_indices}): {reason}")

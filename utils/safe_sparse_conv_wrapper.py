"""
Spconv 安全包装器 - 用于避免触发底层 CUDA bug

使用方法：
1. 在模型初始化时创建 SafeSparseConvWrapper
2. 替换原有的稀疏卷积调用
3. 自动检测并跳过不安全的配置
"""

import torch
import torch.nn as nn
from typing import Optional

from .safe_sparse_conv import is_safe_sparse_conv_config


class SafeSparseConvWrapper(nn.Module):
    """
    稀疏卷积安全包装器

    自动检查输入配置是否安全，如果不安全则跳过卷积（identity）
    避免触发 spconv 底层的 CUDA bug
    """

    def __init__(self, sparse_conv_layer: nn.Module, layer_name: str = "sparse_conv"):
        """
        Args:
            sparse_conv_layer: 原始的稀疏卷积层
            layer_name: 层名称（用于日志）
        """
        super().__init__()
        self.sparse_conv = sparse_conv_layer
        self.layer_name = layer_name
        self.skip_count = 0
        self.total_count = 0

    def forward(self, x):
        """
        前向传播，自动检查配置安全性

        Args:
            x: SparseConvTensor 输入

        Returns:
            SparseConvTensor: 卷积结果或输入（如果跳过）
        """
        self.total_count += 1

        # 检查配置是否安全
        is_safe, reason = is_safe_sparse_conv_config(
            x.spatial_shape,
            x.indices.shape[0]
        )

        if not is_safe:
            self.skip_count += 1
            # 每 100 次跳过打印一次警告
            if self.skip_count % 100 == 1:
                print(f"[{self.layer_name}] 跳过不安全配置 (累计{self.skip_count}次)")
                print(f"  原因: {reason}")
                print(f"  spatial_shape: {x.spatial_shape}, indices: {x.indices.shape}")

            # 跳过卷积，返回输入（identity）
            return x

        # 执行正常的稀疏卷积
        try:
            return self.sparse_conv(x)
        except Exception as e:
            self.skip_count += 1
            print(f"[{self.layer_name}] 稀疏卷积错误，返回输入: {e}")
            return x

    def get_stats(self):
        """获取统计信息"""
        return {
            "layer_name": self.layer_name,
            "total_calls": self.total_count,
            "skip_count": self.skip_count,
            "skip_rate": self.skip_count / max(self.total_count, 1)
        }


def make_sparse_conv_safe(model, pattern="sparse_conv"):
    """
    将模型中的所有稀疏卷积层替换为安全包装器

    Args:
        model: PyTorch 模型
        pattern: 要匹配的层名称模式

    Returns:
        修改后的模型
    """
    import re

    for name, module in model.named_children():
        # 递归处理子模块
        make_sparse_conv_safe(module, pattern)

        # 检查当前模块是否是稀疏卷积
        if hasattr(module, "__class__") and "SparseConv" in module.__class__.__name__:
            # 创建安全包装器
            wrapper = SafeSparseConvWrapper(module, layer_name=name)
            setattr(model, name, wrapper)

    return model


def print_model_skip_stats(model):
    """打印模型中所有安全包装器的统计信息"""
    print("\n" + "=" * 60)
    print("稀疏卷积安全包装器统计")
    print("=" * 60)

    total_skips = 0
    total_calls = 0

    for name, module in model.named_modules():
        if isinstance(module, SafeSparseConvWrapper):
            stats = module.get_stats()
            total_skips += stats["skip_count"]
            total_calls += stats["total_calls"]

            print(f"{name}:")
            print(f"  调用次数: {stats['total_calls']}")
            print(f"  跳过次数: {stats['skip_count']}")
            print(f"  跳过率: {stats['skip_rate']:.2%}")
            print()

    print("-" * 60)
    print(f"总计:")
    print(f"  总调用次数: {total_calls}")
    print(f"  总跳过次数: {total_skips}")
    print(f"  总跳过率: {total_skips / max(total_calls, 1):.2%}")
    print("=" * 60 + "\n")


# 测试代码
if __name__ == "__main__":
    print("稀疏卷积安全包装器测试")
    print("=" * 60)

    # 模拟测试
    class MockSparseConvTensor:
        def __init__(self, spatial_shape, num_indices):
            self.spatial_shape = spatial_shape
            self.indices = torch.randn(num_indices, 4).long()

    # 创建模拟的稀疏卷积层
    class MockSparseConv(nn.Module):
        def forward(self, x):
            return x

    # 创建包装器
    conv = MockSparseConv()
    wrapper = SafeSparseConvWrapper(conv, layer_name="test_conv")

    # 测试用例
    test_cases = [
        ((2, 2, 6), 1000, "❌ 不安全"),  # 应该跳过
        ((120, 40, 12), 5000, "✅ 安全"),  # 不应该跳过
    ]

    for spatial_shape, num_indices, expected in test_cases:
        x = MockSparseConvTensor(spatial_shape, num_indices)
        result = wrapper(x)

        is_safe, _ = is_safe_sparse_conv_config(spatial_shape, num_indices)
        status = "跳过" if not is_safe else "执行"
        print(f"{expected} - {spatial_shape}: {status}")

    # 打印统计
    print("\n统计信息:")
    stats = wrapper.get_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")

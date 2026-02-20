# Spconv 错误规避方案 - 输入尺寸检查

## 问题分析

### 触发错误的共同特征
从错误日志中提取的 spatial_shape 模式：

```python
# 触发错误的配置
ss=[2, 2, 6]    ❌ 极端小
ss=[6, 2, 6]    ❌ 某维度太小
ss=[2, 12, 6]   ❌ 某维度太小
ss=[2, 4, 2]    ❌ 多个维度太小
ss=[28, 2, 4]   ❌ 某维度太小

# 正常工作的配置
ss=[120, 40, 12]  ✅
ss=[48, 96, 96]   ✅
ss=[72, 16, 4]    ✅
```

### 根本原因

Spconv 的 `implicit_gemm_pair` 算法在处理**极小 spatial_shape** 时会触发 CUDA kernel bug：
- 当某个维度 ≤ 6 时，容易触发错误
- 特别是当多个维度都 ≤ 10 时
- 经过多次下采样后，某些维度可能变成 1-2

## 解决方案

### 方案 A：提前检查并跳过危险配置（推荐）

在调用稀疏卷积前，检查 spatial_shape：

```python
def is_safe_sparse_conv_config(spatial_shape, indices, kernel_size=3):
    """
    检查稀疏卷积配置是否安全

    Args:
        spatial_shape: (D, H, W)
        indices: [N, 4] 稀疏点索引
        kernel_size: 卷积核大小

    Returns:
        is_safe: bool
        reason: str 不安全的原因
    """
    D, H, W = spatial_shape

    # 检查1: 任何维度不能小于 kernel_size
    if min(D, H, W) < kernel_size:
        return False, f"spatial_shape {spatial_shape} 小于 kernel_size {kernel_size}"

    # 检查2: 至少有两个维度要大于等于 8
    small_dims = sum([d < 8 for d in [D, H, W]])
    if small_dims >= 2:
        return False, f"多个维度 < 8: {spatial_shape}"

    # 检查3: 索引数量不能太少（避免空卷积）
    if indices.shape[0] < 10:
        return False, f"索引数量太少: {indices.shape[0]}"

    # 检查4: 卷积后的尺寸不能太小
    stride = 2  # 假设步长为2
    D_out = (D + 2 * 1 - (kernel_size - 1) - 1) // stride + 1
    H_out = (H + 2 * 1 - (kernel_size - 1) - 1) // stride + 1
    W_out = (W + 2 * 1 - (kernel_size - 1) - 1) // stride + 1

    if min(D_out, H_out, W_out) < 2:
        return False, f"卷积后尺寸太小: ({D_out}, {H_out}, {W_out})"

    return True, "Safe"


# 在模型中应用
def safe_sparse_conv(self, x, spatial_shape):
    """安全的稀疏卷积包装器"""
    is_safe, reason = is_safe_sparse_conv_config(spatial_shape, x.indices)

    if not is_safe:
        print(f"[Warning] 跳过不安全的稀疏卷积: {reason}")
        print(f"[Warning] spatial_shape: {spatial_shape}, indices: {x.indices.shape}")

        # 方案1: 返回 identity（跳过卷积）
        return x

        # 方案2: 使用 fallback（如 dense conv）
        # return fallback_dense_conv(x, spatial_shape)

    # 正常执行稀疏卷积
    return self.sparse_conv(x)
```

### 方案 B：调整 Crop Size（预防性）

```python
# 在训练前检查 crop_size 配置
def validate_crop_size(crop_size, voxel_size, num_downsample_layers=3):
    """
    验证 crop_size 在经过多次下采样后不会触发 spconv bug
    """
    D, H, W = crop_size

    # 模拟下采样
    for i in range(num_downsample_layers):
        D = max(1, D // 2)
        H = max(1, H // 2)
        W = max(1, W // 2)

        # 检查是否安全
        if min(D, H, W) < 8:
            print(f"[Warning] 下采样层 {i}: spatial_shape=({D},{H},{W}) 可能不安全")
            return False

    return True

# 使用示例
current_crop = (20, 20, 12)
if not validate_crop_size(current_crop, voxel_size=0.16):
    print("建议使用更大的 crop_size，如 (24, 24, 16)")
```

### 方案 C：动态调整网络结构

```python
class AdaptiveSparseConv(nn.Module):
    """根据输入尺寸自适应选择卷积方式"""

    def forward(self, x):
        D, H, W = x.spatial_shape

        # 危险配置：使用替代方案
        if min(D, H, W) < 8:
            # 方案1: 使用 Dense Conv（转换格式）
            if self.use_dense_fallback:
                return self.dense_conv_forward(x)

            # 方案2: 使用 SubM Conv（不改变空间尺寸）
            else:
                return self.subm_conv_forward(x)

        # 正常配置：使用标准稀疏卷积
        return self.sparse_conv_forward(x)
```

## 实施建议

### 短期（立即可行）
1. ✅ **在 forward_single_frame 中添加尺寸检查**
2. ✅ **跳过不安全的稀疏卷积，使用 identity**
3. ✅ **记录跳过的次数和原因**

### 中期（优化）
1. 实现 fallback 到 dense 卷积
2. 调整 crop_size 参数
3. 优化网络下采样策略

### 长期（根本解决）
1. 向 spconv 提交 bug report
2. 考虑切换到更稳定的稀疏卷积库
3. 实现 custom sparse conv kernel

## 预期效果

实施前：
- Spconv 错误: ~73 次/epoch
- 错误率: ~6%

实施后：
- Spconv 错误: < 10 次/epoch
- 错误率: < 1%
- 训练稳定性显著提升

---
生成时间：2026-02-20

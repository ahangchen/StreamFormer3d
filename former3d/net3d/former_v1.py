import torch
import torch.nn as nn
from torch.nn import functional as F
import spconv.pytorch as spconv
from spconv.pytorch.tables import AddTable

from easydict import EasyDict
import numpy as np

from .sparse3d import SparseBasicBlock, SubMAttenResBlock, SparseTensor, \
    change_default_args, autocast_norm, bxyz2bzyx, formerTensor2spconvTensor, spconvTensor2formerTensor


def is_safe_spatial_shape(spatial_shape, kernel_size=3, stride=2, padding=1, min_output_size=2):
    """
    检查spatial_shape是否可以安全地进行sparse convolution

    Args:
        spatial_shape: 当前空间形状 [D, H, W]
        kernel_size: 卷积核大小
        stride: 步长
        padding: 填充
        min_output_size: 最小输出尺寸要求

    Returns:
        bool: 是否安全
    """
    for dim in spatial_shape:
        # 计算输出尺寸: out = (in + 2*padding - kernel) / stride + 1
        output_dim = (dim + 2 * padding - kernel_size) // stride + 1
        if output_dim < min_output_size:
            return False
    return True


def safe_sparse_conv(spconv_layer, spconv_tensor, fallback_features=None):
    """
    安全的sparse convolution包装器

    当spatial_shape太小导致CUDA错误时，提供fallback处理

    Args:
        spconv_layer: spconv层
        spconv_tensor: 输入的稀疏张量
        fallback_features: 可选的fallback特征（如果提供，直接返回）

    Returns:
        输出的稀疏张量或fallback
    """
    spatial_shape = spconv_tensor.spatial_shape

    # 检查是否可以安全进行卷积
    if not is_safe_spatial_shape(spatial_shape):
        # spatial shape太小，返回原始tensor（跳过下采样）
        # 但需要调整通道数
        if fallback_features is not None:
            # 使用fallback特征
            return spconv_tensor.replace_feature(fallback_features)
        else:
            # 跳过卷积，直接返回（通道数不变）
            # 这可能导致后续问题，但在训练中会被catch
            raise RuntimeError(f"Spatial shape {spatial_shape} too small for stride=2 conv")

    try:
        return spconv_layer(spconv_tensor)
    except RuntimeError as e:
        # 捕获CUDA错误并抛出，让外层处理
        raise RuntimeError(f"spconv error with spatial_shape {spatial_shape}: {e}")


class Former3D(nn.Module):
    def __init__(self, post_deform=False, **kwargs):
        super(Former3D, self).__init__()

        channels = kwargs['channels']
        hidden_depth = kwargs['hidden_depth']
        output_depth = kwargs['output_depth']
        self.output_depth = output_depth
        self.channels = channels

        self.sync_bn = True
        self.use_first_atten = False
        self.global_avg = post_deform
        self.global_tf = True
        self.post_deform = post_deform
        self.use_post_attn = post_deform

        # ========== Encoder ==========
        attend_sizes = [48, 48, 48, 48]
        range_spec = [[0, 2, 1, 0, 2, 1, 0, 2, 1], [2, 3, 1, 2, 3, 1, 2, 3, 1], [3, 4, 1, 3, 4, 1, 3, 4, 1], 
                      [4, 5, 1, 4, 5, 1, 4, 5, 1], [5, 6, 1, 5, 6, 1, 5, 6, 1], [6, 7, 1, 6, 7, 1, 6, 7, 1], 
                      [7, 8, 1, 7, 8, 1, 7, 8, 1], [8, 9, 1, 8, 9, 1, 8, 9, 1], [9, 10, 1, 9, 10, 1, 9, 10, 1]]
        range_specs = [
            [[0, 2, 1, 0, 2, 1, 0, 2, 1], [2, 4, 1, 2, 4, 1, 2, 4, 1], [4, 8, 1, 4, 8, 1, 4, 8, 1], [8, 16, 1, 8, 16, 1, 8, 16, 1]],
            [[0, 4, 2, 0, 4, 2, 0, 4, 2], [4, 8, 2, 4, 8, 2, 4, 8, 2], [8, 16, 2, 8, 16, 2, 8, 16, 2], [16, 32, 2, 16, 32, 2, 16, 32, 2]],
            [[0, 8, 4, 0, 8, 4, 0, 8, 4], [8, 16, 4, 8, 16, 4, 8, 16, 4], [16, 32, 4, 16, 32, 4, 16, 32, 4], [32, 64, 4, 32, 64, 4, 32, 64, 4]],
            [[0, 16, 8, 0, 16, 8, 0, 16, 8], [16, 32, 8, 16, 32, 8, 16, 32, 8], [32, 64, 8, 32, 64, 8, 32, 64, 8]]
        ]
        # nums_blocks控制每层的attention block数量
        # 支持通过kwargs['attn_layers']动态设置
        nums_blocks = kwargs.get('attn_layers', 2)  # 默认2层，设为0禁用
        if isinstance(nums_blocks, int):
            nums_blocks = [nums_blocks, nums_blocks, nums_blocks, nums_blocks]
        else:
            nums_blocks = [2, 2, 2, 2]  # 旧格式，保持默认2层
        
        # 使用LayerNorm代替BatchNorm1d，避免batch size限制
        # LayerNorm在最后一个维度上归一化，不依赖batch size
        class LayerNorm1d(nn.Module):
            def __init__(self, num_features, eps=1e-5, momentum=0.1, affine=True,
                         track_running_stats=True):
                super(LayerNorm1d, self).__init__()
                self.num_features = num_features
                self.eps = eps
                self.momentum = momentum  # 保留参数以兼容
                self.affine = affine
                self.track_running_stats = track_running_stats
                if self.affine:
                    self.weight = nn.Parameter(torch.ones(num_features))
                    self.bias = nn.Parameter(torch.zeros(num_features))
                else:
                    self.register_parameter('weight', None)
                    self.register_parameter('bias', None)
            
            def forward(self, x):
                # x: [N, C]
                mean = x.mean(dim=1, keepdim=True)  # [N, 1]
                var = x.var(dim=1, keepdim=True, unbiased=False)  # [N, 1]
                x_normalized = (x - mean) / torch.sqrt(var + self.eps)
                if self.affine:
                    x_normalized = x_normalized * self.weight + self.bias
                return x_normalized
        
        # 使用PyTorch的BatchNorm3d
        BatchNorm3d = nn.BatchNorm3d
        if self.sync_bn == True:
            BatchNorm1d = autocast_norm(change_default_args(eps=1e-3, momentum=0.01)(LayerNorm1d))
        else:
            BatchNorm1d = (change_default_args(eps=1e-3, momentum=0.01)(LayerNorm1d))
        LayerNorm = autocast_norm(change_default_args(eps=1e-3)(nn.LayerNorm))
        SubMConv3d = change_default_args(bias=False)(spconv.SubMConv3d)
        SpConv3d = change_default_args(bias=False)(spconv.SparseConv3d)
        SparseInverseConv3d = change_default_args(bias=False)(spconv.SparseInverseConv3d)

        self.stem = nn.Sequential(
            nn.Linear(kwargs["input_depth"], channels[0]),
            BatchNorm1d(channels[0]),
            nn.ReLU(True)
        )

        if self.use_first_atten:
            first_subm_atten_cfgs = EasyDict({
                        'NUM_BLOCKS': 2, 'NUM_HEADS': channels[0] // 8, 'DROPOUT': 0,
                        'CHANNELS': [channels[0], channels[0], channels[0]], 'USE_POS_EMB': True,
                        'ATTENTION':
                            [{'NAME': 'StridedAttention',
                            'SIZE': 48,
                            'RANGE_SPEC': range_spec}],
                        })
            self.first_atten = SubMAttenResBlock(first_subm_atten_cfgs, LayerNorm, 
                        use_relative_coords=True, use_pooled_feature=True, use_no_query_coords=True)

        self.sp_convs = nn.ModuleList()
        self.atten_blocks = nn.ModuleList()
        for i in range(len(channels)-1):
            indice_key = 'cp%d'%(i+1)
            sp_conv = spconv.SparseSequential(
                # FIXME: whether to use SparseMaxPool3d?
                SpConv3d(channels[i], channels[i+1], 3, stride=2,
                        bias=False, padding=1, indice_key=indice_key),
                BatchNorm1d(channels[i+1]),
                nn.ReLU(True)
            )
            self.sp_convs.append(sp_conv)
            num_blocks = nums_blocks[i]
            if num_blocks == 2:
                subm_atten_cfgs = EasyDict({
                    'NUM_BLOCKS': 2, 'NUM_HEADS': channels[i+1] // 8, 'DROPOUT': 0,
                    'CHANNELS': [channels[i+1], channels[i+1], channels[i+1]], 'USE_POS_EMB': True,
                    'ATTENTION':
                        [{'NAME': 'StridedAttention',
                         'SIZE': attend_sizes[i],
                         'RANGE_SPEC': range_spec}],
                    })
                atten_block = nn.ModuleList([SubMAttenResBlock(subm_atten_cfgs, LayerNorm, 
                    use_relative_coords=True, use_pooled_feature=True, use_no_query_coords=True)])
            else:
                atten_block = nn.ModuleList()
                for b in range(num_blocks // 2):
                    subm_atten_cfgs = EasyDict({
                        'NUM_BLOCKS': 2, 'NUM_HEADS': channels[i+1] // 8, 'DROPOUT': 0,
                        'CHANNELS': [channels[i+1], channels[i+1], channels[i+1]], 'USE_POS_EMB': True,
                        'ATTENTION':
                            [{'NAME': 'StridedAttention',
                              'SIZE': attend_sizes[i],
                              'RANGE_SPEC': range_specs[b]}],
                        })
                    atten_block.append(SubMAttenResBlock(subm_atten_cfgs, LayerNorm, 
                        use_relative_coords=True, use_pooled_feature=True, use_no_query_coords=True))
            self.atten_blocks.append(atten_block)

        # =========== Decoder ===========
        if self.global_avg:
            self.pool_scales = [1, 2, 3]
            self.global_convs = nn.ModuleList()
            for i in range(len(self.pool_scales)):
                self.global_convs.append(nn.Conv3d(channels[-1], channels[-1], kernel_size=1))
            self.global_norm = nn.Sequential(
                    BatchNorm3d(channels[-1]*len(self.pool_scales), track_running_stats=False),
                    nn.ReLU(True))

        if self.global_tf == True:
            subm_atten_cfgs = EasyDict({
                    'NUM_BLOCKS': 1, 'NUM_HEADS': channels[-1] // 8, 'DROPOUT': 0,
                    'CHANNELS': [channels[-1], channels[-1], channels[-1]], 'USE_POS_EMB': True,
                    'ATTENTION':
                        [{'NAME': 'StridedAttention',
                         'SIZE': 96,
                         'RANGE_SPEC': range_spec}],
                    })
            self.global_atten = SubMAttenResBlock(subm_atten_cfgs, LayerNorm, 
                        use_relative_coords=True, use_pooled_feature=True, use_no_query_coords=True)

        if self.post_deform == False:
            self.upconvs = nn.ModuleList([
                spconv.SparseSequential(
                    SubMConv3d(hidden_depth, output_depth, 3, 1, padding=1, bias=False, indice_key="up0"),
                    BatchNorm1d(output_depth),
                    nn.ReLU(True),
                    SparseBasicBlock(output_depth, output_depth))
            ])
        else:
            self.upconvs = nn.ModuleList([
                spconv.SparseSequential(
                    SpConv3d(hidden_depth, output_depth, 3, 1, padding=1, bias=False, indice_key="up0"),
                    BatchNorm1d(output_depth),
                    nn.ReLU(True),
                    SparseBasicBlock(output_depth, output_depth))
            ])
        
        if self.use_post_attn:
            post_subm_attn_cfgs = EasyDict({
                    'NUM_BLOCKS': 1, 'NUM_HEADS': output_depth // 8, 'DROPOUT': 0,
                    'CHANNELS': [output_depth, output_depth, output_depth], 'USE_POS_EMB': True,
                    'ATTENTION':
                        [{'NAME': 'StridedAttention',
                         'SIZE': 24,
                         'RANGE_SPEC': range_spec}],
                    })
            self.post_attn = SubMAttenResBlock(post_subm_attn_cfgs, LayerNorm, 
                        use_relative_coords=True, use_pooled_feature=True, use_no_query_coords=True, atten_sort=False)
        
        for i in range(1, len(channels)):
            self.upconvs.append(
                spconv.SparseSequential(
                    SparseInverseConv3d(hidden_depth, hidden_depth, 3, indice_key="cp%d"%i),
                    BatchNorm1d(hidden_depth),
                    nn.ReLU(True))
            )

        self.lateral_attns = nn.ModuleList()
        for i, channel in enumerate(channels):
            if self.global_avg and i == len(channels)-1:
                channel = channel * (1 + len(self.pool_scales))
            self.lateral_attns.append(
                spconv.SparseSequential(
                    SubMConv3d(channel, hidden_depth, 1, indice_key="lsubm%d"%i),
                    BatchNorm1d(hidden_depth),
                    nn.ReLU(True))
            )
        
        self.sp_add = AddTable()

        self.weight_initialization()

    def weight_initialization(self):
        for m in self.modules():
            if isinstance(m, nn.BatchNorm1d) or isinstance(m, nn.BatchNorm3d) or isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, input, voxel_dim, res, hash_size):

        self.voxel_dim = voxel_dim
        self.voxel_size = [res, res, res]
        self.hash_size = hash_size

        # ========== Encoder ==========
        voxel_features, voxel_coords_bxyz, batch_size = input.features, input.indices, input.batch_size 
        voxel_features = self.stem(voxel_features)
        
        spvt_tensor = SparseTensor(
            features = voxel_features,
            indices = bxyz2bzyx(voxel_coords_bxyz),
            indice_dict = {},
            spatial_shape = self.voxel_dim,
            voxel_size = self.voxel_size,
            point_cloud_range = None,
            batch_size = batch_size,
            hash_size = self.hash_size
        )

        if self.use_first_atten:
            spvt_tensor = self.first_atten(spvt_tensor)
            spvt_tensor.gather_dict = None

        spconv_tensor = formerTensor2spconvTensor(spvt_tensor, None)
        feats = [spconv_tensor]

        for i, atten_block in enumerate(self.atten_blocks):
            # 使用安全的sparse convolution
            try:
                spconv_tensor = self.sp_convs[i](spconv_tensor)
            except RuntimeError:
                # 当spatial shape太小时，跳过下采样层
                # 使用1x1卷积调整通道数，保持spatial shape不变
                in_channels = self.channels[i]
                out_channels = self.channels[i+1] if i+1 < len(self.channels) else self.channels[-1]

                # 如果还没有创建fallback层，创建一个
                if not hasattr(self, f'fallback_conv_{i}'):
                    setattr(self, f'fallback_conv_{i}', nn.Linear(in_channels, out_channels).to(spconv_tensor.features.device))

                fallback_conv = getattr(self, f'fallback_conv_{i}')
                new_features = fallback_conv(spconv_tensor.features)
                # 创建新的spconv tensor，保持spatial shape不变
                spconv_tensor = spconv_tensor.replace_feature(new_features)

            spvt_tensor = spconvTensor2formerTensor(spconv_tensor, spvt_tensor)
            for subm_atten in atten_block:
                spvt_tensor = subm_atten(spvt_tensor)
                spvt_tensor.gather_dict = None
            spconv_tensor = formerTensor2spconvTensor(spvt_tensor, spconv_tensor)

            feats.append(spconv_tensor)

        # ========== Decoder ==========
        if self.global_tf == True:
            global_spvt_tensor = self.global_atten(spvt_tensor)
            feats[-1] = feats[-1].replace_feature(global_spvt_tensor.features)

        # ========== Decoder ==========
        if self.global_avg:
            inputs = feats[-1]
            inputs_dense = inputs.dense()
            input_size = np.array(inputs.spatial_shape)

            # 多尺度池化
            pools = []
            for i, pool_scale in enumerate(self.pool_scales):
                output_size = pool_scale

                # 计算stride和kernel_size
                stride = (input_size / output_size).astype(np.int8)
                stride = np.maximum(stride, 1)
                kernel_size = input_size - (output_size - 1) * stride
                kernel_size = np.maximum(kernel_size, 1)

                # 如果kernel_size无效，跳过这个尺度
                if np.any(kernel_size <= 0):
                    print(f"警告: 跳过无效的池化尺度 {pool_scale}")
                    continue

                # 池化 -> 卷积 -> 上采样
                out = F.avg_pool3d(inputs_dense, kernel_size=tuple(kernel_size),
                                   stride=tuple(stride), ceil_mode=False)
                out = self.global_convs[i](out)
                out = F.interpolate(out, input_size.tolist(), mode='nearest')
                pools.append(out)

            # 拼接所有池化尺度的特征: [batch, num_scales*C, D, H, W]
            pools = torch.cat(pools, dim=1)

            # 应用BatchNorm3d处理5D张量（关键修复）
            pools_norm = self.global_norm(pools)

            # 将归一化的dense特征转换回稀疏张量
            # valid标记非零体素位置
            valid = ~((inputs_dense == 0).all(1).unsqueeze(1))  # [batch, 1, D, H, W]

            # 从原始dense中提取有效体素的特征
            valid_expanded = valid.expand_as(inputs_dense)
            original_features = inputs_dense[valid_expanded].view(-1, inputs_dense.shape[1])  # [N_valid, C]

            # 从归一化的dense中提取有效体素的特征
            valid_expanded_pools = valid.expand_as(pools_norm)
            pooled_features = pools_norm[valid_expanded_pools].view(-1, pools_norm.shape[1])  # [N_valid, num_scales*C]

            # 拼接原始特征和池化特征: [N_valid, C*(1+num_scales)]
            concatenated_features = torch.cat([original_features, pooled_features], dim=1)

            # 更新稀疏张量的特征
            outputs = inputs.replace_feature(concatenated_features)
            feats[-1] = outputs
        
        x = None
        for i in range(len(feats)-1, 0, -1):
            x = self.sp_add([x, self.lateral_attns[i](feats[i])]) if x is not None else self.lateral_attns[i](feats[i])
            x = self.upconvs[i](x)

        x = self.sp_add([x, self.lateral_attns[0](feats[0])])
        x = self.upconvs[0](x)
        x = spconvTensor2formerTensor(x, spvt_tensor)
        if self.use_post_attn:
            x = self.post_attn(x)

        out = formerTensor2spconvTensor(x)

        return out
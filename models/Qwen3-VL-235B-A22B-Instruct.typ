#import "../template/template.typ": *

#show: docstyle

= Qwen/Qwen3-VL-235B-A22B-Instruct

#link("https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Instruct")[huggingface: Qwen/Qwen3-VL-235B-A22B-Instruct]

== 语言部分

=== token 相关

"bos_token_id": 151643,
序列开始的标志

"eos_token_id": 151645,
序列结束的标志

"vision_start_token_id": 151652,
视觉信息开始的token，模态类型是文字

"vision_end_token_id": 151653,
视觉信息结束的标志token，模态类型也是文字

"vision_token_id": 151654,
对应的token是`<|vision_pad|>`，在forward里没被用上

"image_token_id": 151655,
image的占位符，后续会被真实的图片token替换掉

"video_token_id": 151656,
video的占位符，后续会被真实的video token替换掉 

"vocab_size": 151936
词表大小，Qwen2.5 是 152064，正好少了 128 个

=== model_type:"qwen3_vl_moe"

有一个model_type版本是qwen3_vl，一些不带A（A是激活的意思，后面的数字是推理时激活的参数量）的小模型就是`qwen3_vl`

文字部分还有额外的参数是"model_type": "qwen3_vl_moe_text"，嵌套在"text_config"里面


=== hidden_size: 4096

Qwen2.5只有72B但是隐藏层是8192，这里参数量增大后hidden size更小了一些

=== MoE相关

"intermediate_size": 12288 实际没用上， 每一层都是MoE


"hidden_act": "silu"

经典silu激活函数


"decoder_sparse_step": 1,
每隔多少层是moe，这里表示每一层都是


"moe_intermediate_size": 1536
每个专家的中间维度

"norm_topk_prob": true,
对top k最高的软概率进行一次归一化

"num_experts": 128
一共128个专家

"num_experts_per_tok": 8,
每个token使用8个专家

=== attention相关

"attention_bias": false
qkv_proj 不带bias

"head_dim": 128
每一个头注意力的维度

"num_attention_heads": 64,
`num_attention_heads x head_dim = 8192`，和4096不匹配，这是可以的 

"num_key_value_heads": 4,

key和value的头数，会重复来和query的对齐
=== "initializer_range": 0.02,

权重初始化标准差范围，也就是每一个参数在训练时初始化是从$N(0, 0.02)$里采样得到的

=== "max_position_embeddings": 262144,

训练时的最长上下文

=== 层数相关

"num_hidden_layers": 94

一共94层

=== "rms_norm_eps": 1e-06

防止rms除0加的极小值

=== rope相关

"rope_scaling": {
  "mrope_interleaved": true,
  "mrope_section": [
    24,
    20,
    20
  ],
  "rope_type": "default"
}


加起来正好是64，128的一半

这个 mrope_interleaved，其实没有用到， 是一个死编码，但是真正的代码用硬编码实现了interleave，也就是这64维不是连续的24,20,20，而是交错的分布`[0,1,2,0,1,2...,0,0,0,0]`，先temporal，再height再width，余下的填充temporal的角度



"rope_theta": 5000000

rope的基数


=== "tie_word_embeddings": false

lm_head 和 token embedding不是一个


== 视觉部分

看完回来看的：

=== "depth": 27

27层视觉头


=== FFN相关 

"hidden_act": "gelu_pytorch_tanh"

激活函数又换回gelu了

"intermediate_size": 4304

FFN的中间层维度


=== 隐藏层维度


"hidden_size": 1152,

在vision encoder里面做注意力时的向量维度

"out_hidden_size": 4096,    

最后输出的维度，也就是语言层的token维度

=== attention相关

"num_heads": 16

没有显式声明head dim， head dim就是`hidden_size // 16 = 72`

=== patch相关

"patch_size": 16

把图像切成16x16的小块

"spatial_merge_size": 2,

输出的时候会把`2x2`的小块（也就是`4 x 1152 = 4608`）映射到语言层的维度


"temporal_patch_size": 2

如果是视频，就把两帧的块放到一起做vision encoder token的映射，如果是图像，就复制一份一样的

"in_channels": 3,

输入维度是RGB

=== "initializer_range": 0.02,

如果是从0训练，这个表示每个参数采样从N(0, 0.02)里采样


=== "num_position_embeddings": 2304,

siglip的位置编码，`48x48`，会根据图片分辨率线性缩放

=== DeepStack

"vision_config": {
    "deepstack_visual_indexes": [
      8,
      16,
      24
    ],

= 组件

== 视觉部分

视觉部分几乎重新设计了一遍，是siglip风格的小塔，大小比Qwen2.5还要小

=== 激活函数

换回gelu，这里用的是`gelu_pytorch_tanh`

$
  "GELU"(x) = 0.5x(1 + tanh (sqrt(2/pi) (x + 0.044715x^3)))
$

图像如下:

#image("../assets/gelu_curve.png")

MLP部分代码如下:
```py
class Qwen3VLVisionMLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.linear_fc1 = nn.Linear(self.hidden_size, self.intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(self.intermediate_size, self.hidden_size, bias=True)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.linear_fc2(self.act_fn(self.linear_fc1(hidden_state)))
```

=== 注意力

所有层都是全注意力，没有窗口化了

=== Norm

换回LayerNorm，需要两个可学习参数

$
  
  mu &= (1/d) sum_(i) x_i \
  sigma^2 &= (1 / d) sum_(i) (x_i - mu)^2 \
  y & = gamma dot.op (x - mu) / sqrt(sigma^2 + epsilon) + beta
$

=== RoPE加自适应分辨率编码

抄siglip抄出来的血统问题，SigLip里面没有RoPE，只有一个可学习的位置编码`nn.Embedding(config.num_position_embeddings, config.hidden_size)` 

这里面的参数是`num_position_embeddings = 2304`，`hidden_size = 1152`

之后还会计算`self.num_grid_per_side = int(config.num_position_embeddings**0.5)` 也就是$sqrt(2304) = 48$

因为图片不会刚好是`48x48`的小块分布，会进行插值，插值后和块数对应上，直接加到块上（原版siglip也是这么做的），之后会单独算出2D RoPE，只在计算attention的时候加到q和k上

两个位置编码作用的方法如下：

```py
pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
# 直接加在hidden_states上，在层间传递
hidden_states = hidden_states + pos_embeds.to(hidden_states.dtype)
# 单独计算出来作为参数
position_embeddings = self.rotary_pos_emb(hidden_states, position_ids)
# Qwen3VLVisionAttention里：
cos, sin = position_embeddings
query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)
```

然后看一下插值部分怎么处理的：

参数是：`side=48`（48×48 表）、`align_corners=True`、`mode="bilinear"`

假如有一个高100patch的图片

第一步：单轴的插值（1D）
```py
src = index * (side - 1) / (size - 1)     # 目标第 index 行 → 源表中的浮点坐标
floor = floor(src)
taps   = [floor, floor + 1]               # 双线性：每轴取相邻 2 个 tap
weights = [1 - frac, frac]                # frac = src - floor
```

`align_corners=True` 的含义：目标网格首尾正好压到表的首尾——第 0 行取表的第 0 行（权重 1），最后一行取表的第 47 行（权重 1）。

实尺度例子（side=48，图片高 h=100 个 patch）：

#table(
    columns: 4,
    table.header([目标行 i], [src = i 47 / 99], [taps], [weights]),
    [0],[0], [[0,1]],[[1.0, 0]],
    [50],[23.737], [[23,24]],[[0.263, 0.737]],
    [99],[47], [[47,48] $arrow.r$ clamp 成[47, 47]],[[1.0, 0]]
)

中间行离谁近权重就大（50 离 24 更近，所以 0.737）。权重恒和为 1，本质是加权平均。

手算一个完整例子

表：4×4（16 个条目，每个条目是一个 embedding 向量），图片 patch 网格 2×3（即把 4×4 的表缩放到 2 行 3 列）：

```
表的行号:  src = i·3/(2-1) = [0, 3]      → 行 taps: 纯 [0] 和纯 [3]，权重 1
表的列号:  src = j·3/(3-1) = [0, 1.5, 3] → 列 taps: [0]纯, [1,2]各0.5, [3]纯
```

对目标 patch (行0, 列1)（上排中间）：

```
行 taps = [0, 1]，行权重 = [1, 0]     ← 在第一行，纯取表第0行
列 taps = [1, 2]，列权重 = [0.5, 0.5]
```

4 个 tap 的外积（`indices = 行*4 + 列`）：

#table(
    columns: 3,
    table.header([(行tap，列 tap)],[表索引],[权重 = 行权 x 列权]),
    [(0,1)],[1],[1 x 0.5 = 0.5],
    [(0,2)],[2],[1 x 0.5 = 0.5],
    [(1,1)],[5],[0 x 0.5 = 0],
    [(1,2)],[6],[0 x 0.5 = 0],
)

所以这个 patch 的位置嵌入 = 0.5·表[1] + 0.5·表[2]。

再算下排中间 (行1, 列1)：行 taps clamp 后是 [3, 3]、权重 [1, 0]，列同上 → 0.5·表[13] + 0.5·表[14]（13 = 3×4+1，表最底行）。

肉眼验证：上排中间的 patch，取的确实是表里“上边那一行的 1、2 列”的平均——空间对应关系完全正确。

回到 Qwen3-VL 的消费端

```py
pos_embeds = (self.pos_embed(interp_indices) * interp_weights[:, :, None]).sum(1)
#              查出 (N, 4, 1152)              × (N, 4, 1) 广播           → (N, 1152)
```
=== PatchMerger 

代码如下：

```py
class Qwen3VLVisionPatchMerger(nn.Module):
    def __init__(self, config: Qwen3VLVisionConfig, use_postshuffle_norm=False) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size * (config.spatial_merge_size**2)
        self.use_postshuffle_norm = use_postshuffle_norm
        self.norm = nn.LayerNorm(self.hidden_size if use_postshuffle_norm else config.hidden_size, eps=1e-6)
        self.linear_fc1 = nn.Linear(self.hidden_size, self.hidden_size)
        self.act_fn = nn.GELU()
        self.linear_fc2 = nn.Linear(self.hidden_size, config.out_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x.view(-1, self.hidden_size) if self.use_postshuffle_norm else x).view(-1, self.hidden_size)
        x = self.linear_fc2(self.act_fn(self.linear_fc1(x)))
        return x
```

上一个版本的PatchMerger长这样：

```py
class PatchMerger(nn.Module):
    def __init__(self, dim: int, context_dim: int, spatial_merge_size: int = 2) -> None:
        super().__init__()
        self.hidden_size = context_dim * (spatial_merge_size**2)
        self.ln_q = LayerNorm(context_dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(self.hidden_size, self.hidden_size),
            nn.GELU(),
            nn.Linear(self.hidden_size, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mlp(self.ln_q(x).view(-1, self.hidden_size))
        return x
```

比较一下就是多了一个 `use_postshuffle_norm` 开关，决定 LayerNorm 作用的对象：True 是在拼接后的 4608 维上 norm，False 是先逐 patch 在 1152 维上 norm 再 view 拼接。拼 2×2 相邻 patch（spatial_merge_size=2）成 hidden_size*4 这一步两个版本都有，后面都是 fc1 → GELU → fc2 投到 LLM 的 out_hidden_size

旧版的 `ln_q = LayerNorm(context_dim)` 写在 `view` 拼接之前，作用在每个 patch 上，等价于新版 `use_postshuffle_norm=False`；Qwen3-VL 里主干 `self.merger` 传的就是 False，deepstack 的三个 merger 传的才是 True

=== DeepStack 

第一部分是组件上会多出一些：

只有一个超参

```py
deepstack_visual_indexes: list[int] | tuple[int, ...] = (8, 16, 24)
```

从ViT的第8，16，24各取特征，要为这些层新建一个PatchMerger
```py
self.deepstack_visual_indexes = config.deepstack_visual_indexes
self.deepstack_merger_list = nn.ModuleList([
    Qwen3VLVisionPatchMerger(config=config, use_postshuffle_norm=True)
    for _ in range(len(config.deepstack_visual_indexes))
])
```

这里`use_postshuffle_norm`是True，表示从4xhidden_size开始做norm

第二步是逐层推理的时候会存一下需要deepstack的特征（经过了一次patchmerger）

```py
deepstack_feature_lists = []
for layer_num, blk in enumerate(self.blocks):
    hidden_states = blk(...)
    if layer_num in self.deepstack_visual_indexes:
        deepstack_feature = self.deepstack_merger_list[
            self.deepstack_visual_indexes.index(layer_num)
        ](hidden_states)
        deepstack_feature_lists.append(deepstack_feature)

merged_hidden_states = self.merger(hidden_states)
return BaseModelOutputWithDeepstackFeatures(
    last_hidden_state=hidden_states,
    pooler_output=merged_hidden_states,          # 主输出：拼 2×2 后的最终视觉 token
    deepstack_features=deepstack_feature_lists,  # 3 份中间层特征，每个 (visual_seqlen, llm_hidden)
)
```

之后会单独打包，视觉特征还是像原来一样填进去占位符，deepstack单独打包，类型是一个长度为3的list，每个元素的形状是 (visual_token总数, llm_hidden)

```py
# aggregate visual_pos_masks and deepstack_visual_embeds
image_mask = image_mask[..., 0]
video_mask = video_mask[..., 0]
visual_pos_masks = image_mask | video_mask
deepstack_visual_embeds = []
image_mask_joint = image_mask[visual_pos_masks]
video_mask_joint = video_mask[visual_pos_masks]
for img_embed, vid_embed in zip(deepstack_image_embeds, deepstack_video_embeds):
    embed_joint = img_embed.new_zeros(visual_pos_masks.sum(), img_embed.shape[-1]).to(img_embed.device)
    embed_joint[image_mask_joint, :] = img_embed
    embed_joint[video_mask_joint, :] = vid_embed
    deepstack_visual_embeds.append(embed_joint)
```

最后LLM的使用方法是这打包出来的3个特征，给LLM的第0层（吃视觉的第8层），第1层（吃视觉的第16层）， 第2层（吃视觉的第24层）
各吃一份

```py
for layer_idx, decoder_layer in enumerate(self.layers):
    hidden_states = decoder_layer(...)
    # add visual features to the hidden states of first several layers
    if deepstack_visual_embeds is not None and layer_idx in range(len(deepstack_visual_embeds)):
        hidden_states = self._deepstack_process(
            hidden_states, visual_pos_masks, deepstack_visual_embeds[layer_idx]
        )
```
这个处理本身是一个简单的直和，看一下这个函数`deepstack_process`

```py
def _deepstack_process(
    self, hidden_states: torch.Tensor, visual_pos_masks: torch.Tensor, visual_embeds: torch.Tensor
):
    visual_pos_masks = visual_pos_masks.to(hidden_states.device)
    visual_embeds = visual_embeds.to(hidden_states.device, hidden_states.dtype)
    hidden_states = hidden_states.clone()
    local_this = hidden_states[visual_pos_masks, :] + visual_embeds
    hidden_states[visual_pos_masks, :] = local_this
    return hidden_states
```

== 语言部分

大部分和之前的Qwen3一样，可以复习一下

=== 注意力方面

QKV的proj在Qwen2.5都有bias，但是在Qwen3都被删掉了（有点像改了个bug）

会做一个qknorm（在q_proj和k_proj映射之后）

=== MoE 

稀疏 MoE：128 个专家、每 token top-8，moe_intermediate_size=1536，router 先对全部 128 个 logits 做 softmax，取 top-8 后再归一化；输出 router_logits 并计算负载均衡 aux loss 加入训练损失（output_router_logits 训练时开）

=== mrope

interleave版本 

只是改了`recomposition_frequencies`这个函数 

这是Qwen3VL的,用了一个indexing的写入，让64个频率按照先T再H再W的交错排列

```py
def recomposition_frequencies(self, freq):
    """
    Recompose the frequencies into the final spatial layout used per each grid.
    """
    freqs_thw = freq[0]  # just overwrite the first dimension T
    for dim, offset in enumerate((1, 2), start=1):  # H, W
        length = self.mrope_section[dim] * 3
        idx = slice(offset, length, 3)
        freqs_thw[..., idx] = freq[dim, ..., idx]
    return torch.cat((freqs_thw, freqs_thw), dim=-1)
```

这是Qwen2.5VL的， 先排T24个，再排H20个，再排W20个
```py
def recomposition_frequencies(self, freq):
    """
    Recompose the frequencies into the final spatial layout used per each grid.
    """
    freq = torch.cat([m[i % 3] for i, m in enumerate(freq.split(self.mrope_section, dim=-1))], dim=-1)
    return torch.cat((freq, freq), dim=-1)
```

= 拼接

视觉部分是：

PatchEmbed->

27个block，每个是

LayerNorm->Attention(普通MHA) -> LayerNorm -> 普通MLP（激活函数gelu_pytorch_tanh， 隐藏层1152，中间层4304，没有什么整数倍数关系）

最后主干会过一个PatchMerger(先layernorm，再MLP+GELU+MLP到语言层维度，主干的layernorm 逐patch归一化)

分路（deepstack）第8，16，24的特征，也会经过PatchMerger（norm方式为按block进行归一化）的映射，分别并到第1，2，3的语言塔的视觉特征中，融合方式为直接加和

语言部分是：

经过94层的DecoderLayer，每一层是

RMSNorm-> Attention(交错mrope + qk norm + 相对于Qwen2.5删掉了bias) ->残差流加和一下 -> RMSNorm -> Qwen3MoeSparseMoeBlock （Router + Experts)

输出最后是一个交叉熵



= 计算题

设 $d$ = hidden_size = 4096，$d_v$ = 视觉塔 hidden_size = 1152。文字部分的 config 和 Qwen3-235B（纯文本版）一字不差，所以语言塔就是那边的账，快速复核一遍；真正的新账在视觉塔

== 语言塔总参数量

*Attention*（无 bias，带 qk norm）：$q$ 出来 $128 times 64 = 8192 = 2d$，是 hidden_size 的两倍宽，q、o 各一份满的 $2 d^2$；k、v 因为 GQA（4 个 kv head）只有 $128 times 4 = 512$ 列，各 $d^2 / 8$；再补 q_norm + k_norm 各管一个 head_dim，$2 times 128 = 256$

$2 d^2 ("q + o") + 2 times d^2 / 8 ("k + v") = 4.25 d^2 + 256 = 71,303,424$

*Router*：一块 $[128, d]$，$128 d = 524,288$

*128 个 expert*：每个标准 SwiGLU，中间维度 $1536 = 3/8 d$，$3 times 3/8 d times d = 9/8 d^2 = 18,874,368$，是个小不点；128 个共 $144 d^2 = 2,415,919,104$。checkpoint 里存成两个大张量：`gate_up_proj [128, 4096, 3072]`（gate、up 融合在一起）和 `down_proj [128, 1536, 4096]`

*两个 Norm*：$2d = 8192$

"decoder_sparse_step": 1，94 层全是 MoE，没有 dense 层。每层合计 $71,303,424 + 524,288 + 2,415,919,104 + 8192 = 2,487,755,008$，写成 d 的形式是 $148.25 d^2 + 130d + 256$，expert 一项占单层的 $144 / 148.25 approx 97%$

94 层合计 $2,487,755,008 times 94 = 233,848,970,752$

零碎：一个 token_embedding 一个 lm_head（tie=false 所以是两份）$4096 times 151,936 times 2 = 1,244,659,712$，最后一层 norm $4096$

语言塔总计 $235,093,634,560$，和纯文本版分毫不差

== 语言塔激活参数量

每个 token 每层只走 8 个 expert：$8 times 9/8 d^2 = 9 d^2$，加上谁都要过的 attention、router、norm：

$13.25 d^2 + 130d + 256 = 222,830,848$，只占单层的 $13.25 / 148.25 approx 8.9%$

$222,830,848 times 94 + 1,244,659,712 + 4096 = 22,190,763,520 approx 22.2"B"$——这就是 "A22B" 的账本。旧巧合还在：每层被激活的 8 个 expert 共 $150,994,944 = 2.25 times 8192^2$，恰好是 Qwen2.5-72B 一整层 attention 的参数量

== 视觉塔

SigLIP 风格，处处带 bias。

*27 个 block*：attention 是 qkv 合一（出 $3 d_v$）+ proj（出 $d_v$）：

$3 d_v (d_v + 1) + d_v (d_v + 1) = 4 d_v^2 + 4 d_v = 5,313,024$

MLP 中间层 4304（和 $d_v$ 没有整数倍关系）：$2 d_v times 4304 + 4304 + d_v = 9,921,872$；两个 LayerNorm：$4 d_v = 4608$

每个 block $= 15,239,504 approx 11.47 d_v^2$，27 个 block 合计 $411,466,608$

*PatchEmbed*：Conv3d 权重 $1152 times 3 times 2 times 16 times 16 = 1,769,472$——这次带 bias 了（Qwen2.5-VL 的 Conv3d 没有），多 $1152$ 个；可学习位置编码 $2304 times 1152 = 2,654,208$

*PatchMerger*：fc1、fc2 谁都一样——fc1 $4608^2 + 4608 = 21,238,272$，fc2 $4608 times 4096 + 4096 = 18,878,464$，区别只在 LayerNorm 的宽度：主干的 norm 在 $1152$ 上（$2304$ 个），deepstack 三个的 norm 在 $4608$ 上（每个 $9216$ 个）

主干 merger $21,238,272 + 18,878,464 + 2304 = 40,119,040$；deepstack merger $(21,238,272 + 18,878,464 + 9216) times 3 = 120,377,856$

视觉塔合计 $411,466,608 + 1,769,472 + 1152 + 2,654,208 + 40,119,040 + 120,377,856 = 576,388,336 approx 0.58"B"$——不到一层语言塔（2.49B）的四分之一

== 对官方

$235,093,634,560 + 576,388,336 = 235,670,022,896$，官方 safetensors 的 BF16 参数总数正是这个数，一分不差；$times 2$ 是 $471,340,045,792$ 字节 $approx 439$ GiB，分装 96 个分片

最后算一下多模态的账：视觉塔推理时是全激活的，一个图文请求实际走 $22,190,763,520 + 576,388,336 approx 22.77"B"$，比 "A22B" 多出来的 0.58B 就是整个视觉塔；但 128 个 expert 谁都可能被路由到，装显存还是得装下全部 235.67B

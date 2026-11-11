#import "../template/template.typ": *

#show: docstyle 
= Qwen/Qwen2-VL-72B-Instruct

#link("https://huggingface.co/Qwen/Qwen2-VL-72B-Instruct")[huggingface: Qwen/Qwen2-VL-72B-Instruct]

Qwen3_5是多模态的，在Qwen3_5之前先补齐它的一些多模态继承链

这个就是所有多模态部分继承链的开始，来看一下配置

VLM的经典架构就是视觉头+一个线性projector（一般就是视觉维度->语言维度的映射）+语言塔，分开来看参数

= 参数

== 语言部分


=== token相关

"bos_token_id": 151643,

"eos_token_id": 151645,

Qwen系列的bos和eos都是一样的


"vision_start_token_id": 151652,

"vision_end_token_id": 151653,

用来标记vision部分的开始和结束

"vision_token_id": 151654,

没有用到这个token

"image_token_id": 151655,

image token的占位符，会被替换掉

"video_token_id": 151656,

video token的占位符，会被替换掉

"vocab_size": 152064

词表大小


=== model_type: "qwen2_vl"

这个特地提一下，因为Qwen2_5的model_type其实写着"qwen2"，但是Qwen2.5 VL的model_type是"qwen2_5_vl"，说明2->2.5的语言部分架构没变，变的是视觉部分



=== "hidden_size": 8192

layer中间传递的隐藏层维度，也是人们常说的token维度，一个token就可以理解成一个$RR^("hidden_size")$的向量

=== FFN 相关

"hidden_act": "silu"

经典silu激活函数

"intermediate_size": 29568

经典Qwen2系列的intermediate_size和hidden_size没啥关系

=== "initializer_range": 0.02,

权重初始化标准差范围，也就是每一个参数在训练时初始化是从$N(0, 0.02)$里采样得到的



=== RoPE相关

"max_position_embeddings": 32768,

训练时支持的最大上下文，也决定了模型见过怎样的RoPE组合（就像一个钟表上的指针的组合）

"rope_theta": 1000000.0,

$theta = "base"^-(2i)/d$，这是那个base


"rope_scaling": {
  "type": "mrope",
  "mrope_section": [
    16,
    24,
    24
  ]
},

这里表示把64个频率（head_dim是128，两两配对，所以是64个频率）分配给temporal维度16个，height维度24个，width维度24个。

对于文本token来说没有区分，主要作用在视觉token上
=== Norm相关

"rms_norm_eps": 1e-06 

防止除0加的最小值

=== "tie_word_embeddings": false,

lm_head和token_embedding不是同一块权重（虽然形状一样）

=== attention相关

"num_attention_heads": 64,

"num_key_value_heads": 8,

head_dim没填，那就是`hidden_size // num_attention_heads`，是Qwen经典128

这里还是GQA，k和v需要把每个kv头重复8次来和q匹配，如果`num_key_value_heads=1`，这种也可以算是GQA，但是也被叫做MQA

=== 层数相关

"num_hidden_layers": 80

72B，80层模型

还有若干个和sliding windows attention有关的死参数，不放上来了，因为"use_sliding_window": false这些参数都是死的

== 视觉部分

视觉的构成也是pre-norm，所以语言部分有的参数，这里会有一套很类似的

=== 层数

"depth": 32

32层的视觉塔

=== "hidden_size": 1280

视觉token自己的维度，和语言塔的hidden_size重名了但不是一回事。旁边还有个"out_hidden_size": 8192，那个才是语言塔的，告诉PatchMerger最后要把视觉token映射到8192

这个名字在代码里被改成了embed_dim（Qwen2VLVisionConfig的属性，后面PatchEmbed、VisionAttention里都是`config.embed_dim`），看代码的时候别找错

=== FFN相关

vision_config里没写"hidden_act"，代码里默认是"quick_gelu"（不是语言塔的silu，组件部分有图）



"mlp_ratio": 4

中间层是hidden_size的四倍

=== patch 相关

"patch_size": 14,

每张图片切成的小块

"temporal_patch_size": 2

为视频考虑的，如果全是静态图片，就会把图片复制一遍，变成2帧的迷你视频

"in_chans": 3

图片的维度，RGB

=== VisionAttention

"num_heads": 16 

这里没有显式的指定head dim，也就是把vision encoder里的隐藏维度拆成16份，一个head的head_dim是80


=== spatial merge相关

"spatial_merge_size": 2,

把2x2的相邻patch合并成一个token喂给语言塔，所以语言塔收到的视觉token数是patch数的1/4，这件事由后面的PatchMerger完成

"spatial_patch_size": 14,

和"patch_size"重复的一个字段，历史遗留，实际用的是"patch_size"

= 组件

== 视觉部分

整体的定义在`class Qwen2VisionTransformerPretrainedModel(Qwen2VLPreTrainedModel)`

=== PatchEmbed

在Qwen里面的图片输入是有时间维度的，在我们的配置里`patch_size = 14`

`temporal_patch_size = 2`

`embed_dim=1280`，虽然默认是1152，但是实际上Qwen2VL填的是1280

`nn.conv3D`的可学习权重的形状是`[C_out, C_in, kD, kH, kW]`，代入到我们这里也就是`[1280, 3, 2, 14, 14]`，这里没有bias

设置了stride=kernel_size，也就是说，采样的区域没有重叠，是ViT开始经典的把切成小块的图像转换为token的手法，这里额外多了个视频维度，相当于相邻两帧中的小块进行token化（有一定的时间相关性）

hidden_state的形状是`[total_patch, in_channels x temporal_patch_size x patch_size x patch_size]` 这是预处理的patchify决定的

一般都是从uint8（[0,255]）或者float（[0,1]）归一化成([-1,1])

最后输出的维度是`[total_patch, embed_dim]`，也就是`[total_patch, 1280]`，每个patch类似一个token（虽然这里的一个patch其实是两张图片的各一个小块拼起来的迷你视频）
```py
class PatchEmbed(nn.Module):
    def __init__(
        self,
        patch_size: int | list[int] | tuple[int, int] = 14,
        temporal_patch_size: int | list[int] | tuple[int, int] = 2,
        in_channels: int = 3,
        embed_dim: int = 1152,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.in_channels = in_channels
        self.embed_dim = embed_dim

        kernel_size = [temporal_patch_size, patch_size, patch_size]
        self.proj = nn.Conv3d(in_channels, embed_dim, kernel_size=kernel_size, stride=kernel_size, bias=False)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        target_dtype = self.proj.weight.dtype
        hidden_states = hidden_states.view(
            -1, self.in_channels, self.temporal_patch_size, self.patch_size, self.patch_size
        )
        hidden_states = self.proj(hidden_states.to(dtype=target_dtype)).view(-1, self.embed_dim)
        return hidden_states
```
=== VisionRotaryEmbedding


首先还是计算inv_freqs，但是这个inv_freqs是vision里面的，和language不一样，inv_freqs的个数也和vision encoder的head_dim有关

根据"hidden_size"的1280（代码里叫embed_dim）和"num_heads": 16 可以计算得到 head_dim = 80

计算inv_freqs的函数如下


这里`spatial_dim = dim // 2 = 40`，计算的inv_freqs的个数只有`spatial_dim // 2 = 20`个，和language里面通用的`head_dim // 2`是不一样的，这里是`head_dim // 4`

这里axial的意思是按轴平分40个平面（两两配对）

```
平面 0..19 -> 角度只由 h 决定
平面 20..39 -> 角度只由 w 决定
```

```py
@staticmethod
@deprecate_kwarg("device", version="5.18")
def compute_axial_rope_parameters(
    config: Qwen2VLVisionConfig, device=None, **kwargs
) -> tuple[torch.Tensor, float]:
    """
    Computes the inverse frequencies according to the axial RoPE implementation
    Args:
        config ([`~transformers.PreTrainedConfig`]):
            The model configuration.
    Returns:
        Tuple of (`torch.Tensor`, `float`), containing the inverse frequencies for the RoPE embeddings and the
        post-processing scaling factor applied to the computed cos/sin (unused in this type of RoPE).
    """
    base = config.rope_parameters["rope_theta"]
    dim = getattr(config, "head_dim", None) or config.embed_dim // config.num_attention_heads
    spatial_dim = dim // 2

    attention_factor = 1.0  # Unused in this type of RoPE
    inv_freq = 1.0 / (base ** (torch.arange(0, spatial_dim, 2, dtype=torch.float) / spatial_dim))
    return inv_freq.to(device), attention_factor
```

然后看这些频率如何被使用

上游生成ids的函数是`def get_vision_position_ids`

注意几个参数，假如我们输入一个10帧的视频，每一帧是448x448的分辨率，那么`grid_thw`的大小就是`[1, 3]`，数值是`[5, 32, 32]`

然后还有一个参数是`spatial_merge_size`，对Qwen2VL来说它是2，之后的Merger也会用到，这个的意思是把一个`2x2`的patch拼成一个token喂给LLM

输出的position_ids的形状是(5120, 2) （也就是$5 times 32 times 32$， vision encoder处理的总token数），position_ids[:, 0]是这个patch的h坐标，position_ids[:, 1]是这个patch的w坐标，因为设置`include_temporal=False`。如果是true的话，`position_ids`的形状会变成`(5120, 3)`，多了一维是每个patch的时间，排在最前面

然后这5120个2维坐标的构成如下：

```
position_ids (5120, 2)
├─ 行    0–1023 : 第 0 个 temporal tube 的 (h, w) 坐标
├─ 行 1024–2047 : 第 1 个 tube —— 与上面完全相同
├─ 行 2048–3071 : 第 2 个 tube —— 完全相同
├─ 行 3072–4095 : 第 3 个 tube —— 完全相同
└─ 行 4096–5119 : 第 4 个 tube —— 完全相同
```
每一段内部（1024 行）长这样，按 2×2 merge 块的 block-major 顺序：

```
row 0..7 的 [h, w]：
[0,0] [0,1] [1,0] [1,1]   ← merge 块 (0,0)
[0,2] [0,3] [1,2] [1,3]   ← merge 块 (0,1)
[0,4] [0,5] [1,4] [1,5]   ← merge 块 (0,2)
...先扫完 h∈{0,1} 这一横带，再进入 h∈{2,3}
```


这一步需要前面保证，在PatchEmbed之前，所有的patch就已经是block major的顺序了，这里只是要把标号也生成一下而已
```py
def get_vision_position_ids(
    grid_thw: torch.Tensor,
    spatial_merge_size: int | torch.Tensor,
    include_temporal: bool = False,
    kwargs: dict | None = None,
) -> torch.Tensor:
    """Get position IDs for vision rotary embeddings, or pop from `kwargs` if precomputed.

    Args:
        grid_thw: `(num_images_or_videos, 3)`
        spatial_merge_size: merge block size — either a single `int` (same for all images)
            or a `(num_images_or_videos,)` tensor (per-image).
        kwargs: optional caller kwargs — if it contains `"position_ids"` it is popped and returned.
        include_temporal: when ``True``, prepend a temporal-index column and return
            `(total_tokens, 3)` — for encoders whose rotary embedding rotates T/H/W axes
            (minimax_m3_vl). When ``False`` (default), return `(total_tokens, 2)` for the
            2-axis (h, w) case (qwen2_5_vl / qwen3_vl / glm4v / paddleocr_vl); the h/w
            indices are still repeated ``t`` times for video inputs.

    Returns:
        `position_ids`: `(total_tokens, 3)` long if ``include_temporal`` else `(total_tokens, 2)`,
        with the spatial indices laid out block-major over ``m×m`` spatial-merge blocks.
    """
    if kwargs is not None and (position_ids := kwargs.pop("position_ids", None)) is not None:
        return position_ids

    device = grid_thw.device
    if isinstance(spatial_merge_size, int):
        spatial_merge_size = torch.tensor([spatial_merge_size], device=device).expand(len(grid_thw))

    position_ids = []
    for (t, h, w), merge_size in zip(grid_thw.tolist(), spatial_merge_size.tolist()):
        hpos_ids, wpos_ids = torch.meshgrid(
            torch.arange(h, device=device),
            torch.arange(w, device=device),
            indexing="ij",
        )
        block_shape = (h // merge_size, merge_size, w // merge_size, merge_size)
        hpos_ids = hpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        wpos_ids = wpos_ids.reshape(block_shape).transpose(1, 2).flatten()
        if include_temporal:
            tpos_ids = torch.arange(t, device=device).repeat_interleave(h * w)
            position_ids.append(torch.stack([tpos_ids, hpos_ids.repeat(t), wpos_ids.repeat(t)], dim=-1))
        else:
            position_ids.append(torch.stack([hpos_ids, wpos_ids], dim=-1).repeat(t, 1))

    return torch.cat(position_ids, dim=0)
```

再看如何使用

position_ids从上个例子的形状`[5120, 2]`扩展了一维到`[5120, 2, 1]`

此时的inv_freqs形状为`(20,)`，会得到一个`[5120, 2, 20]`的矩阵

cos是`freqs.cos()`，取`[freqs.cos()[:, 0], freqs.cos()[:, 1], freqs.cos()[:, 0], freqs.cos()[:, 1]]`，拼成的`[5120, 80]`的序列，刚好乘在一个token的特征维度上，对于sin来说同理

这个之后RoPE的示数在不同维度上的距离还和二维的空间距离有关了，如果有左右相邻的块，RoPE在20..39的维度的乘积可以最终作用到attention 的score上让模型感知到

```py
@torch.no_grad()
def forward(self, x, position_ids):
    # position_ids: (2, N) — row 0 = h coords, row 1 = w coords
    position_ids_expanded = position_ids[..., None].float()
    device_type = x.device.type if isinstance(x.device.type, str) else "cpu"
    with maybe_autocast(device_type=device_type, enabled=False):
        freqs = position_ids_expanded * self.inv_freq.float()
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

    cos = self.recomposition_frequencies(cos)
    sin = self.recomposition_frequencies(sin)
    return cos, sin

def recomposition_frequencies(self, freq):
    """
    Recompose the frequencies into the final spatial layout used per each grid.
    """
    freq_h, freq_w = freq[:, 0], freq[:, 1]
    freq_hw = torch.cat([freq_h, freq_w], dim=-1)
    return torch.cat([freq_hw, freq_hw], dim=-1)
```

=== LayerNorm

这个LayerNorm是torch 里面的，不是RMSNorm，所以既有可学习的缩放参数$gamma$，还有可学习的平移系数$beta$

ViT系列的，都保留了这个Norm，没什么特别的道理，可能只是代码能跑就不要动

写一下LayerNorm的公式

$
  
  mu &= (1/d) sum_(i) x_i \
  sigma^2 &= (1 / d) sum_(i) (x_i - mu)^2 \
  y & = gamma dot.op (x - mu) / sqrt(sigma^2 + epsilon) + beta
$

=== VisionAttention


可以发现，Vision Attention的代码比较清晰，就是很普通的MHA

num_heads=16，然后qkv都切分出那么多头，head_dim 是 `1280 // 16 = 80`

这里的qkv_proj有bias，proj没显式传bias参数，`nn.Linear`默认也是带bias的

同时注意对于图片来说注意力不是因果的， 是全注意力，也就是两两之间token都会彼此关注到

```py
class VisionAttention(nn.Module):
    def __init__(self, config: Qwen2VLVisionConfig) -> None:
        super().__init__()
        self.dim = config.embed_dim
        self.num_heads = config.num_heads
        self.head_dim = self.dim // self.num_heads
        self.num_key_value_groups = 1  # needed for eager attention
        self.qkv = nn.Linear(self.dim, self.dim * 3, bias=True)
        self.proj = nn.Linear(self.dim, self.dim)
        self.scaling = self.head_dim**-0.5
        self.config = config
        self.attention_dropout = 0.0
        self.is_causal = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        cu_seqlens: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        max_seqlen: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        seq_length = hidden_states.shape[0]
        query_states, key_states, value_states = (
            self.qkv(hidden_states).reshape(seq_length, 3, self.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
        )
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb_vision(query_states, key_states, cos, sin)

        query_states = query_states.transpose(0, 1).unsqueeze(0)
        key_states = key_states.transpose(0, 1).unsqueeze(0)
        value_states = value_states.transpose(0, 1).unsqueeze(0)

        attention_interface: Callable = ALL_ATTENTION_FUNCTIONS.get_interface(
            self.config._attn_implementation, eager_attention_forward
        )

        if is_flash_attention_requested(self.config):
            # Flash Attention: Use cu_seqlens for variable length attention
            max_seqlen = get_max_seqlen(cu_seqlens, self.config, kwargs={"max_seqlen": max_seqlen})
            attn_output, _ = attention_interface(
                self,
                query_states,
                key_states,
                value_states,
                attention_mask=None,
                scaling=self.scaling,
                dropout=0.0 if not self.training else self.attention_dropout,
                cu_seq_lens_q=cu_seqlens,
                cu_seq_lens_k=cu_seqlens,
                max_length_q=max_seqlen,
                max_length_k=max_seqlen,
                is_causal=False,
                **kwargs,
            )
        else:
            # Other implementations: Process each chunk separately
            lengths = cu_seqlens[1:] - cu_seqlens[:-1]
            splits = [
                torch.split(tensor, lengths.tolist(), dim=2) for tensor in (query_states, key_states, value_states)
            ]

            attn_outputs = [
                attention_interface(
                    self,
                    q,
                    k,
                    v,
                    attention_mask=None,
                    scaling=self.scaling,
                    dropout=0.0 if not self.training else self.attention_dropout,
                    is_causal=False,
                    **kwargs,
                )[0]
                for q, k, v in zip(*splits)
            ]
            attn_output = torch.cat(attn_outputs, dim=1)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        attn_output = self.proj(attn_output)
        return attn_output
```

=== VisionMLP

比SwiGLU的3个权重要简陋一些，只有两份权重，这里dim是1280，hidden dim是dim的4倍（mlp_ratio = 4)，就是先放大，过一个激活函数再复原

激活函数用的是"quick_gelu"

#image("/assets/quick_gelu.png")

gelu原始的式子是（BERT,GPT-2/3时代常用的激活函数）

$
  "GELU(x)" = x dot Phi(x)
$

其中$Phi(x)$是高斯CDF（累积分布函数）

对于标准正态分布（均值0，方差1），CDF记作$Phi(x)$，定义概率密度为$-infinity $ 积分到$x$

$
  Phi(x) = 1/sqrt(2pi) integral_(-infinity)^x e^(-t^2 / 2) d t
$

误差函数erf

$
  "erf"(x) = 2/sqrt(pi) integral_0^x e^(-t^2) d t
$

两者只差一个缩放和平移

$
  Phi(x) = 1/2 [1 + "erf"(x/sqrt(2))]
$


实现上gelu是用$x dot 1/2 [1 + "erf"(x/sqrt(2))]$实现的，quick_gelu就是用$sigma$近似$Phi(x)$：$x dot sigma(1.702 x)$，1.702是拟合出来的经验常数，这样就完全类似silu的感觉了，都是需要$sigma(x) = 1/(e^(-x) + 1)$这样一个自门控函数
```py
class VisionMlp(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, hidden_act: str) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = ACT2FN[hidden_act]
        self.fc2 = nn.Linear(hidden_dim, dim)

    def forward(self, x) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))
```

=== PatchMerger

这里是把`spatial_merge_size ** 2`（在这里是4）的小块拼成一个token

dim是language model需要的维度，也就是8192

context_dim是vision encoder里面的token size， 也就是1280， 这里计算hidden size是`1280 * 4 = 5120`，因为传递的x已经按block major排了，所以很自然的拉成5120就是一个2x2小方格里的图片的token拼起来

先过了一个LayerNorm，然后又过了一个MLP（不是那种先扩大再缩小的FFN）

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

== 语言部分

FFN部分是经典silu，两次norm是RMSNorm（这里是llama款，weight从1初始化，gemma款是从0初始化）

Attention是经典GQA

改动和qwen2不太一样的是mrope

=== mrope

这是一个和`VisionRotaryEmbedding`不一样的rope，是的，Qwen2VL里面vision和vision+language的混合部分是两个RoPE

计算`inv_freq`的方法还是一样的，计算64个坐标，`inv_freq[i] = theta^(-2i/head_dim)`，这里的head_dim是128，就是attention的时候计算用的维度


计算`position_ids`的方法比较复杂，入口是`Qwen2VLModel.compute_3d_position_ids`

这里面有一个预处理出来的`mm_token_type_ids`，形状是`[bs, seq_len]`标记每个位置的模态是什么 text=0、image=1、video=2

如果序列没有past_key_value的话，会调用`get_rope_index`


之后对于每个batch，都会生成一条属于这个batch的position序列，主循环代码如下


首先会把pad的部分去掉，返回的时候再写到对应没有被pad的位置

踢掉和返回的代码如下


```py
for batch_idx, current_input_ids in enumerate(input_ids):          # L998
    input_token_type = mm_token_type_ids[batch_idx]                # L999
    if attention_mask is not None:                                 # L1000
        current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]  # L1001
        input_token_type = input_token_type[attention_mask[batch_idx].bool()]    # L1002

    # …… 之后所有逻辑都在这条"压缩序列"上进行：
    #     groupby 切段 (L1005)、text arange / vision meshgrid、
    #     直到 L1029 拼出 llm_positions，形状 (3, 非padding长度)
```

写回对应的位置（bool掩码scatter）
```py
llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)              # L1029
if attention_mask is not None:                                                 # L1030
    # 布尔掩码 scatter：llm_positions 的第 j 列，写到第 j 个 True 槽位
    position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)  # L1031
else:                                                                          # L1032
    position_ids[:, batch_idx] = llm_positions.to(position_ids.device)         # L1033
mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids)) # L1034 ← 注意这里用的是压缩后长度
```


在踢掉pad位置后，用groupby把`mm_token_type_ids`提供的模态信息切段

比如：
```
[0, 0, 1, 1, 1, 1, 0, 2, 2, 0]
#  文本   图像5个    文本 视频2个 文本
```


跑出来的例子就是
```py
[(0, 0, 2),   # 文本，下标 [0, 2)
 (1, 2, 6),   # 图像，下标 [2, 6)  ← 消耗 image_grid_thw 的第 1 个
 (0, 6, 7),   # 文本，下标 [6, 7)
 (2, 7, 9),   # 视频，下标 [7, 9)  ← 消耗 video_grid_thw 的第 1 个
 (0, 9, 10)]  # 文本，下标 [9, 10)
```

主体的循环部分如下，文本的例子比较好理解，就是根据这个区间的长度填上ids，复制3倍一模一样的，然后推进`current_pos`

视频和图像是一个和vision encoder里面不一样的`get_vision_position_ids`计算的，这里注意`current_pos`的推进量是`current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size`，取高宽中占用position较多的那个；不论视频有多少帧，时间维度都不参与推进，只有分辨率影响`current_pos`

```py
for batch_idx, current_input_ids in enumerate(input_ids):
    input_token_type = mm_token_type_ids[batch_idx]
    if attention_mask is not None:
        current_input_ids = current_input_ids[attention_mask[batch_idx].bool()]
        input_token_type = input_token_type[attention_mask[batch_idx].bool()]

    input_type_group = []
    for key, group in itertools.groupby(enumerate(input_token_type.tolist()), lambda x: x[1]):
        group = list(group)
        start_index = group[0][0]
        end_index = group[-1][0] + 1
        input_type_group.append((key, start_index, end_index))

    current_pos = 0
    llm_pos_ids_list = []
    for modality_type, start_idx, end_idx in input_type_group:
        # text == 0
        if modality_type == 0:
            text_len = end_idx - start_idx
            llm_pos_ids_list.append(
                torch.arange(text_len, device=input_ids.device).view(1, -1).expand(3, -1) + current_pos
            )
            current_pos += text_len
        # image == 1, video == 2
        else:
            grid_thw = next(grid_iters[modality_type])
            vision_position_ids = self.get_vision_position_ids(
                current_pos, grid_thw, 1, spatial_merge_size, device=input_ids.device
            )
            llm_pos_ids_list.append(vision_position_ids)
            current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size
    llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
    if attention_mask is not None:
        position_ids[:, batch_idx, attention_mask[batch_idx].bool()] = llm_positions.to(position_ids.device)
    else:
        position_ids[:, batch_idx] = llm_positions.to(position_ids.device)
    mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
mrope_position_deltas = torch.tensor(mrope_position_deltas, device=input_ids.device).unsqueeze(1)
return position_ids, mrope_position_deltas
```


然后来看一下`get_vision_position_ids`

```py

llm_grid_t, llm_grid_h, llm_grid_w = (
    grid_thw[0].item() // temp_merge_size,
    grid_thw[1].item() // spatial_merge_size,
    grid_thw[2].item() // spatial_merge_size,
)

position_temporal = (torch.arange(llm_grid_t, device=device) * time_interval).long()
position_height = torch.arange(llm_grid_h, device=device) + start_position
position_width = torch.arange(llm_grid_w, device=device) + start_position

T_grid, H_grid, W_grid = torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")
vision_position_ids = torch.stack([T_grid, H_grid, W_grid], dim=0).reshape(3, -1)
vision_position_ids[0] += start_position  # must be after time_interval multiply
return vision_position_ids

```

`temp_merge_size`强制是1

这里的`torch.meshgrid(position_temporal, position_height, position_width, indexing="ij")` 会生成3个grid，每个都是`(T, H, W)`

举个例子：

`grid_thw=[1,32,32]`，`spatial_merge_size=2`（来自 vision_config），假设前面已有 2 个文本 token（start_position=2）：

```
llm_grid_t = 1 // 1  = 1
llm_grid_h = 32 // 2 = 16
llm_grid_w = 32 // 2 = 16
```

`position_temporal = [0]` → t 行全 0，最后 += 2 → 整段 t = 2（常数，就是上一轮说的“序列位置”）
`position_height = [2..17]`，`position_width = [2..17]`
meshgrid 16×16 = 256 个 token：

```
t 行: 2 2 2 ... 2               （256 个相同值）
h 行: 2×16, 3×16, ... 17×16     （每行重复 16 次）
w 行: 2..17, 2..17, ...         （逐列交替）
```

游标推进 `current_pos += max(32, 32) // 2 = 16`，下一段文本从位置 18 开始，接在 h/w 的最大值 17 后面，无缝衔接。

最后会叠起来并且摊平，形状是`[3, T x H x W]`

最后还会有delta的部分

计算逻辑是刚刚填充的最大值的下一位`llm_positions.max() + 1`，和去掉所有pad后的token总数的差值，一般都是负数
```py
mrope_position_deltas.append(llm_positions.max() + 1 - len(current_input_ids))
```

举个例子：

text×2 + 图像（16×16=256 个 token）+ text×1，共 259 个真实 token；位置轴上最后那个文本 token 在 18：

```
delta = 18 + 1 - 259 = -240
```


两种边界情况：纯文本序列 max = N−1，delta 恒为 0；超长视频时 t 轴可能成为最大值（比如 t 冲到 100），delta 甚至能是正数——含义是“decode 续写在整段视频的时间范围之后”。所以 delta 的符号不定，它度量的始终是“两根轴的错位量”。

这个delta是用来算decode生成的那个新token的postion_ids

但是这里实现有一个问题是没有对接续kv cache中有新图片的情况进行处理，直接把所有图像当文本token直接加position_ids(有点怪)

回来看mrope如何应用的，本质并不复杂


算完的freqs的形状是`[3, bs, positions, 64]` (64就是inv_freq)的维度

之后会把这64按照 `self.mrope_section = config.rope_parameters.get("mrope_section", [16, 24, 24])`的切割，这个`16 + 24 + 24 = 64`

切出来的代码是 `freq = torch.cat([m[i % 3] for i, m in enumerate(freq.split(self.mrope_section, dim=-1))], dim=-1)
    return torch.cat((freq, freq), dim=-1)`

也就是说前16个用`freqs[0, :, :, :16]`

中间24个表示height，用`freqs[1, :, :, 16: 40]`

最后24个表示width，用`freqs[2, :, :, 40:]`

对于文本来说，0，1，2三个轴的freqs都是一样的，和普通的RoPE等价

```py
def forward(self, x, position_ids):
    # In contrast to other models, Qwen2_VL has different position ids for the grids
    # So we expand the inv_freq to shape (3, ...)
    inv_freq_expanded = self.inv_freq[None, None, :, None].float().expand(3, position_ids.shape[1], -1, 1)
    position_ids_expanded = position_ids[:, :, None, :].float()  # shape (3, bs, 1, positions)

    device_type = x.device.type if isinstance(x.device.type, str) else "cpu"
    with maybe_autocast(device_type=device_type, enabled=False):  # Force float32
        freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(2, 3)
        cos = freqs.cos() * self.attention_scaling
        sin = freqs.sin() * self.attention_scaling

    sin = self.recomposition_frequencies(sin)
    cos = self.recomposition_frequencies(cos)
    return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)

def recomposition_frequencies(self, freq):
    """
    Recompose the frequencies into the final spatial layout used per each grid.
    """
    freq = torch.cat([m[i % 3] for i, m in enumerate(freq.split(self.mrope_section, dim=-1))], dim=-1)
    return torch.cat((freq, freq), dim=-1)
```

= 拼接

== Vision 头

拼接的方式是预处理成block major的patch，形状是`[total_patch, in_channels x temporal_patch_size x patch_size x patch_size]`，代入一下就是`[total_patch, 3 x 2 x 14 x 14]`

然后过一下`PatchEmbed`

形状会变成`[total_patch, 1280]`

之后过32层block，每一个block的拼接方式是

LayerNorm->Attention(普通MHA) -> LayerNorm -> MLP(先4倍再缩小的朴素版本)

最后会经过一个PatchMerger，变成8192维度，形状是`[total_patch // spatial_merge_size ** 2, 8192]`

在chat生成prompt之前，会给图片预留好需要的位置，填充用的token是"image_token_id": 151655（如果是video的话就是"video_token_id": 151656，还有一个vision_token_id: 151654全程没有用上）

前面会有vision_start:151652， 后面会有vision_end: 151653，这两个token的模态类型是文本，会保留让模型学习到图像的边界
== 语言部分
填充好的序列会进入到常规的Language Tower

经过80层的DecoderLayer，每一层是

RMSNorm->Attention(GQA)->RMSNorm -> SwiGLU FFN 

最后经过一个RMSNorm，输出经过lm_head后计算交叉熵得到下一个token的概率

= 计算题

VLM得分三块算：语言塔、视觉塔、中间的PatchMerger。语言塔和Qwen2.5-72B完全同构（$d = 8192$，$i = 29568$，64个q头8个kv头，80层），每一层的结论可以直接搬；新东西在视觉这边，得单独算

== 语言部分

MLP的参数量 $3 times 8192 times 29568 = 726,663,168$

Attention的参数量 $2 times 8192 times 8192 ("q + o") + 2 times 8192 times 1024 ("k + v") = 150,994,944$，qkv的bias是 $8192 + 1024 + 1024 = 10,240$（o_proj没有bias）

两个Norm $8192 times 2 = 16,384$

每一层加起来是 $726,663,168 + 150,994,944 + 16,384 + 10,240 = 877,684,736$，大约877.7 M，80层一共 $877,684,736 times 80 = 70,214,778,880$

零碎权重：最后一层Norm $8192$；一个token_embedding一个lm_head（"tie_word_embeddings": false，两份）$8192 times 152064 times 2 = 2,491,416,576$

语言部分一共

$70,214,778,880 + 2,491,416,576 + 8192 = 72,706,203,648$

约$72.7B$，名字里的72B就是从这里来的

== 视觉部分

视觉塔记$d_v = "hidden_size" = 1280$（代码里叫embed_dim），标准MHA（16个头，head_dim 80，没有GQA）加朴素两层FFN（不是SwiGLU），中间层$4 d_v = 5120$。所有Linear都带bias（qkv是显式写的，proj和fc1/fc2是`nn.Linear`默认），Norm是带$gamma$和$beta$的LayerNorm

VisionAttention的参数量：

$3 d_v^2 + d_v^2 + (3 d_v + d_v) = 4 d_v^2 + 4 d_v = 6,558,720$

VisionMLP的参数量：

$2 times d_v times 4 d_v + (4 d_v + d_v) = 8 d_v^2 + 5 d_v = 13,113,600$

两个LayerNorm：$4 d_v = 5,120$

每一个视觉层加起来 $6,558,720 + 13,113,600 + 5,120 = 19,677,440$，写成d的形式恰好是$12 d_v^2$加一点点bias——MHA占$4 d_v^2$、4倍FFN占$8 d_v^2$，正是ViT经典的"12倍"配方

32层一共 $19,677,440 times 32 = 629,678,080$

零碎权重：

PatchEmbed的Conv3d，权重形状`[1280, 3, 2, 14, 14]`，没有bias：

$1280 times 3 times 2 times 14 times 14 = 1,505,280$

PatchMerger：ln_q是一个LayerNorm（$2 times 1280$），mlp是$5120 -> 5120 -> 8192$的两层Linear：

$2 times 1280 + (5120^2 + 5120) + (5120 times 8192 + 8192) = 68,173,312$

视觉部分一共

$629,678,080 + 1,505,280 + 68,173,312 = 699,356,672$

约$0.70B$，不到总量的1%。顺带一提，2B/7B/72B三个尺寸的Qwen2-VL用的是同一套32层1280维的视觉塔，只有merger的输出维度跟着各自的语言塔变

== 对官方

$72,706,203,648 + 699,356,672 = 73,405,560,320$

约$73.4B$。safetensors全部分片的total_size是$146,811,120,640$字节，$div 2$（bf16）恰好等于这个数，一分不差。所以"72B"数的只是语言塔，把视觉侧的0.7B算进去，实际加载的权重是73.4B






#import "../template/template.typ": *

#show: docstyle 
= Qwen/Qwen2.5-VL-72B-Instruct

#link("https://huggingface.co/Qwen/Qwen2.5-VL-72B-Instruct")[huggingface: Qwen/Qwen2.5-VL-72B-Instruct]

= 参数

== 语言部分

=== token相关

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

"vocab_size": 152064
词表大小

=== "model_type": "qwen2_5_vl"

qwen2.5的model_type是qwen2，但是如果是vl的话，就会单独定义一个


=== "hidden_size": 8192

隐藏层维度，和Qwen2一样

=== FFN 相关

"hidden_act": "silu"

经典silu激活函数

"intermediate_size": 29568

经典Qwen2系列的intermediate_size和hidden_size没啥关系

都和Qwen2一样

=== "initializer_range": 0.02,

权重初始化标准差范围，也就是每一个参数在训练时初始化是从$N(0, 0.02)$里采样得到的

=== RoPE相关

"max_position_embeddings": 128000,

比Qwen2的32768要大，有可能是训练时数据增长了

"rope_theta": 1000000.0,

有6个0，后续会发展成7个0，$theta = "base"^-(2i)/d$，这是那个base

"rope_scaling": {
  "type": "mrope",
  "mrope_section": [
    16,
    24,
    24
  ]
},

这里表示把64个频率（head_dim是128，两两配对，所以是64个频率）分配给temporal维度16个，height维度24个，width维度24个

虽然和Qwen2很类似，但是代码里特地处理了对于视频的时间维度的计算，有点像改了个bug

=== Norm相关

"rms_norm_eps": 1e-06 

防止除0加的最小值

=== "tie_word_embeddings": false,

lm_head和token_embedding不是同一块权重（虽然形状一样）


=== attention相关

"num_attention_heads": 64,

"num_key_value_heads": 8,

head_dim没填，那就是`hidden_size // num_attention_heads`，是Qwen经典128

这里还是GQA，k和v需要把每个kv头重复8次来和q匹配
  
=== 层数相关

"num_hidden_layers": 80

72B，80层模型，和Qwen2一样

还有若干个和sliding windows attention有关的死参数，不放上来了，因为"use_sliding_window": false这些参数都是死的


== 视觉部分

（除了windows attention部分，Norm和FFN也动了：LayerNorm换成RMSNorm，两层MLP换成SwiGLU，其他和Qwen2的vision encoder一样）

=== 层数

"depth": 32

32层的视觉塔

=== "hidden_size": 1280

视觉token自己的维度，和语言塔的hidden_size重名了但不是一回事。旁边还有个"out_hidden_size": 8192，那个才是语言塔的，告诉PatchMerger最后要把视觉token映射到8192

=== FFN相关

FFN进行了一个重写，直接换成SwiGLU

"hidden_act": "silu"

显式声明成silu

"intermediate_size": 3456

LLaMa经验式的8/3倍hidden size（$8/3 times 1280 approx 3413$，实际给了$3456$，是$2.7$倍）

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


"window_size": 112
把112（像素大小）的块划分在一个attention块里，注意112是`patch_size x spatial_merge_size`的倍数（4倍）


"fullatt_block_indexes": [
      7,
      15,
      23,
      31
    ],

每8层进行一次full attention，别的都是在窗口里分块attention

=== spatial merge相关

"spatial_merge_size": 2,

把2x2的相邻patch合并成一个token喂给语言塔，所以语言塔收到的视觉token数是patch数的1/4，这件事由后面的PatchMerger完成

"spatial_patch_size": 14,

和"patch_size"重复的一个字段，历史遗留，实际用的是"patch_size"

=== RoPE相关

"tokens_per_second": 2 

用来计算mrope中时间位置的一个参数

= 组件

== 视觉部分 

`PatchEmbed`，`VisionRotaryEmbedding`都没变

=== Qwen2_5_VLMLP

不止是激活函数换了， 直接把vision的MLP换成SwiGLU了，进步了一些

```py
class Qwen2_5_VLMLP(nn.Module):
    def __init__(self, config, bias: bool = False):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_state):
        return self.down_proj(self.act_fn(self.gate_proj(hidden_state)) * self.up_proj(hidden_state))
```

实例化的时候是`Qwen2_5_VLMLP(config, bias=True)`，gate/up/down三条路都带bias

=== 视觉的窗口注意力

首先是`Qwen2_5_VisionTransformerPretrainedModel`

多了这两个参数

其中具体的值，对于`window_size`来说是112

对于`fullatt_block_indexes`是`[7, 15, 23, 31]`，也就是隔8个一个

```py

self.fullatt_block_indexes = config.fullatt_block_indexes
self.window_size = config.window_size
```

然后会开始计算一些参数，并且重排视觉token

假如有一张图片大小是308x392

这里的grid_thw的形状是`(1,3)`(只有一张图片)，值是`[1, 22, 28]` (每个维度除14)

这里的`cu_seqlens`是 计算所有图片patch的个数，然后在左边pad一个0，在这里值是`[0, 616]`

然后`max_seqlen`就是所有图片视频里最大的patch数



```py
cu_seqlens, max_seqlen = get_vision_attention_seqlens(grid_thw, self.config, kwargs=kwargs)
window_index, cu_window_seqlens = get_vision_window_index(
    grid_thw,
    spatial_merge_size=self.spatial_merge_size,
    window_size=self.window_size,
    patch_size=self.patch_size,
    kwargs=kwargs,
)
max_window_seqlen = get_max_seqlen(
    cu_window_seqlens, self.config, kwargs=kwargs, kwarg_name="max_window_seqlen"
)
```

看一下`get_vision_window_index`函数

会先计算一个`vit_merger_window_size = window_size // spatial_merge_size // patch_size`，算出来的数字就是`112 // 2 // 14 = 4`

也就是说，会把`4x4`个LLM的token，也就是`8x8`个原始的图片token（而且是一个方格）的图片的token排列到一起作为一个windows


第一步是pad到整窗，这里的11是被2x2这个spatial_merge_size再除了一遍之后计算出来的

```
pad_h = 4 - 11 % 4 = 1        # 11 行补 1 行 → 12
pad_w = 4 - 14 % 4 = 2        # 14 列补 2 列 → 16
num_windows = (12//4) × (16//4) = 3 × 4 = 12 个窗
```

pad 位置填 -100，不算 token。12 个窗排成（数字 = 该窗的实际 merged token 数）：

```
            col0-3     col4-7     col8-11    col12-13
          ┌──────────┬──────────┬──────────┬────────┐
  row0-3  │ w0: 16   │ w1: 16   │ w2: 16   │ w3: 8  │
  row4-7  │ w4: 16   │ w5: 16   │ w6: 16   │ w7: 8  │
  row8-10 │ w8: 12   │ w9: 12   │ w10: 12  │ w11: 6 │
          └──────────┴──────────┴──────────┴────────┘
            ↑ 下边 1 行、右边 2 列是 pad，靠边的窗不满

```

window_index（vision_utils.py:179-180）：把 154 个 merged unit 按“窗优先”拉平、去掉 pad。比如第一个窗收的是 merged 网格的第 0–3 行 × 0–3 列，unit 索引为：

```
w0 = [0,1,2,3, 14,15,16,17, 28,29,30,31, 42,43,44,45]   # r*14+c
```

cu_window_seqlens（vision_utils.py:181-187）：每窗长度 × spatial_merge_unit=4（unit→patch token）后 cumsum：

```
窗长(merged): [16,16,16,8, 16,16,16,8, 12,12,12,6]
cu_window_seqlens = [0, 64,128,192,224, 288,352,416,448, 496,544,592, 616]
```

单位是 patch token，末尾 616 正好等于总 patch 数。unique_consecutive 在这里的作用：若整除，pad 会多出一整行/列空窗（如 448×448 → 16×16 merged，pad=4-0=4），长度 0 的窗边界重复，被它去掉。

```py
def get_vision_window_index(
    grid_thw: torch.Tensor,
    spatial_merge_size: int,
    window_size: int,
    patch_size: int,
    kwargs: dict | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Get window attention indices, or pop `"window_index"`/`"cu_window_seqlens"` from `kwargs` if both precomputed.

    Args:
        grid_thw: `(num_images_or_videos, 3)`
        spatial_merge_size: merge block size from vision config.
        window_size: window size from vision config.
        patch_size: patch size from vision config.
        kwargs: optional caller kwargs — if it contains both `"window_index"` and `"cu_window_seqlens"` they are popped and returned.

    Returns:
        `window_index`: `(total_tokens,)` long — reorder indices for windowed attention.
        `cu_window_seqlens`: `(num_windows + 1,)` int32 — cumulative window boundaries.
    """
    if kwargs is not None:
        window_index = kwargs.pop("window_index", None)
        cu_window_seqlens = kwargs.pop("cu_window_seqlens", None)
        if window_index is not None and cu_window_seqlens is not None:
            return window_index, cu_window_seqlens
    window_index: list = []
    cu_window_seqlens: list = [0]
    window_index_id = 0
    vit_merger_window_size = window_size // spatial_merge_size // patch_size
    spatial_merge_unit = spatial_merge_size**2

    for grid_t, grid_h, grid_w in grid_thw.tolist():
        grid_t, grid_h, grid_w = int(grid_t), int(grid_h), int(grid_w)
        llm_grid_h = grid_h // spatial_merge_size
        llm_grid_w = grid_w // spatial_merge_size
        index = torch.arange(grid_t * llm_grid_h * llm_grid_w).reshape(grid_t, llm_grid_h, llm_grid_w)
        pad_h = vit_merger_window_size - llm_grid_h % vit_merger_window_size
        pad_w = vit_merger_window_size - llm_grid_w % vit_merger_window_size
        num_windows_h = (llm_grid_h + pad_h) // vit_merger_window_size
        num_windows_w = (llm_grid_w + pad_w) // vit_merger_window_size
        index_padded = F.pad(index, (0, pad_w, 0, pad_h), "constant", -100)
        index_padded = index_padded.reshape(
            grid_t, num_windows_h, vit_merger_window_size, num_windows_w, vit_merger_window_size
        )
        index_padded = index_padded.permute(0, 1, 3, 2, 4).reshape(
            grid_t, num_windows_h * num_windows_w, vit_merger_window_size, vit_merger_window_size
        )
        seqlens = (index_padded != -100).sum([2, 3]).reshape(-1)
        index_padded = index_padded.reshape(-1)
        index_new = index_padded[index_padded != -100]
        window_index.append(index_new + window_index_id)
        cu_seqlens_tmp = seqlens.cumsum(0) * spatial_merge_unit + cu_window_seqlens[-1]
        cu_window_seqlens.extend(cu_seqlens_tmp.tolist())
        window_index_id += grid_t * llm_grid_h * llm_grid_w

    window_index = torch.cat(window_index, dim=0)
    cu_window_seqlens = torch.tensor(cu_window_seqlens, device=grid_thw.device, dtype=torch.int32)
    cu_window_seqlens = torch.unique_consecutive(cu_window_seqlens)
    return window_index, cu_window_seqlens
```

之后会按照`windows_index`把`hidden_states`和`position_embeddings`都重排

这里的`rotary_pos_emb`还是旧的模块`Qwen2VLVisionRotaryEmbedding`没有动，所以传入的`position_ids`也是block_major的，hidden_states已经被按照`window_index`重排过了，但是只是为了获取device的，所以内容不重要

之后得到的两个`cos`和`sin` 会再按照`window_index`重排一下

```py
position_embeddings = self.rotary_pos_emb(hidden_states, position_ids)
position_embeddings = tuple(
    self.permute_input_for_window_attn(freq, window_index, seq_len=seq_len) for freq in position_embeddings
)

for layer_num, blk in enumerate(self.blocks):
    if layer_num in self.fullatt_block_indexes:
        cu_seqlens_now = cu_seqlens
        max_seqlen_now = max_seqlen
    else:
        cu_seqlens_now = cu_window_seqlens
        max_seqlen_now = max_window_seqlen

    hidden_states = blk(
        hidden_states,
        cu_seqlens=cu_seqlens_now,
        max_seqlen=max_seqlen_now,
        position_embeddings=position_embeddings,
        **kwargs,
    )
```

如果没有flash attention的话，就是把注意力按照`cu_seqlens`切成小块，每一块分别做注意力（和语言的SWA不一样，语言是只看前面windows_size个，图像没有那么强的因果序）

无flash_attention的代码如下：

```py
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
```

== 语言部分

语言部分大部分没变，就是对于视频的mrope 3维编码中，更改了对video部分的编码


主要是两个重要参数

tokens_per_second：时间轴的“钟频”：1 秒视频在 T 轴上占几个位置单位。全局常数，Qwen2.5-VL里面是2

second_per_grid_ts：这条视频的 1 个时间格 = 几秒真实时间，= temporal_patch_size / fps，每条视频一个值	processor 按视频算出

用 checkpoint 真实常数 tokens_per_second=2、temporal_patch_size=2、spatial_merge_size=2，举个例子算一下：

- 视频：4 帧（fps=1，共 4 秒）→ video_grid_thw=(2,4,4)，spatial merge 后 2×2×2 = 8 个 token second_per_grid_ts = 2/1 = 2.0 → time_interval = 2 × 2.0 = 4
- 图片：image_grid_thw=(1,4,6)，merge 后 1×2×3 = 6 个 token
- 序列（20 个 token）：文×3 | 视频×8 | 文×2 | 图片×6 | 文×1，mm_token_type_ids 用 0/1/2 标记 text/image/video，itertools.groupby 按此分段

三轴位置（get_rope_index 的输出，shape (3, 1, 20)）

```
idx:  0  1  2 | 3  4  5  6  7  8  9 10 | 11 12 | 13 14 15 16 17 18 | 19
      文 文 文 |  v0 v1 v2 v3 v4 v5 v6 v7|  文 文 |  i0 i1 i2 i3 i4 i5 | 文
T :   0  1  2 | 3  3  3  3  7  7  7  7  | 5  6  | 7  7  7  7  7  7  | 10
H :   0  1  2 | 3  3  4  4  3  3  4  4  | 5  6  | 7  7  7  8  8  8  | 10
W :   0  1  2 | 3  4  3  4  3  4  3  4  | 5  6  | 7  8  9  7  8  9  | 10
```

这里视觉部分pos的推进还是按`current_pos += max(grid_thw[1], grid_thw[2]) // spatial_merge_size`，所以时间轴会跨过后面的语言5和6

为什么要加这个，因为不同的视频可能token数一样，但是其实fps是不同的，他们真实播放的流速不一样，为了给模型加上对时间的感知所以改了这里(但不知道为什么`current_pos`的推进还是不考虑时间轴)

举个例子，同样是4帧视频，但是如果fps变了的话：

#table(
    columns: 5,
    table.header([fps], [视频时长],[`second_per_grid_ts`],[`time_interval`],[T(不加offset)]),
    [1],[4 s], [2/1 = 2.0],[$2 times 2.0 = 4$],[0, 4],
    [2],[2 s],[2 / 2 = 1.0],[$2 times 1.0 = 2$], [0, 2],
    [4], [1 s],[2 / 4 = 0.5],[$2 times 0.5 = 1$],[0, 1]
)

= 拼接

没有很大改变

视觉部分是

PatchEmbed->

32个block，每个是

RMSNorm->Attention(普通MHA) -> RMSNorm -> SwiGLU（Norm和FFN都和Qwen2VL不一样：LayerNorm换成了RMSNorm，两层MLP换成了SwiGLU）

最后过一个，PatchMerger，里面先RMSNorm（Qwen2-VL里这里是LayerNorm），再投影（两个投影夹一个激活函数的MLP）

语言部分除了mrope计算方式都没变

经过80层的DecoderLayer，每一层是

RMSNorm->Attention(GQA)->RMSNorm -> SwiGLU FFN 

最后经过一个RMSNorm，输出经过lm_head后计算交叉熵得到下一个token的概率

= 计算题

VLM得分三块算：语言塔、视觉塔、中间的PatchMerger。语言塔和Qwen2.5-72B完全同构（$d = 8192$，$i = 29568$，64个q头8个kv头，80层），每一层的结论直接搬；视觉这边FFN换成了SwiGLU、Norm换成了RMSNorm，账要重算

== 语言部分

MLP的参数量 $3 times 8192 times 29568 = 726,663,168$

Attention的参数量 $2 times 8192 times 8192 ("q + o") + 2 times 8192 times 1024 ("k + v") = 150,994,944$，qkv的bias是 $8192 + 1024 + 1024 = 10,240$（o_proj没有bias）

两个Norm $8192 times 2 = 16,384$

每一层加起来 $726,663,168 + 150,994,944 + 16,384 + 10,240 = 877,684,736$，大约877.7 M，80层一共 $877,684,736 times 80 = 70,214,778,880$

零碎权重：最后一层Norm $8192$；token_embedding和lm_head各一份（"tie_word_embeddings": false，两份）$8192 times 152064 times 2 = 2,491,416,576$

语言部分一共

$70,214,778,880 + 2,491,416,576 + 8192 = 72,706,203,648$

约$72.7B$，名字里的72B就是从这里来的

== 视觉部分

记$d_v = "hidden_size" = 1280$，标准MHA（16个头，head_dim 80，没有GQA）。和Qwen2-VL的视觉塔比，有两处账要重算：

- FFN从两层MLP换成SwiGLU：中间层$i_v = 3456$，约$2.7 d_v$（贴着LLaMA的$8/3$经验值），gate/up/down三条路，而且全部带bias
- Norm从LayerNorm换成RMSNorm：每个Norm只剩一份$gamma$（$d_v$个参数），LayerNorm是$gamma$、$beta$两份；PatchMerger里的ln_q也跟着换了

VisionAttention的参数量（qkv和proj都带bias）：

$4 d_v^2 + 4 d_v = 6,558,720$

Qwen2_5_VLMLP的参数量：

$3 d_v i_v + 2 i_v + d_v = 3 times 1280 times 3456 + 8192 = 13,279,232$

两个RMSNorm：$2 d_v = 2560$

每一层加起来 $6,558,720 + 13,279,232 + 2560 = 19,840,512$，写成$d_v$的形式大约是$12.1 d_v^2$——SwiGLU三条路占$8.1 d_v^2$，几乎还是ViT经典的"12倍"配方。但和Qwen2-VL的每层$19,677,440$比反而重了$163,072$：Norm省的$2 d_v$抵不过FFN多出来的$0.1 d_v^2$和bias

#table(
  columns: 4,
  table.header([部件], [Qwen2-VL], [Qwen2.5-VL], [差]),
  [Norm $times 2$], [LayerNorm，$4 d_v = 5120$], [RMSNorm，$2 d_v = 2560$], [$-2560$],
  [Attention], [$4 d_v^2 + 4 d_v = 6,558,720$], [不变], [0],
  [FFN], [$8 d_v^2 + 5 d_v = 13,113,600$], [$3 d_v i_v + 2 i_v + d_v = 13,279,232$], [$+165,632$],
  [每层合计], [$19,677,440$], [$19,840,512$], [$+163,072$],
)

32层一共 $19,840,512 times 32 = 634,896,384$

零碎权重：

PatchEmbed的Conv3d，权重形状`[1280, 3, 2, 14, 14]`，没有bias：

$1280 times 3 times 2 times 14 times 14 = 1,505,280$

PatchMerger：ln_q是一个RMSNorm（$1280$），mlp是$5120 -> 5120 -> 8192$的两层Linear（带bias）：

$1280 + (5120^2 + 5120) + (5120 times 8192 + 8192) = 68,172,032$

视觉部分一共

$634,896,384 + 1,505,280 + 68,172,032 = 704,573,696$

约$0.70B$，占总量的不到1%。顺带一提，Qwen2.5-VL的3B/7B/32B/72B用的也是同一套32层1280维的视觉塔，其中32B/72B连SwiGLU的3456都一样（3B/7B的中间层是3420），只有merger的输出维度跟着各自的语言塔变

== 对官方

$72,706,203,648 + 704,573,696 = 73,410,777,344$

HF上这个checkpoint标注的safetensors参数总量恰好是$73,410,777,344$，bf16下正好$73,410,777,344 times 2 = 146,821,554,688$字节、38个分片，一分不差。这笔总账反过来还能验证两件容易想错的事：视觉FFN的SwiGLU是带bias的（三条路$8192$个bias$times 32$层），视觉塔里所有Norm都是RMSNorm（账里每个Norm只有$d_v$个参数、merger的ln_q也只有$d_v$个）——哪一处记错了总和都对不上。所以"72B"数的仍然只是语言塔，加上视觉侧的$0.70B$，实际加载的是$73.4B$



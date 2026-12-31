#import "../template/template.typ": *

#show: docstyle

= Qwen/Qwen3.8-Flash-Next

#link("https://huggingface.co/Qwen/Qwen3.8-Flash-Next")[huggingface: Qwen/Qwen3.8-Flash-Next]

= 参数

顶层是多模态壳：`"architectures": ["Qwen4ExpForConditionalGeneration"]`、`"model_type": "qwen4_exp"`，里面套 text_config 和 vision_config 两份子配置（代码里就是 `Qwen4ExpConfig` 套 `Qwen4ExpTextConfig` / `Qwen4ExpVisionConfig`）。`"language_model_only": false` 表示带视觉塔。

== 语言部分

=== token相关

特殊token的id和3.5一模一样，一个没动

"image_token_id": 248056

"video_token_id": 248057

image/video的占位符，后续被真实的视觉token替换

"vision_start_token_id": 248053

"vision_end_token_id": 248054

标记vision部分的开始和结束

"eos_token_id": 248044

"bos_token_id": 248044

bos和eos填的是同一个id，等于没有独立的bos（延续Qwen2以来的做法）。另外这次PLE要用eos做n-gram的移位填充和分段边界，config校验里开了PLE就强制要求eos必须设置

"pad_token_id": null

"vocab_size": 248320

和3.5相同的词表，没再扩

=== attention相关

有一个很长的layer_types，48项，规律还是每四层里前三层linear_attention、第四层full_attention，由"full_attention_interval": 4生成，就不全贴了。

但有个坑：config的`__post_init__`会把`layer_types`里所有的"full_attention"改写成"indexed_attention"（这个改写本身不检查indexer字段填没填；另外如果压根不传`layer_types`，它按间隔直接生成出来的也是"indexed_attention"）。代码注释原话是"真实checkpoint里写full_attention的层实际上在用indexer"。所以这代的混合是linear + sparse，不是linear + full

"attention_bias": false

attention的projection权重不带bias参数

"attention_dropout": 0.0

"head_dim": 256

显式指定注意力维度，注意它和hidden_size已经完全解耦（24个头乘256是6144，比2560的hidden_size宽得多）

"num_attention_heads": 24

query的头数

"num_key_value_heads": 2

key和value的头数，GQA比例12:1（3.5是16:1）

q_proj照旧拓宽一倍多输出一份gate分量，attention输出乘`sigmoid(gate)`再过o_proj，q/k后接qk_norm，都和3.5一样。区别是gate的激活这次单独由"output_gate_type"控制

=== QSA indexer相关（新增）

Qwen Sparse Attention，给那12层indexed_attention选token用的小索引器。config校验强制这五个字段打包出现：只要填了其中任意一个，就必须五个全填且都是正数。注意代码里并不存在“全不填就退化成普通full attention”的分支：`validate_architecture`只允许`linear_attention`和`indexed_attention`两种layer_type（`full_attention`又会被`__post_init__`全部改写），`Qwen4ExpTextAttention`也无条件创建并调用indexer；真把这五个字段留成None，会在建`index_qk_proj`算维度时报错

"indexer_n_heads": 4

indexer的query头数

"indexer_kv_heads": 1

indexer的key头数，代码强制必须是1

"indexer_head_dim": 128

indexer每个q/k头的维度。校验要求主attention的rope维度（256 × 0.25 = 64）不能超过它

"indexer_compress_ratio": 4

每4个连续token的key平均成一个索引块

"indexer_budget": 2048

每个query最多从完整块里选2048个token，换算成块就是2048 / 4 = 512个块（校验要求budget能被ratio整除）

工作流程（`Qwen4ExpTextQSAIndexer`）：hidden_states过一块`(4 + 1) × 128`的qk投影，q过norm和rope；可见token按4个一组切块，块内key取平均后过norm、按块首token的位置加rope；4个query头分别打分，`relu`后求和再除以$sqrt(128)$，topk选512个块，把块展开回token下标；最后不满4个token的尾巴块不压缩、无条件保留。选出来的token做成mask叠加到主causal mask上，attention本体只算被选中的部分

所以长上下文时这12层的attention计算量被封顶在约2048 + 3个token，KV cache还是要全存（选谁得先看过谁），另外每层多存一份128维的indexer key。选择是数据依赖的，只支持eager和sdpa，其他backend回退eager，也因为这个不能自动compile

=== linear attention相关

"linear_conv_kernel_dim": 4

qkv短卷积的窗口长度，和3.5一样

"linear_key_head_dim": 128

"linear_num_key_heads": 16

key的head数和维度，query和key一样

"linear_num_value_heads": 48

"linear_value_head_dim": 128

value的头数从3.5的64减到48，q、k按组对齐到v的头上，这次是1个qk头管3个v头（3.5是管4个）

"mamba_ssm_dtype": "float32"

ssm计算强制全程float32，同3.5

"output_gate_type": "sigmoid"

GDN输出门控（`RMSNormGated`里乘到norm结果上的那个）的激活函数。3.5里写死用hidden_act（silu），这次单独拎出来配置成sigmoid；不填就回落到hidden_act。注意这和full attention那边q_proj自带的sigmoid输出gate是两回事

另一个实现细节：3.5里qkvz是一大块in_proj_qkvz，这次拆成了in_proj_qkv、in_proj_z、in_proj_b、in_proj_a四块小的；短卷积只卷qkv（16 × 128 × 2 + 48 × 128 = 10240维），z不过卷积

=== GR（hyper-connection）相关（新增）

GatedResidual，千问自研的残差结构，官方文档说是Hyper-Connection加GatedNorm的组合。整个语言塔不再是一条残差流，而是几条并行的流

"hc_count": 4

残差流的条数。token embedding进塔前直接`repeat`4份变成4 × 2560 = 10240宽的"hyper状态"，之后每层都在这10240维上操作。校验要求必须大于1

"hc_lowrank": 320

每条流进attention/MoE前，用一个低秩mixer把4条流混成一条：分组RMSNorm后过10240 → 320 → 10240的down/up（中间silu、输出sigmoid），得到逐元素的权重乘回各条流再取平均，作为block的输入；320就是这个mixer的秩

block算完后不是简单加残差，而是每层另有一块10240 → 4的`block_inject_weight`，输出`2 × sigmoid(...)`作为注入系数，把block输出按系数分别加回4条流（系数范围0到2，所以既能放大也能衰减）

每层的attention和MoE前面各挂一个这样的GR模块（`attn_hyper_connection` / `mlp_hyper_connection`），48层结束后再用一个不带注入权的GR mixer（`hyper_connection_mixer`，use_combine=False）把4条流合成一条2560维，直接进lm_head——所以这代没有3.5那个独立的最终RMSNorm了，归一化都藏在GR里

=== PLE / n-gram相关（新增）

Per-Layer Embedding，给个别层注入基于token n-gram哈希的词法特征，思路和Gemma那路的per-layer embedding类似，但表大得多

"ple_layer_ids": [2]

哪些decoder层挂PLE，注意是从1计数的层号，[2]就是第二层（layer_idx=1，恰好是linear_attention层）。校验强制PLE只能挂在linear_attention层上

"ple_embed_dim": 2560

每个token查出来的n-gram embedding拼接后的总维度，默认等于hidden_size。要能被n-gram头总数整除：(3 - 1) × 8 = 16个头，每头2560 / 16 = 160维

"ngram_size": 3

最大建模到3-gram，即当前token配上前1个、前2个token的组合（2-gram和3-gram两档）

"heads_per_ngram": 8

每档n-gram用8个独立哈希的embedding头，不同头用不同素数词表，靠多头降低哈希碰撞的伤害

"ngram_vocab_size_base": 20000000

每个头的词表大小是"大于等于两千万的第n个素数"，n按全局头号递增（跨层连续编号）。取素数是为了和哈希乘子配合减少碰撞

"make_ngram_vocab_size_divisible_by": 128

16个头的词表首尾相接拼成一张大embedding表后，总行数向上pad到128的倍数（为了TP切分对齐）

这张表有多大：约16 × 2000万 = 3.2亿行 × 160维 ≈ 512亿参数（bf16下约95.4 GiB，源码TP切分注释里按约数写的是"~45B == 90 GiB"）。按官方README口径，语言塔参数是125B主干（6B激活）加51B n-gram embedding再加4B MTP，合计约180B，所以这张表约占近三成，是最大的单块权重，但并没有比语言塔其余部分（约125B）加起来还大。也因为太大，模型类把它列进`_no_placement_params`，自动推断`device_map`时会跳过它（避免 accelerate 因为它太大而把其余参数也挤去offload，不是把它本身拿去做offload；前向查表时会按权重所在设备搬`ngram_ids`）

"split_ngram_parts": 128

checkpoint里这张大表按第0维（行数维 dim=0）切成`split_ngram_parts`（这里是128）个分片，存成`ngram_embedding.shard_*.weight`。加载时用`Concatenate(dim=0)`沿 dim=0 拼回`(320001536, 160)`，保存走反向转换`Chunk(dim=0)`再沿 dim=0 均分成128片（320001536 / 128 = 2500012行每片，正好整除，这也是上面行数要pad到128倍数的原因之一）。纯存储布局参数，不影响计算

"ple_conv_kernel_size": 4

PLE里dilated depthwise卷积的核大小，dilation固定等于ngram_size=3，所以最远回看(4 - 1) × 3 = 9步，实际取的是当前位置往前第0、3、6、9步这4个抽头，覆盖10个token位置的窗口

哈希本身：每层的乘子由`seed + 10007 × ple_layer_index`（seed默认1234，`ple_layer_index`是第几个PLE模块的序号，本模型只有1个PLE所以是0）作为base_seed再过splitmix64确定性地生成，n-gram的id是各位置token id乘上乘子后异或、再对各头素数词表取模；移位取前文token时不跨eos边界，越界的位置填eos。推理时n-gram上下文（前2个token id）和dilated卷积状态都单独存在cache里（所以这代每层最多有3份conv类状态：GDN短卷积、PLE卷积、n-gram上下文）

=== FFN 和 MoE 相关

"hidden_act": "silu"

SwiGLU的经典激活函数

"moe_intermediate_size": 640

每个专家的中间层，从3.5的1024减到640，正好是hidden_size 2560的1/4，比例和3.5一致

"shared_expert_intermediate_size": 640

shared expert同款宽度，输出照旧乘一个`sigmoid(shared_expert_gate(x))`再加到routed结果上

"num_experts": 512

"num_experts_per_tok": 10

512选10，加1个shared，每token激活11个专家，口径和3.5完全一样

"router_aux_loss_coef": 0.001

moe平衡性loss前面的权重

"output_router_logits": false

推理时不输出router logits（训练算aux loss才要）。router本体是softmax后topk、再把topk权重重新归一化（norm_topk_prob默认true），和3.5一样

=== "hidden_size": 2560

语言部分token维度，从3.5的4096缩到2560

=== "num_hidden_layers": 48

语言塔48层（3.5是60层），36层GDN + 12层indexed attention

=== "initializer_range": 0.02

权重初始化标准差，每个参数从$N(0, 0.02)$采样

=== "max_position_embeddings": 262144

训练时见过的最大position数量，和3.5一样

=== "tie_word_embeddings": false

lm_head和token_embeddings不是同一块权重（顶层也重复写了一份false）

=== "dtype": "bfloat16"

=== "use_cache": true

=== mtp

"mtp_num_hidden_layers": 1

"mtp_use_dedicated_embeddings": false

和3.5一样：1层mtp，和主干共用token_embedding和lm_head

这次还多了一个打包的"mtp"子对象：{"hybrid": true, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10000000}——mtp那层用full attention、自带rope_theta，"mtp_use_hidden_state_from_layer": null表示不指定从主干某一层抽hidden state（沿用最后层）

注意transformers这份实现里没有MTP模块的建模代码，加载时`_keys_to_ignore_on_load_unexpected`直接把checkpoint里`mtp.*`的权重全部忽略——MTP只在推理引擎（vllm那边）做投机解码时用，和3.5的处理方式一样

=== rope相关

"partial_rotary_factor": 0.25

"rope_parameters": {
    "mrope_interleaved": true,
    "mrope_section": [11, 11, 10],
    "partial_rotary_factor": 0.25,
    "rope_theta": 10000000,
    "rope_type": "default"
}

和3.5一字不差：只有indexed attention那12层用rope，作用在head_dim的1/4上，`256 / 4 = 64`维，两两配对所以section加起来是32；interleaved排布，先T再H再W。这次indexer的q和压缩块key也用同一套rope（64维正好不超过indexer_head_dim 128，这就是那条校验的来历）

=== norm相关

"rms_norm_eps": 1e-06

RMSNorm还是weight零初始化、乘的时候+1、float32里算完转回bf16那套。新变化是支持分组norm（group_size）：GR和PLE里对4 × 2560宽的hyper状态做norm时按每条流2560一组分别归一化，而不是10240整体

== 视觉部分

和3.5的视觉塔几乎逐字段相同，deepstack照旧是空的（"deepstack_visual_indexes": []），唯一实质变化是出口维度跟着语言塔缩了

=== "depth": 27

27层siglip经典配置

=== 视觉FFN

"hidden_act": "gelu_pytorch_tanh"

"intermediate_size": 4304

tanh拟合的gelu，中间层4304，都没变

=== token维度

"hidden_size": 1152

视觉token维度1152

"out_hidden_size": 2560

PatchMerger的出口对齐语言token维度，从3.5的4096改成2560，这是视觉config里唯一改的数

=== attention相关

"num_heads": 16

1152切16个头，每头72

=== Patch相关

"in_channels": 3

"patch_size": 16

"spatial_merge_size": 2

"temporal_patch_size": 2

RGB三通道、16 × 16切patch、2 × 2合并进一个语言token、视频相邻两帧合一（图像复制一份），全套照旧

=== 位置编码

"num_position_embeddings": 2304

48 × 48的可学习位置编码码本，patch数不匹配时按位置比例线性缩放，同3.5

"initializer_range": 0.02

= 组件

== QSA 

QSA就是Qwen Sparse Attention，和DSA有着异曲同工之妙

和MoE的思路有点一样，也是要配一个小的打分器，给低维的qk压缩块打分，挑出最相关的token，主token只对选中的token算注意力分数

配上linear的GDN，这种一般叫作linear+sparse混合架构

主要的组件有 `Qwen4ExpTextQSAIndexer`和 `Qwen4ExpTextAttention`

"indexer_n_heads": 4

indexer的query头数

"indexer_kv_heads": 1

indexer的key头数，代码强制必须是1

"indexer_head_dim": 128

indexer每个q/k头的维度。校验要求主attention的rope维度（256 × 0.25 = 64）不能超过它

=== Indexer部分

参数有三部分，一个联合的qk投影，两个q和k的RMSNorm

```py
self.block_topk = self.token_budget // self.compress_ratio   # 2048 / 4 = 512
self.index_qk_proj = nn.Linear(hidden_size,
    (index_n_heads + index_kv_heads) * index_head_dim, bias=False)  # 2560 -> 640
self.q_layernorm = RMSNorm(index_head_dim)
self.k_layernorm = RMSNorm(index_head_dim)
```

"indexer_n_heads": 4

indexer的query头数

"indexer_kv_heads": 1

indexer的key头数，代码强制必须是1

"indexer_head_dim": 128

indexer每个q/k头的维度。校验要求主attention的rope维度（256 × 0.25 = 64）不能超过它

forward的过程如下：

```py
cos, sin = position_embeddings
qk = self.index_qk_proj(hidden_states)
q, k = torch.split(
    qk, [self.index_n_heads * self.index_head_dim, self.index_kv_heads * self.index_head_dim], dim=-1
)

q = self.q_layernorm(q.reshape(*hidden_shape))
q = apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)



```

1. 第一步先过映射n层，得到q和k
2. 这里hidden_shape的形状是 `hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)`，然后过一下q和的norm层

3. q上会加一个rope，从当前位置开始的，这个rope是partial rope，只加前64维

```py
k = k.reshape(*hidden_shape).squeeze(2)

# Retain group-start M-RoPE across decoding steps.
rope_dim = cos.shape[-1]
states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)

# Get pools and tails (of keys, cos, and sin) of size compress_ratio
groups, tail = prepare_compression_groups(states, attention_mask, group_size=group_size, tail=tail, **kwargs)

# Compress pools by mean -> norm -> (grouped) rope
keys, cos_groups, sin_groups = groups.split([self.index_head_dim, rope_dim, rope_dim], dim=-1)

k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
k = apply_rotary_pos_emb(
    k.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
).squeeze(2)
```

4. 把k和cos还有sin拼起来，形状是`(B,T, 128 + 64 + 64)`，压缩是按token分组的，但是M-RoPE的计算方式根据t h w来，不能根据position_id算出来系数，就跟着token走

5. 进行按照4为大小的压缩`preprare_compression_groups`，`groups`的大小是`(B,G,4,256)`（G是凑齐的完整组数），`tail`是最后一个未凑满组的候选池，形状固定是`(B,4,256)`（不足4个的槽位补0）

6. 一组是4个token，对这4个token求均值（转成32再求）然后过一次layernorm

7. 这里`cos_groups`和`sin_groups`是从4维的`groups`切出来的，形状是`(B,G,4,64)`（注意是四维，cos/sin最后一维是64）。`[:,:,0]`取的是第2维（组内4个token）的下标0，也就是每个组各自组首token的cos和sin，对所有G个组各取一个，结果形状`(B,G,64)`（所以组数那一维长度是G）

```py
if cache is not None:
    k = cache.update_compressed_states(
        k, self.layer_idx, attention_mask, seq_length, group_size=group_size, tail=tail, groups=groups
    )

# Score groups of tokens
scores = torch.matmul(q.float(), k.transpose(-1, -2).float().unsqueeze(1))
scores = scores.relu().sum(dim=-2) / math.sqrt(self.index_head_dim)

return select_compression_indices(scores, attention_mask, self.token_budget, group_size=group_size, **kwargs)
```

8. 如果有cache，会把压缩后的key接在后面

9. scores和attention稍有不同，其中 `k.transpose(-1, -2).float().unsqueeze(1)`是 `(B, G, 128) -> (B, 128, G) -> (B, 1, 128, G)` 加了一个伪头维。 然后`q`是`(B, T, 4, 128)`，最后得到的形状是`(B, T, 4, G)` 可以发现这是对每个位置计算4个头的分数，而不是针对每个头得到一个序列长度x序列长度的注意力分数，和传统的注意力乘法有所不同

10. 计算完score后过一个relu，就没有了负分，然后对头维进行求和得到`(B,T,K)`，都是正分，和也是正的。然后除上一个缩放常数$sqrt(128)$

然后这个select_compression_indices函数


```py
def select_compression_indices(
    scores: torch.Tensor,
    attention_mask: torch.Tensor,
    budget: int,
    group_size: int,
    include_tail: bool = True,
    **kwargs: Unpack[TransformersKwargs],
) -> torch.Tensor:
    """
    Select causal groups, excluding incomplete groups from the top-k selection.
    The budget counts tokens and selected groups are expanded into physical KV indices.

    With `include_tail=True`, up to `group_size-1` additional tokens are selected outside
    the token budget.

    Example with group_size=2, budget=2 and include_tail=True:
        Tokens:                     [PAD, A, B, PAD, C, D, E]
        Cumulative mask:            [0, 0, 1, 2, 2, 3, 4, 5]
        Complete groups:            [AB, CD]
        Selected group:             1 [CD]
        Valid-token ranks in mask:  [2, 3]
        Physical indices:           [4, 5]
        Tail indices:               [6]
        Final selection:            [4, 5, 6]

    Finally, we pad unavailable token selections with -1 to keep uniform shapes.
    """
    attention_mask = torch.atleast_2d(attention_mask)
    counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)

    # A jump in the counts marks a new packed sequence
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    first_group = sequence_starts // group_size

    # Only complete groups are visible
    complete_groups = query_counts // group_size

    candidates = torch.arange(scores.shape[-1], device=scores.device)
    invalid = (candidates < first_group) | (candidates >= complete_groups)
    scores = scores.masked_fill(invalid, float("-inf"))

    group_budget = budget // group_size
    groups = select_topk_indices(scores, group_budget)

    # Expand groups into valid-token ranks, preserving -1 for invalid selections
    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)

    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)

    # Optionally append the unfinished group outside the budget
    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        indices = torch.cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)

    # Convert ranks into KV indices
    return (
        torch.searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True).reshape_as(indices)
        - 1  # boundary
        + attention_mask[0, 0]  # negative prefix for static masks, zero otherwise
    )
```

11. `attention_mask = torch.atleast_2d(attention_mask)` 这个attention mask存的不是0/1，而是*有效token的累计前缀计数*，attention_mask[p]就是位置p之前的有效token数。 docstring里的例子就是这样

Tokens: [PAD, A, B, PAD, C, D, E]

Cumulative mask:            [0, 0, 1, 2, 2, 3, 4, 5]

这个tensor的形状是`(B, L+1)`

12. `counts = attention_mask[:, -(scores.shape[-2]+1):, None]`

`scores.shape[-2]=T`（query 数）。取累积 mask 的最后 T+1 项 → (B,T+1,1)。这 T+1 项正好覆盖当前 T 个 query：第一项是"第一个 query 之前的累积计数"，后面 T 项是每个 query 含自身的累积计数。末尾 None 加一维是为了后面和 (K,) 广播

13. `increments = counts.diff(dim=1)` → (B,T,1)
相邻累积计数之差 = 该 query token 是否有效：1=有效，0=pad。例子里 diff=[0,1,1,0,1,1,1]。

14. `query_counts = counts[:,1:].masked_fill(increments==0, 0)` → (B,T,1)
counts[:,1:] 是每个 query 含自身的累积有效数；把 pad 位置（increment==0）强制清 0。例子：[0,1,2,0,3,4,5]（两个 PAD 被清 0）。这就是每个 query"到目前为止看到多少个有效 token"。

15. `sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]`，这句看上去比较诡异，因为一个单一序列increments要么是0要么是1，这里是针对pack的序列设计的。query_count - 1就是这个序列起始的秩

16. 之后把前一段序列里的东西和后一段序列里的东西都mask掉
```py
invalid = (candidates < first_group) | (candidates >= complete_groups)

scores = scores.masked_fill(invalid, float("-inf"))
```

17. 选出topk个分组：

```py
group_budget = budget // group_size
groups = select_topk_indices(scores, group_budget)
```

18. 选出来后按组展开

```py
offsets = arange(gs)                                  # (4,)
indices = (groups[...,None]*gs + offsets).flatten(-2).clamp_min(-1)
```

(B,T,512,1)×4+(4,) 广播 → (B,T,512,4) → flatten → (B,T,2048)。每个选中组展开成 4 个连续秩。−1 哨兵乘 4 加偏移落在 [−4,−1]，clamp 统一回 −1。

19. 然后补上尾巴，尾巴默认都选
```py
tail = complete_groups*gs + offsets[:-1]              # (B,T,3)
indices = cat((indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1)
```

20. 对整行 mask（含负数前缀）逐 batch 行查秩 r：mask[p]=r 且 mask[p+1]>r 的位置 p 就是该秩 token 的物理下标；right=True 跳过所有等于 r 的项（含 pad 平台），−1 落到 p。
```py 
searchsorted(attention_mask, indices.flatten(1), right=True, out_int32=True)
    .reshape_as(indices) - 1 + attention_mask[0,0]
```

用一下docstring里的例子

场景：tokens [PAD, A, B, PAD, C, D, E]，物理下标 0–6，gs=2，budget=2。

累积 mask = [0, 0, 1, 2, 2, 3, 4, 5]（长度 8，mask[p] = 位置 p 之前的有效 token 数）。

#table(
    columns: 8,
    table.header([物理下标],[0],[1],[2],[3],[4],[5],[6]),
    [token],[PAD],[A],[B],[PAD],[C],[D],[E],
    [mask [p]],[0],[0],[1],[2],[2],[3],[4],
    [秩（有效序号)],[-],[0],[1],[-],[2],[3],[4]
)

例如选中组1（C,D)，尾巴补一个4，`indices = [2,3,4]`

逐个查 searchsorted(mask, r, right=True)就是返回整行第一个 >r 的位置：

- r=2：mask 里等于 2 的是下标 3、4（PAD 平台和 C 自己），第一个 >2 的在下标 5（值 3）→ 返回 5
- r=3：第一个 >3 的在下标 6（值 4）→ 返回 6
- r=4：第一个 >4 的在下标 7（值 5）→ 返回 7

然后统一做 −1 + mask[0,0]，这里 mask[0,0]=0：

`[5, 6, 7] − 1 + 0 = [4, 5, 6]`

对于−1 ：假设 budget 段里有个没选中的位置，indices 里是 −1。mask 全行 ≥0，没有比 −1 小的，searchsorted 返回 0，0−1+0=−1。

=== 嵌入attention

嵌入的部分就是通过算出来的topk来计算一个新的稀疏的attention mask 

```py
topk_indices = self.indexer(
    hidden_states=hidden_states,
    position_embeddings=position_embeddings,
    attention_mask=attention_mask,
    cache=cache,
    **kwargs,
)

attention_mask = build_attention_mask_from_topk(
    self.config,
    topk_indices=topk_indices,
    query_states=query_states,
    kv_length=key_states.shape[-2],
)
```

后续的加速就交给attention算子了

== Hyper Connection

代码里的类名是`Qwen4ExpTextGatedResidual`，下面简称GR。做的事情：残差主干不再是一条2560维的流，而是4条并联的流拼成10240维；每个子层前用一个GR把4条流混成一条2560维的输入，子层算完后按每条流各自的系数把输出加回4条流。子层（GDN、attention、MoE）本身不感知流的存在，接口还是2560进2560出。

记号：`B`=batch，`T`=序列长，`H`=hidden_size=2560，`N`=hc_count=4，`R`=hc_lowrank=320，hyper状态宽`N × H = 10240`

=== GR构造

构造代码：

```py
self.hc_count = config.hc_count # 4, 4条流
self.hidden_size = config.hidden_size # 2560
hc_hidden_size = self.hc_count * self.hidden_size # 10240
self.hc_norm = Qwen4ExpTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps) # rms_norm_eps 是 1e-06
self.input_mix_weight_down = nn.Linear(hc_hidden_size, config.hc_lowrank, bias=False)  # 10240 -> 320
self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden_size, bias=False) # 320 -> 10240
self.block_inject_weight = nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None # 10240 -> 4
```

=== forward函数

```py
def forward(
    self, hyper_input: torch.Tensor
) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
        raise ValueError(
            f"Expected {self.hc_count * self.hidden_size} hyper-connection features, got {hyper_input.shape[-1]}."
        )
    hyper_input_normed = self.hc_norm(hyper_input)
    input_mix_weight = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
    input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
    input_mix_weight = input_mix_weight.unflatten(-1, (self.hc_count, self.hidden_size))
    mixed_input = (input_mix_weight * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(
        dim=-2
    )
    if self.block_inject_weight is None:
        return mixed_input
    injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
    return mixed_input, hyper_input, injection_weights
```

第0步是要求输入维度必须是10240，加了GR之后层间传递的都是`(B,T,10240)`大小的向量，初始化是tokenizer对每个词查表后得到的2560维度向量直接复制4次。



1. 过一个hc_norm，这里是一个分组的rms_norm，形状不变。替代了原来的pre_norm

```py
hyper_input_normed = self.hc_norm(hyper_input)
```


2. down投影，生成混合权重的低秩瓶颈：

- `input_mix_weight_down(hyper_input_normed)`：`(B, T, 10240)` → `(B, T, 320)`
- `/ self.hc_count`：除以4，`(B, T, 320)`
- `F.silu`：`(B, T, 320)` 


```py
input_mix_weight = F.silu(self.input_mix_weight_down(hyper_input_normed) / self.hc_count)
```

3. up投影回全宽并sigmoid：

- `input_mix_weight_up(...)`：`(B, T, 320)` → `(B, T, 10240)`
- `torch.sigmoid`：`(B, T, 10240)`，每个元素在(0, 1)

```py
input_mix_weight = torch.sigmoid(self.input_mix_weight_up(input_mix_weight))
```

4.，`unflatten(-1, (4, 2560))`：`(B, T, 10240)` → `(B, T, 4, 2560)`。这就是读出权重：逐token、逐流、逐通道各一个值。

```py
input_mix_weight = input_mix_weight.unflatten(-1, (self.hc_count, self.hidden_size))
```

5.加权平均得到子层输入：

- `hyper_input_normed.unflatten(-1, (4, 2560))`：`(B, T, 4, 2560)`
- 和读出权重逐元素相乘：`(B, T, 4, 2560)`
- `.mean(dim=-2)`：沿流那一维取平均，`(B, T, 4, 2560)` → `mixed_input` `(B, T, 2560)`

```py
mixed_input = (input_mix_weight * hyper_input_normed.unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
```

6. 如果`block_inject_weight is None`（mixer走到这里），直接返回`mixed_input` `(B, T, 2560)`，forward结束。 (最后需要lm_head输出token的时候会把10240大小的东西转回去)

```py
if self.block_inject_weight is None:
    return mixed_input
```

7. 注入权重：

- `block_inject_weight(hyper_input_normed)`：`(B, T, 10240)` → `(B, T, 4)`
- `/ 4`、`sigmoid`、乘2：`(B, T, 4)`，每个元素在(0, 2)

每条流一个标量，一个4个。和读出权重用的是同一份`hyper_input_normed`。

```py
injection_weights = 2 * torch.sigmoid(self.block_inject_weight(hyper_input_normed) / self.hc_count)
```
8，返回三元组：

- `mixed_input`：`(B, T, 2560)`，给子层的输入
- `hyper_input`：`(B, T, 10240)`，原始未归一化的主干，留着做残差加法
- `injection_weights`：`(B, T, 4)`

```py
return mixed_input, hyper_input, injection_weights
```

这个injection_weights后续在decoder层的残差链接里会用到，因为attention层和mlp的通道都是2560，injection_weights把它们放大到10240

```py
injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
```

== PLE 

语言塔只有第二层（layer_idx=1，是一个linear_attention层）挂这个东西

主要用到两个类：

`class Qwen4ExpTextNGramEmbedding(nn.Module)` 负责把token id 哈希成查表id，然后查出n-gram embedding

`Qwen4ExpTextPLELayer` 用这份embedding做门控和dilated 卷积


简单说一下，主要流程就是得到一个每个token和自己的前1个token或者前2个token组成的2-gram，3-gram词组的一个hash值(16个)，去从`Qwen4ExpTextNGramEmbedding`的`Embedding(320001536, 160)`(整整51.2B，要知道这个模型总共参数才180B，同时要注意这是一个可学习参数)查出残差流`(B,T,16, 160)` (160就是2560/16)

之后会拿这个残差流用一种可学习门控的方式为HyperConnection的4条流限制注入多少

=== `Qwen4ExpTextPLELayer`构造

先从构造函数看一下它有什么组件


```py
self.layer_idx = layer_idx # 1
self.hidden_size = config.hidden_size # 2560
self.hc_count = config.hc_count # 4
ple_embed_dim = config.ple_embed_dim # 2560，默认等于hidden_size，要能被n_gram的总头数整除
hc_hidden_size = self.hidden_size * self.hc_count
self.ple_embedding = Qwen4ExpTextNGramEmbedding(config, ple_embed_dim, layer_idx, ple_layer_index)
conv_kernel_size = config.ple_conv_kernel_size   # 4
conv_dilation = config.ngram_size                # 3
self.short_conv_state_len = (conv_kernel_size - 1) * conv_dilation   # 9
self.key_proj = nn.Linear(ple_embed_dim, hc_hidden_size, bias=False)   # 2560 -> 10240
self.value_proj = nn.Linear(ple_embed_dim, self.hidden_size, bias=False)  # 2560 -> 2560
self.norm_key = Qwen4ExpTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=...)
self.norm_query = Qwen4ExpTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=...)
self.norm_conv = Qwen4ExpTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=...)
self.conv1d = nn.Conv1d(hc_hidden_size, hc_hidden_size, kernel_size=4,
                        groups=hc_hidden_size, dilation=3, bias=False)
```

权重形状（`nn.Linear`的weight按`(out, in)`存）：

- `ple_embedding.ngram_embedding.weight`：`(320001536, 160)`，那张大表，约51.2B参数
- `key_proj.weight`：`(10240, 2560)`，26214400
- `value_proj.weight`：`(2560, 2560)`，6553600
- `norm_key.weight` / `norm_query.weight` / `norm_conv.weight`：各`(10240,)`，Gemma风格的零初始化、按`(1 + w)`生效，分组norm（每2560一组）
- `conv1d.weight`：`(10240, 1, 4)`，40960。depthwise所以第二维是1（`in_channels / groups = 10240 / 10240`），显式零初始化

全部没有bias。另有三个`nn.Buffer`（不是参数、不训练，是确定性常量）：`layer_multipliers` `(3,)`、`ngram_heads_vocab_sizes` `(16,)`、`ngram_heads_offsets` `(16,)`。


大表行数：16个头各取一个素数词表（≥20000000的第n个素数，n按全局头号递增），首尾相接。本checkpoint（`ple_layer_index=0`）16个头的词表大小依次是20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077, 20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171，合计320001446行；向上pad到128的倍数得320001536行（多出的90行永远不会被查到的id落在有效区间内）。乘160维 = 51200245760参数，约51.2B，bf16下约95 GiB。

=== Qwen4ExpTextNGramEmbedding

这里面最重要的就是这张大表，看一下这个大表的构造

构造的那一行是`Qwen4ExpTextNGramEmbedding(config, ple_embed_dim, layer_idx, ple_layer_index)`，这里面的参数分别是

`ple_embed_dim=2560`（和hidden_size一样）

`layer_idx=1`（注入到第二层，编号为1）

`ple_layer_index=0`，表示这一层在总共的ple里是第几层，事实上ple就1层，计算方法是这样的`ple_layer_index = config.ple_layer_ids.index(layer_idx + 1) if layer_idx + 1 in config.ple_layer_ids else None`，这里的参数`ple_layer_ids = [2]`

这个组件里唯一的可学习参数是这个`self.ngram_embedding = nn.Embedding(padded_vocab_size, head_dim_per_ngram)`，计算出的方法和上面类似，维度是`(320001536, 160)`，

第1步是取前文上下文，如果没有历史就填两个eos

```py
if past_key_values is not None and past_key_values.has_previous_state(self.layer_idx, state_idx=2):
    previous_context = past_key_values.layers[self.layer_idx].conv_states[2].clone()   # (B, 2)
else:
    previous_context = input_ids.new_full((input_ids.shape[0], self.context_len), self.eos_token_id)  # (B, 2) 全eos
```

然后第2步会把历史和当前的输入拼起来，再生成移位的版本

```py
token_history = torch.cat([previous_context, input_ids], dim=-1)   # (B, 2+T)
shifted_tokens = [self._shift_right_ignore_eos(token_history, shift) for shift in range(self.ngram_size)]
```
这里`ngram_size=3`， 位移会有三个版本，分别是不移（位移为0），位移为1，位移为2

`_shift_right_ignore_eos` 是做右移、但不跨eos边界"：

```py
positions = torch.arange(seq_len, ...)
eos_positions = torch.where(token_ids == self.eos_token_id, positions, -1)
previous_eos_inclusive = torch.cummax(eos_positions, dim=1).values
previous_eos = torch.cat([eos_positions.new_full((batch_size, 1), -1), previous_eos_inclusive[:, :-1]], dim=1)
segment_start = previous_eos + 1
position_in_segment = positions.unsqueeze(0) - segment_start
source_positions = positions - shift
gather_positions = source_positions.clamp_min(0).unsqueeze(0).expand(batch_size, -1)
shifted = token_ids.gather(dim=1, index=gather_positions)
valid = (position_in_segment >= shift) & (source_positions.unsqueeze(0) >= 0)
return torch.where(valid, shifted, token_ids.new_full((), self.eos_token_id))
```

用`cummax`找出每个位置之前最近一个eos的下标（`previous_eos`，严格在当前位之前），`segment_start = previous_eos + 1`就是当前段起点，`position_in_segment`是当前位在段内的偏移。只有段内偏移≥shift、且源位置≥0（不越token_history左边界）时才取移位值，否则填eos。这样就不会跨过eos把上一段的token混进来，段首不够前文的位置用eos占位。

第3步，哈希。对2-gram和3-gram两档各算一次

```py
for ngram in range(2, self.ngram_size + 1):        # 2, 3
    start_idx = (ngram - 2) * self.heads_per_ngram  # 0, 8
    end_idx = start_idx + self.heads_per_ngram      # 8, 16
    mixed_ids = shifted_tokens[0] * self.layer_multipliers[0]
    for position in range(1, ngram):
        mixed_ids = torch.bitwise_xor(mixed_ids, shifted_tokens[position] * self.layer_multipliers[position])
    head_vocab_sizes = self.ngram_heads_vocab_sizes[start_idx:end_idx]   # (8,)
    head_offsets = self.ngram_heads_offsets[start_idx:end_idx]           # (8,)
    ngram_ids = torch.remainder(mixed_ids.unsqueeze(-1), head_vocab_sizes.view(1, 1, -1))
    blocks.append(ngram_ids + head_offsets.view(1, 1, -1))
```

- 2-gram：`mixed = (x_t × m0) ⊕ (x_{t-1} × m1)`，用头0-7
- 3-gram：`mixed = (x_t × m0) ⊕ (x_{t-1} × m1) ⊕ (x_{t-2} × m2)`，用头8-15
- `mixed_ids` `(B, 2+T)` int64；`unsqueeze(-1)` `(B, 2+T, 1)`对各头素数取模`(B, 2+T, 8)`，得到每头的桶号；加偏移变成大表全局行号

第4步，拼接、切位、查表：

```py
ngram_ids = torch.cat(blocks, dim=-1)[:, -input_ids.shape[1] :]   # (B, 2+T, 16) -> (B, T, 16)
execution_device = self.ngram_embedding.weight.device if ... != "meta" else None
return self.ngram_embedding(ngram_ids.to(execution_device)).to(ngram_ids.device).flatten(-2)
```

两档blocks沿最后一维连接成`(B, 2+T, 16)`（前8列2-gram、后8列3-gram），切掉前2个位置只留当前T个——那2个位置只是给移位提供左上下文的。查表`(B, T, 16)` → `(B, T, 16, 160)`，`flatten(-2)` → `(B, T, 2560)`

=== PLELayer.forward

```py
embeddings = self.ple_embedding(input_ids, past_key_values)                    # (B,T,2560)
key_normed = self.norm_key(self.key_proj(embeddings)).unflatten(-1, (self.hc_count, self.hidden_size))
value = self.value_proj(embeddings)                                            # (B,T,2560)
query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))
gate = (key_normed * query_normed).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)
gated_value_normed = self.norm_conv(gated_value.flatten(-2))
gated_value = gated_value.flatten(-2)
if conv_mask is not None:
    gated_value = apply_mask_to_padding_states(gated_value, conv_mask)
    gated_value_normed = apply_mask_to_padding_states(gated_value_normed, conv_mask)
output = gated_value + self._short_conv(gated_value_normed, past_key_values)
return output
```

一步一步来看，`embeddings`：`(B, T, 2560)`，`Qwen4ExpTextNGramEmbedding`查出来的n-gram特征

接下来是对于key_normed的计算，第一步的`key_proj`映射会把embedding的维度从2560映射到10240，这个维度是之前算的`hc_hidden_size = self.hidden_size * self.hc_count`， 是为了配合hyperconnection有4条流

这里的norm是一个分组的norm，注册的时候参数是这样：
`self.norm_key = Qwen4ExpTextRMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=...)`

代码是这样
```py
class Qwen4ExpTextRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hidden_size))
        self.group_size = group_size
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size}).")

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        if self.group_size is not None:
            x = x.reshape(*x.shape[:-1], -1, self.group_size)
        out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return out.flatten(-2) if self.group_size is not None else out

    def forward(self, x):
        output = self._norm(x.float())
        # Llama does x.to(float16) * w whilst Qwen4ExpText is (x * w).to(float16)
        # See https://github.com/huggingface/transformers/pull/29402
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"
```

这里weight的个数是跟着hc_hidden_size走的，每一次计算也都会先整理成4x2560再打平，乘上10240

然后第三步是value的映射，还是`(B,T,2560)->(B,T,2560)`， hyperconnection的4条流用的都是同一个value，所以维度并没有增加

第四步对query的处理，这里和key不一样：模块里只有`key_proj`和`value_proj`，没有`query_proj`，所以query不过线性投影，直接拿输入的hyper状态`hidden_states`（已经是`(B,T,10240)`）过`norm_query`再unflatten成4条流，维度变化是`(B,T,10240)->(B,T,10240)->(B,T,4,2560)`

第五步算一个gate，`gate = (key_normed * query_normed).sum(-1, keepdim=True) / sqrt(2560)`：逐流做key和query的点积（沿2560维求和），`(B, T, 4, 2560)` → `(B, T, 4, 1)`，除以$sqrt(2560)$。每条流一个标量分数，衡量PLE特征和该流当前内容的相关性

第六步是一个带符号的开方，主要为了压缩幅值，`gate.abs().clamp_min(1e-6).sqrt() * gate.sign()`：`(B, T, 4, 1)`。把大数值压缩（如100→10），让后面的sigmoid不容易饱和。注意`clamp_min(1e-6)`是在开方之前作用在`abs(gate)`上的，截断后非零项开方出来的最小值是`sqrt(1e-6) = 1e-3`（`gate`本身为0时乘`sign`结果还是0），这样做是为了避开0附近开方梯度无穷大的问题

第七步是gate和value相乘，`gated_value = torch.sigmoid(gate) * value.unsqueeze(-2)` 首先过一个sigmoid把值域改成[0,1]，形状是`(B, T, 4, 1) x (B, T, 1, 2560)` $arrow.r$ `(B, T, 4, 2560)`

`gated_value_normed = self.norm_conv(gated_value.flatten(-2))`
这个是和key query一样的分组norm，但是由于接口是打平成`4 x 2560`的所以要先flatten一下

第八步是短卷积前的一个mask：`conv_mask`不为None时，两个分支都过`apply_mask_to_padding_states`（199-208）：乘`mask[:, :, None]` `(B, T, 1)`把padding位整行置0

第九步是输出，`output = gated_value + self._short_conv(gated_value_normed, cache, **kwargs)`，把原始的gated_value(没有经过norm的归一化)，再加上一个norm后的gated_value做短卷积，这个动机主要是为了*扩大感受野，增加非线性*，但是消融后的收益并不是很大

看一下这个短卷积函数：

```py
def _short_conv(
        self, hidden_states: torch.Tensor, cache: Cache | None, **kwargs: Unpack[TransformersKwargs]
    ) -> torch.Tensor:
        # TODO: Add integration into the decode path (`update_conv1d`) so we can remove this private wrapper
        seq_len = hidden_states.shape[1]
        hidden_states = hidden_states.transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        dilation = self.conv1d.dilation[0]

        if cache is not None:
            hidden_states = cache.update_conv_state(
                hidden_states, self.layer_idx, state_idx=1, conv_kernel_size=self.short_conv_state_len
            )

        hidden_states = causal_conv1d_fn(
            hidden_states, weight, self.conv1d.bias, activation="silu", dilation=dilation, **kwargs
        )
        # Drop the previous states prepended by the cache
        if cache is not None:
            hidden_states = hidden_states[:, :, -seq_len:]

        return hidden_states.transpose(1, 2)
```

第一步是把hidden_states后两维转置一下，形状从`(B,T,10240)`转到`(B,10240,T)`，因为conv1D的输入是`(B, C_in, L_in)`，这个10240是写进参数形状的通道数，`T`也就是token个数是可变的形状

如果存在cache的话，会调`cache.update_conv_state`把当前输入和缓存里的卷积历史拼起来，并返回拼接后的完整序列`full_conv_states`（同时把末尾9个状态写回cache留给下一步用）。注意`update_conv_state`不是无条件取9个历史拼上去，具体分两种情况（见`cache_utils.py`里的`update_conv_state`）：

这个short_conv_state_len的计算方式是：

```py
conv_kernel_size = config.ple_conv_kernel_size
conv_dilation = config.ngram_size
self.short_conv_state_len = (conv_kernel_size - 1) * conv_dilation
```

其中："ple_conv_kernel_size": 4，"ngram_size": 3，所以这个short_conv_state_len是9

第一种是首次prefill（还没有历史状态）：只有当`T < 9`时才在左边补`9 - T`个0凑到9个位置，若`T >= 9`则完全不补零、长度就是`T`（但写回cache的仍是末尾9个状态）。第二种是非首次（decode或后续prefill分块）：把cache里存的上一步末尾9个状态和当前`T`个token直接`cat`起来，返回长度是`9 + T`。

这里`update_conv_state`并不会把序列统一切成`short_conv_state_len + seq_len`的长度，返回的就是上面说的`full_conv_states`。真正保证“卷积左边有9个前置位置”的是下面`causal_conv1d_fn`里的`F.conv1d(..., padding=9)`：它在传入序列的左右两边各pad 9个0再卷积，这样输出第`j`个位置（`0 <= j < L_in`）对应的输入下标恰好是`j`、`j-3`、`j-6`、`j-9`（越界处用刚pad的0）。随后`_short_conv`里注释`# Drop the previous states prepended by the cache`下面那句`hidden_states[:, :, -seq_len:]`用的`seq_len`是函数开头保存的*原始输入长度`T`*，把前面历史状态对应的那部分输出切掉，只留下当前`T`个位置的结果

之后会做一个conv1d，这个conv1d的参数是：
```py
self.conv1d = nn.Conv1d(
    hc_hidden_size,
    hc_hidden_size,
    kernel_size=conv_kernel_size,
    groups=hc_hidden_size,
    dilation=conv_dilation,
    bias=False,
)
```

这个算子的形状是`(Cout, Cin/g, k)`，也就是`(10240, 1, 4)`

但是并没有直接调用这个算子，而是写了一个短卷积函数去调用weight

```py
@use_kernel_func_from_hub_with_fallback("causal_conv1d_fn", "causal_conv1d")
def causal_conv1d_fn(
    hidden_states: torch.Tensor,
    weight: nn.Parameter,
    bias: nn.Parameter | None = None,
    activation: str | None = None,
    dilation: int = 1,
    **kwargs,
):
    _, hidden_size, seq_len = hidden_states.shape
    padding = (weight.shape[-1] - 1) * dilation

    out = F.conv1d(
        hidden_states.to(weight.dtype),
        weight=weight.unsqueeze(1),
        bias=bias,
        padding=padding,
        groups=hidden_size,
        dilation=dilation,
    )[:, :, :seq_len]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)
```

这个padding是左右padding 各9个， dilation表示卷积不再作用于连续的位置，而是每隔dilation，总计kernel个，作为一个卷积，在这里kernel=4，dilation=3

注意`causal_conv1d_fn`内部的`seq_len`是重新从传进来的张量读的（`_, hidden_size, seq_len = hidden_states.shape`），所以它是拼接/补齐之后的长度`L_in`（非首次decode时确实是`origin_seq_len + 9`，但首次prefill且`T >= 9`时就是`T`本身），它先做`[:, :, :seq_len]`把右边多出来的pad切掉。回到`_short_conv`后，如果开了cache还会按函数开头记下的原始长度`T`再切一次最后`T`个位置：

```py
if cache is not None:
    hidden_states = hidden_states[:, :, -seq_len:]
```

短卷积结束后过了一个silu函数
```py
if activation is not None:
    out = ACT2FN[activation](out)
```

这让累加的修正值里的负数被大幅衰减到0附近（注意SiLU不是ReLU，不会把负数严格清零：负数区最小值约为-0.278，在x≈-1.278处），同时增加了非线性

但我个人觉得norm+silu的配置，最后又是作为一个类似残差的东西加在原有的value值上，本身就是很压缩其作用的



= 拼接

= 优化器

这里有个新的修改，就是加入了Muon，最先应该是kimi开始用的

Muon的具体算法如下，首先优化的目标必须是一个矩阵形状的权重（比如attention 的qkvo的投影）

设有一个隐藏层权重$W$，形状为$(n, m)$

*初始化阶段*：和$W$同形状的动量缓冲$B$，初始全0。对比Adam要存两份状态（一阶动量m和二阶动量v），Muon只存1份，所以省显存

*每个训练步*： 拿到反向传播算出来的梯度$G$(形状和$W$一样，走5步流水线)

1. $B_t = mu B_(t - 1) + G_t$ 动量累积

2. $N_t = G_t + mu B_t$ Nesterov动量, 再多探一步

3. $O_t = "NS5"(N_t)$归一化+5次Newton-schulz迭代

4. $W_t = W_(t - 1)(1 - eta dot lambda) - eta dot gamma dot O_t$ 其中$gamma = 0.2 dot sqrt(max(m, n))$, $lambda$是解耦weight decay 


这个Nesterov动量主要就是提升了新动量的话语权，例如$mu = 0.95$

普通动量的新梯度和历史梯度的比值是：$1:0.95 approx 1.05:1$
Nesterov的比值是：$1.95:0.9025 approx 2.16:1$

```py
def newtonschulz5(G, steps=5, eps=1e-7):
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= (X.norm() + eps)          # ② Frobenius归一化：保证所有奇异值≤1
    if G.size(0) > G.size(1):
        X = X.T                    # 保证"宽≥高"，让A=X@X.T是小方阵，省算力
    for _ in range(steps):         # ③ 这就是那5步
        A = X @ X.T
        B = b*A + c*A@A
        X = a*X + B@X
    if G.size(0) > G.size(1):
        X = X.T
    return X
```

归一化：$||X||_2 lt.eq ||X||_(2,F)$，所有奇异值都会落到[0,1]以内

任何*奇多项式*作用在矩阵上等于作用在奇异值上
```
p(X) = aX + b(XXᵀ)X + c(XXᵀ)²X = U·p(Σ)·Vᵀ
```

我们希望得到$U V^top$，所以这个奇多项式就需要把所有奇异值往1去拉

我们用两套系数去看一下这个奇多项式五步会如何拉动奇异值

取 `G = diag(2, 0.05)`。归一化后 $(sigma_1, sigma_2) = (0.999688, 0.024992)$。我逐步实算的两条轨迹：

然后 `baseline (2, −1.5, 0.5)`：满足 p(1)=1 且 p'(1)=0，所以 σ=1 是稳定不动点、附近二次收敛：大σ一步就钉死在 1。但 p'(0)=2，小σ每步只翻一倍，0.025 起步 5 轮才爬到 0.69，病态矩阵根本不够用。

第二个是调整后的对照组：`tuned (3.4445, −4.7750, 2.0315)`：博客的调参目标是最大化 p'(0)=a（小σ起步涨得快），约束是反复复合后轨迹始终落在 [0.7, 1.3] 区间内不发散。代价是 p(1)=0.701≠1，大σ不再收敛，而是在 0.70↔1.11 之间有界振荡。5 步后两个σ都落在 1 的 ±30% 内。

表格如下：

#table(
    columns: 5,
    table.header([迭代],[tuned $sigma_1$], [tuned $sigma_2$], [baseline $sigma_1$], [baseline $sigma_2$]),
    [1],[0.7012],[0.0860],[1.0000],[0.0500],
    [2],[1.1134],[0.2932],[1.0000],[0.0997],
    [3],[0.7204],[0.8941],[1.0000],[0.1980],
    [4],[1.0904],[0.8276],[1.0000],[0.3845],
    [5],[0.6968],[0.9327],[1.0000],[0.6879]
)

千问的更新方式和原始版本有区别，大概是每一轮都用了不同的多项式系数

然后是更新步：

原版只有这一步`W_t = W_{t-1} − η_t·O_t`

然后在大模型上权重会无界漂移，所以加了一个weight decay上去

`W_t = W_{t-1} − η_t·(O_t + λ·W_{t-1})`，和AdamW的思路一样，正则化项不能被混入梯度

整理后的形式就是`W_{t-1}·(1 − η_t·λ) − η_t·O_t`

然后对于$gamma = 0.2 times sqrt(max(m, n))$，需要拆成两部分来看

第一个是$sqrt(max(m, n))$

按照Muon的计算，更新的矩阵$"RMS" = sqrt(1 / max(n, m))$

计算方法如下，设$O = U V^top $，设$n gt.eq m$，满秩 r=m

$
O_(i,j) &= sum_k U_(i,k) V_(k, j) \
"RMS"^2 &= (1 / (m n)) dot sum_(i,j) sum_k U_(i,k)^2 V_(k,j)^2 \
&= (1 / (m n)) dot sum_k (sum_i U_(i,k)^2) (sum_j V_(k,j)^2)
$

这里面均方根的平方就是均方，平方的均值

U、V 是正交阵，*每列平方和恰为 1*，所以两个括号都是 1：

$"RMS"^2 = 1/(m n) sum_k 1 = m/(m n) = 1/n = 1/max(m,n)$

同一个学习率，在不同形状的矩阵上实际步长天差地别。 

dense MLP 矩阵 max(A,B) 很大 → 更新 RMS 极小 → 该层学不动，容量受限；
GQA/MLA 里把每个 KV head 当独立小矩阵 → max(A,B) 很小 → 更新 RMS 极大 → 训练不稳。

乘上$sqrt(max(m, n))$把这个影响抵消

第二步是0.2： 

抵消完形状，RMS恒为1

Muon 只管矩阵参数，embedding、LM head、RMSNorm 这些非矩阵参数仍归 AdamW 管，目标是两组参数共用同一套 η 和 λ，不用分别调参

$beta_1 < beta_2$ 和 $epsilon > 0$通常比较小，经验观测在$0.2 ~ 0.4$

#table(
    columns: 7,
    table.header([锚定RMS],[0.05],[0.1],[0.2],[0.4],[0.8],[Adam 基线]),
    [val loss],[3.503],[3.374],[*3.325*],[*3.314*],[3.543],[3.679]
)

0.2 和 0.4 明显最好且彼此接近，选了 0.2。*Muon 可以直接复用为 AdamW 调好的学习率和 weight decay*


所以最后的更新是`W_t = W_{t-1}·(1 − η·λ) − η·γ·O_t`

然后说一下qwen的改动，首先是把5步迭代改成了8步迭代，每一步用Polar Express来调动系数，而不是直接取好一个全局的系数

` X /= (X.norm() + eps)` 归一化的参数也改成了1e-14


然后是用muon的参数还有用adam优化器的参数

#table(
    columns: 3,
    table.header([参数],[优化器],[报告给的理由]),
    [attention q/k/v/o 投影、GDN 输入/输出投影、routed+shared experts 的 fc1(是up和gate，会拆开来算)/fc2、n-gram 层的 K/V 投影],[Muon],["真正充当线性映射的二维权重"],
    [input embedding、输出头],[AdamW],[沿用管理],
    [*MoE router*],[*AdamW*],[Muon 加剧早期训练波动、 destabilize router；中后期虽稳但无显著收益。解释：router 每个输出维对应一个专家的打分，维度间基本独立，没有共享线性结构可供正交化利用],
    [GR 的两个低秩投影],[AdamW],[形状过于细长（very elongated）],
    [attention 输出门、GDN z门控投影],[AdamW],[消融显示 AdamW 持平或略好],
    [GDN decay/beta 投影],[Adam],[每 head 输出一个标量，本质是向量，正交化无意义],
    [n-gram embedding 表],[Adam(无weight decay)],[单独处理]
)

 router 这条和 Moonlight 形成对照：Moonlight 的 SVD 熵分析说 router 权重从 Muon 受益最明显。两家结论相反，说明"哪些矩阵该正交化"仍是架构相关的经验问题，不是定论。


第三点是把权重分开，之前权重是一个映射层直接出qkv（以及GDN的输入投影、SwiGLU的fc1），但是正交化的时候不能把这个拼接的大投影矩阵整体正交化（会把不相关子块的奇异方向混在一起，而且`gamma`里的形状`max(A,B)`也会按拼接后的错误形状去算），而是先拆开来各自做NS迭代再拼回原布局。具体拆法报告里写了：qkv和GDN的输入投影是按每个head的粒度拆（不只是简单拆成q、k、v三大块），fc1拆成gate和up两半

= 拼接

每一层是HyperConnection（GatedResidual）+linear/sparse attention + HyperConnection + MoE的拼接 

更细致来说

进去的token会复制成4条流，变成`(B,T,10240)`

第二层（PLE注入的层），这个流在进去的时候会和hidden_states发生一次直和

```py
if self.ple is not None:
    hidden_states = hidden_states + self.ple(
        hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs
    )

```

过一次HyperConnection，得到变量
- hidden_states: (B,T,2560)
- hyper_input: (B,T,10240)  
- injection_weights: (B,T,4)

```py
hidden_states, hyper_input, injection_weights = self.attn_hyper_connection(hidden_states)
```

可以发现这里变量有点混用，之前hidden_states都是`(B,T,10240)`的大小，之后为了塞给attention变成了`(B,T,2560)`

之后会根据层的类型过linear attention或者sparse attention

```py
if self.layer_type == "linear_attention":
    hidden_states = self.linear_attn(hidden_states, cache=cache, attention_mask=conv_mask, **kwargs)
else:
    hidden_states, _ = self.self_attn(
        hidden_states,
        position_embeddings,
        attention_mask=attention_mask,
        cache=cache,
        **kwargs,
    )
```

残差连接的部分就是：

```py
injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
hidden_states = hyper_input + injection.flatten(-2)
```

- `hidden_states.unsqueeze(-2)`：`(B, T, 2560)` → `(B, T, 1, 2560)`
- `injection_weights.unsqueeze(-1)`：`(B, T, 4)` → `(B, T, 4, 1)`
- 相乘：`(B, T, 4, 2560)`，同一份子层输出广播到4条流，各乘各的标量
- `flatten(-2)`：`(B, T, 4, 2560)` → `(B, T, 10240)`
- 加`hyper_input`：`(B, T, 10240)`

MoE的部分也类似

```py
hidden_states, hyper_input, injection_weights = self.mlp_hyper_connection(hidden_states)
hidden_states = self.mlp(hidden_states)

injection = hidden_states.unsqueeze(-2) * injection_weights.unsqueeze(-1)
hidden_states = hyper_input + injection.flatten(-2)
```

等到了需要汇总回2560的时候，在`Qwen4ExpTextModel`中注册了一个`self.hyper_connection_mixer = Qwen4ExpTextGatedResidual(config, use_combine=False)`

这个分支会走完低秩混合作为权重和原始输入相乘后直接加权平均的那条路，直接获得`(B,T,2560)`的tensor

之后会过交叉熵去预测next token





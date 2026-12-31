#import "../template/template.typ": *

#show: docstyle

= Qwen/Qwen3.5-397B-A17B

#link("https://huggingface.co/Qwen/Qwen3.5-397B-A17B")[huggingface: Qwen/Qwen3.5-397B-A17B]

= 参数

== 语言部分 

=== token相关

特殊编码的位置进行了一个大换

"image_token_id": 248056

image的占位符，后续会被真实的图片token替换掉

"video_token_id": 248057

video的占位符，后续会被真实的video token 替换掉

"eos_token_id": 248044

EOS token的id

在Qwen2的时候就没有bos了，之前填过的只是占位符，这里彻底不填了


"vision_start_token_id": 248053

"vision_end_token_id": 248054

标记vision部分的开始和结束，模态类型是文本    

"vocab_size": 248320

总词数，扩张了很多

=== attention相关

有一个很长的layer_types，里面写了每一层的类型，实际上是每四层里前三层是linear_attention，第四层是full_attention

"attention_bias": false

attention的projection权重不带bias参数

"attn_output_gate": true

Qwen3Next引入的，在`Qwen3NextAttention`里，o_proj之前会乘上一个可学习的门控

"head_dim": 256 

显式指定注意力维度，和后面的rope用多少比例有关

"num_attention_heads": 32

attention头数，这里是query的头数

"num_key_value_heads": 2

这里是key和value的头数，比例到了16:1

=== linear attention相关

"linear_conv_kernel_dim": 4

把token进行短卷积的长度（一个小窗口里融合自己之前的token的信息）

"linear_key_head_dim": 128

key的head dim

"linear_num_key_heads": 16,

key的head数，query的head数和key一样（都是16）；v那边有64个头，q、k会按组对齐到v的头上（1个qk头管4个v头）

"linear_num_value_heads": 64,

value的head数
        
"linear_value_head_dim": 128,

value的head dim

"mamba_ssm_dtype": "float32"

计算ssm的时候精度调高一点，强制全程float32

=== FFN 和 MoE 相关

"hidden_act": "silu" 

SwiGLU的经典激活函数

"moe_intermediate_size": 1024

每个专家的中间层

"shared_expert_intermediate_size": 1024

Qwen3Next 把shared expert加回来了


"num_experts": 512,

"num_experts_per_tok": 10

512个专家，每个token路由10个，再加一个shared expert，所以每个token会激活11个专家（官方口径 10 routed + 1 shared，`num_experts_per_tok`不含shared）

"router_aux_loss_coef": 0.001 

moe 平衡性loss前面的权重

=== "hidden_size": 4096

语言部分 token维度


=== "initializer_range": 0.02

权重初始化标准差范围，也就是每一个参数在训练时初始化是从$N(0, 0.02)$里采样得到的

===  "max_position_embeddings": 262144

训练时见过的最大position embedding数量

=== mtp 

"mtp_num_hidden_layers": 1

1 层mtp

"mtp_use_dedicated_embeddings": false,

和主干用一样的token_embedding和lm_head

=== rope相关


"rope_parameters": {
    "mrope_interleaved": true,
    "mrope_section": [
        11,
        11,
        10
    ],
    "rope_type": "default",
    "rope_theta": 10000000,
    "partial_rotary_factor": 0.25
}

rope 只有full attention的时候要用，所以这里的factor也就计算在full attention的head_dim上，`256 / 4 = 64`，然后因为rope是两两配对，所以section的部分加起来也是32

排布是interleaved，和qwen3vl的排法一样，先T再H再W

=== norm相关

"rms_norm_eps": 1e-06

=== "num_hidden_layers": 60

语言塔有60层

=== "tie_word_embeddings": false

lm_head和token_embeddings不是同一块权重

== 视觉部分

和Qwen3 VL几乎一模一样，只不过把deepstack的参数全部清除，不再使用这个通路了（……）

=== "depth": 27

27层siglip经典配置

=== 视觉FFN 

"hidden_act": "gelu_pytorch_tanh"

激活函数是tanh拟合的gelu

"intermediate_size": 4304

中间层维度

=== token维度


"hidden_size": 1152,

视觉token维度1152

"out_hidden_size": 4096,

语言token维度4096

=== attention相关

"num_heads": 16

1152切成16个头，每个头是72

=== Patch相关

"in_channels": 3

RGB 3 通道

"patch_size": 16,

图像按照`16 x 16`切成小块

"spatial_merge_size": 2,

token按照`2 x 2`的 patch方格的block-major排列到一起，同时这`2 x 2`个patch也会进入到同一个语言的token里

"temporal_patch_size": 2

视频的两帧相邻patch合并成一个token，如果是图像就复制一份

=== 位置编码

"num_position_embeddings": 2304

这是一个可学习的位置编码的码本大小，是`48 x 48`，如果patch数多了（或者少了），会根据patch的位置来线性缩放这些位置编码


= 组件

== 语言部分 

基本和Qwen3Next一样，多了一些MTP的参数

重复的部分也提一遍，重新复习一下

=== MTP 

MTP就是Multi Token Prediction， 训练时主模型在位置 i 输出隐状态 h_i(预测 token i+1);MTP 模块取 h_i 和 token i+1 的 embedding(h_i 是用来预测 token i+1 的那个隐状态，配的正是 token i+1 自己),各自 norm 后拼接、过 fc,进这层 MoE decoder,再 norm、用共享 lm_head 出 logits——预测的是 token i+2。训练时它是额外的密集监督信号(每个位置同时学两个未来 token)。

每个MTP层长得和普通的decoder layer一样（在这里就1层）

vllm里的推理投机前向长这样

定义的组件如下
```py
self.num_mtp_layers = getattr(config, "mtp_num_hidden_layers", 1)
self.embed_tokens = VocabParallelEmbedding(vocab_size, hidden_size)
self.fc = ColumnParallelLinear(hidden_size * 2, hidden_size, ...)   # 融合投影
self.layers = ModuleList(Qwen3_5DecoderLayer(vllm_config,
                        layer_type="full_attention", ...)          # 复用主模型的 decoder 层
                        for idx in range(self.num_mtp_layers))
self.norm = Qwen3_5RMSNorm(hidden_size)
self.pre_fc_norm_hidden    = Qwen3_5RMSNorm(hidden_size)   # target 隐状态先归一化
self.pre_fc_norm_embedding = Qwen3_5RMSNorm(hidden_size)   # embedding 先归一化
```

使用方法是

计算预测的token的embedding `inputs_embeds = self.embed_input_ids(input_ids)`，过一个norm

然后和用于预测这个token的hidden state（也过norm），拼起来后，过一个`(2 x hidden_size, hidden_size)`的线性层

之后这个hidden_size大小的新特征过一遍多出来的MTP层，然后过一个norm，然后出一个预测结果

训练的时候可以作为辅助loss，不训练的时候作为投机预测，投机预测的方法是，比如 t1是“你”，是真实预测，t2是草稿预测出了“好”

然后t1会和预测的t2一起进推理，现在t2可能会预测出t3“呀”，但是如果t1预测出的不是“好”，而是别的，那么错误的“好呀”会被一起丢掉。换成[“你”，“的”]
```py
def forward(self, input_ids, positions, hidden_states, ..., spec_step_idx=0):
    inputs_embeds = self.embed_input_ids(input_ids)
    inputs_embeds = self.pre_fc_norm_embedding(inputs_embeds)
    hidden_states = self.pre_fc_norm_hidden(hidden_states)
    hidden_states = torch.cat([inputs_embeds, hidden_states], dim=-1)  # [emb ; h]
    hidden_states = self.fc(hidden_states)                             # 2H -> H
    current_step_idx = spec_step_idx % self.num_mtp_layers             # 多层按 draft 步轮换
    hidden_states, residual = self.layers[current_step_idx](positions, hidden_states, residual)
    hidden_states, _ = self.norm(hidden_states, residual)
    return hidden_states
```

=== RMSNorm 

两个要点都是从Gemma来的，一个是weight是0初始化，乘的时候要+1，一个是先再float32做乘法再转回原来的精度（大部分是bfloat16）

```py
class Qwen3NextRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float())
        # Llama does x.to(float16) * w whilst Qwen3Next is (x * w).to(float16)
        # See https://github.com/huggingface/transformers/pull/29402
        output = output * (1.0 + self.weight.float())
        return output.type_as(x)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.eps}"
```

=== Full Attention

正常GQA，query和kv比例16:1

q_proj和k_proj后加qk_norm，防止分数过大导致错误溢出炸精度

同时q_proj会拓宽一倍、多输出一份gate分量（不是单独一个gate_proj），计算`torch.sigmoid(gate)`，乘到`attention_output`上，再过`o_proj`

补充RoPE是interleaved的，同时只有64维用了RoPE(head_dim是256），剩下部分没改

注意只有Full Attention才会用RoPE

=== Gated Delta Net(Linear Attention)

通过一些映射权重获得 q,k,v , z(门控用)，b,a

在后面用到的beta是`b.sigmoid()`

后面用到的alpha（代码里叫g）实际是`-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias) `，其中softplus是$ln(1 + e^x)$，式子总体是一个负值

后面会对这些值进行exp，得到的是正的且小于1的系数

Gated Delta Net的计算公式是：

$S_t = alpha_t S_(t - 1)  + beta_t (v_t - alpha_t S_(t - 1) k_t)k_t^T$ 

第一步是qkv做一个窗口为4的短卷积，混合上自己之前token的权重

推理的话直接代入公式算，输出是 $q_t^T S_t$

训练的话按照chunk切分减少反向传播链条的长度，比较复杂，大致思路是把
$S_t = alpha_t S_(t - 1)  + beta_t (v_t - alpha_t S_(t - 1) k_t)k_t^T$ 

证明可以转化成这种形式

$
  S_t = d_t S_0 + sum_(s lt.eq t ) (d_t / d_s) dot xi_(s) k_s^T
$ 

就变成了对每个位置的累加，但是这个系数需要一次矩阵求逆，复杂度并不低$O(C^3)$，所以就切成64大小的小块去做，最后的反向传播链条长度是$T / 64$，其中$T$是序列长度

最后输出会过一下z主导的门控，过的方法是rmsnorm的输出乘一下 silu(z)

最后过`out_proj`



== 视觉部分

Qwen3VL大书特书的deepstack被放弃了

=== LayerNorm 

两个可学习参数的LayerNorm

=== 普通FFN 

激活函数是`gelu_pytorch_tanh`

中间维度4304

=== 全注意力

普通MHA， qkv的头都是16，head_dim是72

2D RoPE会在注意力的时候只需要计算`72 / 4 = 18`个freqs，因为有两个坐标（H和W）会各占掉36（18的两倍，RoPE两两配对）的位置

=== 按照分辨率缩放的可学习编码

大小只有`48x48`，但是可以缩放，系数就是当前patch在当前图像里的位置比例乘上48后和前后整数的差

=== PatchMerger 

视觉层和语言层的通路，首先会逐Patch做一次LayerNorm 

然后一个维度不变的Linear（4倍单patch的vision token维度），一个gelu，一个输出维度和语言token相等的Linear，正式进入语言层填入image或者video的占位符

= 拼接

视觉部分是：

PatchEmbed->

27个block，每个是

LayerNorm->Attention(普通MHA) -> LayerNorm -> 普通MLP（激活函数gelu_pytorch_tanh， 隐藏层1152，中间层4304，没有什么整数倍数关系）

最后主干会过一个PatchMerger(先layernorm，再MLP+GELU+MLP到语言层维度，主干的layernorm 逐patch归一化)

语言部分是：

经过60层的DecoderLayer，每一层是

RMSNorm-> Full Attention(若层数从0计数模4余3，交错mrope + qk norm + out_proj前的gate)/Linear Attention（若层数从0计数模4余0、1、2，映射q k v b a z， z作为门控，有一个4窗口短卷积，后续训练会分块解方程，输出过一次门控） ->残差流加和一下 -> RMSNorm -> Qwen3NextMoeSparseMoeBlock （Router + Experts + Shared Expert) -> 残差流加一下

最后过一个RMSNorm，交叉熵出文本

如果有MTP，那么会把最后一个token的hidden_state，新token的embedding，做RMSNorm后合并为一个token的大小，让和DecoderLayer的同一层出一个草稿token，训练是会用i+2位置的token作为辅助loss

= 计算题

设 d = hidden_size = 4096。60 层里 45 层 GDN、15 层 full attention（layer_types 每 4 层一组 3 + 1，官方卡上写的 hidden layout 是 $15 times (3 times "GDN -> MoE" -> 1 times "Gated Attention -> MoE")$），两种层的账要分开算

== 语言塔总参数量

*Full attention（15 层）*：q 出来 $32 times 256 = 8192 = 2d$ 宽，为了塞 out gate 拓宽两倍到 $16384 = 4d$；k、v 因为 GQA（2 个 kv head）只有 $2 times 256 = 512 = d/8$ 列，各 $d^2/8$；o_proj 接的是 $8192 = 2d$ 宽的输入，$2d^2$；再补 q_norm + k_norm 各管一个 head_dim，$2 times 256 = 512$

$4d^2 ("q + gate") + 2 times d^2/8 ("k + v") + 2d^2 ("o") = 6.25d^2 + 512 = 104,858,112$

*GDN（45 层）*：进项是 in_proj_qkvz 一块 $20480 times d$ 的矩阵（q、k 各 $16 times 128 = 2048 = d/2$，v、z 各 $64 times 128 = 8192 = 2d$），$5d^2$；in_proj_ba 出 $2 times 64 = 128$ 行（b、a 每个 value head 一份），$128d$；出项 out_proj 接 $8192 = 2d$ 宽，$2d^2$。零碎：depthwise 的 conv1d 权重 $[20480, 1, 4]$ 共 $81,920$（q、k、v、z 全宽 $20480$ 过短卷积），A_log 和 dt_bias 各 64，RMSNormGated 128（按 value head_dim 算）

$7d^2 + 128d + 82,176 = 118,046,976$

GDN 还是比 full attention 厚 13M，和 Next 那边一样的结论：linear attention 省的是 KV cache 和注意力的计算量，参数反而多一点点

*MoE（每层都有）*：router 一块 $[512, d]$，$512d = 2,097,152$；512 个 expert，每个标准 SwiGLU，intermediate $1024 = d/4$，$3 times d/4 times d = 3/4 d^2 = 12,582,912$，复制 512 遍就是

$384d^2 = 6,442,450,944$

shared expert（"shared_expert_intermediate_size": 1024）同款 $3/4 d^2$，再加 shared_expert_gate 一条 $d$。MoE 合计

$384.75d^2 + 513d = 6,457,135,104$

expert 一项占单层参数的约 $98%$。512 个 expert 总宽 $512 times 1024 = 524,288 = 128d$，和 Next 一模一样的"总宽是 hidden_size 的 128 倍"，只是 d 翻倍后专家也跟着全部变胖：单个 expert $12.6 "M"$（Next 是 3.1M）

*两个 Norm*：$2d = 8,192$

每层合计：full attention 层 $391d^2 + 515d + 512 = 6,562,001,408$，GDN 层 $391.75d^2 + 643d + 82,176 = 6,575,190,272$。60 层一共

$15 times 6,562,001,408 + 45 times 6,575,190,272 = 394,313,583,360$

零碎部分：

最后一层 Norm $4096$

一个 token_embedding，一个 lm_head（"tie_word_embeddings": false 所以是两份）：$4096 times 248,320 times 2 = 2,034,237,440$——词表从 Qwen3 的 151,936 扩到 248,320，光这两份大表就比 235B 的多出 $approx 0.79"B"$

语言塔总计 $396,347,824,896$，约 396.3B

== 语言塔激活参数量

每个 token 每层只走 10 个 routed expert，稀疏度 $10/512 approx 2%$（和 Next 相同，235B 是 $1/16$，Mixtral 是 $25%$）；但 mixer、shared expert、router、Norm 谁都要过

*每层激活*：full attention 层 = attention $6.25d^2 + 512$ + router $512d$ + 10 个 expert $7.5d^2$ + shared expert $3/4 d^2$ + gate $d$ + Norm $2d$ $= 14.5d^2 + 515d + 512 = 245,379,584$，占该层参数的 $approx 3.7%$

GDN 层 $= 15.25d^2 + 643d + 82,176 = 258,568,448$，占 $approx 3.9%$

60 层一共

$15 times 245,379,584 + 45 times 258,568,448 = 15,316,273,920$

加上每个 token 必走的零碎（两份大表 + 最后一层 Norm）

$15,316,273,920 + 2,034,241,536 = 17,350,515,456 approx 17.35"B"$

这就是 "A17B" 的账本，激活只有总量的 $approx 4.4%$。注意这次的官方口径把两份大表也算进了激活——Next 的"A3B"是砍掉 embedding 后的 $approx 3.3"B"$，这里若同样砍掉只剩 $approx 15.3"B"$，对不上 17，说明这次是带着大表四舍五入的。图文请求还要加上全激活的视觉塔 $0.46"B"$，一次图文请求实际走 $approx 17.8"B"$。当然和所有 MoE 一样：512 个 expert 谁都可能被路由到，全得常驻显存，实际要装的是下面算的 403B

== KV cache 和 GDN 状态

这才是混架构真正的卖点，bf16（2 字节一个数）算账：

*full attention 层（15 层）*：K、V 各 $2 times 256 = 512$ 列，一层一个 token $2 times 512 times 2 = 2 "KB"$，15 层一个 token $30 "KB"$，随上下文线性涨

*GDN 层（45 层）*：不存 KV，存固定大小的 recurrent state，一层 $[64, 128, 128] = 2^20$ 个数，恰好 $2 "MB"$，45 层 $90 "MB"$，和上下文多长完全无关（config 里 "mamba_ssm_dtype": "float32" 把计算强制成 fp32，若状态也按 fp32 存则翻倍成 $180 "MB"$；另有 conv state 每层 $20480 times 3$ 个数即 $120 "KB"$，45 层约 5.3 "MB"，先忽略）

对比：如果 60 层全是 full attention，一个 token $120 "KB"$，262,144 的上下文要恰好 $30 "GiB"$；现在是 $30 "KB" times 262,144 = 7.5 "GiB"$ 加上固定的 $90 "MB"$，约 $7.6 "GiB"$——比例不多不少就是 $15/60 = 1/4$，把 3/4 的层换成 delta net 落到实处就是这个 1/4

回本点：GDN 的固定开销 $90 "MB"$，每 token 省下 $120 - 30 = 90 "KB"$，$90 "MB" div 90 "KB" = 1024$，恰好 1024 个 token 回本，之后全是赚的；YaRN 外推到官方说的 1,010,000 上下文时，全 full 版要 $approx 115.6 "GiB"$，混架构只要 $approx 28.9 "GiB" + 90 "MB"$

== 视觉塔

Qwen3-VL 那本的账直接抄，减去 deepstack。27 个 block 每个 $15,239,504$（attention $4d_v^2 + 4d_v = 5,313,024$ + SwiGLU MLP $9,921,872$ + 两个 LayerNorm $4,608$，$d_v = 1152$）；PatchEmbed 的 Conv3d 带 bias：$1152 times 3 times 2 times 16 times 16 + 1152 = 1,770,624$；可学习位置编码 $2304 times 1152 = 2,654,208$；一个主干 PatchMerger $40,119,040$

视觉塔合计

$411,466,608 + 1,770,624 + 2,654,208 + 40,119,040 = 456,010,480 approx 0.456"B"$

恰好等于 Qwen3-VL 视觉塔的 $576,388,336$ 减去三个 deepstack merger 的 $120,377,856$——deepstack 拆除工程一分不差，除此之外连 Conv3d 的 bias 都原样保留

== 对官方

$396,347,824,896 ("语言塔") + 456,010,480 ("视觉塔") + 6,595,568,128 ("MTP") = 403,399,403,504$

HF 页面给这个仓库标的参数总数是 403B，对上了。三项里前两项刚算过，第三项 $6,595,568,128 approx 6.6"B"$ 是 checkpoint 里附带的 MTP 模块：fc 一块 $2d^2 = 33,554,432$（把 $["emb ; h"]$ 拼回 hidden_size），一层照抄主干的 full attention decoder layer（attention + MoE + 两个 Norm）$6,562,001,408$，再加三个 norm $12,288$；"mtp_use_dedicated_embeddings": false，embedding 和 lm_head 都用主干的，MTP 自己不带大表——不过它比 Next 的 MTP（1.65B）厚得多，因为 decoder layer 里的 MoE 也被整套照抄了进来。名字里的 "397B" 数的是语言塔加视觉塔 $396.8"B"$ 四舍五入，和 Next 的 79.7B -> 80B 一个路数；bf16 下整个 checkpoint $times 2 = 806,798,807,008$ 字节 $approx 751 "GiB"$


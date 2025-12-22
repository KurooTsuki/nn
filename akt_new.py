#改了之后的,用了folibi的

import torch
from torch import nn
from torch.nn.init import xavier_uniform_
from torch.nn.init import constant_
from torch.nn.init import xavier_normal_
import math
import torch.nn.functional as F
from enum import IntEnum
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ===== 新增：FoLiBi slopes 计算函数 =====
def get_folibi_slopes(n_heads):
    """
    计算 FoLiBi 的 slopes: m_h = 2^(-8/H * h)
    Args:
        n_heads: 注意力头数
    Returns:
        slopes: [n_heads] 的 Tensor
    """

    def get_slopes_power_of_2(n):
        start = 2 ** (-(2 ** -(math.log2(n) - 3)))
        ratio = start
        return [start * (ratio ** i) for i in range(n)]

    if math.log2(n_heads).is_integer():
        return torch.Tensor(get_slopes_power_of_2(n_heads))
    else:
        closest_power_of_2 = 2 ** math.floor(math.log2(n_heads))
        slopes = get_slopes_power_of_2(closest_power_of_2)
        extra_slopes = get_slopes_power_of_2(2 * closest_power_of_2)
        slopes.extend(extra_slopes[:n_heads - closest_power_of_2])
        return torch.Tensor(slopes[:n_heads])


class Dim(IntEnum):
    batch = 0
    seq = 1
    feature = 2


class AbilityRNNTracker(nn.Module):
    def __init__(self, n_question, d_ability=16, dropout=0.1):
        super().__init__()
        self.n_question = n_question
        self.d_ability = d_ability

        self.r_embed = nn.Embedding(2, d_ability)  # r ∈ {0,1}

        # RNN：GRU，hidden_size = d_ability
        self.rnn = nn.GRU(
            input_size=d_ability,
            hidden_size=d_ability,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, q_embed_for_ability, target):

        batch_size, seq_len, _ = q_embed_for_ability.size()
        device = q_embed_for_ability.device

        r_t = target.clamp(min=0).long()  # -1/0/1 -> 0/0/1

        r_emb = self.r_embed(r_t)
        ability_input = q_embed_for_ability + r_emb

        zero_pad = torch.zeros(batch_size, 1, self.d_ability, device=device)
        ability_input_shifted = torch.cat(
            [zero_pad, ability_input[:, :-1, :]],
            dim=1
        )

        z_seq, _ = self.rnn(ability_input_shifted)
        z_seq = self.dropout(z_seq)
        return z_seq


class AKT(nn.Module):
    def __init__(self, n_question, n_pid, d_model, n_blocks,
                 kq_same, dropout, model_type, final_fc_dim=512,
                 n_heads=8, d_ff=2048,  l2=1e-5, separate_qa=False, lambda_smooth=0.1):
        super().__init__()
        """
        Input:
            d_model: dimension of attention block
            final_fc_dim: dimension of final fully connected net before prediction
            n_heads: number of heads in multi-headed attention
            d_ff : dimension for fully conntected net inside the basic block
        """
        self.n_question = n_question
        self.dropout = dropout
        self.kq_same = kq_same
        self.n_pid = n_pid
        self.l2 = l2
        self.model_type = model_type
        self.separate_qa = separate_qa
        self.lambda_smooth = lambda_smooth  # 新增：慢通道平滑正则权重

        embed_l = d_model
        # 若存在题目实例 id (n_pid > 0)
        # self.difficult_param: [n_pid+1, 1]，每道题的“难度系数 uq`
        if self.n_pid > 0:
            self.difficult_param = nn.Embedding(self.n_pid+1, 1) #每道题难度系数
            self.q_embed_diff = nn.Embedding(self.n_question+1, embed_l)  #题目难度修正向量
            self.qa_embed_diff = nn.Embedding(2 * self.n_question + 1, embed_l)  #对交互的修正向量
        #通用embedding：
        #self.q_embed: 题目 embedding，shape [n_question+1, d_model]
        self.q_embed = nn.Embedding(self.n_question+1, embed_l)

        # separate_qa：True：为每个(题目,正确/错误)组合都建一个独立 embedding
        # separate_qa：False：只对“正确/错误”建 embedding，然后加到题目 embedding 上
        if self.separate_qa:
            self.qa_embed = nn.Embedding(2*self.n_question+1, embed_l)
        else:
            self.qa_embed = nn.Embedding(2, embed_l)

        # 主干 Transformer 结构，包含两组TransformerLayer序列
        # blocks_1: 只对 qa_embed_data 做 self-attention（encoder）
        # blocks_2: 交替地对 q_embed_data 做带/不带 peek 的 attention（decoder 风格）
        self.model = Architecture(n_question=n_question, n_blocks=n_blocks, n_heads=n_heads, dropout=dropout,
                                    d_model=d_model, d_feature=d_model / n_heads, d_ff=d_ff,  kq_same=self.kq_same, model_type=self.model_type)

        # 新版：慢通道（能力追踪）—— 基于交互序列的 RNN
        # 能力维度设为一个较小的值，比如 16（可自己调成 8/32 等）
        self.d_ability = 16
        # 把主干的题目 embedding q_embed 从 d_model 映射到 d_ability
        # 这里就实现了“复用 AKT 原本题目 embedding，再降维到 ability 空间”
        self.q_to_ability = nn.Linear(d_model, self.d_ability, bias=False)
        # 能力追踪模块：内部只处理 [题目在 ability 空间的表示 + 正误 embedding]，不关心 d_model
        self.ability_tracker = AbilityRNNTracker(
            n_question=self.n_question,
            d_ability=self.d_ability,
            dropout=dropout
        )

        self.out = nn.Sequential(
            nn.Linear(d_model + self.d_ability + embed_l, final_fc_dim),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(final_fc_dim, 256),
            nn.ReLU(),
            nn.Dropout(self.dropout),
            nn.Linear(256, 1)
        )

        self.reset()

    # reset：把 difficult_param 这类和 pid 相关的 embedding 初始化为 0
    def reset(self):
        for p in self.parameters():
            if p.size(0) == self.n_pid+1 and self.n_pid > 0:
                torch.nn.init.constant_(p, 0.)


    def forward(self, q_data, qa_data, target, pid_data=None):
        # 题目embedding
        q_embed_data = self.q_embed(q_data)  # [B, L, d_model]
        # 题目+作答 embedding
        if self.separate_qa:
            qa_embed_data = self.qa_embed(qa_data) # 直接查表
        else:
            qa_data = (qa_data-q_data)//self.n_question  # 得到 rt (0/1)
            qa_embed_data = self.qa_embed(qa_data)+q_embed_data # 题 embedding + 正误 embedding

        # 如果有题目难度
        if self.n_pid > 0:
            q_embed_diff_data = self.q_embed_diff(q_data)  # d_ct 题目难度
            pid_embed_data = self.difficult_param(pid_data)  # uq, shape [B,L,1]
            q_embed_data = q_embed_data + pid_embed_data * q_embed_diff_data  # uq *d_ct + c_ct
            #对(题+作答) embedding 加修正：
            qa_embed_diff_data = self.qa_embed_diff(qa_data)  # f_(ct,rt) or #h_rt
            if self.separate_qa:
                qa_embed_data = qa_embed_data + pid_embed_data * qa_embed_diff_data  # uq* f_(ct,rt) + e_(ct,rt)
            else:
                qa_embed_data = qa_embed_data + pid_embed_data * (qa_embed_diff_data+q_embed_diff_data)  # + uq *(h_rt+d_ct)
            # L2正则
            c_reg_loss = (pid_embed_data ** 2.).sum() * self.l2
        else:
            c_reg_loss = 0.

        # ability 通道用的题目 embedding（低维）：共用 q_embed，再投影到 d_ability
        q_embed_for_ability = self.q_to_ability(q_embed_data)  # [B, L, d_ability]

        d_output = self.model(q_embed_data, qa_embed_data)  # 211x512

        z_seq = self.ability_tracker(q_embed_for_ability, target)  # [B, L, d_ability]

        smooth_loss = torch.tensor(0.0, device=q_embed_data.device)

        # 拼接
        concat_q = torch.cat([d_output, z_seq, q_embed_data], dim=-1)  # [B, L, d_model + d_ability + d_model]
        output = self.out(concat_q)

        # 计算loss
        labels = target.reshape(-1)
        m = nn.Sigmoid()
        preds = (output.reshape(-1))  # logit
        mask = labels > -0.9
        masked_labels = labels[mask].float()
        masked_preds = preds[mask]
        loss_fn = nn.BCEWithLogitsLoss(reduction='none')
        output_loss = loss_fn(masked_preds, masked_labels)
        # 总 loss：BCE + c_reg_loss（当前不加平滑）
        total_loss = output_loss.sum() + c_reg_loss
        # 返回保持 5 个值：
        #   1) total_loss
        #   2) sigmoid 后的 preds（全序列）
        #   3) 有效标签数量 mask.sum()
        #   4) 能力轨迹 z_seq（替代原来的 a_output）
        #   5) smooth_loss（目前恒为 0，占位）
        return total_loss, m(preds), mask.sum(), z_seq, smooth_loss


class Architecture(nn.Module):
    def __init__(self, n_question,  n_blocks, d_model, d_feature,
                 d_ff, n_heads, dropout, kq_same, model_type):
        super().__init__()
        """
            n_block : number of stacked blocks in the attention
            d_model : dimension of attention input/output
            d_feature : dimension of input in each of the multi-head attention part.
            n_head : number of heads. n_heads*d_feature = d_model
        """
        self.d_model = d_model
        self.model_type = model_type

        if model_type in {'akt'}:
            self.blocks_1 = nn.ModuleList([ #用于对 qa_embed_data 做 encode
                TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same)
                for _ in range(n_blocks)
            ])
            self.blocks_2 = nn.ModuleList([ #用于对 q_embed_data 做更复杂的解码式注意力
                TransformerLayer(d_model=d_model, d_feature=d_model // n_heads,
                                 d_ff=d_ff, dropout=dropout, n_heads=n_heads, kq_same=kq_same)
                for _ in range(n_blocks*2)
            ])

    #这里forward输出的是ht吗？
    def forward(self, q_embed_data, qa_embed_data):
        # target shape  bs, seqlen
        seqlen, batch_size = q_embed_data.size(1), q_embed_data.size(0)

        qa_pos_embed = qa_embed_data
        q_pos_embed = q_embed_data

        y = qa_pos_embed  # y 表示“带 response 的序列”特征；
        seqlen, batch_size = y.size(1), y.size(0)
        x = q_pos_embed  #x 表示“问题序列”特征

        # 问题和交互的encoder ？
        for block in self.blocks_1:  # encode qas
            y = block(mask=1, query=y, key=y, values=y)

        # knowledge retriever ？
        flag_first = True
        for block in self.blocks_2:
            if flag_first:  # 只看自己 (q->q)，且 apply_pos=False
                x = block(mask=1, query=x, key=x,
                          values=x, apply_pos=False)
                flag_first = False
            else:  # 不 peek 当前响应，query 是 x，key/value 是 y（已经 encode 的 qa）
                x = block(mask=0, query=x, key=x, values=y, apply_pos=True)
                flag_first = True

        # 这样 x 最终是融合了题目信息 + 历史答题表现的表示 ，这是 ht 吗
        return x


class TransformerLayer(nn.Module):
    def __init__(self, d_model, d_feature,
                 d_ff, n_heads, dropout,  kq_same):
        super().__init__()
        """
            This is a Basic Block of Transformer paper. It containts one Multi-head attention object. Followed by layer norm and postion wise feedforward net and dropout layer.
        """
        kq_same = kq_same == 1
        # Multi-Head Attention Block
        self.masked_attn_head = MultiHeadAttention(
            d_model, d_feature, n_heads, dropout, kq_same=kq_same)

        # Two layer norm layer and two droput layer
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)

        self.linear1 = nn.Linear(d_model, d_ff)
        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ff, d_model)

        self.layer_norm2 = nn.LayerNorm(d_model)
        self.dropout2 = nn.Dropout(dropout)

    def forward(self, mask, query, key, values, apply_pos=True):
        """
        Input:
            block : object of type BasicBlock(nn.Module). It contains masked_attn_head objects which is of type MultiHeadAttention(nn.Module).
            mask : 0 means, it can peek only past values. 1 means, block can peek only current and pas values
            query : Query. In transformer paper it is the input for both encoder and decoder
            key : Keys. In transformer paper it is the input for both encoder and decoder
            Values. In transformer paper it is the input for encoder and  encoded output for decoder (in masked attention part)

        Output:
            query: Input gets changed over the layer and returned.

        """

        seqlen, batch_size = query.size(1), query.size(0)
        nopeek_mask = np.triu(
            np.ones((1, 1, seqlen, seqlen)), k=mask).astype('uint8')
        src_mask = (torch.from_numpy(nopeek_mask) == 0).to(device)
        if mask == 0:  # If 0, zero-padding is needed.
            # Calls block.masked_attn_head.forward() method
            query2 = self.masked_attn_head(
                query, key, values, mask=src_mask, zero_pad=True)
        else:
            # Calls block.masked_attn_head.forward() method
            query2 = self.masked_attn_head(
                query, key, values, mask=src_mask, zero_pad=False)

        query = query + self.dropout1((query2))
        query = self.layer_norm1(query)
        if apply_pos:
            query2 = self.linear2(self.dropout(
                self.activation(self.linear1(query))))
            query = query + self.dropout2((query2))
            query = self.layer_norm2(query)
        return query


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, d_feature, n_heads, dropout, kq_same, bias=True):
        super().__init__()
        """
        It has projection layer for getting keys, queries and values. Followed by attention and a connected layer.
        """
        self.d_model = d_model
        self.d_k = d_feature
        self.h = n_heads
        self.kq_same = kq_same

        self.v_linear = nn.Linear(d_model, d_model, bias=bias)
        self.k_linear = nn.Linear(d_model, d_model, bias=bias)
        if kq_same is False:
            self.q_linear = nn.Linear(d_model, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.proj_bias = bias
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        self.gammas = nn.Parameter(torch.zeros(n_heads, 1, 1))
        torch.nn.init.xavier_uniform_(self.gammas)
        # ===== 新增：FoLiBi bias 初始化 =====
        # 计算 slopes: [n_heads]
        slopes = get_folibi_slopes(n_heads)

        # 构造 alibi_bias: slopes * [0, 1, 2, ..., 511]
        # 假设最大序列长度 512（可根据实际情况调整）
        max_len = 512
        positions = torch.arange(max_len).float()  # [max_len]

        # slopes: [n_heads] -> [n_heads, 1]
        # positions: [max_len] -> [1, max_len]
        # alibi_bias: [n_heads, max_len]
        alibi_bias = slopes.unsqueeze(1) * positions.unsqueeze(0)

        # 注册为 buffer（不参与梯度，但会保存到 state_dict）
        self.register_buffer('folibi_bias', alibi_bias)
        # ===== 结束新增 =====

        self._reset_parameters()

    def _reset_parameters(self):
        xavier_uniform_(self.k_linear.weight)
        xavier_uniform_(self.v_linear.weight)
        if self.kq_same is False:
            xavier_uniform_(self.q_linear.weight)

        if self.proj_bias:
            constant_(self.k_linear.bias, 0.)
            constant_(self.v_linear.bias, 0.)
            if self.kq_same is False:
                constant_(self.q_linear.bias, 0.)
            constant_(self.out_proj.bias, 0.)

    def forward(self, q, k, v, mask, zero_pad):
        bs = q.size(0)
        #线性投影
        k = self.k_linear(k).view(bs, -1, self.h, self.d_k)

        if self.kq_same is False:
            q = self.q_linear(q).view(bs, -1, self.h, self.d_ka)
        else:
            q = self.k_linear(q).view(bs, -1, self.h, self.d_k)
        v = self.v_linear(v).view(bs, -1, self.h, self.d_k)
        # transpose to get dimensions bs * h * sl * d_model
        k = k.transpose(1, 2)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)

        # ===== 修改：传递 folibi_bias =====
        gammas = self.gammas
        # 如果要用 FoLiBi，传 self.folibi_bias；否则传 None（用原始 AKT）
        scores = attention(
            q, k, v, self.d_k,
            mask, self.dropout, zero_pad,
            gamma=gammas,
            folibi_bias=self.folibi_bias  # ← 新增参数
        )
        # ===== 结束修改 =====

        # concatenate heads
        concat = scores.transpose(1, 2).contiguous()\
            .view(bs, -1, self.d_model)

        output = self.out_proj(concat)

        return output


def attention(q, k, v, d_k, mask, dropout, zero_pad, gamma=None, folibi_bias=None):
    """
    计算注意力，支持原始 AKT 衰减或 FoLiBi

    Args:
        q, k, v: [batch, heads, seq_len, d_k]
        folibi_bias: [heads, max_len] FoLiBi 线性 bias（可选）
    """
    # 1. 计算原始 QK 分数
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
    # [batch, heads, seq_len, seq_len]

    bs, head, seqlen = scores.size(0), scores.size(1), scores.size(2)

    # ===== 判断使用哪种衰减方式 =====
    if folibi_bias is not None:
        # ===== FoLiBi 方式 =====
        # folibi_bias: [heads, max_len] -> 截取到 [heads, seqlen]
        bias = folibi_bias[:, :seqlen]  # [heads, seqlen]

        # 扩展到 [batch, heads, 1, seqlen]，然后 broadcast 到每一行
        bias = bias.unsqueeze(0).unsqueeze(2)  # [1, heads, 1, seqlen]

        # 直接加到 scores 上（注意是加法！）
        scores = scores + bias  # [batch, heads, seqlen, seqlen]

    else:
        # ===== 原始 AKT 的 Monotonic 衰减方式 =====
        # 构建位置距离矩阵
        x1 = torch.arange(seqlen).expand(seqlen, -1).to(device)
        x2 = x1.transpose(0, 1).contiguous()

        with torch.no_grad():
            scores_ = scores.masked_fill(mask == 0, -1e32)
            scores_ = F.softmax(scores_, dim=-1)
            scores_ = scores_ * mask.float().to(device)
            distcum_scores = torch.cumsum(scores_, dim=-1)
            disttotal_scores = torch.sum(scores_, dim=-1, keepdim=True)

            # 时间间隔
            position_effect = torch.abs(x1 - x2)[None, None, :, :].type(torch.FloatTensor).to(device)

            # 计算衰减权重
            dist_scores = torch.clamp(
                (disttotal_scores - distcum_scores) * position_effect, min=0.)
            dist_scores = dist_scores.sqrt().detach()

        m = nn.Softplus()
        # 应用指数衰减
        gamma = -1. * m(gamma).unsqueeze(0)
        total_effect = torch.clamp(torch.clamp(
            (dist_scores * gamma).exp(), min=1e-5), max=1e5)

        # 修正原始 scores（乘法）
        scores = scores * total_effect
    # ===== 结束分支 =====

    # 2. 应用 causal mask
    scores.masked_fill_(mask == 0, -1e32)

    # 3. Softmax
    scores = F.softmax(scores, dim=-1)

    # 4. zero padding（如果需要）
    if zero_pad:
        pad_zero = torch.zeros(bs, head, 1, seqlen).to(device)
        scores = torch.cat([pad_zero, scores[:, :, 1:, :]], dim=2)

    scores = dropout(scores)

    # 5. 加权求和
    output = torch.matmul(scores, v)
    return output


class LearnablePositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        # Compute the positional encodings once in log space.
        pe = 0.1 * torch.randn(max_len, d_model)
        pe = pe.unsqueeze(0)
        self.weight = nn.Parameter(pe, requires_grad=True)

    def forward(self, x):
        return self.weight[:, :x.size(Dim.seq), :]  # ( 1,seq,  Feature)


class CosinePositionalEmbedding(nn.Module):
    def __init__(self, d_model, max_len=512):
        super().__init__()
        # Compute the positional encodings once in log space.
        pe = 0.1 * torch.randn(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             -(math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.weight = nn.Parameter(pe, requires_grad=False)

    def forward(self, x):
        return self.weight[:, :x.size(Dim.seq), :]  # ( 1,seq,  Feature)



#没有上升的那个冗余版本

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


class Dim(IntEnum):
    batch = 0
    seq = 1
    feature = 2

#新增！
class AbilityTracker(nn.Module):
    """
    慢通道：追踪跨概念的稳定能力状态
    通过对历史h的全局平均 + 累积统计特征来实现"慢速"更新
    """

    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.d_model = d_model

        # 统计特征维度：1个 (序列内累积正确率)
        n_stats = 1

        # 融合层：把 (全局平均h + 累积正确率) 映射回 d_model
        self.fusion = nn.Sequential(
            nn.Linear(d_model + n_stats, d_model),
            nn.Tanh(),  # 限制值域，增加稳定性
            nn.Dropout(dropout)
        )

    def forward(self, h_seq, target_seq):

        batch_size, seq_len, _ = h_seq.size()
        device = h_seq.device

        # ✅ 关键修复：右移 target 和 h
        target_shifted = torch.cat([
            torch.zeros(batch_size, 1, device=device),
            target_seq[:, :-1]
        ], dim=1)

        h_shifted = torch.cat([
            torch.zeros(batch_size, 1, self.d_model, device=device),
            h_seq[:, :-1, :]
        ], dim=1)

        # 基于右移后的数据计算统计特征
        mask = (target_shifted > -0.5).float()
        corrects = (target_shifted * mask).float()

        cum_correct = torch.cumsum(corrects, dim=1)
        cum_count = torch.cumsum(mask, dim=1)
        cum_acc = cum_correct / (cum_count + 1e-5)
        stat_feature = cum_acc.unsqueeze(-1)

        # 基于右移后的 h 计算平滑特征
        h_cum = torch.cumsum(h_shifted, dim=1)
        denominator = torch.arange(1, seq_len + 1, device=device).view(1, -1, 1)
        h_avg_so_far = h_cum / denominator

        # 融合
        concat_input = torch.cat([h_avg_so_far, stat_feature], dim=-1)
        a_seq = self.fusion(concat_input)

        return a_seq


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

        # 新增：慢通道模块
        self.ability_tracker = AbilityTracker(d_model=d_model, dropout=dropout)

        # 输出层：输入是 [d_output, q_embed_data] 拼接（即 [编码后的序列特征, 当前题 embedding]）
        # 输出是 logit（未过 sigmoid）
        # 修改：输出层输入维度从 (d_model + embed_l) 改为 (d_model*2 + embed_l)
        # 因为现在是 [h_t, a_t, q_embed]
        self.out = nn.Sequential(
            nn.Linear(d_model * 2 + embed_l, final_fc_dim),  # 修改这里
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

        # 进入 Transformer 结构编码(快通道)
        d_output = self.model(q_embed_data, qa_embed_data)  # 211x512

        # 新增：计算慢通道
        a_output = self.ability_tracker(d_output, target)  # [B, L, d_model]

        # 新增：计算平滑正则项 (让a_t变化不要太大)
        # a_t - a_{t-1} 的L2范数
        if a_output.size(1) > 1:  # 序列长度>1才计算
            a_diff = a_output[:, 1:, :] - a_output[:, :-1, :]  # [B, L-1, d_model]
            smooth_loss = (a_diff ** 2).sum() * self.lambda_smooth
        else:
            smooth_loss = 0.

        # 拼接：[快通道, 慢通道, 当前题目]
        concat_q = torch.cat([d_output, a_output, q_embed_data], dim=-1)  # [B, L, d_model*2 + embed_l]
        output = self.out(concat_q)

        # 计算loss
        labels = target.reshape(-1)
        m = nn.Sigmoid()
        preds = (output.reshape(-1))  # logit
        mask = labels > -0.9
        masked_labels = labels[mask].float()
        masked_preds = preds[mask]
        loss = nn.BCEWithLogitsLoss(reduction='none')
        output = loss(masked_preds, masked_labels)

        # 新增：加上平滑正则项
        return output.sum() + c_reg_loss + smooth_loss, m(preds), mask.sum(), a_output, smooth_loss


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

        # perform linear operation and split into h heads

        k = self.k_linear(k).view(bs, -1, self.h, self.d_k)

        if self.kq_same is False:
            q = self.q_linear(q).view(bs, -1, self.h, self.d_k)
        else:
            q = self.k_linear(q).view(bs, -1, self.h, self.d_k)

        v = self.v_linear(v).view(bs, -1, self.h, self.d_k)

        # transpose to get dimensions bs * h * sl * d_model

        k = k.transpose(1, 2)
        q = q.transpose(1, 2)
        v = v.transpose(1, 2)

        # calculate attention using function we will define next
        gammas = self.gammas
        scores = attention(q, k, v, self.d_k,
                           mask, self.dropout, zero_pad, gammas)

        # concatenate heads and put through final linear layer
        concat = scores.transpose(1, 2).contiguous()\
            .view(bs, -1, self.d_model)

        output = self.out_proj(concat)

        return output


def attention(q, k, v, d_k, mask, dropout, zero_pad, gamma=None):
    """
    This is called by Multi-head atention object to find the values.
    """
    scores = torch.matmul(q, k.transpose(-2, -1)) / \
        math.sqrt(d_k)  # BS, 8, seqlen, seqlen
    bs, head, seqlen = scores.size(0), scores.size(1), scores.size(2)

    x1 = torch.arange(seqlen).expand(seqlen, -1).to(device)
    x2 = x1.transpose(0, 1).contiguous()

    with torch.no_grad():
        scores_ = scores.masked_fill(mask == 0, -1e32)
        scores_ = F.softmax(scores_, dim=-1)  # BS,8,seqlen,seqlen
        scores_ = scores_ * mask.float().to(device)
        distcum_scores = torch.cumsum(scores_, dim=-1)  # bs, 8, sl, sl
        disttotal_scores = torch.sum(
            scores_, dim=-1, keepdim=True)  # bs, 8, sl, 1
        position_effect = torch.abs(
            x1-x2)[None, None, :, :].type(torch.FloatTensor).to(device)  # 1, 1, seqlen, seqlen
        # bs, 8, sl, sl positive distance
        dist_scores = torch.clamp(
            (disttotal_scores-distcum_scores)*position_effect, min=0.)
        dist_scores = dist_scores.sqrt().detach()
    m = nn.Softplus()
    gamma = -1. * m(gamma).unsqueeze(0)  # 1,8,1,1
    # Now after do exp(gamma*distance) and then clamp to 1e-5 to 1e5
    total_effect = torch.clamp(torch.clamp(
        (dist_scores*gamma).exp(), min=1e-5), max=1e5)
    scores = scores * total_effect

    scores.masked_fill_(mask == 0, -1e32)
    scores = F.softmax(scores, dim=-1)  # BS,8,seqlen,seqlen
    if zero_pad:
        pad_zero = torch.zeros(bs, head, 1, seqlen).to(device)
        scores = torch.cat([pad_zero, scores[:, :, 1:, :]], dim=2)
    scores = dropout(scores)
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

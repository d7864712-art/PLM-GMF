

import random

from models.ema2 import EMA
import numpy as np
import torch
import torch.nn as nn
from utils.utils import NeighborSampler
from models.modules import TimeEncoder, TimeDualDecayEncoder1


# neighbor sampler strategy: recent

class KTGMF(nn.Module):
    def __init__(self, node_raw_features: np.ndarray,
                 edge_raw_features: np.ndarray,
                 time_dim=16,
                 num_neighbors: int = 50,
                 ablation='-1',
                 dropout: float = 0.5,
                 device: str = 'cuda:0'):

        super(KTGMF, self).__init__()
        self.num_neighbors = num_neighbors
        self.ablation = ablation

        self.node_raw_features = torch.from_numpy(node_raw_features.astype(np.float32))  # .to(device)
        self.edge_raw_features = torch.from_numpy(edge_raw_features.astype(np.float32))  # .to(device)

        self.num_skills = int(np.unique(self.node_raw_features[:, 0]).max()) + 1
        self.num_nodes = self.node_raw_features.shape[0]

        self.edge_dim = 64
        self.node_dim = 64
        self.time_dim = time_dim

        # MSA（Multi-scale Attention）模块：用EMA实现多尺度特征增强，详见论文3.4节
        self.src_ema = EMA(channels=self.edge_dim, factor=32)#//2
        self.dst_ema = EMA(channels=self.edge_dim, factor=32)#//2

        # 门控融合机制：自适应融合EMA增强特征与原始特征
        self.gate = nn.Sequential(
            nn.Linear(2 * self.edge_dim, self.edge_dim),  # 输入：拼接后的特征（2*feature_dim）
            nn.Sigmoid()  # 输出：0~1的门控权重
        )

        # 投影层：对应论文五个编码器的线性映射
        self.projection_layer = nn.ModuleDict({
            # 对应general performance/difficulty encoder、concept encoder的基础线性映射
            'feature_Linear': nn.Linear(in_features=self.node_raw_features.shape[-1],
                                        out_features=self.node_dim,
                                        bias=True),
            # 'feature_Embed':nn.Embedding(self.num_skills, self.node_dim),
            # 'node': nn.Embedding(self.num_nodes, self.node_dim),
            # 对应答题结果r_t的嵌入，general performance encoder的核心输入
            'edge': nn.Linear(in_features=1, out_features=self.node_dim, bias=True),
            # 对应两个时间编码器的输出投影
            'time': nn.Linear(in_features=self.time_dim, out_features=self.node_dim, bias=True),
            # 对应repetition learning encoder的结构特征投影
            'struct': nn.Linear(in_features=1, out_features=self.node_dim, bias=True),
        })

        # 特征变换层：对应论文公式(19)，拼接多编码器特征后的维度统一
        self.src_trans_layer = nn.Linear(in_features=5*self.node_dim, out_features=self.node_dim, bias=True)
        self.dst_trans_layer = nn.Linear(in_features=4*self.node_dim, out_features=self.node_dim, bias=True)
        # dst 少了一个"知识点重复特征"，因为从题目的视角看，不需要判断"学生有没有做过同类知识点的题"——那是学生侧才关心的。
        # 最终输出层：对应论文公式(22)的MLP前置特征变换
        self.output_layer = nn.Linear(in_features=self.node_dim, out_features=self.node_dim, bias=True)

        self.dropout = dropout
        self.device = device

        # GRU时序更新层：对应论文公式(21)，捕捉知识状态的时序演化
        # GRU（门控循环单元）是一种处理序列的神经网络。比如你有小明最近50次做题记录，GRU会按时间顺序一条一条地读，读完第1条更新
        # 一下"对小明的认知"，读完第2条再更新一下...读完50条后，GRU输出的就是综合了所有历史信息的"最终认知状态"。
        self.src_node_updater = KTGMF_Seq(edge_dim=self.edge_dim, node_dim=self.node_dim)
        self.dst_node_updater = KTGMF_Seq(edge_dim=self.edge_dim, node_dim=self.node_dim)
        if self.ablation == 'dual':
            # 绝对时间间隔编码
            self.time_encoder = TimeEncoder(time_dim=self.time_dim)
        else:
            # 连续时间间隔双分支编码（24h阈值区分长短时）
            self.time_encoder = TimeDualDecayEncoder1(time_dim=self.time_dim)  # TimeEncoder(time_dim=self.time_dim)
            # 1

    def set_neighbor_sampler(self, neighbor_sampler: NeighborSampler):
        self.neighbor_sampler = neighbor_sampler

    '''@staticmethod
    def process_row(row):
        """
        处理单行数据，按要求填充、补全并排序
        :param self: 一维数组（长度50）
        :return: 处理后的一维数组（长度50，升序排列）
        """
        # 1. 提取非零值并统计数量
        non_zero = row[row != 0].tolist()  # 转为列表方便操作
        n = len(non_zero)

        # 边界处理：若全零（理论上应避免，此处兜底）
        if n == 0:
            return np.sort(np.random.rand(50))

        # 2. 计算复制次数并复制非零值
        copy_times = 51 // n - 1
        filled_values = non_zero * (copy_times + 1)  # 原数据+复制的次数

        # 3. 补全剩余零值（随机抽取已有非零值）
        remaining = 51 - len(filled_values)
        if remaining > 0:
            fill_random = random.choices(non_zero, k=remaining)  # 随机抽样（可重复）
            filled_values += fill_random

        # 4. 排序并转为numpy数组
        filled_values.sort()
        return np.array(filled_values)'''

    def compute_src_dst_node_temporal_embeddings(
            self,
            src_node_ids: np.ndarray,  # (B,)    学生节点ID
            edge_ids: np.ndarray,  # (B,)    交互边ID（本函数内未直接使用）
            node_interact_times: np.ndarray,  # (B,)    当前交互发生的时间戳
            dst_node_ids: np.ndarray  # (B,)    题目节点ID
    ):
        '''┌──────┬────────────┬──────────────────────────┐
           │ 符号  │     值     │           含义           │
           ├──────┼────────────┼──────────────────────────┤
           │ B    │ 如 256     │ batch_size               │
           ├──────┼────────────┼──────────────────────────┤
           │ N    │ 50         │ num_neighbors            │
           ├──────┼────────────┼──────────────────────────┤
           │ D    │ 64         │ node_dim                 │
           ├──────┼────────────┼──────────────────────────┤
           │ T    │ 16         │ time_dim                 │
           ├──────┼────────────┼──────────────────────────┤
           │ F    │ 视数据而定   │ node_raw_features 的列数 │
           └──────┴────────────┴──────────────────────────┘'''
        '''目标是为动态时序图中的源节点（src）和目标节点（dst）计算带时间感知的节点嵌入。
        核心逻辑是：采样节点历史邻居→提取多维度特征（节点/边/时间/结构）→特征增强（EMA）→门控融合→GRU时序更新→输出最终嵌入，
        全程适配动态图的"时序交互+空间邻居"特性。'''
        # 1. BFS一阶邻居采样：严格匹配论文的BFS策略，仅取预测时间前的历史交互
        # 采样目标学生（src）的历史交互邻居，输出：邻居节点ID、交互边ID、交互时间戳
        src_neighbor_node_ids, src_neighbor_edge_ids, src_neighbor_times = self.neighbor_sampler.get_historical_neighbors(
            src_node_ids, node_interact_times, self.num_neighbors)
        # 采样目标题目（dst）的历史交互邻居
        dst_neighbor_node_ids, dst_neighbor_edge_ids, dst_neighbor_times = self.neighbor_sampler.get_historical_neighbors(
            dst_node_ids, node_interact_times, self.num_neighbors)
        '''├─────────────────────────────┼─────────┼──────────────────────────────────┤
           │ src_neighbor_node_ids       │ (B, 50) │ 每个学生最近50次交互对应的节点ID     │
           ├─────────────────────────────┼─────────┼──────────────────────────────────┤
           │ src_neighbor_edge_ids       │ (B, 50) │ 对应的50条边的ID                   │
           ├─────────────────────────────┼─────────┼──────────────────────────────────┤
           │ src_neighbor_times          │ (B, 50) │ 对应的50个时间戳                   │
           └─────────────────────────────┴─────────┴──────────────────────────────────┘'''

        # 2. 序列补全：把目标节点自身拼接到序列末尾，保证包含目标节点的当前状态
        # 学生序列：形状从(batch, 50) → (batch, 51)，对应论文的序列长度固定为50+1
        src_neighbor_node_ids = np.concatenate(
            (src_neighbor_node_ids,  # (B, 50)
             src_node_ids[:, np.newaxis]),  # (B, 1)
            axis=1)
        # → (B, 51)

        src_neighbor_edge_ids = np.concatenate(
            (src_neighbor_edge_ids,  # (B, 50)
             np.zeros((len(src_node_ids), 1)).astype(np.longlong)),  # (B, 1) 全零
            axis=1)
        # → (B, 51)

        src_neighbor_times = np.concatenate(
            (src_neighbor_times,  # (B, 50)
             node_interact_times[:, np.newaxis]),  # (B, 1)
            axis=1)
        # → (B, 51)
        # 将节点自身加入邻居列表，保证后续特征计算包含"节点自身+历史邻居"的完整信息。

        # 题目序列同理补全
        dst_neighbor_node_ids = np.concatenate((dst_neighbor_node_ids, dst_node_ids[:, np.newaxis]), axis=1)
        dst_neighbor_edge_ids = np.concatenate(
            (dst_neighbor_edge_ids, np.zeros((len(dst_node_ids), 1)).astype(np.longlong)), axis=1)
        dst_neighbor_times = np.concatenate((dst_neighbor_times, node_interact_times[:, np.newaxis]), axis=1)
        # 将节点自身加入邻居列表，保证后续特征计算包含"节点自身+历史邻居"的完整信息。

        # 3. 重复学习特征预计算：对应论文3.3.4节repetition learning encoder的分级赋值
        # 3.1 同一题目重复交互：对应论文公式(11) h=2的情况
        # 标记源节点的历史邻居中是否出现过目标节点，捕捉节点间的直接交互关联。
        src_nodes_neighbor_co_occurrence_features = (
                torch.from_numpy(src_neighbor_node_ids[:, :-1])  # (B, 50) numpy → tensor 取前50个邻居（不含第51个=自己）
                ==
                torch.from_numpy(dst_node_ids)  # (B,)  numpy → tensor 目标题目ID
                .unsqueeze(1)  # (B, 1)
                .repeat(1, self.num_neighbors)  # (B, 50) 广播复制 每个目标ID复制50份
        ).unsqueeze(-1).float().to(self.device)  # (B, 50, 1)   布尔→浮点   搬到GPU
        # → src_nodes_neighbor_co_occurrence_features: (B, 50, 1)

        dst_nodes_neighbor_co_occurrence_features = (
                torch.from_numpy(dst_neighbor_node_ids[:, :-1])  # (B, 50)
                ==
                torch.from_numpy(src_node_ids)  # (B,)
                .unsqueeze(1).repeat(1, self.num_neighbors)  # (B, 50)
        ).unsqueeze(-1).float().to(self.device)
        # 标记目标节点邻居中是否出现源节点。

        # 3.2 同知识点题目交互：对应论文公式(11) h=1的情况
        # self.node_raw_features 是节点原始特征数组，其中第0列存储"技能ID"；
        # [:, :-1, 0]：剔除源节点自身（:-1），仅保留邻居的"技能ID"列（第0列）；
        src_node_skill = self.node_raw_features[
                             torch.from_numpy(src_neighbor_node_ids)  # (B, 51) 用节点ID查表
                         ][:, :-1, 0].long().to(self.device)  # (B, 50) 取前50个邻居的第0列=技能ID 转为长整型
        # → src_node_skill: (B, 50)，每个值是一个技能编号（如 3 代表"一元二次方程"）

        dst_node_skill = self.node_raw_features[torch.from_numpy(dst_neighbor_node_ids)][:, -1, 0].long().to(
            self.device).unsqueeze(1).repeat(1, self.num_neighbors)
        # → dst_node_skill: (B, 50)，目标题目的技能ID被复制了50次

        src_nodes_neighbor_skill_features = (
                src_node_skill == dst_node_skill  # (B, 50) == (B, 50) → (B, 50) bool
        ).unsqueeze(-1).float()    # (B, 50, 1) 1.0或0.0
        # → src_nodes_neighbor_skill_features: (B, 50, 1)
        # 含义： 学生的50个历史记录各自的知识点，是否和当前目标题的知识点相同。

        a = 1   # 标量，正常模式为1
        if self.ablation == 'counter':
            a = 0   # 消融模式：关闭重复学习特征

        # 重复学习编码器(Repetition Learning Encoder)
        src_nodes_neighbor_struct_features = self.projection_layer['struct'](
            a * src_nodes_neighbor_co_occurrence_features)  # (B, 50, 1) × 标量a → nn.Linear(1,64) → (B, 50, 64)
        dst_nodes_neighbor_struct_features = self.projection_layer['struct'](
            a * dst_nodes_neighbor_co_occurrence_features)  # (B, 50, 1) × 标量a → nn.Linear(1,64) → (B, 50, 64)
        src_nodes_neighbor_skill_struct_features = self.projection_layer['struct'](
            a * src_nodes_neighbor_skill_features)          # (B, 50, 1) × 标量a → nn.Linear(1,64) → (B, 50, 64)

        # 逐行处理矩阵
        #src_neighbor_node_ids = np.apply_along_axis(self.process_row, axis=1, arr=src_neighbor_node_ids)

        #dst_neighbor_node_ids = np.apply_along_axis(self.process_row, axis=1, arr=dst_neighbor_node_ids)

        # 4. 提取三类基础特征：调用get_features获取概念编码、表现编码、时间编码
        src_nodes_neighbor_node_raw_features, \
            src_nodes_edge_raw_features, \
            src_nodes_neighbor_time_features = self.get_features(
            node_interact_times=node_interact_times,  # (B,)
            nodes_edge_ids=src_neighbor_edge_ids,  # (B, 51)
            nodes_neighbor_ids=src_neighbor_node_ids,  # (B, 51)
            nodes_neighbor_times=src_neighbor_times  # (B, 51)
        )
        dst_nodes_neighbor_node_raw_features, dst_nodes_edge_raw_features, dst_nodes_neighbor_time_features = self.get_features(
            node_interact_times=node_interact_times, nodes_edge_ids=dst_neighbor_edge_ids,
            nodes_neighbor_ids=dst_neighbor_node_ids, nodes_neighbor_times=dst_neighbor_times)
        #   调用 get_features() 方法，一次获取三个编码器的输出：
        #   - node_raw_features（概念编码器③的输出）：这个题目/学生有什么属性
        #   - edge_raw_features（表现编码器①的输出）：这次做题是对是错
        #   - time_features（时间编码器②④的输出）：这次做题是什么时候


        # 基础特征求和：概念+表现+时间
        src_nodes_features = (src_nodes_neighbor_node_raw_features  # (B, 51, 64)
                              + src_nodes_edge_raw_features  # (B, 51, 64)
                              + src_nodes_neighbor_time_features)  # (B, 51, 64)
        dst_nodes_features = dst_nodes_neighbor_node_raw_features + dst_nodes_edge_raw_features + dst_nodes_neighbor_time_features  # + dst_nodes_neighbor_struct_features  # torch.cat((dst_nodes_neighbor_node_raw_features, dst_nodes_edge_raw_features), dim=-1)
        # → src_nodes_features: (B, 51, 64)
        # → dst_nodes_features: (B, 51, 64)

        # 5. 五通道特征堆叠：5个编码器输出沿新维度stack，对应论文的multi-faced特征拼接
        # src: [概念, 表现, 时间, 知识点重复, 题目重复] 共5通道
        # dst: [概念, 表现, 时间, 题目重复] 共4通道
        srcNodeFeat = torch.stack([
            src_nodes_neighbor_node_raw_features[:, :-1, :],  # (1)
            src_nodes_edge_raw_features[:, :-1, :],  # (2)
            src_nodes_neighbor_time_features[:, :-1, :],  # (3)
            src_nodes_neighbor_skill_struct_features,  # (4)
            src_nodes_neighbor_struct_features  # (5)
        ], dim=3)
        # 注意 [:, :-1, :]： 每个 (B, 51, 64) 切掉最后一行（自身），变成 (B, 50, 64)。因为目标节点自身不应该出现在"历史特征堆叠"中。
        # 5个 (B, 50, 64) 在 dim=3（第4维，从0起算）上堆叠：
        #   → srcNodeFeat: (B, 50, 64, 5)
        dstNodeFeat = torch.stack([
            dst_nodes_neighbor_node_raw_features[:, :-1, :],  # (B, 50, 64)
            dst_nodes_edge_raw_features[:, :-1, :],  # (B, 50, 64)
            dst_nodes_neighbor_time_features[:, :-1, :],  # (B, 50, 64)
            dst_nodes_neighbor_struct_features  # (B, 50, 64)
        ], dim=3)
        # 4个 (B, 50, 64) 在 dim=3 堆叠：
        #   → dstNodeFeat: (B, 50, 64, 4)
        #   dst 为什么比 src 少1个通道？
        #   因为"同知识点重复"特征（skill_struct）只在学生侧有意义——它衡量学生历史是否做过同知识点的题。题目侧不需要这个信息。

        # 6. MSA多尺度注意力：EMA沿channel维度做多尺度特征增强（对应论文3.4节）
        srcNodeFeat = srcNodeFeat.permute(0, 2, 1, 3)   # 调整维度顺序为(B, 64, 50, 5)
        dstNodeFeat = dstNodeFeat.permute(0, 2, 1, 3)

        # ablation 'nomsa' (LLM-GMF-m): skip the EMA-based MSA enhancement
        if self.ablation != 'nomsa':
            srcNodeFeat = self.src_ema(srcNodeFeat)
            dstNodeFeat = self.dst_ema(dstNodeFeat)

        # 恢复维度并reshape，压平channel和特征维度
        srcNodeFeat = srcNodeFeat.permute(0, 2, 1, 3)   # 调整维度顺序为(B, 50, 64, 5)
        dstNodeFeat = dstNodeFeat.permute(0, 2, 1, 3)
        batchSize = srcNodeFeat.size(0)  # B
        channelNum = srcNodeFeat.size(1)  # 50
        srcNodeFeat = srcNodeFeat.reshape(batchSize, channelNum, -1)    # (B, 50, 320)
        # 320 = 64 × 5。后两个维度被压平——每个历史记录现在由320个数字表示（5种特征 × 每种64维，全部拼接在一起）。
        dstNodeFeat = dstNodeFeat.reshape(batchSize,channelNum,-1)      # (B, 50, 256)

        # 7. 特征变换：对应论文公式(19)，将多通道特征映射到统一维度
        srcNodeFeat = self.src_trans_layer(srcNodeFeat)  # nn.Linear(320, 64) 每个历史记录的5通道融合特征被压缩回64维的统一表示。
        dstNodeFeat = self.dst_trans_layer(dstNodeFeat)  # nn.Linear(256, 64) 每个历史记录的4通道融合特征被压缩回64维的统一表示。

        # 8. 门控自适应融合：用sigmoid门控权重自适应融合EMA增强特征与原始特征
        #    消融：'nogate'（LLM-GMF-g）跳过门控，MSA 输出直接进 GRU；
        #          'nomsa'（LLM-GMF-m）既不做 EMA 也不做门控，五编码器特征经 trans_layer 后直接进 GRU。
        if self.ablation in ('nogate', 'nomsa'):
            srcNodeFeat_gate = srcNodeFeat
            dstNodeFeat_gate = dstNodeFeat
        else:
            src_weight = self.gate(
                torch.concat([
                    srcNodeFeat,  # (B, 50, 64)
                    src_nodes_features[:, :-1, :]  # (B, 50, 64) 前50个邻居的基础特征（不含自身）
                ], dim=-1)  # (B, 50, 128)
            )   # self.gate: Linear(128,64) → Sigmoid  (B, 50, 64)
            srcNodeFeat_gate =src_weight*srcNodeFeat+(1-src_weight)*src_nodes_features[:, :-1, :]   # → srcNodeFeat_gate: (B, 50, 64)
            dst_weight = self.gate(torch.concat([dstNodeFeat,dst_nodes_features[:, :-1, :]],dim=-1))
            dstNodeFeat_gate = dst_weight*dstNodeFeat+(1-dst_weight)*dst_nodes_features[:, :-1, :]

        # 9. GRU时序更新：对应论文公式(21)，捕捉知识状态的时序演化
        src_node_embeddings = (
                self.src_node_updater.update(srcNodeFeat_gate)  # GRU处理后
                + (src_nodes_edge_raw_features  # 残差连接
                   + src_nodes_neighbor_time_features)[:, -1, :]  # [:, -1, :] 取最后一行   (B, 64)
        )
        # src_nodes_edge_raw_features(B, 51, 64)    src_nodes_neighbor_time_features(B, 51, 64)
        # src_node_embeddings = GRU输出(B,64) + 残差(B,64)
        # → src_node_embeddings: (B, 64)
        # 为什么加这一项？ 这是"残差连接"（residual connection）。
        # GRU处理了50条历史后，可能对"最近一次交互"的信息有所稀释。直接把当前交互的边特征和时间特征加回去，确保"最近一次做题的即时信息"不会丢失。

        dst_node_embeddings = self.dst_node_updater.update(dstNodeFeat_gate) + dst_nodes_features[:, -1, :]

        # 10. 最终输出层：对应论文公式(22)
        src_node_embeddings = self.output_layer(src_node_embeddings)  # nn.Linear(64, 64)
        dst_node_embeddings = self.output_layer(dst_node_embeddings)  # nn.Linear(64, 64)

        return src_node_embeddings, dst_node_embeddings

    def get_features(self, nodes_neighbor_ids: np.ndarray, nodes_edge_ids: np.ndarray,
                     nodes_neighbor_times: np.ndarray, node_interact_times: np.ndarray):
        '''提取三类特征：概念特征（concept encoder）、表现特征（general performance encoder）、时间特征（时间编码器）。
        对应论文五个编码器中的三个核心编码器输出，剩余两个编码器（repetition learning encoder, continuous time interval encoder
        和absolute time interval encoder）的逻辑分布在compute方法和time_encoder中。'''

        # 概念编码器（Concept Encoder）：将节点原始特征（含技能ID等）映射到node_dim维嵌入空间
        # 对应论文3.3.5节
        if self.ablation in ['embed', 'q_kid']:
            nodes_neighbor_node_raw_features = self.projection_layer['feature_Embed'](
                self.node_raw_features[torch.from_numpy(nodes_neighbor_ids)].to(self.device)[:, :, 0].long())
            # 先通过 nodes_neighbor_ids 索引原始节点特征 node_raw_features，取第0列（技能ID列）并转为长整型
            # 用预定义的 feature_Embed 嵌入层（nn.Embedding）将离散技能ID转为稠密向量
        elif self.ablation == 'q_qid':
            nodes_neighbor_node_raw_features = self.projection_layer['node'](
                torch.from_numpy(nodes_neighbor_ids).to(self.device))
            # 直接将邻居节点ID本身输入node嵌入层，编码节点ID而非节点属性
        else:
            nodes_neighbor_node_raw_features = self.projection_layer['feature_Linear'](
                self.node_raw_features[
                    torch.from_numpy(nodes_neighbor_ids)  # (B, 51)
                ].to(self.device)  # (B, 51, F) 用51个ID查原始特征表，每个节点F维原始属性 （Concept Encoder）
            )
            # → nodes_neighbor_node_raw_features: (B, 51, 64)
            # 将完整的节点原始特征（多维）输入feature_Linear线性层，将原始特征投影到目标维度（64维）

        # 时间编码器（Continuous Time Interval Encoder + Absolute Time Interval Encoder）
        # 对应论文3.3.2和3.3.3节，使用TimeDualDecayEncoder1实现24h长短时双分支编码
        if self.ablation == 'dual':
            nodes_neighbor_time_features = self.time_encoder(
                torch.from_numpy(node_interact_times[:, np.newaxis] - nodes_neighbor_times).float().to(self.device))
            # dual模式：输入「当前节点交互时间-邻居交互时间」（时间差，捕捉相对时序）
        else:
            nodes_neighbor_time_features = self.time_encoder(
                torch.from_numpy(nodes_neighbor_times)  # (B, 51)
                .double().to(self.device)  # (B, 51) float64
            )
            # 默认非dual模式：直接输入邻居交互时间（绝对时序）

        '''row_non_zero_counts = np.count_nonzero(nodes_neighbor_times, axis=1)  # axis=1表示按行统计

        # 2. 统计非0元素个数超过n的行数
        over_40_rows = np.sum(row_non_zero_counts > 40)
        over_30_rows = np.sum(row_non_zero_counts > 30)
        over_20_rows = np.sum(row_non_zero_counts > 20)
        print("非0元素个数超过40的行数:", over_40_rows)
        print("非0元素个数超过30的行数:", over_30_rows)
        print("非0元素个数超过20的行数:", over_20_rows)'''

        # 时间特征投影
        nodes_neighbor_time_features = self.projection_layer['time'](
            nodes_neighbor_time_features  # (B, 51, 16)
        )
        # → nodes_neighbor_time_features: (B, 51, 64)
        # 通过time线性层将时间编码器输出（16维）投影到节点维度（64维），统一特征维度

        # 表现编码器（General Performance/Difficulty Encoder）：嵌入答题结果r_t
        # 对应论文3.3.1节，使用edge_raw_features中的答题得分作为输入
        nodes_edge_raw_features = self.projection_layer['edge'](
            self.edge_raw_features[
                torch.from_numpy(nodes_edge_ids)  # (B, 51)
            ].to(self.device)  # (B, 51, E)
            [:, :, 0]  # (B, 51)    取第0列=答题得分
            .unsqueeze(-1)  # (B, 51, 1) 恢复末维
        )
        # → nodes_edge_raw_features: (B, 51, 64)

        # 消融实验控制：按ablation参数选择性置零某一特征分支
        if self.ablation == 'time':
            nodes_neighbor_time_features *= 0
        elif self.ablation == 'skill':
            nodes_neighbor_node_raw_features *= 0
        elif self.ablation == 'perform':
            nodes_edge_raw_features *= 0

        return nodes_neighbor_node_raw_features, nodes_edge_raw_features, nodes_neighbor_time_features


class KTGMF_Seq(nn.Module):
    '''GRU时序更新模块：对应论文公式(21)，对融合后的特征序列进行时序建模，
    捕捉学生知识状态的动态演化过程。'''

    def __init__(self, edge_dim: int, node_dim: int):
        """
        GRU-based memory updater.
        :param memory_bank: MemoryBank
        :param message_dim: int, dimension of node messages
        :param memory_dim: int, dimension of node memories
        """
        super(KTGMF_Seq, self).__init__()
        self.patch_enc_layer = nn.Linear(edge_dim, node_dim)
        #self.ema = EMA(channels=node_dim, factor=32)
        self.hid_node_updater = nn.GRU(input_size=edge_dim, hidden_size=node_dim, batch_first=True)  # LSTM

    def update(self, x):  # x: (B, 50, 64)
        outputs, hidden = self.hid_node_updater(x)  # nn.GRU(64, 64, batch_first=True)
        # outputs（所有时间步输出）(B, 50, 64)       hidden（最终隐藏状态）(1, B, 64)
        hidden = torch.squeeze(hidden, dim=0)  # (1, B, 64) → (B, 64)
        return hidden

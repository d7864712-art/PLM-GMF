import ast
import math
from torch.utils.data import Dataset, DataLoader
import numpy as np
import random
import pandas as pd


class CustomizedDataset(Dataset):
    def __init__(self, indices_list: list):
        """
        Customized dataset.
        :param indices_list: list, list of indices
        """
        super(CustomizedDataset, self).__init__()

        self.indices_list = indices_list

    def __getitem__(self, idx: int):
        """
        get item at the index in self.indices_list
        :param idx: int, the index
        :return:
        """
        return self.indices_list[idx]

    def __len__(self):
        return len(self.indices_list)


def get_idx_data_loader(indices_list: list, batch_size: int, shuffle: bool):
    """
    get data loader that iterates over indices
    :param indices_list: list, list of indices
    :param batch_size: int, batch size
    :param shuffle: boolean, whether to shuffle the data
    :return: data_loader, DataLoader
    """
    dataset = CustomizedDataset(indices_list=indices_list)

    data_loader = DataLoader(dataset=dataset,
                             batch_size=batch_size,
                             shuffle=shuffle,
                             drop_last=False)
    # drop_last=False确保最后一个batch不丢弃。
    return data_loader



class Data:

    def __init__(self,src_node_ids: np.ndarray, dst_node_ids: np.ndarray, node_interact_times: np.ndarray, edge_ids: np.ndarray, labels: np.ndarray):
        """
        Data object to store the nodes interaction information.
        :param src_node_ids: ndarray
        :param dst_node_ids: ndarray
        :param node_interact_times: ndarray
        :param edge_ids: ndarray
        :param labels: ndarray
        """
        self.src_node_ids = src_node_ids    # 源节点（学生ID）
        self.dst_node_ids = dst_node_ids    # 目标节点（问题ID）
        self.node_interact_times = node_interact_times
        self.edge_ids = edge_ids
        self.labels = labels    # 正确 / 错误 (0 or 1)
        self.num_interactions = len(src_node_ids)
        self.unique_node_ids = set(src_node_ids) | set(dst_node_ids) # 唯一节点     |是并集
        self.num_unique_nodes = len(self.unique_node_ids)

def get_link_prediction_data(dataset_name: str, val_ratio: float, test_ratio: float):
    """
    generate data for link prediction task (inductive & transductive settings)
    :param dataset_name: str, dataset name
    :param val_ratio: float, validation data ratio
    :param test_ratio: float, test data ratio
    :return: node_raw_features, edge_raw_features, (np.ndarray),
            full_data, train_data, val_data, test_data, new_node_val_data, new_node_test_data, (Data object)
    """
    # Load data and train val test split
    graph_df = pd.read_csv('./processed_data/{}/ml_{}.csv'.format(dataset_name, dataset_name))
    edge_raw_features = np.load('./processed_data/{}/ml_{}.npy'.format(dataset_name, dataset_name),allow_pickle=True)
    node_raw_features = np.load('./processed_data/{}/ml_{}_node.npy'.format(dataset_name, dataset_name),allow_pickle=True)
    # edge_raw_features = np.tile(edge_raw_features, (1, 4)).reshape(-1, 8)
    NODE_FEAT_DIM = EDGE_FEAT_DIM = 256
    assert NODE_FEAT_DIM >= node_raw_features.shape[1], f'Node feature dimension in dataset {dataset_name} is bigger than {NODE_FEAT_DIM}!'
    assert EDGE_FEAT_DIM >= edge_raw_features.shape[1], f'Edge feature dimension in dataset {dataset_name} is bigger than {EDGE_FEAT_DIM}!'
    # padding the features of edges and nodes to the same dimension (172 for all the datasets)
    if node_raw_features.shape[1] < NODE_FEAT_DIM:
        node_zero_padding = np.zeros((node_raw_features.shape[0], NODE_FEAT_DIM - node_raw_features.shape[1]))
        node_raw_features = np.concatenate([node_raw_features, node_zero_padding], axis=1)
    if edge_raw_features.shape[1] < EDGE_FEAT_DIM:
        edge_zero_padding = np.zeros((edge_raw_features.shape[0], EDGE_FEAT_DIM - edge_raw_features.shape[1]))
        edge_raw_features = np.concatenate([edge_raw_features, edge_zero_padding], axis=1)

    assert NODE_FEAT_DIM == node_raw_features.shape[1] and EDGE_FEAT_DIM == edge_raw_features.shape[1], 'Unaligned feature dimensions after feature padding!'

    # get the timestamp of validate and test set
    val_time, test_time = list(np.quantile(graph_df.ts, [(1 - val_ratio - test_ratio), (1 - test_ratio)]))

    src_node_ids = graph_df.u.values.astype(np.longlong)
    dst_node_ids = graph_df.i.values.astype(np.longlong)
    node_interact_times = graph_df.ts.values.astype(np.float64)
    edge_ids = graph_df.idx.values.astype(np.longlong)
    labels = graph_df.label.values



    full_data = Data(src_node_ids=src_node_ids, dst_node_ids=dst_node_ids, node_interact_times=node_interact_times, edge_ids=edge_ids, labels=labels)

    # the setting of seed follows previous works
    #random.seed(2020)
    random.seed(2025)

    # union to get node set
    node_set = set(src_node_ids) | set(dst_node_ids)
    num_total_unique_node_ids = len(node_set)

    # compute nodes which appear at test time
    test_node_set = set(src_node_ids[node_interact_times > val_time]).union(set(dst_node_ids[node_interact_times > val_time]))
    #print("test node set",len(test_node_set))
    # sample nodes which we keep as new nodes (to test inductiveness), so then we have to remove all their edges from training
    new_test_node_set = set(random.sample(sorted(test_node_set), int(0.1 * num_total_unique_node_ids)))

    # mask for each source and destination to denote whether they are new test nodes
    new_test_source_mask = graph_df.u.map(lambda x: x in new_test_node_set).values
    new_test_destination_mask = graph_df.i.map(lambda x: x in new_test_node_set).values

    # mask, which is true for edges with both destination and source not being new test nodes (because we want to remove all edges involving any new test node)
    observed_edges_mask = np.logical_and(~new_test_source_mask, ~new_test_destination_mask)

    # for train data, we keep edges happening before the validation time which do not involve any new node, used for inductiveness
    train_mask = np.logical_and(node_interact_times <= val_time, observed_edges_mask)

    train_data = Data(src_node_ids=src_node_ids[train_mask], dst_node_ids=dst_node_ids[train_mask],
                      node_interact_times=node_interact_times[train_mask],
                      edge_ids=edge_ids[train_mask], labels=labels[train_mask])

    # define the new nodes sets for testing inductiveness of the model
    train_node_set = set(train_data.src_node_ids).union(train_data.dst_node_ids)
    assert len(train_node_set & new_test_node_set) == 0
    # new nodes that are not in the training set
    new_node_set = node_set - train_node_set

    val_mask = np.logical_and(node_interact_times <= test_time, node_interact_times > val_time)
    test_mask = node_interact_times > test_time

    # new edges with new nodes in the val and test set (for inductive evaluation)
    edge_contains_new_node_mask = np.array([(src_node_id in new_node_set or dst_node_id in new_node_set)
                                            for src_node_id, dst_node_id in zip(src_node_ids, dst_node_ids)])
    new_node_val_mask = np.logical_and(val_mask, edge_contains_new_node_mask)
    new_node_test_mask = np.logical_and(test_mask, edge_contains_new_node_mask)

    # validation and test data
    val_data = Data(src_node_ids=src_node_ids[val_mask], dst_node_ids=dst_node_ids[val_mask],
                    node_interact_times=node_interact_times[val_mask], edge_ids=edge_ids[val_mask], labels=labels[val_mask])

    test_data = Data(src_node_ids=src_node_ids[test_mask], dst_node_ids=dst_node_ids[test_mask],
                     node_interact_times=node_interact_times[test_mask], edge_ids=edge_ids[test_mask], labels=labels[test_mask])

    # validation and test with edges that at least has one new node (not in training set)
    new_node_val_data = Data(src_node_ids=src_node_ids[new_node_val_mask], dst_node_ids=dst_node_ids[new_node_val_mask],
                             node_interact_times=node_interact_times[new_node_val_mask],
                             edge_ids=edge_ids[new_node_val_mask], labels=labels[new_node_val_mask])

    new_node_test_data = Data(src_node_ids=src_node_ids[new_node_test_mask], dst_node_ids=dst_node_ids[new_node_test_mask],
                              node_interact_times=node_interact_times[new_node_test_mask],
                              edge_ids=edge_ids[new_node_test_mask], labels=labels[new_node_test_mask])

    print("The dataset has {} interactions, involving {} different nodes".format(full_data.num_interactions, full_data.num_unique_nodes))
    print("The training dataset has {} interactions, involving {} different nodes".format(
        train_data.num_interactions, train_data.num_unique_nodes))
    print("The validation dataset has {} interactions, involving {} different nodes".format(
        val_data.num_interactions, val_data.num_unique_nodes))
    print("The test dataset has {} interactions, involving {} different nodes".format(
        test_data.num_interactions, test_data.num_unique_nodes))
    print("The new node validation dataset has {} interactions, involving {} different nodes".format(
        new_node_val_data.num_interactions, new_node_val_data.num_unique_nodes))
    print("The new node test dataset has {} interactions, involving {} different nodes".format(
        new_node_test_data.num_interactions, new_node_test_data.num_unique_nodes))
    print("{} nodes were used for the inductive testing, i.e. are never seen during training".format(len(new_test_node_set)))

    return node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data, new_node_val_data, new_node_test_data


def get_node_classification_data(dataset_name: str, val_ratio: float, test_ratio: float):
    """
    generate data for node classification task
    :param dataset_name: str, dataset name
    :param val_ratio: float, validation data ratio
    :param test_ratio: float, test data ratio
    :return: node_raw_features, edge_raw_features, (np.ndarray),
            full_data, train_data, val_data, test_data, (Data object)
    """
    # Load data and train val test split
    graph_df = pd.read_csv('./processed_data/{}/ml_{}.csv'.format(dataset_name, dataset_name))
    edge_raw_features = np.load('./processed_data/{}/ml_{}.npy'.format(dataset_name, dataset_name))
    node_raw_features = np.load('./processed_data/{}/ml_{}_node.npy'.format(dataset_name, dataset_name))

    NODE_FEAT_DIM = EDGE_FEAT_DIM = 172
    assert NODE_FEAT_DIM >= node_raw_features.shape[1], f'Node feature dimension in dataset {dataset_name} is bigger than {NODE_FEAT_DIM}!'
    assert EDGE_FEAT_DIM >= edge_raw_features.shape[1], f'Edge feature dimension in dataset {dataset_name} is bigger than {EDGE_FEAT_DIM}!'
    # padding the features of edges and nodes to the same dimension (172 for all the datasets)
    if node_raw_features.shape[1] < NODE_FEAT_DIM:
        node_zero_padding = np.zeros((node_raw_features.shape[0], NODE_FEAT_DIM - node_raw_features.shape[1]))
        node_raw_features = np.concatenate([node_raw_features, node_zero_padding], axis=1)
    if edge_raw_features.shape[1] < EDGE_FEAT_DIM:
        edge_zero_padding = np.zeros((edge_raw_features.shape[0], EDGE_FEAT_DIM - edge_raw_features.shape[1]))
        edge_raw_features = np.concatenate([edge_raw_features, edge_zero_padding], axis=1)

    assert NODE_FEAT_DIM == node_raw_features.shape[1] and EDGE_FEAT_DIM == edge_raw_features.shape[1], 'Unaligned feature dimensions after feature padding!'

    # get the timestamp of validate and test set
    val_time, test_time = list(np.quantile(graph_df.ts, [(1 - val_ratio - test_ratio), (1 - test_ratio)]))

    src_node_ids = graph_df.u.values.astype(np.longlong)
    dst_node_ids = graph_df.i.values.astype(np.longlong)
    node_interact_times = graph_df.ts.values.astype(np.float64)
    edge_ids = graph_df.idx.values.astype(np.longlong)
    labels = graph_df.label.values

    # The setting of seed follows previous works
    random.seed(2020)

    train_mask = node_interact_times <= val_time
    val_mask = np.logical_and(node_interact_times <= test_time, node_interact_times > val_time)
    test_mask = node_interact_times > test_time

    full_data = Data(src_node_ids=src_node_ids, dst_node_ids=dst_node_ids, node_interact_times=node_interact_times, edge_ids=edge_ids, labels=labels)
    train_data = Data(src_node_ids=src_node_ids[train_mask], dst_node_ids=dst_node_ids[train_mask],
                      node_interact_times=node_interact_times[train_mask],
                      edge_ids=edge_ids[train_mask], labels=labels[train_mask])
    val_data = Data(src_node_ids=src_node_ids[val_mask], dst_node_ids=dst_node_ids[val_mask],
                    node_interact_times=node_interact_times[val_mask], edge_ids=edge_ids[val_mask], labels=labels[val_mask])
    test_data = Data(src_node_ids=src_node_ids[test_mask], dst_node_ids=dst_node_ids[test_mask],
                     node_interact_times=node_interact_times[test_mask], edge_ids=edge_ids[test_mask], labels=labels[test_mask])

    return node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data



def get_link_classification_data(dataset_name: str, val_ratio: float, test_ratio: float,
                                 new_node_mode: str = 'all', split_mode: str = 'global',
                                 eval_pos_rate: float = None):
    """
    generate data for link prediction task (inductive & transductive settings)
    :param dataset_name: str, dataset name
    :param val_ratio: float, validation data ratio
    :param test_ratio: float, test data ratio
    :param new_node_mode: str, how to sample the inductive "new" nodes:
        'all'     - legacy: 10% of ALL unique node ids sampled from nodes appearing after val_time
        'student' - 10% of the test-window students only (keeps item/skill nodes in the training graph)
        'none'    - disable the inductive hold-out
    :param split_mode: str, how to split train/val/test:
        'global'      - legacy: global time quantiles (val_time / test_time)
        'per_student' - each student's own last test_ratio / val_ratio interactions
    :param eval_pos_rate: float or None, target positive rate of the **evaluation** sets
        (val/test/new_node_val/new_node_test). Training set is untouched. None = keep original.
    :return: node_raw_features, edge_raw_features, (np.ndarray),
            full_data, train_data, val_data, test_data, new_node_val_data, new_node_test_data, (Data object)
    """
    # Load data and train val test split
    graph_df = pd.read_csv('./processed_data/{}/ml_{}.csv'.format(dataset_name, dataset_name))
    edge_raw_features = np.load('./processed_data/{}/ml_{}.npy'.format(dataset_name, dataset_name),allow_pickle=True)[:,:4]
    node_raw_features = np.load('./processed_data/{}/ml_{}_node.npy'.format(dataset_name, dataset_name),allow_pickle=True)[:,:4]
    # edge_raw_features = np.tile(edge_raw_features, (1, 4)).reshape(-1, 8)
    # 每一行是一个节点 / 边的特征向量
    NODE_FEAT_DIM = EDGE_FEAT_DIM = 64#128
    print(graph_df.head(2))#.shape,node_raw_features.shape[0], edge_raw_features.shape[0])
    # shape[0]：节点数量     shape[1]：原始特征维度     不够的部分用0填
    assert NODE_FEAT_DIM >= node_raw_features.shape[1], f'Node feature dimension in dataset {dataset_name} is bigger than {NODE_FEAT_DIM}!'
    assert EDGE_FEAT_DIM >= edge_raw_features.shape[1], f'Edge feature dimension in dataset {dataset_name} is bigger than {EDGE_FEAT_DIM}!'
    # padding the features of edges and nodes to the same dimension (172 for all the datasets)
    if node_raw_features.shape[1] < NODE_FEAT_DIM:
        node_zero_padding = np.zeros((node_raw_features.shape[0], NODE_FEAT_DIM - node_raw_features.shape[1]))
        node_raw_features = np.concatenate([node_raw_features, node_zero_padding], axis=1)
    if edge_raw_features.shape[1] < EDGE_FEAT_DIM:
        edge_zero_padding = np.zeros((edge_raw_features.shape[0], EDGE_FEAT_DIM - edge_raw_features.shape[1]))
        edge_raw_features = np.concatenate([edge_raw_features, edge_zero_padding], axis=1)

    assert NODE_FEAT_DIM == node_raw_features.shape[1] and EDGE_FEAT_DIM == edge_raw_features.shape[1], 'Unaligned feature dimensions after feature padding!'

    # get the timestamp of validate and test set
    if split_mode == 'global':
        val_time, test_time = list(np.quantile(graph_df.ts, [(1 - val_ratio - test_ratio), (1 - test_ratio)]))
    elif split_mode == 'per_student':
        # 每个学生自己的最后 test_ratio / val_ratio 条交互作为 test / val。
        # 适用于 assist09 这类「ts 只是导出顺序、不是真实时间轴」的数据集：
        # 全局分位数切分会让测试段退化成最后几个学生的整段记录。
        val_time = test_time = None
    else:
        raise ValueError(f'Unknown split_mode: {split_mode}')

    src_node_ids = graph_df.u.values.astype(np.longlong)
    dst_node_ids = graph_df.i.values.astype(np.longlong)
    node_interact_times = graph_df.ts.values.astype(np.float64)
    edge_ids = graph_df.idx.values.astype(np.longlong)
    labels = graph_df.label.values

    if split_mode == 'per_student':
        # 行已按 ts 全局升序，且同一学生的子序列保持时间顺序（stable sort）
        order_student = np.argsort(src_node_ids, kind='stable')
        counts_per_student = np.bincount(src_node_ids)
        starts = np.concatenate([[0], np.cumsum(counts_per_student)[:-1]])
        rank_in_student = np.empty(len(src_node_ids), dtype=np.int64)
        rank_in_student[order_student] = np.arange(len(src_node_ids)) - np.repeat(starts, counts_per_student)
        student_frac = (rank_in_student + 1.0) / counts_per_student[src_node_ids]
        split_train_mask = student_frac <= (1.0 - val_ratio - test_ratio)
        split_val_mask = np.logical_and(student_frac > (1.0 - val_ratio - test_ratio),
                                        student_frac <= (1.0 - test_ratio))
        split_test_mask = student_frac > (1.0 - test_ratio)
    else:
        split_train_mask = node_interact_times <= val_time
        split_val_mask = np.logical_and(node_interact_times <= test_time, node_interact_times > val_time)
        split_test_mask = node_interact_times > test_time



    full_data = Data(src_node_ids=src_node_ids, dst_node_ids=dst_node_ids, node_interact_times=node_interact_times, edge_ids=edge_ids, labels=labels)

    # the setting of seed follows previous works主要作用是保证随机数的可重复性
    random.seed(2025)

    # union to get node set
    node_set = set(src_node_ids) | set(dst_node_ids)
    num_total_unique_node_ids = len(node_set)

    # compute nodes which appear at test time
    # 测试阶段出现的节点集：全局切分下是「ts > val_time 的节点」；per-student 切分下是 test_mask 里的节点
    if split_mode == 'per_student':
        test_node_set = set(src_node_ids[split_test_mask]).union(set(dst_node_ids[split_test_mask]))
    else:
        test_node_set = set(src_node_ids[node_interact_times > val_time]).union(set(dst_node_ids[node_interact_times > val_time]))
    #print("test node set",len(test_node_set))
    # sample nodes which we keep as new nodes (to test inductiveness), so then we have to remove all their edges from training
    # print(len(test_node_set), num_total_unique_node_ids)
    # 采样「新测试节点」（这些节点的边会从训练集中移除），确保模型训练时从未见过这些节点。
    # new_node_mode:
    #   'all'     —— 旧行为：从「测试期出现过的节点」里抽 10% 的「全部节点数」。
    #                注意测试期出现的节点里稠密题目/技能占比高于其在全体节点中的占比，
    #                因此这个采样会系统性地多抽题目（algebra05 上会删掉 59% 的训练边）。
    #   'student' —— 只从学生节点里抽 10% 的学生，不动题目/技能节点，训练集保留更多边。
    #   'none'    —— 不做归纳式留出（new_node_* 指标退化为普通指标）。
    if new_node_mode == 'all':
        new_test_node_set = set(random.sample(sorted(test_node_set), int(0.1 * num_total_unique_node_ids)))
    elif new_node_mode == 'student':
        test_student_set = sorted(set(src_node_ids[split_test_mask].tolist()))
        new_test_node_set = set(random.sample(test_student_set, int(0.1 * len(test_student_set))))
    elif new_node_mode == 'none':
        new_test_node_set = set()
    else:
        raise ValueError(f'Unknown new_node_mode: {new_node_mode}')

    # mask for each source and destination to denote whether they are new test nodes
    # 标记源/目标节点是否属于新测试节点
    new_test_source_mask = graph_df.u.map(lambda x: x in new_test_node_set).values
    new_test_destination_mask = graph_df.i.map(lambda x: x in new_test_node_set).values

    # mask, which is true for edges with both destination and source not being new test nodes (because we want to remove all edges involving any new test node)
    # 过滤条件：源+目标节点都不是新测试节点（移除所有涉及新测试节点的边）
    observed_edges_mask = np.logical_and(~new_test_source_mask, ~new_test_destination_mask)

    # for train data, we keep edges happening before the validation time which do not involve any new node, used for inductiveness
    # 训练集掩码：时间≤val_time（或 per-student 的前 80%）+ 不涉及新测试节点
    train_mask = np.logical_and(split_train_mask, observed_edges_mask)

    train_data = Data(src_node_ids=src_node_ids[train_mask], dst_node_ids=dst_node_ids[train_mask],
                      node_interact_times=node_interact_times[train_mask],
                      edge_ids=edge_ids[train_mask], labels=labels[train_mask])
    # 训练集完全不包含新测试节点的任何边，确保模型训练时从未见过这些节点

    # define the new nodes sets for testing inductiveness of the model
    train_node_set = set(train_data.src_node_ids).union(train_data.dst_node_ids)
    assert len(train_node_set & new_test_node_set) == 0
    # new nodes that are not in the training set
    new_node_set = node_set - train_node_set

    # 普通验证/测试集掩码（全局时间切分 或 per-student 切分）    Transductive
    val_mask = split_val_mask
    test_mask = split_test_mask

    # new edges with new nodes in the val and test set (for inductive evaluation)
    # 归纳式评估掩码：时间在验证/测试区间 + 至少包含1个新节点    Inductive
    edge_contains_new_node_mask = np.array([(src_node_id in new_node_set or dst_node_id in new_node_set)
                                            for src_node_id, dst_node_id in zip(src_node_ids, dst_node_ids)])
    new_node_val_mask = np.logical_and(val_mask, edge_contains_new_node_mask)
    new_node_test_mask = np.logical_and(test_mask, edge_contains_new_node_mask)

    # validation and test data
    # 封装普通验证/测试集
    # eval_pos_rate：只在**评测集**（val/test/new_node_*）上把正例下采样到目标比例，
    # 训练集保持原分布。用于让 AP 与"正例率≈0.5"的数据集可比（AP 的下界就是正例率）。
    eval_rng = np.random.RandomState(2025)

    def _eval_indices(mask):
        idx = np.where(mask)[0]
        if eval_pos_rate is None or eval_pos_rate <= 0 or len(idx) == 0:
            return idx
        y = labels[idx]
        pos_idx = idx[y == 1]
        neg_idx = idx[y == 0]
        n_pos = int(round(len(neg_idx) * eval_pos_rate / (1.0 - eval_pos_rate)))
        n_pos = min(n_pos, len(pos_idx))
        if n_pos <= 0:
            return neg_idx
        keep = np.concatenate([neg_idx, eval_rng.choice(pos_idx, n_pos, replace=False)])
        keep.sort()
        return keep

    val_idx = _eval_indices(val_mask)
    test_idx = _eval_indices(test_mask)
    new_node_val_idx = _eval_indices(new_node_val_mask)
    new_node_test_idx = _eval_indices(new_node_test_mask)
    if eval_pos_rate is not None and eval_pos_rate > 0:
        print(f'[eval_pos_rate] positives downsampled in val/test to target rate {eval_pos_rate}; '
              f'val {len(np.where(val_mask)[0])} -> {len(val_idx)} (pos {labels[val_idx].mean():.4f}), '
              f'test {len(np.where(test_mask)[0])} -> {len(test_idx)} (pos {labels[test_idx].mean():.4f})')

    val_data = Data(src_node_ids=src_node_ids[val_idx], dst_node_ids=dst_node_ids[val_idx],
                    node_interact_times=node_interact_times[val_idx], edge_ids=edge_ids[val_idx], labels=labels[val_idx])

    test_data = Data(src_node_ids=src_node_ids[test_idx], dst_node_ids=dst_node_ids[test_idx],
                     node_interact_times=node_interact_times[test_idx], edge_ids=edge_ids[test_idx], labels=labels[test_idx])

    # validation and test with edges that at least has one new node (not in training set)
    # 封装归纳式（新节点）验证/测试集
    new_node_val_data = Data(src_node_ids=src_node_ids[new_node_val_idx], dst_node_ids=dst_node_ids[new_node_val_idx],
                             node_interact_times=node_interact_times[new_node_val_idx],
                             edge_ids=edge_ids[new_node_val_idx], labels=labels[new_node_val_idx])

    new_node_test_data = Data(src_node_ids=src_node_ids[new_node_test_idx], dst_node_ids=dst_node_ids[new_node_test_idx],
                              node_interact_times=node_interact_times[new_node_test_idx],
                              edge_ids=edge_ids[new_node_test_idx], labels=labels[new_node_test_idx])

    '''普通验证 / 测试集：仅按时间划分（直推式评估，节点都是训练集见过的）；
    归纳式验证 / 测试集：在时间划分基础上，要求边至少包含 1 个「训练未见过的新节点」（核心用于验证模型对新节点的泛化能力）。'''

    print("The dataset has {} interactions, involving {} different nodes".format(full_data.num_interactions, full_data.num_unique_nodes))
    print("The training dataset has {} interactions, involving {} different nodes".format(
        train_data.num_interactions, train_data.num_unique_nodes))
    print("The validation dataset has {} interactions, involving {} different nodes".format(
        val_data.num_interactions, val_data.num_unique_nodes))
    print("The test dataset has {} interactions, involving {} different nodes".format(
        test_data.num_interactions, test_data.num_unique_nodes))
    print("The new node validation dataset has {} interactions, involving {} different nodes".format(
        new_node_val_data.num_interactions, new_node_val_data.num_unique_nodes))
    print("The new node test dataset has {} interactions, involving {} different nodes".format(
        new_node_test_data.num_interactions, new_node_test_data.num_unique_nodes))
    print("{} nodes were used for the inductive testing, i.e. are never seen during training".format(len(new_test_node_set)))

    return node_raw_features, edge_raw_features, full_data, train_data, val_data, test_data, new_node_val_data, new_node_test_data

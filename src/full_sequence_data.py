"""全量、惰性的下一物品训练集：只保存每用户累计样本数，不复制所有前缀。

用户顺序及样本内容与原 Data_Train 完全一致。每个用户第一条交互只作为历史，
其余训练交互逐个作为目标；验证/测试交互不进入训练。没有任何抽样开关。
"""
from bisect import bisect_right
import numbers
import pickle

import torch
from torch.utils.data import Dataset, DataLoader

from utils import lifecycle_collate


def normalize_item_ids(data):
    """仅将连续零基物品ID转换为1基，保留源文件、交互、用户和留出划分。

    本地 Yelp 使用真实 item 0，不能将其当成 padding 或过滤。通过 smap 的完整
    索引范围判断原ID基准；不猜测稀疏/混合编号，不丢弃不合法的交互。
    """
    values = list(data['smap'].values())
    n = len(values)
    if not n or not all(isinstance(x, numbers.Integral) for x in values):
        raise ValueError('smap must map source items to contiguous numeric internal IDs')
    ids = {int(x) for x in values}
    if ids == set(range(1, n+1)):
        offset = 0
    elif ids == set(range(n)):
        offset = 1
    else:
        raise ValueError('Non-contiguous/duplicate smap IDs; no interactions were dropped')
    metadata = dict(source_index_base=1-offset, runtime_index_base=1,
                    item_id_offset_from_source=offset, source_file_unchanged=True)
    if not offset:
        return data, metadata
    converted = dict(data)
    converted['smap'] = {key: int(value)+1 for key, value in data['smap'].items()}
    for split in ('train', 'val', 'test'):
        converted[split] = {}
        for user, sequence in data[split].items():
            if any(not isinstance(i, numbers.Integral) or not 0 <= int(i) < n for i in sequence):
                raise ValueError('Invalid zero-based interaction ID in '+split)
            converted[split][user] = [int(i)+1 for i in sequence]
    return converted, metadata


def load_full_dataset(path):
    with open(path, 'rb') as stream:
        data = pickle.load(stream)
    return normalize_item_ids(data)


class FullPrefixDataset(Dataset):
    def __init__(self, train, max_len, history=False):
        if max_len < 1 or not train:
            raise ValueError('Nonempty train and positive max_len required')
        self.train = train
        self.users = list(train)
        self.max_len = max_len
        self.history = history
        self.offsets = [0]
        for user in self.users:
            if len(train[user]) < 2:
                raise ValueError('Every user needs at least two training interactions')
            self.offsets.append(self.offsets[-1]+len(train[user])-1)

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        user_index = bisect_right(self.offsets, index)-1
        sequence = self.train[self.users[user_index]]
        target_position = index-self.offsets[user_index]+1
        recent = list(sequence[max(0, target_position-self.max_len):target_position])
        tokens = torch.tensor([0]*(self.max_len-len(recent))+recent, dtype=torch.long)
        label = torch.tensor([sequence[target_position]], dtype=torch.long)
        if self.history:
            return tokens, label, torch.tensor(sequence[:target_position], dtype=torch.long)
        return tokens, label


def full_train_loader(data, args, batch_size=None, history=False):
    dataset = FullPrefixDataset(data['train'], args.max_len, history=history)
    return DataLoader(dataset, batch_size=batch_size or args.batch_size, shuffle=True,
                      drop_last=False, num_workers=0, pin_memory=args.device == 'cuda',
                      collate_fn=lifecycle_collate if history else None)

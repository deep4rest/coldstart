import numpy as np  # 导入用于数值计算的NumPy库
import pandas as pd  # 导入用于数据处理的Pandas库（此处未直接使用，可能保留兼容性）
import pickle  # 导入pickle用于反序列化数据文件
import os  # 导入os模块（此处未直接使用，可能为扩展预留）
import torch  # 导入PyTorch主库
from torch.utils.data import Dataset, DataLoader  # 导入数据集与数据加载器工具


class Movielens1MbaseDataset(Dataset):
    """
    Load a base Movielens Dataset 
    """

    def __init__(self, dataset_name, df, description, device):
        super(Movielens1MbaseDataset, self).__init__()
        self.dataset_name = dataset_name  # 数据集名称标识
        self.df = df  # 原始DataFrame数据
        self.length = len(df)  # 数据集长度
        # 将每个特征列转换为张量并放入字典，保持形状为[样本数, 特征维]
        self.name2array = {name: torch.from_numpy(np.array(list(df[name])).reshape(
            [self.length, -1])).to(device) for name in df.columns}
        self.format(description)  # 按描述将特征张量转换为对应数据类型
        self.features = [name for name in df.columns if name != 'rating']  # 特征字段列表
        self.label = 'rating'  # 标签字段名称

    def format(self, description):
        # 根据description指定的数据类型将每个特征张量转换到合适dtype
        for name, size, type in description:
            if type == 'spr' or type == 'seq':  # 稀疏或序列特征使用长整型
                self.name2array[name] = self.name2array[name].to(torch.long)
            elif type == 'ctn':  # 连续型特征使用浮点型
                self.name2array[name] = self.name2array[name].to(torch.float32)
            elif type == 'label':  # 标签保持原dtype
                pass
            else:
                raise ValueError('unknown type {}'.format(type))

    def __getitem__(self, index):
        # 返回索引位置的特征字典和对应标签
        return {name: self.name2array[name][index] for name in self.features}, \
            self.name2array[self.label][index].squeeze()

    def __len__(self):
        return self.length


class MovieLens1MColdStartDataLoader(object):
    """
    Load all splitted MovieLens 1M Dataset for cold start setting

    :param dataset_path: MovieLens dataset path
    """

    def __init__(self, dataset_name, dataset_path, device, bsz=32, shuffle=True):
        with open(dataset_path, 'rb+') as f:
            # 反序列化读取拆分好的数据集字典（含train/test/meta等）
            data = pickle.load(f)
        self.dataset_name = dataset_name  # 数据集名称
        self.dataloaders = {}  # 存储不同子集对应的DataLoader
        self.description = data['description']  # 特征描述信息
        # 为字典中各数据子集创建DataLoader
        for key, df in data.items():
            if key == 'description':
                continue
            if 'metaE' not in key:
                # 普通子集允许打乱
                self.dataloaders[key] = DataLoader(Movielens1MbaseDataset(
                    dataset_name, df, self.description, device), batch_size=bsz, shuffle=shuffle)
            else:
                # 元路径特征（metaE）保持顺序
                self.dataloaders[key] = DataLoader(Movielens1MbaseDataset(
                    dataset_name, df, self.description, device), batch_size=bsz, shuffle=False)
        self.keys = list(self.dataloaders.keys())  # 可用数据子集名称列表
        self.item_features = ['year', 'title', 'genres', 'count']  # 电影条目侧特征名称

    def __getitem__(self, name):
        assert name in self.keys, '{} not in keys of datasets'.format(name)  # 检查请求子集是否存在
        return self.dataloaders[name]  # 返回对应DataLoader

import torch
import torch.nn as nn
import torch.autograd as autograd
import os
import pickle as pkl


class FUMS(nn.Module):
    def __init__(self,
                 model: nn.Module,
                 warm_features: list,
                 train_loader,
                 device,
                 item_id_name='item_id',
                 emb_dim=16):
        super(FUMS, self).__init__()
        self.build(model, warm_features, train_loader,
                   device, item_id_name, emb_dim)
        return

    def build(self,
              model: nn.Module,
              item_features: list,
              train_loader,
              device,
              item_id_name='item_id',
              emb_dim=16):
        self.model = model  # 预训练好的deepfm
        self.device = device
        self.item_id_name = item_id_name  # item_id，待会就是要对它进行warm up
        self.item_features = []
        self.output_emb_size = 0

        # 解析item的sideinfo特征，也就是普通特征，总共有4个features：[year, title, genres, count]。在用dataloader加载movielens数据集时就定义好了
        for item_f in item_features:
            type = self.model.description[item_f][1]
            if type == 'spr' or type == 'seq':
                self.output_emb_size += emb_dim  # embedding维度
            elif type == 'ctn':
                self.output_emb_size += 1  # 数值特征直接用
            else:
                raise ValueError(
                    'illegal feature tpye for warm: {}'.format(item_f))
            self.item_features.append(item_f)

        # 获取原始的item id embedding层，(3953, 16)，3953是item数量，16是embedding维度
        self.origin_item_emb = self.model.emb_layer[self.item_id_name]

        # 编码器：从 item_id_emb 编码
        self.mean_encoder = nn.Sequential(  # MLP
            nn.Linear(emb_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )

        self.log_v_encoder = nn.Sequential(  # MLP
            nn.Linear(emb_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )

        # 编码器：从 side info 编码
        self.mean_encoder_p = nn.Sequential(
            nn.Linear(self.output_emb_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )

        self.log_v_encoder_p = nn.Sequential(
            nn.Linear(self.output_emb_size, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
        )

        # 解码器
        self.decoder = nn.Sequential(
            nn.Linear(9, 12),
            nn.ReLU(),
            nn.Linear(12, 16),
        )

        # 元偏移网络
        self.meta_shift = nn.Sequential(
            nn.Linear(emb_dim, 16),
            nn.ReLU(),
            nn.Linear(16, emb_dim)
        )
        self.get_item_avg_users_emb(train_loader, device)
        return

    def wasserstein(self, mean1, log_v1, mean2, log_v2):
        p1 = torch.sum(torch.pow(mean1 - mean2, 2), 1)  # 分布中心差距(2048, )
        p2 = torch.sum(torch.pow(torch.sqrt(torch.exp(log_v1)) -
                       torch.sqrt(torch.exp(log_v2)), 2), 1)  # 分布标准差差距 (2048, )
        return torch.sum(p1 + p2)  # 总的Wasserstein距离（一维标量）

    def init_all(self):
        for name, param in self.named_parameters():
            torch.nn.init.uniform_(param, -0.01, 0.01)

    def optimize_all(self):
        for name, param in self.named_parameters():
            param.requires_grad_(True)
        return

    def init_fums(self):
        for name, param in self.named_parameters():
            if ('encoder') in name or ('decoder' in name):
                torch.nn.init.uniform_(param, -0.01, 0.01)

    def optimizer_fums(self):
        for name, param in self.named_parameters():
            if ('encoder' in name) or ('decoder' in name):
                param.requires_grad_(True)  # 计算梯度
            else:
                param.requires_grad_(False)  # 不计算梯度
            for item_f in self.item_features:
                if item_f in name:
                    param.requires_grad_(True)
        return

    def warm_item_id_p(self, x_dict):
        # get embedding of item features
        item_ids = x_dict[self.item_id_name]
        item_embs = []
        for item_f in self.item_features:
            type = self.model.description[item_f][1]
            x = x_dict[item_f]
            if type == 'spr':
                emb = self.model.emb_layer[item_f](x).squeeze()
            elif type == 'ctn':
                emb = x
            elif type == 'seq':  # 序列特征使用池化
                emb = self.model.emb_layer[item_f](x) \
                    .sum(dim=1, keepdim=True).squeeze()
            else:
                raise ValueError(
                    'illegal feature tpye for warm: {}'.format(item_f))
            item_embs.append(emb)
        sideinfo_emb = torch.concat(item_embs, dim=1)
        freq = x_dict['count']

        mean_p = self.mean_encoder_p(torch.concat([sideinfo_emb], 1))
        log_v_p = self.log_v_encoder_p(torch.concat([sideinfo_emb], 1))

        z = mean_p + torch.exp(log_v_p * 0.5) * \
            torch.randn(mean_p.size()).to(self.device)
        pred = self.decoder(torch.concat([z, freq], 1))

        user_emb = self.avg_users_emb(item_ids).detach().squeeze()
        if user_emb.sum() == 0:
            user_emb = self.model.emb_layer['user_id'](
                x_dict['user_id']).squeeze()
        shift = self.meta_shift(user_emb)
        pred = pred + shift
        return pred

    # 计算item的user交互序列的embedding的均值
    def get_item_avg_users_emb(self, data_loaders, device):
        dataset_name = data_loaders.dataset.dataset_name
        path = "./datahub/item2users/zb_{}_item2users.pkl".format(dataset_name)
        if os.path.exists(path):
            with open(path, 'rb+') as f:
                item2users = pkl.load(f)
        # else:
        #     item2users = {} # 长为3533的dict，key是item，value是user
        #     for features, _ in data_loaders:
        #         u_ids = features['user_id'].squeeze().tolist()
        #         i_ids = features['item_id'].squeeze().tolist()
        #         for i in range(len(i_ids)):
        #             iid = i_ids[i]
        #             uid = u_ids[i]
        #             # iid, uid = u_ids[i], i_ids[i]
        #             if iid not in item2users.keys():
        #                 item2users[iid] = []
        #             item2users[iid].append(uid)
        #     with open(path, 'wb+') as f:
        #         pkl.dump(item2users, f)
        avg_users_emb = []
        emb_dim = self.model.emb_layer[self.item_id_name].embedding_dim  # 16
        for item in range(self.model.emb_layer[self.item_id_name].num_embeddings):
            if item in item2users.keys():  # 如果存在，就取对应的user序列的emb的均值
                users = torch.Tensor(item2users[item]).long().to(device)
                avg_users_emb.append(
                    self.model.emb_layer['user_id'](users).mean(dim=0))
            else:
                avg_users_emb.append(torch.zeros(
                    emb_dim).to(device))  # 否则就加全0向量
        avg_users_emb = torch.stack(avg_users_emb, dim=0)
        self.avg_users_emb = nn.Embedding.from_pretrained(
            avg_users_emb, freeze=True)
        return

    def warm_item_id(self, x_dict):
        # 获取原始的item id embedding
        item_ids = x_dict[self.item_id_name]  # (2048,1)
        item_id_emb = self.origin_item_emb(item_ids).squeeze()  # (2048, 16)
        # 提取item的sideInfo的embedding
        item_embs = []
        for item_f in self.item_features:
            type = self.model.description[item_f][1]
            x = x_dict[item_f]
            if type == 'spr':
                emb = self.model.emb_layer[item_f](x).squeeze()
            elif type == 'ctn':
                emb = x
            elif type == 'seq':
                emb = self.model.emb_layer[item_f](x).sum(
                    dim=1, keepdim=True).squeeze()  # (2048, 16)
            else:
                raise ValueError(
                    'illegal feature tpye for warm: {}'.format(item_f))
            item_embs.append(emb)
        # (2048, 49),3个类别型特征的emb + 1个数值型
        sideinfo_emb = torch.concat(item_embs, dim=1)
        # 双路径编码
        # 用已有item id embedding
        mean = self.mean_encoder(torch.concat([item_id_emb], 1))  # (2048, 8)
        log_v = self.log_v_encoder(torch.concat([item_id_emb], 1))  # (2048, 8)
        z = mean + torch.exp(log_v * 0.5) * torch.randn(mean.size()
                                                        ).to(self.device)  # (2048, 8)，重参数化采样
        freq = x_dict['count']  # # (2048, 1)
        pred = self.decoder(torch.concat([z, freq], 1))  # (2048, 16)
        # 用item的sideInfo信息编码
        mean_p = self.mean_encoder_p(
            torch.concat([sideinfo_emb], 1))  # (2048, 8)
        log_v_p = self.log_v_encoder_p(
            torch.concat([sideinfo_emb], 1))  # (2048, 8)
        # 对齐两个分布
        reg_term = self.wasserstein(mean, log_v, mean_p, log_v_p)
        # 加序列
        user_emb = self.avg_users_emb(item_ids).detach().squeeze()
        if user_emb.sum() == 0:
            user_emb = self.model.emb_layer['user_id'](
                x_dict['user_id']).squeeze()
        shift = self.meta_shift(user_emb)
        # 最终预测结果
        # pred = pred + shift
        return pred, reg_term

    def forward(self, x_dict):
        item_ids = x_dict[self.item_id_name]  # (2048,1)
        item_id_emb = self.origin_item_emb(item_ids).squeeze()  # (2048, 16)
        warm_id_emb, reg_term = self.warm_item_id(x_dict)
        # 重建损失：warm emb 应接近原始 emb（对已知 item）
        recon_loss = torch.square(warm_id_emb - item_id_emb).sum(-1).mean()
        # 用 warm embedding 替换原 item emb，输入 deepfm 预测 CTR
        target = self.model.forward_with_item_id_emb(warm_id_emb, x_dict)
        return recon_loss, reg_term, target  # target:(2048, )

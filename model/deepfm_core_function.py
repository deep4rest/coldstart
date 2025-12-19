import torch

from model.layers import FactorizationMachine, MultiLayerPerceptron


class Core_Function_DeepFm(torch.nn.Module):

    def __init__(self, description, embed_dim, mlp_dims, dropout, item_id_name='item_id'):
        super().__init__()
        self.features = [name for name, _, type in description if type != 'label']  # 记录11个feature的名字
        self.description = {name: (size, type) for name, size, type in description}
        self.item_id_name = item_id_name
        self.build(embed_dim, mlp_dims, dropout)

    def build(self, embed_dim, mlp_dims, dropout):
        self.emb_layer = torch.nn.ModuleDict()
        self.ctn_emb_layer = torch.nn.ParameterDict()
        self.ctn_linear_layer = torch.nn.ModuleDict()
        self.embed_output_dim = 0
        for name, (size, type) in self.description.items():  # 开始处理每个特征，把每个特征都转化为embedding
            if type == 'spr':
                self.emb_layer[name] = torch.nn.Embedding(size, embed_dim)  # 创建了(6041,16)的矩阵
                self.embed_output_dim += embed_dim
            elif type == 'ctn':
                self.ctn_emb_layer[name] = torch.nn.Parameter(torch.zeros([1, embed_dim], requires_grad=True))
                self.ctn_linear_layer[name] = torch.nn.Linear(1, 1, bias=False)
                self.embed_output_dim += embed_dim
            elif type == 'seq':
                self.emb_layer[name] = torch.nn.Embedding(size, embed_dim)
                self.embed_output_dim += embed_dim
            elif type == 'label':
                pass
            else:
                raise ValueError('unkown feature type: {}'.format(type))

        self.embed_output_dim = 66 * 16
        self.fm = FactorizationMachine()
        self.mlp = MultiLayerPerceptron(self.embed_output_dim, mlp_dims, dropout)
        return

    # 参数初始化
    def init(self):
        for param in self.parameters():  # 参数初始化
            torch.nn.init.uniform_(param, -0.01, 0.01)

    def only_optimize_itemid(self):
        for name, param in self.named_parameters():
            if self.item_id_name not in name:
                param.requires_grad_(False)
            else:
                param.requires_grad_(True)
        return

    def optimize_all(self):
        for name, param in self.named_parameters():
            param.requires_grad_(True)
        return

    def forward(self, x_dict):  # 长为11的dict，对应11个特征，每个位置存着2048个特征值
        item_id_emb = self.emb_layer[self.item_id_name](x_dict[self.item_id_name])  # (?, 1, 16)item_id的embedding
        loss = self.forward_with_item_id_emb(item_id_emb, x_dict)
        return loss

    def forward_with_item_id_emb(self, item_id_emb, x_dict):
        if item_id_emb.dim() == 2:  # item_id_emb是(2048, 16)时，变为(2048, 1, 16)
            item_id_emb = item_id_emb.unsqueeze(1)
        linears = []
        embs = []
        # 把特征全转化为embedding，并连起来
        for name, (_, type) in self.description.items():
            if name == self.item_id_name or type == 'label':  # 不处理item_id和label
                continue
            x = x_dict[name]
            if type == 'spr':
                embs.append(self.emb_layer[name](x))
            elif type == 'ctn':
                embs.append((self.ctn_emb_layer[name] * x).unsqueeze(1))
                linears.append(self.ctn_linear_layer[name](x))
            elif type == 'seq':
                embs.append(self.emb_layer[name](x).sum(dim=1, keepdims=True))
            else:
                raise ValueError('unkwon feature: {}'.format(name))
        embs_item_id = embs + [item_id_emb]
        embs_copy = []
        for i in range(len(embs_item_id)):
            for j in range(i):
                embs_copy.append(embs_item_id[i] * embs_item_id[j])
        emb = torch.concat([item_id_emb] + embs + embs_copy, dim=1)  # (?, 11, 16)
        # emb = torch.concat([item_id_emb] + embs, dim=1) # (2048, 11, 16)
        # a = self.mlp(emb.view(-1, self.embed_output_dim)) # (2048, 1), self.embed_output_dim是176
        # linear_part = torch.concat(linears, dim=1).sum(dim=1, keepdims=True) # (?, 1)只有一个数值型特征
        res = (self.mlp(emb.view(-1, self.embed_output_dim))).squeeze(dim=1)
        return torch.sigmoid(res)
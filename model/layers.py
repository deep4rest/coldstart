import numpy as np  # 导入NumPy用于数值计算
import torch  # 导入PyTorch主库
import torch.nn.functional as F  # 导入常用函数式API


class FeaturesLinear(torch.nn.Module):  # FM中的线性部分

    def __init__(self, field_dims, output_dim=1):
        super().__init__()
        self.fc = torch.nn.Embedding(
            sum(field_dims), output_dim)  # 为离散特征建立Embedding以模拟一阶权重
        self.bias = torch.nn.Parameter(torch.zeros((output_dim,)))  # 线性偏置项
        self.offsets = np.array(
            (0, *np.cumsum(field_dims)[:-1]), dtype=np.long)  # 计算各field在Embedding中的偏移量

    def forward(self, x):
        # 为每列特征加上对应偏移，映射到同一Embedding表
        x = x + x.new_tensor(self.offsets).unsqueeze(0)
        return torch.sum(self.fc(x), dim=1) + self.bias  # 按字段求和得到一阶部分并加偏置


class FeaturesEmbedding(torch.nn.Module):  # 类别特征的Embedding层

    def __init__(self, field_dims, embed_dim):
        """
        :param x: Long tensor of size ``(batch_size, num_fields)``
        """
        super().__init__()
        self.embedding = torch.nn.Embedding(
            sum(field_dims), embed_dim)  # Embedding表
        self.offsets = np.array(
            (0, *np.cumsum(field_dims)[:-1]), dtype=np.long)  # 计算各field偏移
        torch.nn.init.xavier_uniform_(self.embedding.weight.data)  # Xavier初始化

    def forward(self, x):
        x = x + x.new_tensor(self.offsets).unsqueeze(0)  # 加偏移后取Embedding
        # 返回shape:(batch_size, num_fields, embed_dim)，为每个特征取出对应embedding
        return self.embedding(x)


class SeqFeatureEmbedding(torch.nn.Module):  # 序列特征Embedding（如多标签）

    def __init__(self, vocab_sizes, embed_dim):
        super().__init__()
        self.embedding = torch.nn.Embedding(
            sum(vocab_sizes), embed_dim)  # Embedding表
        self.offsets = np.array(
            (0, *np.cumsum(vocab_sizes)[:-1]), dtype=np.long)  # 不同序列字段的偏移
        torch.nn.init.xavier_uniform_(self.embedding.weight.data)  # 初始化

    def forward(self, x_list):
        embs = list()  # 存放各字段embedding和
        for i, x in enumerate(x_list):
            embs.append(self.embedding(
                x + self.offsets[i]).sum(dim=1, keepdims=True))  # 序列内求和，保持字段维度
        emb = torch.concat(embs, dim=1)  # 拼接所有字段
        return emb  # shape:(batch_size, num_seq_fields, embed_dim)


class FactorizationMachine(torch.nn.Module):  # 标准FM二阶交互

    def __init__(self, reduce_sum=True):
        super().__init__()
        self.reduce_sum = reduce_sum  # 是否对所有交互再求和

    def forward(self, x):
        """
        :param x: Float tensor of size ``(batch_size, num_fields, embed_dim)``
        """
        square_of_sum = torch.sum(x, dim=1) ** 2  # (∑v)^2
        sum_of_square = torch.sum(x ** 2, dim=1)  # ∑(v^2)
        ix = square_of_sum - sum_of_square  # 计算所有二阶交互
        if self.reduce_sum:
            ix = torch.sum(ix, dim=1, keepdim=True)  # 汇总到单个值
        return 0.5 * ix  # FM系数0.5


class MultiLayerPerceptron(torch.nn.Module):  # 通用多层感知机

    def __init__(self, input_dim, embed_dims, dropout, output_layer=True):
        super().__init__()
        layers = list()  # 按顺序堆叠层
        for embed_dim in embed_dims:
            layers.append(torch.nn.Linear(input_dim, embed_dim))  # 全连接
            layers.append(torch.nn.BatchNorm1d(embed_dim))  # BN稳定训练
            layers.append(torch.nn.ReLU())  # ReLU激活
            layers.append(torch.nn.Dropout(p=dropout))  # Dropout防过拟合
            input_dim = embed_dim  # 更新下一层输入维度
        if output_layer:
            layers.append(torch.nn.Linear(input_dim, 1))  # 最后一层输出1维
        self.mlp = torch.nn.Sequential(*layers)  # 打包为顺序模型

    def forward(self, x):
        """
        :param x: Float tensor of size ``(batch_size, embed_dim)``
        """
        return self.mlp(x)  # 前向传播


class Gate_mlp(torch.nn.Module):  # 简化版MLP（无BN/Dropout）

    def __init__(self, input_dim, embed_dims, output_layer=True):
        super().__init__()
        layers = list()  # 层列表
        for embed_dim in embed_dims:
            layers.append(torch.nn.Linear(input_dim, embed_dim))  # 全连接
            layers.append(torch.nn.ReLU())  # 激活
            input_dim = embed_dim  # 更新输入维
        if output_layer:
            layers.append(torch.nn.Linear(input_dim, 1))  # 可选输出层
        self.mlp = torch.nn.Sequential(*layers)  # 组装

    def forward(self, x):
        return self.mlp(x)  # 前向


class AttentionalFactorizationMachine(torch.nn.Module):  # AFM带注意力权重的FM

    def __init__(self, embed_dim, attn_size, dropouts):
        super().__init__()
        self.attention = torch.nn.Linear(embed_dim, attn_size)  # 注意力打分MLP
        self.projection = torch.nn.Linear(attn_size, 1)  # 将注意力隐藏层映射到标量权重
        self.fc = torch.nn.Linear(embed_dim, 1)  # 输出层
        self.dropouts = dropouts  # (attn_dropout, output_dropout)

    def forward(self, x):
        """
        :param x: Float tensor of size ``(batch_size, num_fields, embed_dim)``
        """
        num_fields = x.shape[1]  # 字段数
        row, col = list(), list()  # 存储两两组合索引
        for i in range(num_fields - 1):
            for j in range(i + 1, num_fields):
                row.append(i), col.append(j)  # 生成上三角索引
        p, q = x[:, row], x[:, col]  # 取出所有两两组合
        inner_product = p * q  # 按元素相乘对应交互
        attn_scores = F.relu(self.attention(inner_product))  # 注意力隐藏层
        attn_scores = F.softmax(self.projection(attn_scores), dim=1)  # 归一化权重
        attn_scores = F.dropout(
            attn_scores, p=self.dropouts[0], training=self.training)  # 注意力dropout
        attn_output = torch.sum(attn_scores * inner_product, dim=1)  # 加权求和交互
        attn_output = F.dropout(
            attn_output, p=self.dropouts[1], training=self.training)  # 输出前dropout
        return self.fc(attn_output)  # 线性输出


class CrossNetwork(torch.nn.Module):  # DCN交叉层

    def __init__(self, input_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers  # 交叉层数
        self.w = torch.nn.ModuleList([
            torch.nn.Linear(input_dim, 1, bias=False) for _ in range(num_layers)
        ])  # 每层的权重向量
        self.b = torch.nn.ParameterList([
            torch.nn.Parameter(torch.zeros((input_dim,))) for _ in range(num_layers)
        ])  # 每层的偏置向量

    def forward(self, x):
        """
        :param x: Float tensor of size ``(batch_size, num_fields, embed_dim)``
        """
        x0 = x  # 原始输入
        for i in range(self.num_layers):
            # self.w里面有num_layers个Linear，每个Linear相当于做了次点积，输出是(batch_size, 1)
            xw = self.w[i](x)
            # 执行交叉：x_{l+1} = x0 * w^T x_l + b + x_l
            x = x0 * xw + self.b[i] + x
        return x  # 返回交叉后的特征

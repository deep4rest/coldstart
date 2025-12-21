import torch
from torch import nn

from model.layers import FactorizationMachine, MultiLayerPerceptron


class DeepFactorizationMachineModel(nn.Module):
    """
    Standard DeepFM:
    - Linear part captures first-order effects.
    - FM part captures pairwise feature interactions.
    - Deep MLP captures higher-order interactions.
    The `description` argument should be a list of (name, vocab_size, type),
    where type is one of {"spr", "ctn", "seq", "label"}.
    """

    def __init__(self, description, embed_dim=16, mlp_dims=(128, 64), dropout=0.2, item_id_name="item_id"):
        super().__init__()
        # 记录11个feature的名字
        self.features = [name for name, _,
                         type in description if type != 'label']
        self.description = {name: (size, ftype)
                            for name, size, ftype in description}
        self.item_id_name = item_id_name
        self.build(embed_dim, mlp_dims, dropout)

    def build(self, embed_dim, mlp_dims, dropout):
        # Embeddings for sparse & sequence features; parameters for continuous features
        self.emb_layer = torch.nn.ModuleDict()
        self.ctn_emb = nn.ParameterDict()

        # Linear terms for sparse & continuous features
        self.sparse_linear = nn.ModuleDict()
        self.ctn_linear = nn.ModuleDict()

        # Track how many fields feed into FM/MLP
        self.embed_output_dim = 0
        for name, (size, ftype) in self.description.items():
            if ftype == "spr":
                self.emb_layer[name] = nn.Embedding(size, embed_dim)
                self.sparse_linear[name] = nn.Embedding(size, 1)
                self.embed_output_dim += embed_dim
            elif ftype == "ctn":
                self.ctn_emb[name] = nn.Parameter(
                    torch.zeros([1, embed_dim], requires_grad=True))
                self.ctn_linear[name] = nn.Linear(1, 1, bias=False)
                self.embed_output_dim += embed_dim
            elif ftype == "seq":
                self.emb_layer[name] = nn.Embedding(size, embed_dim)
                self.embed_output_dim += embed_dim
            elif ftype == "label":
                # Label is the target; skip building layers
                continue
            else:
                raise ValueError(f"Unknown feature type: {ftype}")

        self.fm = FactorizationMachine()
        self.mlp = MultiLayerPerceptron(
            self.embed_output_dim, mlp_dims, dropout)

    def init(self):
        """Uniformly initialize all parameters."""
        for param in self.parameters():
            nn.init.uniform_(param, -0.01, 0.01)

    def only_optimize_itemid(self):
        """Freeze all parameters except those related to item_id."""
        for name, param in self.named_parameters():
            param.requires_grad_(self.item_id_name in name)

    def optimize_all(self):
        """Unfreeze all parameters."""
        for _, param in self.named_parameters():
            param.requires_grad_(True)

    def forward(self, x_dict):  # 长为11的dict，对应11个特征，每个位置存着2048个特征值
        item_id_emb = self.emb_layer[self.item_id_name](
            x_dict[self.item_id_name])  # (?, 1, 16)item_id的embedding

        return self.forward_with_item_id_emb(item_id_emb, x_dict)

    def forward_with_item_id_emb(self, item_id_emb, x_dict):
        if item_id_emb.dim() == 2:  # item_id_emb是(2048, 16)时，变为(2048, 1, 16)
            item_id_emb = item_id_emb.unsqueeze(1)

        fm_fields = []
        linear_terms = []

        for name, (size, ftype) in self.description.items():
            if ftype == "label":
                continue

            x = x_dict[name]

            if name == self.item_id_name:
                emb = item_id_emb  # 使用传入的item_id_emb
            elif ftype == "spr":
                emb = self.emb_layer[name](x)  # (B, 1, embed_dim)
                linear_terms.append(self.sparse_linear[name](x).sum(dim=1))
            elif ftype == "ctn":
                # (B, 1, embed_dim)
                emb = (x * self.ctn_emb[name]).unsqueeze(1)
                linear_terms.append(self.ctn_linear[name](x))
            elif ftype == "seq":
                """
                TO DO
                池化,需要变成混合序列
                """
                seq_emb = self.emb_layer[name](x)  # (B, L, embed_dim)
                emb = seq_emb.sum(dim=1, keepdim=True)  # (B, 1, embed_dim)
            else:
                raise ValueError(f"Unknown feature type: {ftype}")

            fm_fields.append(emb)

        # Concatenate all fields for FM & deep part
        fm_input = torch.cat(fm_fields, dim=1)  # (B, num_fields, embed_dim)
        fm_output = self.fm(fm_input)  # (B, 1)
        deep_output = self.mlp(
            fm_input.view(fm_input.size(0), -1))  # (B, 1)
        linear_part = torch.stack(linear_terms, dim=1).sum(dim=1)  # (B, 1)

        logits = linear_part + fm_output + deep_output
        return torch.sigmoid(logits.squeeze(1))

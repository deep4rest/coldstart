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
        self.description = {name: (size, ftype)
                            for name, size, ftype in description}
        self.item_id_name = item_id_name

        # Embeddings for sparse & sequence features; parameters for continuous features
        self.sparse_emb = nn.ModuleDict()
        self.seq_emb = nn.ModuleDict()
        self.ctn_emb = nn.ParameterDict()

        # Linear terms for sparse & continuous features
        self.sparse_linear = nn.ModuleDict()
        self.ctn_linear = nn.ModuleDict()

        # Track how many fields feed into FM/MLP
        self.embed_output_dim = 0
        for name, (size, ftype) in self.description.items():
            if ftype == "spr":
                self.sparse_emb[name] = nn.Embedding(size, embed_dim)
                self.sparse_linear[name] = nn.Embedding(size, 1)
                self.embed_output_dim += embed_dim
            elif ftype == "ctn":
                self.ctn_emb[name] = nn.Parameter(torch.zeros(1, embed_dim))
                self.ctn_linear[name] = nn.Linear(1, 1, bias=False)
                self.embed_output_dim += embed_dim
            elif ftype == "seq":
                self.seq_emb[name] = nn.Embedding(size, embed_dim)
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

    def forward(self, x_dict):
        """
        x_dict: mapping feature_name -> tensor
        - spr: LongTensor of shape (B, 1) or (B,)
        - ctn: FloatTensor of shape (B, 1)
        - seq: LongTensor of shape (B, L)
        Returns: sigmoid logits of shape (B,)
        """
        linear_terms = []
        fm_fields = []

        for name, (size, ftype) in self.description.items():
            if ftype == "label":
                continue

            x = x_dict[name]

            if ftype == "spr":
                # Linear term for first-order weight
                linear_terms.append(self.sparse_linear[name](x).sum(dim=1))
                # Embedding for FM/MLP
                fm_fields.append(self.sparse_emb[name](x).unsqueeze(1))
            elif ftype == "ctn":
                # Continuous value scaled by learnable embedding vector
                # (B, 1, embed_dim)
                emb = (x * self.ctn_emb[name]).unsqueeze(1)
                fm_fields.append(emb)
                linear_terms.append(self.ctn_linear[name](x))
            elif ftype == "seq":
                # Sum/mean pooling over sequence tokens
                seq_emb = self.seq_emb[name](
                    x)               # (B, L, embed_dim)
                # (B, 1, embed_dim)
                pooled = seq_emb.sum(dim=1, keepdim=True)
                fm_fields.append(pooled)
            else:
                raise ValueError(f"Unknown feature type: {ftype}")

        # Concatenate all fields for FM & deep part
        # (B, num_fields, embed_dim)
        fm_input = torch.cat(fm_fields, dim=1)
        fm_output = self.fm(fm_input)                        # (B, 1)
        deep_output = self.mlp(fm_input.view(fm_input.size(0), -1))  # (B, 1)
        linear_part = torch.stack(linear_terms, dim=1).sum(dim=1)    # (B, 1)

        logits = linear_part + fm_output + deep_output
        return torch.sigmoid(logits.squeeze(1))

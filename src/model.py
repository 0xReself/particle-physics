import torch
import torch.nn as nn


class AttentionPooling(nn.Module):
    def __init__(self, input_dim, hidden_dim=None):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = input_dim
        self.attn = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.Tanh(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        # x: [batch, set_size, dim]
        scores = self.attn(x)
        weights = torch.softmax(scores, dim=1)
        return (x * weights).sum(dim=1)


class SelfAttentionLayer(nn.Module):
    def __init__(self, hidden_dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=hidden_dim, num_heads=num_heads, batch_first=True, dropout=dropout
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        # x: [batch, set_size, dim]
        attn_out, _ = self.mha(x, x, x)
        return self.norm(x + self.dropout(attn_out))


class DeepSets(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_dim=128,
        output_dim=1,
        phi_layers=3,
        rho_layers=2,
        dropout=0.1,
        use_self_attn=True,
        num_attention_layers=1,
        pooling_type="attention",
    ):
        """
        Deep Sets implementation.

        Args:
            input_dim (int): Number of input features per event.
            hidden_dim (int): Dimension of the latent embedding and hidden layers.
            output_dim (int): Dimension of the output (1 for regression, N for classification).
            phi_layers (int): Number of layers in the feature extractor (event processing).
            rho_layers (int): Number of layers in the final predictor (post-aggregation).
        """
        super().__init__()

        phi_modules = []
        curr_dim = input_dim
        for i in range(phi_layers):
            phi_modules.append(nn.Linear(curr_dim, hidden_dim))
            phi_modules.append(nn.LayerNorm(hidden_dim))
            phi_modules.append(nn.ReLU())
            phi_modules.append(nn.Dropout(dropout))
            curr_dim = hidden_dim
        self.phi = nn.Sequential(*phi_modules)

        self.use_self_attn = use_self_attn
        self.pooling_type = pooling_type
        if use_self_attn:
            self.self_attn_layers = nn.ModuleList(
                [
                    SelfAttentionLayer(hidden_dim, num_heads=4, dropout=dropout)
                    for _ in range(num_attention_layers)
                ]
            )

        rho_modules = []
        curr_dim = hidden_dim
        for i in range(rho_layers - 1):
            rho_modules.append(nn.Linear(curr_dim, hidden_dim))
            rho_modules.append(nn.LayerNorm(hidden_dim))
            rho_modules.append(nn.ReLU())
            rho_modules.append(nn.Dropout(dropout))
            curr_dim = hidden_dim

        rho_modules.append(nn.Linear(curr_dim, output_dim))
        self.rho = nn.Sequential(*rho_modules)

        self.pooling = AttentionPooling(hidden_dim)

    def forward(self, x):
        """
        Args:
            x: Input tensor of shape [batch_size, set_size, input_dim]
        Returns:
            output: Tensor of shape [batch_size] (if output_dim=1) or [batch_size, output_dim]
        """
        event_embeddings = self.phi(x)

        if self.use_self_attn:
            for attn in self.self_attn_layers:
                event_embeddings = attn(event_embeddings)

        if self.pooling_type == "max":
            set_embedding = event_embeddings.max(dim=1)[0]
        else:
            set_embedding = self.pooling(event_embeddings)

        output = self.rho(set_embedding)

        if output.shape[-1] == 1:
            return output.squeeze(-1)
        return output

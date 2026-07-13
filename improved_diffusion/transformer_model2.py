from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertEncoder
import os
from pathlib import Path
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from .GeneVAE import GeneVAE
from .nn import SiLU, timestep_embedding


class CrossAttnBlock(nn.Module):
    """
    Bidirectional / unidirectional cross-attention block:
    - Multi-head attention (Q from query, K/V from context)
    - Residual + FFN + LayerNorm
    Shape convention: input [B, L, D]
    """
    def __init__(self, dim, num_heads, dropout=0.1, ffn_ratio=4.0):
        super().__init__()
        self.mha = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True
        )
        self.ln1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, int(ffn_ratio * dim)),
            SiLU(),
            nn.Dropout(dropout),
            nn.Linear(int(ffn_ratio * dim), dim),
        )
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, query, context, context_mask=None):
        kpm = None
        if context_mask is not None:
            kpm = ~(context_mask.bool())

        q = self.ln1(query)
        k = context
        v = context
        out, _ = self.mha(q, k, v, key_padding_mask=kpm, need_weights=False)
        query = query + self.drop(out)

        y = self.ln2(query)
        y = self.ffn(y)
        query = query + self.drop(y)
        return query


class TransformerNetModel2(nn.Module):
    def __init__(
        self,
        in_channels,
        model_channels,
        dropout=0.1,
        num_classes=None,
        use_checkpoint=False,
        config=None,
        config_name='bert-base-uncased',
        training_mode='emb',
        vocab_size=None,
        experiment_mode='lm',
        init_pretrained=False,
        logits_mode=1,
        num_heads=8,
        hidden_size=768,
        num_attention_heads=12,
        num_hidden_layers=12,
        mask=False,
        num_props: int = 3,
        gene_token_len: int = 8,
        ffn_ratio: float = 4.0,
        gene_vae_path: str = None,
    ):
        super().__init__()

        config = BertConfig(
            is_decoder=True,
            add_cross_attention=True,
            hidden_dropout_prob=dropout,
            hidden_size=hidden_size,
            num_attention_heads=num_attention_heads,
            num_hidden_layers=num_hidden_layers,
            vocab_size=30522,
            max_position_embeddings=1024,
        )
        self.hidden_size = config.hidden_size
        self.max_pos = config.max_position_embeddings

        self.vae_model = GeneVAE(
            input_size=978,
            hidden_sizes=[512, 256, 128],
            latent_size=64,
            output_size=978,
            activation_fn=nn.ReLU(),
            dropout=0.2
        )
        default_vae_path = Path(__file__).resolve().parents[1] / "models" / "saved_gene_vae_train_13755_gen3.pkl"
        vae_path = Path(
            gene_vae_path
            or os.environ.get("JOPMOL_GENE_VAE_PATH", default_vae_path)
        ).expanduser()
        if not vae_path.is_file():
            raise FileNotFoundError(
                f"GeneVAE checkpoint not found at {vae_path}. Set gene_vae_path or "
                "the JOPMOL_GENE_VAE_PATH environment variable."
            )
        vae_state_dict = torch.load(vae_path, map_location="cpu")
        self.vae_model.load_state_dict(vae_state_dict)
        self.vae_model.eval()

        self.gene_tokens_proj = nn.Linear(1042, gene_token_len * config.hidden_size)
        self.gene_pos = nn.Embedding(gene_token_len, config.hidden_size)
        self.gene_token_len = gene_token_len

        self.mask = mask
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.dropout_prob = dropout
        self.logits_mode = logits_mode

        self.word_embedding = nn.Embedding(vocab_size, in_channels)
        self.lm_head = nn.Linear(in_channels, vocab_size)
        self.lm_head.weight = self.word_embedding.weight

        self.num_props = num_props
        self.prop_linears = None
        self.prop_type_embedding = None
        self.use_prop_norm = False
        self.register_buffer("prop_mean", torch.empty(0))
        self.register_buffer("prop_std", torch.empty(0))
        self.token_type_embedding = nn.Embedding(2, config.hidden_size)

        self.desc_down_proj = nn.Sequential(
            nn.Linear(768, config.hidden_size),
            SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        )
        self.desc_ln = nn.LayerNorm(config.hidden_size)

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, time_embed_dim),
            SiLU(),
            nn.Linear(time_embed_dim, config.hidden_size),
        )

        self.input_up_proj = nn.Sequential(
            nn.Linear(in_channels, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, config.hidden_size)
        )

        self.input_transformers = BertEncoder(config)

        self.register_buffer(
            "position_ids",
            torch.arange(config.max_position_embeddings).expand((1, -1))
        )
        self.position_embeddings = nn.Embedding(
            config.max_position_embeddings, config.hidden_size
        )
        self.LayerNorm = nn.LayerNorm(
            config.hidden_size, eps=config.layer_norm_eps
        )
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

        self.output_down_proj = nn.Sequential(
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.Tanh(),
            nn.Linear(config.hidden_size, in_channels)
        )

        self.text_to_gene = CrossAttnBlock(
            dim=config.hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            ffn_ratio=ffn_ratio
        )
        self.gene_to_text = CrossAttnBlock(
            dim=config.hidden_size,
            num_heads=num_heads,
            dropout=dropout,
            ffn_ratio=ffn_ratio
        )
        self.fuse_ln = nn.LayerNorm(config.hidden_size)
        self.fuse_proj = nn.Linear(config.hidden_size, config.hidden_size)
        self._ensure_prop_modules(num_props, torch.device("cpu"))

    def _ensure_prop_modules(self, K: int, device):
        if self.num_props is None:
            self.num_props = K
        if self.prop_linears is None:
            self.prop_linears = nn.ModuleList(
                [nn.Linear(1, self.hidden_size) for _ in range(K)]
            )
            self.prop_type_embedding = nn.Embedding(K, self.hidden_size)
            self.prop_mean = torch.zeros(K, device=device)
            self.prop_std = torch.ones(K, device=device)
            self.prop_linears.to(device)
            self.prop_type_embedding.to(device)
        else:
            if self.num_props != K:
                raise ValueError(
                    f"Model initialized with K={self.num_props}, "
                    f"but received K={K}."
                )

    @torch.no_grad()
    def set_prop_norm(self, means, stds):
        if self.num_props is None or self.prop_mean.numel() == 0:
            raise RuntimeError("Call _ensure_prop_modules before set_prop_norm.")
        means = torch.as_tensor(
            means, dtype=torch.float32, device=self.prop_mean.device
        )
        stds = torch.as_tensor(
            stds, dtype=torch.float32, device=self.prop_std.device
        )
        if means.numel() != self.num_props or stds.numel() != self.num_props:
            raise ValueError(
                f"Expected length K={self.num_props}, "
                f"got mean={means.numel()}, std={stds.numel()}."
            )
        self.prop_mean = means
        self.prop_std = torch.clamp(stds, min=1e-6)
        self.use_prop_norm = True

    def get_embeds(self, input_ids):
        return self.word_embedding(input_ids)

    def get_logits(self, hidden_repr):
        if self.logits_mode == 1:
            return self.lm_head(hidden_repr)
        elif self.logits_mode == 2:
            emb_norm = (self.lm_head.weight ** 2).sum(-1).view(-1, 1)
            text_emb_t = hidden_repr.view(
                -1, hidden_repr.size(-1)
            ).transpose(0, 1)
            arr_norm = (hidden_repr ** 2).sum(-1).view(-1, 1)
            dist = (
                emb_norm
                + arr_norm.transpose(0, 1)
                - 2.0 * torch.mm(self.lm_head.weight, text_emb_t)
            )
            scores = torch.sqrt(torch.clamp(dist, 0.0, np.inf)).view(
                emb_norm.size(0),
                hidden_repr.size(0),
                hidden_repr.size(1)
            )
            return -scores.permute(1, 2, 0).contiguous()
        else:
            raise NotImplementedError

    def cosine_similarity_loss(self, seq_hidden, gene_tokens):
        h = seq_hidden.mean(dim=1)
        g = gene_tokens.mean(dim=1)
        h = F.normalize(h, p=2, dim=-1)
        g = F.normalize(g, p=2, dim=-1)
        cos_sim = F.cosine_similarity(h, g, dim=-1)
        return (1 - cos_sim).mean()

    def forward(
        self,
        x,
        timesteps,
        desc_state,
        desc_mask,
        gene_expression,
        chemical_metric,
        y=None
    ):
        device = x.device
        B, L = x.size(0), x.size(1)
        assert chemical_metric.dim() == 2
        K = chemical_metric.size(1)

        if (
            self.prop_linears is None
            or self.prop_type_embedding is None
            or self.num_props is None
        ):
            raise RuntimeError(
                "Property modules are not initialized. "
                "Call _ensure_prop_modules before training."
            )
        if self.num_props != K:
            raise ValueError(
                f"Expected K={self.num_props}, but got K={K}."
            )

        emb_t = self.time_embed(
            timestep_embedding(timesteps, self.model_channels)
        )

        if self.mask:
            threshold = 200
            desc_state = torch.where(
                (timesteps.reshape(-1, 1, 1) < threshold),
                torch.zeros_like(desc_state),
                desc_state
            )
            desc_mask = torch.where(
                (timesteps.reshape(-1, 1) < threshold),
                torch.zeros_like(desc_mask),
                desc_mask
            )

        emb_x = self.input_up_proj(x)

        props = chemical_metric
        if self.use_prop_norm:
            props = (
                (props - self.prop_mean.view(1, -1))
                / self.prop_std.view(1, -1)
            )

        prop_tokens = []
        for i in range(K):
            vi = props[:, i:i + 1]
            tok = self.prop_linears[i](vi).unsqueeze(1)
            tok = tok + self.prop_type_embedding(
                torch.full((B, 1), i, dtype=torch.long, device=device)
            )
            prop_tokens.append(tok)
        prop_tok = torch.cat(prop_tokens, dim=1)

        token_type = torch.ones((B, L), dtype=torch.long, device=device)
        emb_x = emb_x + self.token_type_embedding(token_type)

        emb_x = torch.cat([prop_tok, emb_x], dim=1)
        seq_length = emb_x.size(1)
        if seq_length > self.max_pos:
            raise ValueError(
                f"Sequence length {seq_length} exceeds max_pos {self.max_pos}."
            )

        position_ids = self.position_ids[:, :seq_length]
        emb_inputs = (
            self.position_embeddings(position_ids)
            + emb_x
            + emb_t.unsqueeze(1).expand(-1, seq_length, -1)
        )
        emb_inputs = self.dropout(self.LayerNorm(emb_inputs))

        desc_state = self.desc_ln(self.desc_down_proj(desc_state))
        desc_state = self.dropout(desc_state)

        mu, logvar = self.vae_model(gene_expression)
        latent_1042 = torch.cat([gene_expression, mu], dim=-1)
        gene_tokens = self.gene_tokens_proj(latent_1042)
        gene_tokens = gene_tokens.view(
            B, self.gene_token_len, self.hidden_size
        )

        gene_pos_ids = torch.arange(
            self.gene_token_len, device=device
        ).unsqueeze(0).expand(B, -1)
        gene_tokens = gene_tokens + self.gene_pos(gene_pos_ids)
        gene_tokens = self.dropout(gene_tokens)
        gene_mask = torch.ones(B, self.gene_token_len, device=device)

        text_enh = self.text_to_gene(
            desc_state, gene_tokens, context_mask=gene_mask
        )
        gene_enh = self.gene_to_text(
            gene_tokens, desc_state, context_mask=desc_mask
        )

        fused_context = torch.cat([text_enh, gene_enh], dim=1)
        fused_context = self.fuse_ln(fused_context)
        fused_context = self.fuse_proj(fused_context)

        fused_mask = torch.cat([desc_mask, gene_mask], dim=1).to(device)
        fused_mask_4d = fused_mask[:, None, None, :]
        fused_mask_4d = (1 - fused_mask_4d.float()) * -10000.0

        out = self.input_transformers(
            emb_inputs,
            encoder_hidden_states=fused_context,
            encoder_attention_mask=fused_mask_4d,
        )
        hs = out[0] if isinstance(out, tuple) else out.last_hidden_state

        cos_sim_loss = self.cosine_similarity_loss(hs, gene_tokens)

        h_full = self.output_down_proj(hs)
        h = h_full[:, K:, :]
        return h.type(x.dtype), cos_sim_loss

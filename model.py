
import torch
import torch.nn as nn


class TinyGPT(nn.Module):
    def __init__(
        self,
        vocab_size,
        context_length,
        embedding_dim,
        num_heads=4
    ):
        super().__init__()

        # 1. Token and position embeddings
        self.token_embedding = nn.Embedding(
            vocab_size, embedding_dim
        )
        self.position_embedding = nn.Embedding(
            context_length, embedding_dim
        )

        # 2. First normalization layer
        self.ln1 = nn.LayerNorm(embedding_dim)

        # 3. Causal multi-head self-attention
        self.self_attention = nn.MultiheadAttention(
            embed_dim=embedding_dim,
            num_heads=num_heads,
            batch_first=True
        )

        # 4. Second normalization layer
        self.ln2 = nn.LayerNorm(embedding_dim)

        # 5. Feed-forward network
        self.feed_forward = nn.Sequential(
            nn.Linear(embedding_dim, 4 * embedding_dim),
            nn.GELU(),
            nn.Linear(4 * embedding_dim, embedding_dim)
        )
        # Convert each token's vector into vocabulary scores
        self.lm_head = nn.Linear(embedding_dim, vocab_size)
        self.ln_f = nn.LayerNorm(embedding_dim)
    def forward(self, input_ids):
        # input_ids shape: (batch_size, sequence_length)
        _, sequence_length = input_ids.shape

        # Create position numbers: 0, 1, 2, ...
        positions = torch.arange(
            sequence_length,
            device=input_ids.device
        )

        # Convert token IDs and positions into vectors
        token_vectors = self.token_embedding(input_ids)
        position_vectors = self.position_embedding(positions)

        # Combine token meaning and position information
        x = token_vectors + position_vectors

        # Create a mask that blocks attention to future tokens
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=input_ids.device
            ),
            diagonal=1
        ).bool()

        # Normalize before attention
        normalized_x = self.ln1(x)

        # Self-attention: query, key, and value come from normalized_x
        attention_output, _ = self.self_attention(
            normalized_x,
            normalized_x,
            normalized_x,
            attn_mask=causal_mask,
            need_weights=False
        )

        # Residual connection: keep the original information
        x = x + attention_output

        # Normalize before the feed-forward network
        normalized_x = self.ln2(x)

        # Process each token's representation
        feed_forward_output = self.feed_forward(normalized_x)

        # Another residual connection
        x = x + feed_forward_output

        # Final normalization before predicting vocabulary scores
        x = self.ln_f(x)

        # Convert each token's representation into vocabulary logits
        logits = self.lm_head(x)

        return logits
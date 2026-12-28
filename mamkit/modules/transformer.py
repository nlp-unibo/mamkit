import math

import torch
import torch.nn as nn


def sinusoids(length: int, d_model: int) -> torch.Tensor:
    """Sinusoidal positional encodings of shape [1, length, d_model]."""
    position = torch.arange(length).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
    pe = torch.zeros(1, length, d_model)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)
    return pe


class PositionalEncoding(nn.Module):
    """Adds sinusoidal positional encodings to a sequence, then dropout.

    The encodings of the first ``max_len`` positions are stored once. A longer
    sequence gets encodings computed for its own length.
    """

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        self.register_buffer("pe", sinusoids(max_len, d_model))

    def forward(self, x):
        """Encodes ``x`` of shape [bs, T, d]."""
        length, d_model = x.shape[1:]
        if length > self.pe.shape[1]:
            pe = sinusoids(length, d_model).to(x)
        else:
            pe = self.pe[:, :length]
        return self.dropout(x + pe)


class CustomScaleDotProductAttention(nn.Module):
    """Scaled dot-product attention over text tokens followed by audio frames.

    The attention weights of each modality are rescaled by its share of the
    valid positions, so that a long clip does not outweigh a short text.
    """

    def __init__(self):
        super().__init__()
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, q, k, v, text_mask, audio_mask):
        """
        Args:
            q: queries of shape [bs, heads, T, d]
            k: keys of shape [bs, heads, T, d]
            v: values of shape [bs, heads, T, d]
            text_mask: mask of the text tokens, of shape [bs, T_text]
            audio_mask: mask of the audio frames, of shape [bs, T_audio]
        """
        score = (q @ k.transpose(2, 3)) / math.sqrt(k.size(-1))

        # Mask the padded queries and the padded keys.
        padding_mask = torch.cat((text_mask, audio_mask), dim=1)[:, None, :]
        score = score.masked_fill(padding_mask.unsqueeze(-1) == 0, -10_000)
        score = score.masked_fill(padding_mask.unsqueeze(1) == 0, -10_000)
        score = self.softmax(score)

        # One coefficient per modality, of shape [bs, 1].
        text_lengths = text_mask.sum(dim=1, keepdim=True)
        audio_lengths = audio_mask.sum(dim=1, keepdim=True)
        total_lengths = text_lengths + audio_lengths
        coefficients = torch.cat(
            (
                text_mask * (total_lengths / (2 * text_lengths)),
                audio_mask * (total_lengths / (2 * audio_lengths)),
            ),
            dim=1,
        )
        score = score * coefficients[:, None, None, :]
        return score @ v, score


class CustomMultiHeadAttention(nn.Module):
    """
    Multi Head Attention Class for Transformer
    """

    def __init__(self, d_model, n_head):
        """
        Args:
            d_model: dimension of model
            n_head: number of heads
        """
        super().__init__()
        self.n_head = n_head
        self.attention = CustomScaleDotProductAttention()
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_concat = nn.Linear(d_model, d_model)

    def forward(self, q, k, v, text_mask, audio_mask):
        """
        Args:
            q: query (decoder)
            k: key (encoder)
            v: value (encoder)
            text_mask: mask for text sequence
            audio_mask: mask for audio sequence
        """
        # 1. dot product with weight matrices
        q, k, v = self.w_q(q), self.w_k(k), self.w_v(v)

        # 2. split tensor by number of heads
        q, k, v = self.split(q), self.split(k), self.split(v)

        # 3. do scale dot product to compute similarity
        out, _ = self.attention(q, k, v, text_mask, audio_mask)

        # 4. concat and pass to linear layer
        out = self.concat(out)
        return self.w_concat(out)

    def split(self, tensor):
        """
        split tensor by number of head

        Args:
            tensor: [batch_size, length, d_model]
        """

        batch_size, length, d_model = tensor.size()
        d_tensor = d_model // self.n_head
        return tensor.view(batch_size, length, self.n_head, d_tensor).transpose(1, 2)

    def concat(self, tensor):
        """
        inverse function of self.split(tensor : torch.Tensor)
        Args:
            tensor: [batch_size, head, length, d_tensor]
        """
        batch_size, head, length, d_tensor = tensor.size()
        d_model = head * d_tensor

        tensor = tensor.transpose(1, 2).contiguous().view(batch_size, length, d_model)
        return tensor


class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed Forward Layer
    """

    def __init__(self, d_model, hidden, drop_prob=0.1):
        """
        Args:
            d_model: dimension of model
            hidden: dimension of hidden layer
            drop_prob: dropout rate
        """
        super().__init__()
        self.linear1 = nn.Linear(d_model, hidden)
        self.linear2 = nn.Linear(hidden, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=drop_prob)

    def forward(self, x):
        """
        Args:
            x: input tensor
        """
        x = self.linear1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear2(x)
        return x


class CustomEncoderLayer(nn.Module):
    """
    Encoder Layer Class
    """

    def __init__(self, d_model, ffn_hidden, n_head, drop_prob):
        """
        Args:
            d_model: dimension of model
            ffn_hidden: dimension of hidden layer
            n_head: number of heads
            drop_prob: dropout rate
        """
        super().__init__()
        self.attention = CustomMultiHeadAttention(d_model=d_model, n_head=n_head)
        self.norm1 = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout1 = nn.Dropout(p=drop_prob)

        self.ffn = PositionwiseFeedForward(
            d_model=d_model, hidden=ffn_hidden, drop_prob=drop_prob
        )
        self.norm2 = nn.LayerNorm(d_model, eps=1e-12)
        self.dropout2 = nn.Dropout(p=drop_prob)

    def forward(self, x, text_mask, audio_mask):
        """
        Args:
            x: input tensor
            text_mask: mask for text sequence
            audio_mask: mask for audio sequence
        """
        # 1. compute self attention
        _x = x
        x = self.attention(q=x, k=x, v=x, text_mask=text_mask, audio_mask=audio_mask)

        # 2. add and norm
        x = self.dropout1(x)
        x = self.norm1(x + _x)

        # 3. positionwise feed forward network
        _x = x
        x = self.ffn(x)

        # 4. add and norm
        x = self.dropout2(x)
        x = self.norm2(x + _x)
        return x


class CustomEncoder(nn.Module):
    """
    Encoder Class
    """

    def __init__(self, d_model, ffn_hidden, n_head, n_layers, drop_prob):
        """
        Args:
            d_model: dimension of model
            ffn_hidden: dimension of hidden layer
            n_head: number of heads
            n_layers: number of layers
            drop_prob: dropout rate
        """
        super().__init__()

        self.layers = nn.ModuleList(
            [
                CustomEncoderLayer(
                    d_model=d_model,
                    ffn_hidden=ffn_hidden,
                    n_head=n_head,
                    drop_prob=drop_prob,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, embedding, text_mask, audio_mask):
        """
        Args:
            embedding: input tensor
            text_mask: mask for text sequence
            audio_mask: mask for audio sequence
        """
        x = embedding
        for layer in self.layers:
            x = layer(x, text_mask, audio_mask)

        return x


class MulTACrossAttentionBlock(torch.nn.Module):
    """
    Class for the cross modal attention block
    """

    def __init__(
        self, embedding_dim, d_ffn, num_heads=4, dropout_prob=0.1, ffn_dropout_prob=0.1
    ):
        """
        Args:
            embedding_dim: dimension of the embedding
            d_ffn: dimension of the feed forward layer
            num_heads: number of heads to use
            dropout_prob: dropout of the attention weights
            ffn_dropout_prob: dropout inside the feed forward layer
        """
        super().__init__()
        self.embedding_dim = embedding_dim
        self.d_ffn = d_ffn
        self.num_heads = num_heads
        self.dropout_prob = dropout_prob
        self.layer_norm = torch.nn.LayerNorm(self.embedding_dim)
        self.mh_attention = torch.nn.MultiheadAttention(
            embed_dim=self.embedding_dim,
            num_heads=self.num_heads,
            dropout=self.dropout_prob,
            batch_first=True,
        )
        self.pointwise_ff = PositionwiseFeedForward(
            d_model=self.embedding_dim, hidden=self.d_ffn, drop_prob=ffn_dropout_prob
        )

    def forward(self, elem_a, elem_b, attn_mask):
        """
        Forward pass of the model
        Args:
            elem_a: elements of the modality A
            elem_b: elements of the modality B
            attn_mask: mask of modality B, with 1 for valid positions and 0 for padding
        """
        elem_a = self.layer_norm(elem_a)
        elem_b = self.layer_norm(elem_b)

        # cross modal attention with elem_a as query and elem_b as key and value
        mh_out, _ = self.mh_attention(
            elem_a,
            elem_b,
            elem_b,
            key_padding_mask=~attn_mask.to(torch.bool),
            need_weights=False,
        )
        # residual connection
        add_out = mh_out + elem_a

        add_out_norm = self.layer_norm(add_out)
        out_ffn = self.pointwise_ff(add_out_norm)
        out = out_ffn + add_out
        return out

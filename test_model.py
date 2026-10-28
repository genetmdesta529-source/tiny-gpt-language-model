
import torch
from model import TinyGPT

VOCAB_SIZE = 50257
CONTEXT_LENGTH = 63
EMBEDDING_DIM = 64

model = TinyGPT(
    vocab_size=VOCAB_SIZE,
    context_length=CONTEXT_LENGTH,
    embedding_dim=EMBEDDING_DIM
)

input_ids = torch.randint(
    0, VOCAB_SIZE, (4, CONTEXT_LENGTH)
)

logits = model(input_ids)

print("Input shape:", input_ids.shape)
print("Output shape:", logits.shape)

assert logits.shape == (
    4,
    CONTEXT_LENGTH,
    VOCAB_SIZE
)

print("Language model output test passed!")

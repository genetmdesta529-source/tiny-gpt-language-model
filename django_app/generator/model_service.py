
import sys
from pathlib import Path

import torch
import tiktoken

# Find the main tiny_gpt project folder.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Allow Django to import model.py from the project root.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model import TinyGPT

# These will hold the loaded model and tokenizer.
model = None
tokenizer = None
config = None


def load_model():
    global model, tokenizer, config

    if model is not None:
        return

    checkpoint_path = PROJECT_ROOT / "tiny_gpt_checkpoint.pt"

    # Load the checkpoint saved by train.py.
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True
    )

    config = checkpoint["config"]

    # Rebuild the model using the saved configuration.
    model = TinyGPT(
        vocab_size=config["vocab_size"],
        context_length=config["context_length"],
        embedding_dim=config["embedding_dim"],
        num_heads=config["num_heads"]
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    # Use the same tokenizer used during training.
    tokenizer = tiktoken.get_encoding("gpt2")

    print("TinyGPT model loaded successfully!")


def generate_text(prompt, max_new_tokens=30):
    if model is None:
        load_model()

    token_ids = tokenizer.encode(prompt)

    # The model needs at least one token to continue from.
    if not token_ids:
        token_ids = tokenizer.encode("The")

    input_ids = torch.tensor([token_ids], dtype=torch.long)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Keep the context within the model's maximum length.
            input_context = input_ids[:, -config["context_length"]:]

            logits = model(input_context)

            # Use the predictions for the final position.
            next_token_logits = logits[:, -1, :]

            # Greedy decoding: choose the most likely next token.
            next_token = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True
            )

            input_ids = torch.cat([input_ids, next_token], dim=1)

    return tokenizer.decode(input_ids[0].tolist())


import torch
import tiktoken

from model import TinyGPT


# 1. Load the saved checkpoint
checkpoint = torch.load(
    "tiny_gpt_checkpoint.pt",
    map_location="cpu",
    weights_only=True
)

# 2. Read the model configuration
config = checkpoint["config"]

# 3. Re-create the same model architecture
model = TinyGPT(
    vocab_size=config["vocab_size"],
    context_length=config["context_length"],
    embedding_dim=config["embedding_dim"],
    num_heads=config["num_heads"]
)

# 4. Load the trained weights
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

# 5. Load the same tokenizer used during training
tokenizer = tiktoken.get_encoding("gpt2")


# 6. Generate text one token at a time
def generate_text(prompt, max_new_tokens=30):
    token_ids = tokenizer.encode(prompt)
    input_ids = torch.tensor([token_ids], dtype=torch.long)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Keep only the most recent context tokens
            input_context = input_ids[:, -config["context_length"]:]

            # Predict scores for the next token
            logits = model(input_context)

            # Get scores at the final position
            next_token_logits = logits[:, -1, :]

            # Select the token with the highest score
            next_token = torch.argmax(
                next_token_logits,
                dim=-1,
                keepdim=True
            )

            # Append the predicted token to the sequence
            input_ids = torch.cat(
                [input_ids, next_token],
                dim=1
            )

    # Convert token IDs back into readable text
    return tokenizer.decode(input_ids[0].tolist())


# 7. Test three different prompts
prompts = [
    "The student",
    "Machine learning",
    "The history of"
]

print("Loaded trained TinyGPT checkpoint successfully.")

for prompt in prompts:
    print("\nPrompt:", prompt)
    print("Generated text:", generate_text(prompt))

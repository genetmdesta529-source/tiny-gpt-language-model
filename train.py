
import torch
import torch.nn as nn
from torch.optim import Adam
from datasets import load_dataset
import tiktoken

from model import TinyGPT
from data import inputs, targets


# 1. Set the training configuration
VOCAB_SIZE = 50257
CONTEXT_LENGTH = 31
EMBEDDING_DIM = 32
NUM_HEADS = 4
BATCH_SIZE = 2
TRAINING_STEPS = 50
LEARNING_RATE = 0.001

torch.manual_seed(42)


# 2. Prepare training examples
# Use the first 31 tokens of each existing sequence.
train_inputs = [x[:CONTEXT_LENGTH] for x in inputs]
train_targets = [y[:CONTEXT_LENGTH] for y in targets]

assert len(train_inputs) >= BATCH_SIZE

print("Number of training examples:", len(train_inputs))
print("Tokens per example:", len(train_inputs[0]))


# 3. Prepare validation examples from separate data
tokenizer = tiktoken.get_encoding("gpt2")

validation_dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-2-raw-v1",
    split="validation"
)

validation_dataset = validation_dataset.filter(
    lambda example: example["text"].strip() != ""
)

validation_text = "\n".join(
    validation_dataset["text"][:30]
)

validation_token_ids = tokenizer.encode(validation_text)

usable_length = (
    len(validation_token_ids) // (CONTEXT_LENGTH + 1)
) * (CONTEXT_LENGTH + 1)

validation_token_ids = validation_token_ids[:usable_length]

validation_sequences = [
    validation_token_ids[i:i + CONTEXT_LENGTH + 1]
    for i in range(
        0,
        usable_length,
        CONTEXT_LENGTH + 1
    )
]

val_inputs = [sequence[:-1] for sequence in validation_sequences]
val_targets = [sequence[1:] for sequence in validation_sequences]

assert len(val_inputs) > 0
assert len(val_inputs[0]) == CONTEXT_LENGTH

print("Number of validation examples:", len(val_inputs))


# 4. Create the model
model = TinyGPT(
    vocab_size=VOCAB_SIZE,
    context_length=CONTEXT_LENGTH,
    embedding_dim=EMBEDDING_DIM,
    num_heads=NUM_HEADS
)

optimizer = Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_function = nn.CrossEntropyLoss()


# 5. Function to calculate loss on a dataset
def calculate_loss(example_inputs, example_targets):
    model.eval()

    with torch.no_grad():
        x = torch.tensor(
            example_inputs,
            dtype=torch.long
        )
        y = torch.tensor(
            example_targets,
            dtype=torch.long
        )

        logits = model(x)

        loss = loss_function(
            logits.reshape(-1, VOCAB_SIZE),
            y.reshape(-1)
        )

    model.train()
    return loss.item()


# 6. Train the model
model.train()

for step in range(TRAINING_STEPS):
    # Select random training examples
    indices = torch.randperm(len(train_inputs))[:BATCH_SIZE]

    x = torch.tensor(
        [train_inputs[i] for i in indices.tolist()],
        dtype=torch.long
    )
    y = torch.tensor(
        [train_targets[i] for i in indices.tolist()],
        dtype=torch.long
    )

    # Clear gradients from the previous step
    optimizer.zero_grad()

    # Predict vocabulary scores
    logits = model(x)

    # Compare predictions with correct next tokens
    loss = loss_function(
        logits.reshape(-1, VOCAB_SIZE),
        y.reshape(-1)
    )

    # Calculate gradients
    loss.backward()

    # Update model parameters
    optimizer.step()

    if (step + 1) % 10 == 0:
        print(
            f"Step {step + 1}/{TRAINING_STEPS} "
            f"- Training loss: {loss.item():.4f}"
        )


# 7. Evaluate on validation data
validation_loss = calculate_loss(val_inputs, val_targets)

print("\nFinal validation loss:", round(validation_loss, 4))


# 8. Save model weights and configuration
checkpoint = {
    "model_state_dict": model.state_dict(),
    "config": {
        "vocab_size": VOCAB_SIZE,
        "context_length": CONTEXT_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "num_heads": NUM_HEADS
    },
    "training_steps": TRAINING_STEPS,
    "learning_rate": LEARNING_RATE,
    "final_validation_loss": validation_loss
}

torch.save(checkpoint, "tiny_gpt_checkpoint.pt")

print("Checkpoint saved as tiny_gpt_checkpoint.pt")

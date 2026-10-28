# From ChatGPT to a Tiny GPT: How Language Models Work

A small GPT-style language model built from random initialization using PyTorch. This project demonstrates tokenization, next-token prediction, causal self-attention, training, checkpoint loading, text generation, and a simple Django web interface.

## Project Overview

TinyGPT is an educational decoder-only Transformer trained on the WikiText-2 raw dataset. It predicts the next token from previous tokens and generates text autoregressively.

This is a small experimental model, not a production chatbot or a model comparable to ChatGPT.

## Features

- GPT-2 tokenization using `tiktoken`.
- WikiText-2 training and validation data.
- Fixed-length token sequences and shifted input-target pairs.
- Token embeddings and positional embeddings.
- Causal multi-head self-attention using PyTorch.
- Residual connections, LayerNorm, and a feed-forward network.
- Cross-entropy loss and the Adam optimizer.
- Saved model checkpoint and standalone text generation.
- Django frontend and backend for prompt-based generation.
- Assertions and tests for tokenizer, sequences, batches, and model output shape.

## Project Structure

```text
tiny_gpt/
├── data.py
├── model.py
├── test_model.py
├── train.py
├── generate.py
├── tiny_gpt_checkpoint.pt
├── requirements.txt
├── README.md
├── .gitignore
└── django_app/
    ├── manage.py
    ├── config/
    │   ├── settings.py
    │   └── urls.py
    └── generator/
        ├── views.py
        ├── model_service.py
        ├── templates/
        │   └── generator/
        │       └── index.html
        └── static/
            └── generator/
                └── style.css
```

## Requirements

- Python
- PyTorch
- `tiktoken`
- Hugging Face `datasets`
- Django

The first data-preparation or training run may need an internet connection to download WikiText-2 and its tokenizer assets.

## Setup

Open Command Prompt in the project root directory.

Create a virtual environment if you do not already have one:

```bat
python -m venv .venv
```

Install the dependencies:

```bat
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Run the Tests

Run the model shape test:

```bat
.venv\Scripts\python.exe test_model.py
```

The expected output shape for a batch of four sequences of length 63 is:

```text
Input shape: torch.Size([4, 63])
Output shape: torch.Size([4, 63, 50257])
Language model output test passed!
```

The data pipeline also includes checks for tokenizer round-tripping, input-target shifting, sequence lengths, and batch shapes.

## Train the Model

From the project root, run:

```bat
.venv\Scripts\python.exe train.py
```

Training uses cross-entropy loss to measure next-token prediction error and Adam to update the model parameters. The script saves the learned weights and model configuration to `tiny_gpt_checkpoint.pt`.

Training is performed from random initialization; the project does not load pretrained GPT weights.

## Training Configuration and Results

The reported run used the following configuration:

| Setting | Value |
|---|---:|
| Dataset | WikiText-2 raw |
| Vocabulary size | 50,257 |
| Context length | 31 tokens |
| Embedding dimension | 32 |
| Attention heads | 4 |
| Batch size | 2 |
| Training steps | 50 |
| Learning rate | 0.001 |
| Optimizer | Adam |
| Training loss, step 10 | 10.9793 |
| Training loss, step 20 | 10.7319 |
| Training loss, step 30 | 10.5644 |
| Training loss, step 40 | 10.4040 |
| Training loss, step 50 | 9.7604 |
| Final validation loss | 10.2839 |

Training loss decreased overall during the run. The validation loss was slightly higher than the final training loss. Because the model was trained for only 50 steps on a small number of sequences, these results indicate a functioning training pipeline rather than strong language-generation ability.

## Generate Text Without Retraining

After training has saved the checkpoint, run:

```bat
.venv\Scripts\python.exe generate.py
```

This loads the saved checkpoint and generates text for the prompts configured in `generate.py`. It should not run the training loop again.
### Sample Generated Outputs

The following samples were produced by running `generate.py` with the saved TinyGPT checkpoint.

**Prompt:** `The student`

**Generated output:**
```text
The studentboat , the to multiple the the the discipline Music the the the incorporating escorted citizen the the the the the the , the the While the the the While
```

**Prompt:** `Machine learning`

**Generated output:**
```text
Machine learning the the director recycled arsenal the the the While the the the the incorporating While are , the the the the the , the the While the the the While
```

**Prompt:** `The history of`

**Generated output:**
```text
The history of , Governor the the the the the discipline Music the the the incorporating the the the the the the the the , the the While the the the While While
```

## Run the Django Web Application

The Django app provides a webpage where users enter a prompt and receive generated text.

Open a second Command Prompt and move into the Django application directory:

```bat
cd django_app
```

Apply Django's database migrations:

```bat
..\.venv\Scripts\python.exe manage.py migrate
```

Start the development server:

```bat
..\.venv\Scripts\python.exe manage.py runserver
```

Open this address in your browser:

```text
http://127.0.0.1:8000/
```

Enter a prompt and select **Generate text**. The frontend sends the prompt to Django, and the backend uses the saved TinyGPT checkpoint to return generated text.

Stop the development server with `Ctrl+C`.

## Architecture

1. **Tokenization:** Text is converted into GPT-2 token IDs using `tiktoken`.
2. **Input and targets:** Each target sequence is shifted one token forward from its corresponding input sequence.
3. **Embeddings:** Token embeddings represent token IDs as vectors, while positional embeddings provide sequence-position information.
4. **Causal self-attention:** A causal mask prevents each position from attending to future tokens.
5. **Feed-forward network:** The hidden representations are transformed independently at each sequence position.
6. **Residual connections and normalization:** Residual connections preserve information across sublayers, and LayerNorm stabilizes hidden representations.
7. **Language-model head:** The final hidden representations are converted into vocabulary logits.
8. **Training:** Cross-entropy loss measures prediction error, and Adam updates the model's parameters.
9. **Generation:** The model selects a next token, appends it to the context, and repeats the process.

## Limitations

The model is intentionally small and has been trained for only 50 steps. Its generated text may repeat words, contain grammatical errors, or lack coherent meaning. Greedy decoding always selects the highest-scoring next token, which can contribute to repetitive output. The small training sample, short context length, limited model capacity, and brief training run restrict the model's ability to learn language patterns. The generated text should not be treated as reliable factual information.

## Future Improvements

With more time or computing resources, I would train for more steps using more training sequences, evaluate validation loss regularly, experiment with larger context lengths and embedding dimensions, and compare different decoding strategies such as temperature sampling or top-k sampling. I would also improve the evaluation process, record pre-training and post-training generations, and add more automated tests and error handling to the web application.

## Acknowledgements

This project was developed for the iCog Labs training assignment, *From ChatGPT to a Tiny GPT: How Language Models Work*.

The implementation uses PyTorch, Hugging Face Datasets, `tiktoken`, and Django.

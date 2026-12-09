# Conversational AI CLI Chatbot (DialoGPT + PyTorch)

A lightweight, multi-turn command-line chatbot built with Python, **PyTorch**, and Hugging Face **Transformers** using Microsoft's `DialoGPT-medium` causal language model.

## Features
- **Multi-Turn Conversation Memory:** Concatenates tokenized dialogue history across turns using PyTorch tensors (`torch.cat`) so the bot remembers context.
- **Context Window Management:** Automatically trims older conversation history to stay safely within GPT-2's 1,024-token limit and prevent overflow crashes.
- **Natural Response Sampling:** Configured with top-k, top-p (nucleus) sampling, and temperature scaling to generate varied, human-like replies instead of repetitive greedy outputs.
- **Optimized CPU Inference:** Uses `torch.no_grad()` to reduce memory overhead during text generation.

## Tech Stack
- **Language:** Python 3.9+
- **Deep Learning Framework:** PyTorch
- **NLP Library:** Hugging Face `transformers`
- **Model:** `microsoft/DialoGPT-medium`

## Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd dialoGPT-cli-chatbot
   ```

2. **Install dependencies (CPU-only PyTorch recommended for lightweight setup):**
   ```bash
   pip install torch --index-url https://pytorch.org
   pip install -r requirements.txt
   ```

3. **Run the chatbot:**
   ```bash
   python Chatbot.py
   ```
   *(Note: The first run downloads ~1.4 GB of pre-trained model weights from Hugging Face and caches them locally.)*

## Sample Output
```text
Chatbot ready! Type 'quit', 'exit', or 'bye' to stop.

You: Hi! How is your day going so far?
Chatbot: Pretty good, just relaxing and browsing around. How about you?
You: I just built an AI chatbot in Python!
Chatbot: That's awesome! What library did you use to build it?
You: PyTorch and Hugging Face Transformers.
Chatbot: Nice combo, those make working with language models so much easier.
You: bye
Chatbot: Goodbye!
```

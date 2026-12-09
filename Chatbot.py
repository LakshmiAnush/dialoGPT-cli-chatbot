import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_name = "microsoft/DialoGPT-medium"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

def chat_with_bot():
    chat_history_ids = None  # Track conversation history

    while True:
        input_text = input("You: ")
        if input_text.lower() in ["quit", "exit", "bye"]:
            print("Chatbot: Goodbye!")
            break

        # Encode new user input with eos_token
        new_input_ids = tokenizer.encode(
            input_text + tokenizer.eos_token,
            return_tensors="pt"
        )

        # Append new input to chat history (if history exists)
        bot_input_ids = (
            torch.cat([chat_history_ids, new_input_ids], dim=-1)
            if chat_history_ids is not None
            else new_input_ids
        )

        # Generate response while keeping full history in context
        chat_history_ids = model.generate(
            bot_input_ids,
            max_new_tokens=100,
            pad_token_id=tokenizer.eos_token_id,
            do_sample=True,      # Adds variety so replies aren't repetitive
            top_k=50,
            top_p=0.95,
            temperature=0.75
        )

        # Decode only the newly generated tokens
        response = tokenizer.decode(
            chat_history_ids[:, bot_input_ids.shape[-1]:][0],
            skip_special_tokens=True
        )
        print("Chatbot:", response)

chat_with_bot()

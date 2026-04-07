from transformers import AutoTokenizer
from datasets import load_dataset  
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased", use_fast=False)
text="Tokenization with Hugging Face Transformers is easy and efficient!"
encoded = tokenizer(text)
print(encoded)
tokens = tokenizer.tokenize(text)
token_ids = tokenizer.convert_tokens_to_ids(tokens)
print("Tokens:", tokens)
print("Token IDs:", token_ids)

decoded_text = tokenizer.decode(token_ids)
print("Decoded Text:", decoded_text)

sentences = [
    "Hugging Face provides powerful tools for NLP.",
    "Tokenization is a crucial step in text preprocessing.",
    "Transformers have revolutionized natural language processing."
]
tokenizer.add_special_tokens({'pad_token': '[PAD]'})
encoded_sentences = tokenizer(sentences, padding=True, truncation=True, return_tensors="pt")
print(encoded_sentences)

import torch
torch.save(encoded_sentences, "encoded_sentences.pt")
loaded_encoded_sentences = torch.load("encoded_sentences.pt", weights_only=False)
print("Loaded Encoded Sentences:", loaded_encoded_sentences)

from transformers import BertTokenizer
tokenizer = BertTokenizer.from_pretrained("bert-base-uncased", use_fast=False )
print("Custom Vocabulary Tokenizer:", tokenizer("this is a custom vocabulary tokenizer"))
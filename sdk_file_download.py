from huggingface_hub import hf_hub_download
file_path = hf_hub_download(repo_id="bert-base-uncased", filename="config.json")
print(file_path)
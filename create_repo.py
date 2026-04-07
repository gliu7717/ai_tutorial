from huggingface_hub import HfApi
api = HfApi()
repo_url = api.create_repo(repo_id="my-first-model", private=False, exist_ok=True)
api.upload_file(
    path_or_fileobj="README.md",
    path_in_repo="README.md",
    repo_id="gliu7717/my-first-model",
)
models = api.list_models(limit=10)
for model in models:
    print(model.modelId)
    

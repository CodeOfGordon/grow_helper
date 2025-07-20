from langchain_community.embeddings import HuggingFaceEmbeddings

## Verify GPU Support
# import torch
# print(torch.cuda.is_available())

def get_embedding_function():
    embeddings = HuggingFaceEmbeddings(
        model_name='nomic-ai/nomic-embed-text-v1',
        model_kwargs={"device": "cuda", "trust_remote_code": True}
    )
    return embeddings

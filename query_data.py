from get_embed import get_embedding_function
from langchain_community.vectorstores import Chroma
# from langchain_community.chat_models import ChatHuggingFace
# from langchain_community.llms.huggingface_pipeline import HuggingFacePipeline
from langchain.prompts import ChatPromptTemplate
## Low-level transforming
from transformers.pipelines import pipeline
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
from populate_db import DATA_PATH, CHROMA_PATH, CHROMA_CONFIG
## Credentials
from dotenv import load_dotenv
import os
import huggingface_hub

load_dotenv()
CHAT_LLM_NAME = 'mistralai/Mistral-7B-Instruct-v0.1'
ACCESS_TOKEN = os.getenv("HUGGING_FACE_ACCESS_TOKEN")
DEVICE = 'cuda'
huggingface_hub.login(token=ACCESS_TOKEN)

def query_llm(question_text: str):
    db = Chroma(**CHROMA_CONFIG)

    ## Use user's question to query the closest related documents to use as context
    results = db.similarity_search_with_score(question_text, k=5)

    context_texts = "\n\n---\n\n".join([doc.page_content for doc, _score in results])

    ## Setting up the chat LLM's template format as that is what is was fine-tuned on
    prompt = [
        {"role": "system", "content": f"The context provided is:\n\n{context_texts}"},
        {"role": "user", "content": question_text}
    ]

    ## Download Casual Chat LLM
    ## Use torch w/ float 16-bits to reduce VRAM load
    ## Load was still too heavy, so had to set device_map so it can use both GPU + CPU when needed
    model = AutoModelForCausalLM.from_pretrained(
        CHAT_LLM_NAME,
        torch_dtype=torch.float16,
        device_map='auto',
        token=True
    )
    print("✅ Model loaded")
    tokenizer = AutoTokenizer.from_pretrained(CHAT_LLM_NAME, token=True)
    print("✅ Tokenizer loaded")
    ## Applying the chat LLM's template format as that is what is was fine-tuned on
    # inputs = tokenizer.apply_chat_template(prompt, tokenize=True, return_tensors="pt")
    prompt_text = tokenizer.apply_chat_template(prompt, tokenize=False)
    ## If the model doesn't have a pad token, then use EOS token as padding 
    # (i.e. the tags) we put at the end of each prompt
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        model.config.pad_token_id = model.config.eos_token_id

    tokens = tokenizer(prompt_text, return_tensors="pt", padding=True)

    # You now get a dictionary again:
    input_ids = tokens["input_ids"].to(DEVICE)
    attention_mask = tokens["attention_mask"].to(DEVICE)
    ## Length of prompt tokens
    input_length = input_ids.size(-1)
    
    ## Generate tokens but creatively (since do_sample=True), and decode it
    raw_result = model.generate(
        input_ids,
        attention_mask=attention_mask,
        max_new_tokens=1000,
        pad_token_id=tokenizer.eos_token_id,
        do_sample=True
    )
    ## Taking all rows in result, only look at the tokens after the prompt i.e. new stuff
    ## the chat LLM generated
    generated_tokens = raw_result[:, input_length:]
    result = tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
    return result[0] if result else ""

## Test
response = query_llm('Hi how are you?')
print(response)




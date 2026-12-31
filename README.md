![GoGrow RAG Helper — nomic-embed-text-v1 + Mistral-7B-Instruct pipeline](assets/grow_helper.gif)
*RAG pipeline: GoGrow docs → nomic-embed-text-v1 (ChromaDB) → Mistral-7B-Instruct → grounded answer.*

In this project, I appplied the RAG framework to create a LLM based on the documentation from GoGrow by Epicor. This idea came as the result of me having trouble navigating through the web app, before deciding to create an LLM based on it rather than sifting through the documentation.

## Summary
Using the folder of GoGrow documentations, I plan to use an embedding LLM to split and turn them into semantic representations of themselves but as vectors in a vector database.
Then, using a chat LLM, I will use the question given by the user when prompted in order to query from the vector database any necessary documents to provide context.



## Embedding
Firstly, in order to satisfy RAG, I will need to split the text of my documents into chunks, and store them as embeddings. These embeddings will act as semantic representations of the GoGrow documents in the vector database.

To do this, I will download an LLM embedding model from Hugging Face. I decided to choose the [nomic-text-embed model-v1](https://huggingface.co/nomic-ai/nomic-embed-text-v1) after combing through [huggingface's models leaderboard](https://huggingface.co/models), as it isn't too resource intensive for what its worth.

Afterwards, I will store these embeddings onto a vector database in order to later use it to provide context to the LLM that will actually be chatting with the user.
![Grow RAG helper embed diagram](Grow_RAG_helper_embed.drawio.png)


## Chatting
Next, I will install the chat LLM that will be providing the responses. I decided to use [Mistral-7B-Instruct](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.1) as GoGrow BI is generally a low-code platform that performs SQL-like capabilities via drag-and-drops and intuitive UI. 
(Note: for this model, you have to create a HuggingFace account and agree to their terms before use)

As a result, working off of the embedded context from documents will be the main focus, meaning although understnad SQL is good, a more general-focus LLM would be more preferrable than one that is fine-tuned on SQL coding. 

Additionally, I need the LLM to have a solid grasp of APIs, data pipelines, and security; which this LLM seems to understand.

Lastly, the model has 7 Billion parameters, which amounts to **around 6-8GB VRAM**.
**This is something that my PC can handle, but may be different for the reader if they are trying to implement it on their device.**
![Grow RAG helper diagram](Grow_RAG_helper.drawio.png)







## Download notes
If you want to reproduce this, make sure to:
- `pip install -r requirements.txt` to install the necessary libraries
- unzip the `GROW.zip` file to have the GROW folder for the model to train on
- Keep in mind that this model uses around 6-8GB VRAM.

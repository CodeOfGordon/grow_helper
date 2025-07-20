## Documents
from langchain_community.document_loaders import PyPDFDirectoryLoader
# Using RecursiveCharacterTextSplitter since it splits by
# largest possible separator => smarter
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema.document import Document
## Vectors & embedding
from get_embed import get_embedding_function
from langchain_community.vectorstores import Chroma
import os

## Testing
#DATA_PATH = 'test_GROW'
DATA_PATH = 'GROW'
CHROMA_PATH = 'db_chroma'
CHROMA_CONFIG = {
    'persist_directory': CHROMA_PATH, 
    'embedding_function': get_embedding_function()
}
# Set Tensorflow GPU logs to only errors to reduce clutter
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"



def load_docs() -> list[Document]:
    document_loader = PyPDFDirectoryLoader(DATA_PATH)
    return document_loader.load()


def split_docs(documents: list[Document]) -> list[Document]:
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=100,
        length_function=len,
        is_separator_regex=False
    )
    return text_splitter.split_documents(documents)


def add_to_chroma_db(chunks: list[Document]):
    '''
    Add/Update the documents if they don't exist in the DB.\n
    We do this by creating a unique "ID" in the format:\n
    [Page Source] : [Page Number] : [Chunk Index]\n
    so that when we add a document chunk, we can store it and later 
    check if it exists in the DB or not.

    Args:
        chunks (Document): A list of chunks (from langchain) with metadata.
    '''
    db = Chroma(**CHROMA_CONFIG)

    chunks_with_ids = calculate_chunk_ids(chunks)

    # Get existing chunk from ChromaDB
    existing_items = db.get(include=[])
    existing_ids = set(existing_items['ids'])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Add chunks that don't exist in ChromaDB
    new_chunks = []
    new_chunk_ids = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)
            new_chunk_ids.append(chunk.metadata["id"])
    
    if len(new_chunks):
        print(f"👉 Adding new documents: {len(new_chunks)}")
        db.add_documents(new_chunks, ids=new_chunk_ids)
        db.persist()
    else:
        print("✅ No new documents to add")


def calculate_chunk_ids(chunks: list[Document]):
    '''
    This will create IDs like "data/Accelo – Grow.pdf:1:2".\n
    [Page Source] : [Page Number] : [Chunk Index]

    Args:
        chunks (Document): A list of chunks with metadata.
    '''
    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        # Gets current [Page Source] : [Page Number] of a chunk
        source = chunk.metadata.get('source')
        page = chunk.metadata.get('page')
        current_page_id = f'{source}:{page}'

        # Gets chunk # by incrementing if its same [Page Source] : [Page Number].
        # Else, it's a new [Page Source] : [Page Number], so we start from chunk # = 0
        # again & begin incrementing
        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0
        chunk_id = f'{current_page_id}:{current_chunk_index}'
        # Embed our "id" into langchain chunk metada
        chunk.metadata['id'] = chunk_id

        last_page_id = current_page_id
    
    return chunks

def __main__():
    test_docs = load_docs()
    test_chunks = split_docs(test_docs)
    add_to_chroma_db(test_chunks)


__main__()



    
    


    






# documents = load_docs()
# chunks = split_docs(documents)
# print(chunks[0])

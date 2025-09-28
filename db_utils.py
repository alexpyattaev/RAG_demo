import os
import shutil
from langchain_community.vectorstores import Chroma

from get_embedding_function import get_embedding_function
from conf import CHROMA_PATH


def calculate_chunk_ids(chunks):
    """
    Assigns a unique identifier (ID) to each text fragment from the
    chunks list
    For example: data/document_name.pdf:6:2,
    Document: Page number: Chunk index
    :param chunks: chunks
    :return: chunks and indexes
    """

    last_page_id = None
    current_chunk_index = 0

    for chunk in chunks:
        source = chunk.metadata.get("source")
        page = chunk.metadata.get("page")
        current_page_id = f"{source}:{page}"

        if current_page_id == last_page_id:
            current_chunk_index += 1
        else:
            current_chunk_index = 0

        chunk_id = f"{current_page_id}:{current_chunk_index}"
        last_page_id = current_page_id

        chunk.metadata["id"] = chunk_id

    return chunks


def save_to_chroma(chunks, clear=False):
    """
    Saves data to a Chroma vector database.
    :param chunks: text fragments
    :param clear: whether to clear the database before writing data.
    """

    if clear:
        clear_db()

    db = Chroma(
        persist_directory=CHROMA_PATH,
        embedding_function=get_embedding_function()
    )

    chunks_with_ids = calculate_chunk_ids(chunks)

    existing_items = db.get(include=[])  # IDs are always included by default
    existing_ids = set(existing_items["ids"])
    print(f"Number of existing documents in DB: {len(existing_ids)}")

    # Check if the document is already in the database, add it if it is not
    new_chunks = []
    for chunk in chunks_with_ids:
        if chunk.metadata["id"] not in existing_ids:
            new_chunks.append(chunk)

    if len(new_chunks):
        print(f"Adding new documents: {len(new_chunks)}")
        new_chunk_ids = [chunk.metadata["id"] for chunk in new_chunks]
        db.add_documents(new_chunks, ids=new_chunk_ids)
    else:
        print("No new documents to add")


def clear_db():
    if os.path.exists(CHROMA_PATH):
        shutil.rmtree(CHROMA_PATH)

from langchain_community.document_loaders import DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from db_utils import *
from conf import DATA_PATH, DOC_FORMAT


def load_documents():
    """
    Loads text files and folders to DATA_PATH
    :return: list of text
    """
    loader = DirectoryLoader(DATA_PATH, glob=f"*{DOC_FORMAT}")
    documents = loader.load()
    return documents


def split_text(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80,
        length_function=len,
        add_start_index=True,
        is_separator_regex=False,
    )
    chunks = text_splitter.split_documents(documents)
    print(f"Split {len(documents)} documents into {len(chunks)} chunks.")
    document = chunks[0]
    print(document.page_content)
    print(document.metadata)

    return chunks


if __name__ == '__main__':
    d = load_documents()
    print(type(d))
    chunks = split_text(documents=d)
    save_to_chroma(chunks, clear=False)

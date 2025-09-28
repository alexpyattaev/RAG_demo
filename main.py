import argparse
from get_embedding_function import get_embedding_function
from langchain_community.vectorstores import Chroma
from langchain.prompts import ChatPromptTemplate
from langchain_community.llms.ollama import Ollama

from conf import CHROMA_PATH, LLM_MODEL

# PROMPT_TEMPLATE = """
# Answer the question based only on the following context:
#
# {context}
#
# ---
#
# Answer the question based on the above context: {question}
# """

PROMPT_TEMPLATE = """
Answer the question in Finnish based only on the following context:

{context}

---

Answer the question in Finnish based on the context above: {question}
"""


def get_request(request_text):
    """
    Receives a request, sends it to the DB, then from the DB to the model.
    :param request_text: text request
    :return: text response to the question
    """
    # Preparing the DB
    embedding_function = get_embedding_function()
    db = Chroma(persist_directory=CHROMA_PATH,
                embedding_function=embedding_function)

    # Searching the database (k - 5 most relevant answers)
    results = db.similarity_search_with_score(request_text, k=5)
    # Concatenate the contents of the search results pages into a single string,
    # separating each page with the string "---"
    context_text = "\n\n---\n\n".join(
        [doc.page_content for doc, _score in results])

    # Generates a prompt template based on the found content and the query itself
    prompt_template = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
    prompt = prompt_template.format(context=context_text,
                                    question=request_text)

    print('Prompt', prompt)
    model = Ollama(model=LLM_MODEL)

    response_text = model.invoke(prompt)

    sources = [doc.metadata.get("id", None) for doc, _score in results]
    formatted_response = f"Response: {response_text}\nSources: {sources}"
    print(formatted_response)
    return response_text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("request_text", type=str)
    args = parser.parse_args()
    request_text = args.request_text
    get_request(request_text)


if __name__ == '__main__':
    main()

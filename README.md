# AI_Assistant_demo

Demo of an AI assistant that answers questions about local documents.

# Installation
1) Clone the repository
2) Install the libraries from requirements.txt
3) Install ollama from https://ollama.com/
4) Install the llama3 model: ollama pull llama3 (you can install a different model by changing the model name in the conf.py file)
5) Run the model locally: ollama serve (If it complains about a busy port, first run export OLLAMA_HOST=localhost:8888). The model must be running while working with the program.

# How to use

1) Place documents, for example, in PDF format, in the data folder (you will need to install the dependency pip install "unstructured[pdf]")
2) Run data_loader.py and wait for the database write to complete
3) Ask a question about the document python main.py "Question?"

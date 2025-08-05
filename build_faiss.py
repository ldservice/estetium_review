import os
import pickle
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader

from langchain.text_splitter import CharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPEN_AI_KEY")
MODEL_NAME = os.getenv("MODEL_NAME", "estetium_knowledge")

# Путь к папке с документами
DATA_DIR = "data"

# Загрузка и разбиение документов
docs = []
for filename in os.listdir(DATA_DIR):
    if filename.endswith(".txt") and filename != "AI-відгуки.txt":
        filepath = os.path.join(DATA_DIR, filename)
        loader = TextLoader(filepath, encoding="utf-8")
        docs.extend(loader.load())

# Разбиение на чанки
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
split_docs = text_splitter.split_documents(docs)

# Создание индекса
embeddings = OpenAIEmbeddings(openai_api_key=OPENAI_API_KEY)
faiss_index = FAISS.from_documents(split_docs, embeddings)

# Сохранение индекса
os.makedirs("models", exist_ok=True)
faiss_index.save_local(f"models/{MODEL_NAME}")


print(f"Индекс сохранён: models/{MODEL_NAME}.pickle")

import logging
import os
from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate
from langchain_gigachat import GigaChat

logging.basicConfig(level=logging.INFO)

# Загружаем .env
load_dotenv()


def create_qa_chain(retriever):
    """
    Создает цепочку RetrievalQA с GigaChat.
    """
    prompt_template = """Ты — юридический ассистент. 
Отвечай строго на основе предоставленных документов.

⚖ Контекст:
{context}

❓ Вопрос: {question}

📌 Требования:
- Если есть информация, дай точный ответ с указанием документа (название, статья/пункт, страница).
- Если информации нет — напиши: "Нет информации в предоставленных документах".
- Не выдумывай фактов.

💬 Ответ:"""

    PROMPT = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )

    llm = GigaChat(
        credentials=os.getenv("GIGACHAT_SECRET_KEY"),
        model="GigaChat",
        scope=os.getenv("GIGACHAT_SCOPE"),
        verify_ssl_certs=False
    )

    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT},
        return_source_documents=True
    )


def create_rag_agent():
    """Создает RAG-агента для работы с документами"""

    # Загружаем модель эмбеддингов
    try:
        embedding_model = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        )
        print("✅ Модель эмбеддингов загружена")
    except Exception as e:
        print(f"❌ Не удалось загрузить модель эмбеддингов: {e}")
        return None

    # Загружаем векторную БД
    try:
        vectorstore = Chroma(
            persist_directory="./chroma_db",
            embedding_function=embedding_model
        )

        # Улучшаем поиск — используем MMR
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 4,        # количество документов в ответе
                "fetch_k": 25, # расширенный поиск
                "lambda_mult": 0.5
            }
        )
        print("✅ Векторная БД загружена")

    except Exception as e:
        print(f"❌ Не удалось загрузить векторную БД: {e}")
        return None

    return vectorstore, retriever


def print_results(results):
    """Красиво выводит результаты поиска"""
    if not results:
        print("   Ничего не найдено")
        return

    for i, doc in enumerate(results):
        doc_name = doc.metadata.get("document_name", doc.metadata.get("filename", "unknown"))
        page = doc.metadata.get("page_number")
        print(f"\n   --- Результат {i+1} ---")
        print(f"   📄 Источник: {doc_name}")
        print(f"   🏷️ Тип: {doc.metadata.get('document_type')}")

        content = doc.page_content
        if len(content) > 300:
            lines = content.split('\n')
            relevant_lines = [line for line in lines if any(
                word in line.lower() for word in ['высота', 'потолок', 'метр', 'комната', 'кухня']
            )]
            if relevant_lines:
                content_preview = "\n".join(relevant_lines[:3])
            else:
                content_preview = content[:250] + "..."
        else:
            content_preview = content

        print(f"   📝 Содержание:\n{content_preview}")


def ask_question(query, qa_chain):
    """Задает вопрос агенту и красиво выводит результат"""
    print(f"\n🔍 Вопрос: {query}")
    print("=" * 60)

    try:
        result = qa_chain({"query": query})
        answer = result["result"]
        sources = result.get("source_documents", [])

        print(f"\n💬 Ответ:\n{answer}")

        if sources:
            print("\n📚 Использованные источники:")
            for i, doc in enumerate(sources, 1):
                doc_name = doc.metadata.get("document_name", doc.metadata.get("filename", "unknown"))
                page = doc.metadata.get("page_number")
                print(f"   {i}. {doc_name} (стр. {page})")
        else:
            print("\n⚠️ Источники не найдены")

    except Exception as e:
        print(f"Ошибка при запросе: {e}")


def test_queries():
    """Тестовые запросы"""
    vectorstore, retriever = create_rag_agent()
    if not vectorstore:
        return

    qa_chain = create_qa_chain(retriever)

    test_questions = [
        "Высота от пола до потолка в комнатах?",
        "Когда вступает в силу Федеральный закон №495-ФЗ?",
        "Условия о признании дома аварийным?",
        "Какие полномочия у комиссии Воронежской области?"
    ]

    for q in test_questions:
        ask_question(q, qa_chain)


if __name__ == "__main__":
    print("=== ТЕСТИРОВАНИЕ RAG-АГЕНТА (GigaChat) ===")
    test_queries()

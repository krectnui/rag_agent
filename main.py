from service import process_all_pdfs, chunk_documents
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
import logging
import os

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    print("=== СОЗДАНИЕ RAG-СИСТЕМЫ ===")
    
    # 1. Парсим PDF
    print("1. Парсинг PDF-файлов...")
    try:
        raw_docs = process_all_pdfs("./data")
        print(f"   Извлечено документов: {len(raw_docs)}")
        
        if not raw_docs:
            print("   ⚠️  Предупреждение: удалось извлечь только некоторые документы")
            print("   Система будет работать с доступными данными")
            # Можно продолжить, даже если не все документы распарсились
            # return
        
    except Exception as e:
        print(f"   ❌ Ошибка при парсинге: {e}")
        return
    
    # 2. Разбиваем на чанки
    print("2. Разбивка на чанки...")
    try:
        chunks = chunk_documents(raw_docs)
        print(f"   Получено чанков: {len(chunks)}")
        
        # Покажем примеры
        print("\n   Примеры чанков:")
        for i, chunk in enumerate(chunks[:2]):
            print(f"\n   --- Чанк {i+1} ---")
            print(f"      Источник: {chunk.metadata.get('filename')}")
            print(f"      Тип: {chunk.metadata.get('document_type')}")
            content_preview = chunk.page_content[:100] + "..." if len(chunk.page_content) > 100 else chunk.page_content
            print(f"      Содержание: {content_preview}")
            
    except Exception as e:
        print(f"   ❌ Ошибка при разбивке на чанки: {e}")
        return
    
    # 3. Создаем эмбеддинги
    print("3. Создание эмбеддингов...")
    try:
        # Пробуем разные модели по очереди
        embedding_models = [
            "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            "sentence-transformers/all-MiniLM-L6-v2",
            "intfloat/multilingual-e5-small"
        ]
        
        embedding_model = None
        
        for model_name in embedding_models:
            try:
                print(f"   Пробуем модель: {model_name}")
                embedding_model = HuggingFaceEmbeddings(model_name=model_name)
                # Тестируем модель
                test_embedding = embedding_model.embed_query("тест")
                print(f"   ✅ Модель {model_name} работает")
                break
            except Exception as model_error:
                print(f"   ❌ Модель {model_name} не сработала: {model_error}")
                continue
        
        if embedding_model is None:
            print("   ❌ Не удалось загрузить ни одну модель эмбеддингов")
            print("   Установите библиотеку: pip install sentence-transformers")
            return
            
    except Exception as e:
        print(f"   ❌ Ошибка при создании эмбеддингов: {e}")
        return
    
    # 4. Создаем векторную БД
    print("4. Создание векторной БД...")
    try:
        vectorstore = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory="./chroma_db"
        )
        vectorstore.persist()
        print("   ✅ Векторная БД успешно создана!")
        
    except Exception as e:
        print(f"   ❌ Ошибка при создании векторной БД: {e}")
        return
    
    # 5. Тестируем поиск
    print("5. Тестирование поиска...")
    try:
        # Примеры тестовых запросов
        test_queries = [
            "требования к высоте потолков",
            "материнский капитал",
            "жилое помещение"
        ]
        
        for query in test_queries:
            print(f"\n   Запрос: '{query}'")
            results = vectorstore.similarity_search(query, k=2)
            
            if results:
                for i, doc in enumerate(results):
                    source = doc.metadata.get('filename', 'unknown')
                    content_preview = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                    print(f"      Результат {i+1}: [{source}] {content_preview}")
            else:
                print("      Ничего не найдено")
                
    except Exception as e:
        print(f"   ❌ Ошибка при тестировании поиска: {e}")
    
    print("\n=== СИСТЕМА ГОТОВА К РАБОТЕ ===")
    print("Векторная БД сохранена в папке: ./chroma_db/")
    print("Можно запускать RAG-агента!")

if __name__ == "__main__":
    main()
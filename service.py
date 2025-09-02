import os
from pathlib import Path
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
import logging
import fitz  # PyMuPDF

# Настройка логирования
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_document_type(filename: str) -> str:
    """Определяет тип документа по имени файла"""
    filename_lower = filename.lower()
    if "495" in filename_lower or "фз" in filename_lower:
        return "federal_law"
    elif "47" in filename_lower or "постановление" in filename_lower:
        return "government_decree" 
    elif "94" in filename_lower or "приказ" in filename_lower:
        return "regional_order"
    else:
        return "other"

def get_document_name(filename: str) -> str:
    """Возвращает человекочитаемое название документа"""
    filename_lower = filename.lower()
    if "495" in filename_lower or "фз" in filename_lower:
        return "ФЗ от 26.12.2024 № 495-ФЗ"
    elif "47" in filename_lower or "постановление" in filename_lower:
        return "Постановление Правительства РФ от 28.01.2006 № 47"
    elif "94" in filename_lower:
        return "Приказ Департамента ЖКХ Воронежской области от 16.05.2022 № 94"
    else:
        return os.path.basename(filename)

def parse_pdf_simple(file_path: str) -> list[Document]:
    """Парсер PDF → возвращает список Document (по документу целиком)"""
    try:
        filename = os.path.basename(file_path)
        logger.info(f"Парсим файл: {filename}")

        full_text = ""

        with fitz.open(file_path) as doc:
            for page_num, page in enumerate(doc, start=1):
                try:
                    text = page.get_text("text")

                    if not text.strip():
                        blocks = page.get_text("blocks")
                        if isinstance(blocks, list):
                            text = "\n".join([block[4] for block in blocks if isinstance(block[4], str)])

                    if not text.strip():
                        words = page.get_text("words")
                        if isinstance(words, list):
                            text = " ".join([word[4] for word in words if isinstance(word[4], str)])

                    if text.strip():
                        full_text += text + "\n\n"

                except Exception as page_error:
                    logger.warning(f"Ошибка на странице {page_num}: {page_error}")
                    continue

        if full_text.strip():
            metadata = {
                "source": file_path,
                "filename": filename,
                "document_type": get_document_type(filename),
                "document_name": get_document_name(filename)
            }
            return [Document(page_content=full_text, metadata=metadata)]
        else:
            logger.warning(f"Не удалось извлечь текст из {filename}")
            return []

    except Exception as e:
        logger.error(f"Ошибка при парсинге {file_path}: {e}")
        return []

def process_all_pdfs(data_dir: str = "./data") -> list[Document]:
    """Обрабатывает все PDF-файлы в указанной директории"""
    all_docs = []
    data_path = Path(data_dir)

    if not data_path.exists():
        raise FileNotFoundError(f"Директория {data_dir} не найдена!")

    pdf_files = list(data_path.glob("*.pdf"))
    logger.info(f"Найдено PDF-файлов: {len(pdf_files)}")

    for pdf_file in pdf_files:
        docs = parse_pdf_simple(str(pdf_file))
        if docs:
            all_docs.extend(docs)

    return all_docs

def chunk_documents(documents: list[Document]) -> list[Document]:
    """Разбивает документы на чанки"""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=300,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    return text_splitter.split_documents(documents)

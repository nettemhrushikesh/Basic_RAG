from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    CSVLoader,
    Docx2txtLoader,
)
from langchain_community.document_loaders.excel import (
    UnstructuredExcelLoader,
)


def load_all_documents(data_dir: str) -> List:
    data_path = Path(data_dir).resolve()

    print(f"\n[INFO] Loading documents from: {data_path}")

    if not data_path.exists():
        raise FileNotFoundError(f"Data directory not found: {data_path}")

    documents = []

    loaders = {
        ".pdf": PyPDFLoader,
        ".txt": TextLoader,
        ".csv": CSVLoader,
        ".docx": Docx2txtLoader,
        ".xlsx": UnstructuredExcelLoader,
    }

    for file_path in data_path.rglob("*"):
        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension not in loaders:
            continue

        try:
            print(f"[INFO] Loading: {file_path.name}")

            if extension == ".txt":
                loader = TextLoader(str(file_path), encoding="utf-8")
            else:
                loader = loaders[extension](str(file_path))

            loaded_docs = loader.load()

            print(
                f"[INFO] Loaded {len(loaded_docs)} document pages "
                f"from {file_path.name}"
            )

            documents.extend(loaded_docs)

        except Exception as e:
            print(f"[ERROR] Failed to load {file_path.name}: {e}")

    print(f"\n[INFO] Total documents loaded: {len(documents)}")

    return documents

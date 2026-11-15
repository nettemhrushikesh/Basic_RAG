from operator import le
from pathlib import Path
from typing import List,Any
from langchain_community.document_loaders import PyPDFLoader,TextLoader,CSVLoader
from langchain_community.document_loaders import Docx2txtLoader
from langchain_community.document_loaders.excel import UnstructuredExcelLoader
from langchain_community.document_loaders import JSONLoader
from langchain_core import documents

def load_all_documents(data_dir:str) -> List[Any]:

    data_path = Path(data_dir).resolve()
    print(f"\n[DEBUG] Data path: {data_path}")
    documents = []

    #pdf files 
    pdf_files = list(data_path.glob("**/*.pdf"))
    print(f"[DEBUG] Found {len(pdf_files)} PDF files:{[str(f) for f in pdf_files]}")
    for pdf_file in pdf_files:
        print(f"Loading PDF:{pdf_file.name}")
        try:
            loader = PyPDFLoader(str(pdf_file))
            loaded = loader.load()
            print(f"Loaded {len(loaded)} PDF docs from {pdf_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"Error! Failed to load PDF {pdf_file}: {e}")

        # return documents

    
    #Txt files 
    txt_files = list(data_path.glob("**/*.txt"))
    print(f"\n [DEBUG] Found {len(txt_files)} Txt files:{[str(t) for t in txt_files]}")
    for txt_file in txt_files:
        print(f"\n Loading Txt:{txt_file.name}")
        try:
            loader = TextLoader(str(txt_file), encoding="utf-8")
            loaded = loader.load()
            print(f"Loaded {len(loaded)} TXT docs from {txt_file}")
            documents.extend(loaded)
        except Exception as e:
            print(f"Error! Failed to load Txt {pdf_file}: {e}")

        return documents
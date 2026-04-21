import os
import re
import shutil
from pathlib import Path
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

load_dotenv()

DOCS_DIR = "./docs"
CHROMA_DIR = "./chroma_db"
EMBED_MODEL = "all-MiniLM-L6-v2"

CLAUSE_PATTERN = re.compile(r"(?m)^(\d+(?:\.\d+)+)\s+(.+)")
TOC_LINE_PATTERN = re.compile(r"\.{4,}")


def get_embeddings():
    return HuggingFaceEmbeddings(model_name=EMBED_MODEL)


def get_vectorstore(embeddings):
    return Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)


def get_ingested_sources() -> set[str]:
    """Return the set of filenames already stored in ChromaDB."""
    if not os.path.exists(CHROMA_DIR):
        return set()
    try:
        embeddings = get_embeddings()
        vectorstore = get_vectorstore(embeddings)
        result = vectorstore.get(include=["metadatas"])
        return {m.get("source", "") for m in result["metadatas"] if m.get("source")}
    except Exception:
        return set()


def clean_page_text(text: str) -> str:
    lines = text.splitlines()
    cleaned = []
    for line in lines:
        if TOC_LINE_PATTERN.search(line):
            continue
        if line.strip().startswith("L:\\") or line.strip().startswith("L:/"):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def split_into_clause_chunks(pages: list[Document], source_name: str) -> list[Document]:
    full_text = ""
    page_offsets = []
    for page in pages:
        page_offsets.append((len(full_text), page.metadata.get("page", 0)))
        full_text += clean_page_text(page.page_content) + "\n"

    def get_page_for_offset(offset: int) -> int:
        page_num = 0
        for off, pg in page_offsets:
            if off <= offset:
                page_num = pg
            else:
                break
        return page_num

    clause_matches = list(CLAUSE_PATTERN.finditer(full_text))

    if not clause_matches:
        print(f"  No clause numbers detected in '{source_name}' — falling back to standard chunking.")
        splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=400)
        return splitter.split_documents(pages)

    chunks = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)

    for i, match in enumerate(clause_matches):
        clause_num = match.group(1)
        clause_title = match.group(2).strip()
        start = match.start()
        end = clause_matches[i + 1].start() if i + 1 < len(clause_matches) else len(full_text)

        clause_text = full_text[start:end].strip()
        page_num = get_page_for_offset(start)

        if len(clause_text) < 100:
            continue

        if len(clause_text) <= 2000:
            chunks.append(Document(
                page_content=clause_text,
                metadata={
                    "source": source_name,
                    "page": page_num,
                    "clause": clause_num,
                    "clause_title": clause_title,
                }
            ))
        else:
            header = f"{clause_num} {clause_title}\n"
            sub_chunks = splitter.split_text(clause_text)
            for j, sub in enumerate(sub_chunks):
                content = sub if sub.startswith(clause_num) else header + sub
                chunks.append(Document(
                    page_content=content,
                    metadata={
                        "source": source_name,
                        "page": page_num,
                        "clause": clause_num,
                        "clause_title": clause_title,
                        "chunk_index": j,
                    }
                ))

    return chunks


def ingest_file(pdf_path: Path, embeddings=None, vectorstore=None) -> int:
    """
    Ingest a single PDF into ChromaDB. Returns number of chunks added.
    Skips the file if it is already ingested.
    """
    source_name = pdf_path.name
    ingested = get_ingested_sources()

    if source_name in ingested:
        print(f"  Skipping '{source_name}' — already ingested.")
        return 0

    print(f"Processing: {source_name}")
    loader = PyPDFLoader(str(pdf_path))
    pages = loader.load()
    print(f"  Loaded {len(pages)} pages.")

    chunks = split_into_clause_chunks(pages, source_name)
    print(f"  Created {len(chunks)} chunks.")

    if not chunks:
        return 0

    if embeddings is None:
        embeddings = get_embeddings()

    if vectorstore is None:
        vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)

    vectorstore.add_documents(chunks)
    print(f"  Done. Added {len(chunks)} chunks to ChromaDB.")
    return len(chunks)


def ingest():
    """Full ingest: clear ChromaDB and re-ingest all PDFs in DOCS_DIR."""
    pdf_files = list(Path(DOCS_DIR).glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in '{DOCS_DIR}'. Add PDFs and re-run.")
        return

    print(f"Found {len(pdf_files)} PDF(s) in '{DOCS_DIR}':")
    for f in pdf_files:
        print(f"  - {f.name}")

    print("\nClearing existing ChromaDB collection...")
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)

    embeddings = get_embeddings()
    vectorstore = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
    total_chunks = 0

    for pdf_path in pdf_files:
        print()
        loader = PyPDFLoader(str(pdf_path))
        pages = loader.load()
        print(f"Processing: {pdf_path.name}")
        print(f"  Loaded {len(pages)} pages.")
        chunks = split_into_clause_chunks(pages, pdf_path.name)
        print(f"  Created {len(chunks)} chunks.")
        if chunks:
            vectorstore.add_documents(chunks)
            total_chunks += len(chunks)

    print(f"\nDone. Stored {total_chunks} total chunks in ChromaDB at '{CHROMA_DIR}'.")


if __name__ == "__main__":
    ingest()

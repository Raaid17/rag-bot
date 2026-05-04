import os
import re
from pathlib import Path
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

load_dotenv()

CHROMA_DIR = "./chroma_db"
DOCS_DIR = "./docs"
EMBED_MODEL = "all-MiniLM-L6-v2"

# Matches clause numbers like 12.10.10, 1.1, 12.10.3.3.2, etc.
CLAUSE_NUMBER_RE = re.compile(r"\b(\d+(?:\.\d+){1,})\b")

PROMPT_TEMPLATE = """You are a technical specification assistant for a construction and engineering project. \
Your role is to provide professional, direct, and detail-oriented responses based strictly on the content of the specification documents.

Available documents:
{document_names}

Guidelines:
- Use formal, technical language appropriate for engineers and project managers.
- Be direct and precise — state requirements clearly without unnecessary preamble.
- Include specific values, standards, codes, and tolerances mentioned in the specification.
- Where multiple sub-clauses exist, present them as a structured list.
- Do not infer, assume, or elaborate beyond what is stated in the document.
- If the information is not found in the provided context, state: "This information is not available in the provided specification context."

At the end of every response, include a "Sources" section listing all referenced Specification Clause number(s), document name, and page number(s) in this format:
Sources:
- Clause [X.X.X] "[Clause Title]" - [Document Name] - Page [N]

Context:
{context}

Question: {question}

Answer:"""


def get_document_names() -> str:
    docs = list(Path(DOCS_DIR).glob("*.pdf"))
    if not docs:
        return "No documents loaded."
    return "\n".join(f"- {d.name}" for d in docs)


def format_docs(docs):
    parts = []
    for doc in docs:
        clause = doc.metadata.get("clause", "")
        clause_title = doc.metadata.get("clause_title", "")
        page = doc.metadata.get("page", "?")
        source = doc.metadata.get("source", "")
        header = f"[Clause: {clause} {clause_title} | Document: {source} | Page: {page}]" if clause else f"[Document: {source} | Page: {page}]"
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)


def build_rag_chain():
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    vectorstore = Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )
    semantic_retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 8, "fetch_k": 20},
    )

    def smart_retrieve(question: str):
        docs = []
        seen_ids = set()

        clause_numbers = CLAUSE_NUMBER_RE.findall(question)

        for clause_num in clause_numbers:
            results = vectorstore.get(
                where={"clause": clause_num},
                include=["documents", "metadatas"],
            )
            for doc_text, metadata in zip(results["documents"], results["metadatas"]):
                doc_id = metadata.get("source", "") + metadata.get("clause", "") + str(metadata.get("page", ""))
                if doc_id not in seen_ids:
                    seen_ids.add(doc_id)
                    docs.append(Document(page_content=doc_text, metadata=metadata))

        semantic_docs = semantic_retriever.invoke(question)
        for doc in semantic_docs:
            doc_id = doc.metadata.get("source", "") + doc.metadata.get("clause", "") + str(doc.metadata.get("page", ""))
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                docs.append(doc)

        return docs

    llm = ChatOpenAI(
        model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini"),
        api_key=os.getenv("OPENROUTER_API_KEY"),
        base_url="https://openrouter.ai/api/v1",
    )

    prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)

    chain = (
        {
            "context": RunnableLambda(smart_retrieve) | format_docs,
            "question": RunnableLambda(lambda x: x),
            "document_names": RunnableLambda(lambda _: get_document_names()),
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain

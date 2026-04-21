import os
import asyncio
import logging
import tempfile
import shutil
import threading
from pathlib import Path
from dotenv import load_dotenv
import uvicorn
from telegram import Update
from telegram.ext import (
    ApplicationBuilder,
    CommandHandler,
    MessageHandler,
    filters,
    ContextTypes,
)
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler
from ingest import ingest_file, get_embeddings, get_vectorstore
from rag_chain import build_rag_chain

load_dotenv()

DOCS_DIR = "./docs"

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Build the RAG chain once at startup
rag_chain = build_rag_chain()

_ingest_lock = threading.Lock()
_embeddings = None
_vectorstore = None


def get_shared_stores():
    global _embeddings, _vectorstore
    if _embeddings is None:
        _embeddings = get_embeddings()
    if _vectorstore is None:
        _vectorstore = get_vectorstore(_embeddings)
    return _embeddings, _vectorstore


# ── File Watcher ──────────────────────────────────────────────────────────────

class NewDocumentHandler(FileSystemEventHandler):
    """Auto-ingests PDFs dropped into the docs/ folder."""

    def on_created(self, event):
        if event.is_directory:
            return
        path = Path(event.src_path)
        if path.suffix.lower() != ".pdf":
            return
        logger.info(f"New document detected: {path.name}")
        with _ingest_lock:
            try:
                embeddings, vectorstore = get_shared_stores()
                count = ingest_file(path, embeddings=embeddings, vectorstore=vectorstore)
                if count > 0:
                    logger.info(f"Auto-ingested '{path.name}' — {count} chunks added.")
            except Exception as e:
                logger.error(f"Failed to auto-ingest '{path.name}': {e}")


def start_watcher():
    Path(DOCS_DIR).mkdir(exist_ok=True)
    observer = Observer()
    observer.schedule(NewDocumentHandler(), path=DOCS_DIR, recursive=False)
    observer.start()
    logger.info(f"Watching '{DOCS_DIR}' for new PDFs...")
    return observer


# ── Helpers ──────────────────────────────────────────────────────────────────

TELEGRAM_MAX_LENGTH = 4096

async def send_long_message(update: Update, text: str):
    """Split and send a message that may exceed Telegram's 4096 char limit."""
    if len(text) <= TELEGRAM_MAX_LENGTH:
        await update.message.reply_text(text)
        return

    # Split on newlines where possible to avoid breaking mid-sentence
    chunks = []
    current = ""
    for line in text.splitlines(keepends=True):
        if len(current) + len(line) > TELEGRAM_MAX_LENGTH:
            if current:
                chunks.append(current)
            # If a single line itself exceeds the limit, hard split it
            while len(line) > TELEGRAM_MAX_LENGTH:
                chunks.append(line[:TELEGRAM_MAX_LENGTH])
                line = line[TELEGRAM_MAX_LENGTH:]
            current = line
        else:
            current += line
    if current:
        chunks.append(current)

    for chunk in chunks:
        await update.message.reply_text(chunk)


# ── Web UI ────────────────────────────────────────────────────────────────────

def start_web():
    uvicorn.run("web:app", host="0.0.0.0", port=8000, log_level="warning")


# ── Telegram Handlers ─────────────────────────────────────────────────────────

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Hello! I'm your specification assistant.\n"
        "Ask me anything about the loaded documents, or send me a PDF to add it to the knowledge base.\n\n"
        "Commands:\n"
        "/docs  - List loaded documents\n"
        "/help  - Show this help message"
    )


async def help_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "Send me a question and I'll search the specification documents for an answer.\n"
        "Send me a PDF file to add it to the knowledge base.\n\n"
        "Commands:\n"
        "/start - Welcome message\n"
        "/docs  - List loaded documents\n"
        "/help  - Show this help message"
    )


async def docs_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    pdf_files = list(Path(DOCS_DIR).glob("*.pdf"))
    if not pdf_files:
        await update.message.reply_text("No documents are currently loaded.")
        return
    doc_list = "\n".join(f"- {f.name}" for f in sorted(pdf_files))
    await update.message.reply_text(f"Loaded documents ({len(pdf_files)}):\n\n{doc_list}")


async def handle_document(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """Handle PDF files sent directly to the bot."""
    doc = update.message.document

    if doc.mime_type != "application/pdf":
        await update.message.reply_text("Only PDF files are supported. Please send a .pdf file.")
        return

    await update.message.reply_text(f"Received '{doc.file_name}'. Ingesting, please wait...")

    Path(DOCS_DIR).mkdir(exist_ok=True)
    dest = Path(DOCS_DIR) / doc.file_name

    if dest.exists():
        await update.message.reply_text(f"'{doc.file_name}' is already in the knowledge base.")
        return

    try:
        # Download to a temp file first, then move atomically to docs/
        tg_file = await context.bot.get_file(doc.file_id)
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            await tg_file.download_to_drive(tmp.name)
            tmp_path = tmp.name
        shutil.move(tmp_path, str(dest))

        # Ingest in a thread pool so we don't block the event loop
        loop = asyncio.get_event_loop()
        with _ingest_lock:
            embeddings, vectorstore = get_shared_stores()
            count = await loop.run_in_executor(
                None,
                lambda: ingest_file(dest, embeddings=embeddings, vectorstore=vectorstore),
            )

        if count > 0:
            await update.message.reply_text(
                f"'{doc.file_name}' has been ingested successfully.\n{count} chunks added to the knowledge base."
            )
        else:
            await update.message.reply_text(
                f"'{doc.file_name}' was already in the knowledge base."
            )
    except Exception as e:
        logger.error(f"Failed to ingest '{doc.file_name}': {e}")
        await update.message.reply_text(
            f"Failed to ingest '{doc.file_name}'. Please try again."
        )


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    user_question = update.message.text
    await update.message.reply_text("Searching the documents...")

    try:
        response = rag_chain.invoke(user_question)
        await send_long_message(update, response)
    except Exception as e:
        logger.error(f"Error processing message: {e}")
        await update.message.reply_text(
            "Sorry, something went wrong while processing your question. Please try again."
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        raise ValueError("TELEGRAM_BOT_TOKEN is not set in your .env file.")

    # Start file watcher
    observer = start_watcher()

    # Start web UI in a background thread
    web_thread = threading.Thread(target=start_web, daemon=True)
    web_thread.start()
    logger.info("Web UI started on http://0.0.0.0:8000")

    try:
        app = ApplicationBuilder().token(token).build()

        app.add_handler(CommandHandler("start", start))
        app.add_handler(CommandHandler("help", help_command))
        app.add_handler(CommandHandler("docs", docs_command))
        app.add_handler(MessageHandler(filters.Document.PDF, handle_document))
        app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

        print("Bot is running. Press Ctrl+C to stop.")
        app.run_polling()
    finally:
        observer.stop()
        observer.join()


if __name__ == "__main__":
    main()

import hashlib
from contextlib import asynccontextmanager
from typing import Annotated
from uuid import UUID

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from openai import OpenAIError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from app.config import settings
from app.database import Base, SessionLocal, engine, get_db
from app.models import Chunk, Document
from app.rag import answer_question, embed_texts, extract_pdf_pages, retrieve, safe_pdf_filename, split_text
from app.schemas import ChatOut, ChatRequest, DocumentOut, SearchOut, SourceOut


@asynccontextmanager
async def lifespan(_: FastAPI):
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    yield


app = FastAPI(
    title="Grounded Document Assistant",
    version="1.0.0",
    description="Upload PDFs, retrieve relevant passages, and get answers with page citations.",
    lifespan=lifespan,
)


def openai_error(exc: Exception) -> HTTPException:
    if isinstance(exc, OpenAIError):
        return HTTPException(status_code=502, detail="The AI provider request failed.")
    return HTTPException(status_code=503, detail=str(exc))


@app.get("/health")
def health(session: Annotated[Session, Depends(get_db)]) -> dict[str, str]:
    try:
        session.execute(text("SELECT 1"))
    except SQLAlchemyError as exc:
        raise HTTPException(status_code=503, detail="Database is unavailable.") from exc
    return {"status": "ok"}


@app.post("/documents", response_model=DocumentOut, status_code=201)
def upload_document(
    file: Annotated[UploadFile, File(description="A text-based PDF document")],
    session: Annotated[Session, Depends(get_db)],
) -> DocumentOut:
    filename = safe_pdf_filename(file.filename)
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Only PDF files are accepted.")

    limit = settings.max_upload_mb * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail=f"PDF exceeds the {settings.max_upload_mb} MB limit.")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="The uploaded file is not a valid PDF.")

    digest = hashlib.sha256(data).hexdigest()
    existing = session.scalar(select_document_by_hash(digest))
    if existing:
        return existing

    try:
        pages = extract_pdf_pages(data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {exc}") from exc

    pieces = [
        (page_number, chunk_index, piece)
        for page_number, page_text in pages
        for chunk_index, piece in enumerate(
            split_text(page_text, settings.chunk_size, settings.chunk_overlap)
        )
    ]
    if not pieces:
        raise HTTPException(status_code=422, detail="No extractable text was found in the PDF.")

    try:
        vectors = embed_texts([piece for _, _, piece in pieces])
    except (OpenAIError, RuntimeError) as exc:
        raise openai_error(exc) from exc

    document = Document(filename=filename, sha256=digest, page_count=len(pages))
    session.add(document)
    session.flush()
    session.add_all(
        [
            Chunk(
                document_id=document.id,
                page_number=page_number,
                chunk_index=chunk_index,
                content=piece,
                embedding=vector,
            )
            for (page_number, chunk_index, piece), vector in zip(pieces, vectors, strict=True)
        ]
    )
    try:
        session.commit()
    except IntegrityError:
        session.rollback()
        existing = session.scalar(select_document_by_hash(digest))
        if existing:
            return existing
        raise HTTPException(status_code=409, detail="A document with the same content already exists.")
    except SQLAlchemyError as exc:
        session.rollback()
        raise HTTPException(status_code=503, detail="Could not save the document.") from exc
    session.refresh(document)
    return document


def select_document_by_hash(digest: str):
    from sqlalchemy import select

    return select(Document).where(Document.sha256 == digest)


@app.get("/documents", response_model=list[DocumentOut])
def list_documents(session: Annotated[Session, Depends(get_db)]) -> list[Document]:
    from sqlalchemy import select

    return list(session.scalars(select(Document).order_by(Document.created_at.desc())))


@app.delete("/documents/{document_id}", status_code=204)
def delete_document(
    document_id: UUID,
    session: Annotated[Session, Depends(get_db)],
) -> None:
    document = session.get(Document, document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    session.delete(document)
    session.commit()


@app.get("/search", response_model=SearchOut)
def search_documents(
    q: Annotated[str, Query(min_length=3, max_length=1000)],
    session: Annotated[Session, Depends(get_db)],
    top_k: Annotated[int, Query(ge=1, le=10)] = settings.default_top_k,
) -> SearchOut:
    try:
        results = retrieve(session, q, top_k)
    except (OpenAIError, RuntimeError) as exc:
        raise openai_error(exc) from exc
    return SearchOut(query=q, results=[SourceOut(**result) for result in results])


@app.post("/chat", response_model=ChatOut)
def chat(
    request: ChatRequest,
    session: Annotated[Session, Depends(get_db)],
) -> ChatOut:
    top_k = min(request.top_k or settings.default_top_k, settings.max_top_k)
    try:
        answer, citations = answer_question(session, request.question, top_k)
    except (OpenAIError, RuntimeError) as exc:
        raise openai_error(exc) from exc
    return ChatOut(answer=answer, citations=[SourceOut(**source) for source in citations])


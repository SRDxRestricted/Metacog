"""Import + functional smoke test for the Metacog RAG/LLM environment.

Runs offline: no model or dataset is downloaded.
"""

import sys
from importlib.metadata import version

FAILED = []


def check(label, fn):
    try:
        info = fn()
    except Exception as exc:  # noqa: BLE001 - report, don't abort the suite
        FAILED.append((label, repr(exc)))
        print(f"FAIL  {label}: {exc!r}")
        return
    print(f"ok    {label}" + (f"  ({info})" if info else ""))


def mods():
    import accelerate
    import alembic
    import docx
    import dotenv
    import fastapi
    import huggingface_hub
    import pgvector
    import psycopg
    import pydantic
    import pymupdf
    import rank_bm25
    import sentence_transformers
    import sklearn
    import sqlalchemy
    import torch
    import transformers
    import uvicorn

    return {
        "PyMuPDF": pymupdf.__version__,
        "python-docx": docx.__version__,
        "sentence-transformers": sentence_transformers.__version__,
        "torch": torch.__version__,
        "scikit-learn": sklearn.__version__,
        "transformers": transformers.__version__,
        "accelerate": accelerate.__version__,
        "huggingface-hub": huggingface_hub.__version__,
        "rank-bm25": version("rank-bm25"),
        "fastapi": fastapi.__version__,
        "uvicorn": uvicorn.__version__,
        "pydantic": pydantic.VERSION,
        "sqlalchemy": sqlalchemy.__version__,
        "psycopg": psycopg.__version__,
        "pgvector": version("pgvector"),
        "alembic": alembic.__version__,
        "python-dotenv": version("python-dotenv"),
    }


def pdf_roundtrip():
    import pymupdf

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Metacog RAG smoke test")
    data = doc.tobytes()
    doc.close()
    with pymupdf.open(stream=data, filetype="pdf") as reopened:
        text = reopened[0].get_text()
    assert "Metacog" in text, text
    return "text extracted"


def docx_roundtrip():
    import io

    from docx import Document

    d = Document()
    d.add_heading("Metacog", level=1)
    d.add_paragraph("DOCX smoke test")
    buf = io.BytesIO()
    d.save(buf)
    buf.seek(0)
    text = "\n".join(p.text for p in Document(buf).paragraphs)
    assert "DOCX smoke test" in text, text
    return "text extracted"


def bm25_ranks():
    from rank_bm25 import BM25Okapi

    corpus = [
        "the cat sat on the mat".split(),
        "retrieval augmented generation with bm25".split(),
        "vector search with pgvector".split(),
    ]
    scores = BM25Okapi(corpus).get_scores("bm25 retrieval".split())
    assert int(max(range(len(scores)), key=scores.__getitem__)) == 1, scores
    return "hit ranked first"


def torch_cpu():
    import torch

    assert not torch.cuda.is_available() or "+cpu" not in torch.__version__, (
        "CPU wheel with CUDA visible"
    )
    x = torch.randn(4, 8)
    y = (x @ x.T).softmax(dim=-1)
    assert y.shape == (4, 4)
    return f"threads={torch.get_num_threads()}"


def st_embed_shapes():
    import torch
    from sentence_transformers import SentenceTransformer, util

    # No download: exercise the same tensor path ST uses for cosine similarity.
    a = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    b = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    cos = util.cos_sim(a, b)
    assert cos.shape == (2, 2) and abs(float(cos[0][0]) - 1.0) < 1e-6
    assert SentenceTransformer is not None
    return "cos_sim ok"


def sklearn_sim():
    from sklearn.metrics.pairwise import cosine_similarity

    sim = cosine_similarity([[1, 0]], [[1, 0]])
    assert abs(float(sim[0][0]) - 1.0) < 1e-9
    return "cosine_similarity ok"


def pgvector_type():
    from pgvector.sqlalchemy import Vector

    v = Vector(384)
    assert v.dim == 384
    return "Vector(384)"


def sqlalchemy_model():
    from pgvector.sqlalchemy import Vector
    from sqlalchemy import String, create_engine
    from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

    class Base(DeclarativeBase):
        pass

    class Chunk(Base):
        __tablename__ = "chunks"
        id: Mapped[int] = mapped_column(primary_key=True)
        text: Mapped[str] = mapped_column(String)
        embedding: Mapped[list[float]] = mapped_column(Vector(384))

    engine = create_engine("sqlite://")  # compile only, no server needed
    ddl = str(
        __import__("sqlalchemy").schema.CreateTable(Chunk.__table__).compile(engine)
    )
    assert "chunks" in ddl
    return "DDL compiles"


def fastapi_app():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from pydantic import BaseModel

    class Q(BaseModel):
        question: str

    app = FastAPI()

    @app.post("/ask")
    def ask(q: Q) -> dict:
        return {"question": q.question, "answer": "stub"}

    r = TestClient(app).post("/ask", json={"question": "hi"})
    assert r.status_code == 200 and r.json()["answer"] == "stub"
    return "POST /ask 200"


def env_file_parsing():
    import tempfile

    from dotenv import dotenv_values

    with tempfile.NamedTemporaryFile("w", suffix=".env", delete=False, encoding="utf-8") as fh:
        fh.write("EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2\n")
        path = fh.name
    values = dotenv_values(path)
    assert values["EMBEDDING_MODEL"].endswith("all-MiniLM-L6-v2")
    return "parsed"


def main():
    print(f"python {sys.version.split()[0]}  ({sys.executable})\n")

    versions = None
    try:
        versions = mods()
        print("Imported all 17 packages")
    except Exception as exc:  # noqa: BLE001
        FAILED.append(("imports", repr(exc)))
        print(f"FAIL  imports: {exc!r}")

    for label, fn in [
        ("PyMuPDF pdf write/read", pdf_roundtrip),
        ("python-docx write/read", docx_roundtrip),
        ("rank-bm25 scoring", bm25_ranks),
        ("torch tensor op (cpu)", torch_cpu),
        ("sentence-transformers cos_sim", st_embed_shapes),
        ("scikit-learn cosine_similarity", sklearn_sim),
        ("pgvector Vector type", pgvector_type),
        ("sqlalchemy + pgvector DDL", sqlalchemy_model),
        ("fastapi TestClient", fastapi_app),
        ("python-dotenv parsing", env_file_parsing),
    ]:
        check(label, fn)

    if versions:
        print("\nVersions:")
        for name, ver in versions.items():
            print(f"  {name:<22} {ver}")

    print()
    if FAILED:
        print(f"{len(FAILED)} check(s) FAILED")
        for label, err in FAILED:
            print(f"  - {label}: {err}")
        return 1
    print("All checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

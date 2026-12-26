"""
文件解析与文本分块边界单元测试（完全离线可运行）

覆盖：
- TXT / MD UTF-8 解析
- Windows 中文文件 GBK 自动回退解析
- PDF 解析（含空白页过滤与页码 metadata 保留）
- 不支持文件类型校验
- 文本分块大小与重叠边界验证及 DocumentService 流水线离线联调
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
import pytest

from backend.config import get_settings
from backend.database import Base
from backend.models import DocumentChunk
from backend.services.document_service import DocumentService, RecursiveCharacterTextSplitter
from backend.services.vector_service import VectorService
from backend.utils.file_parser import parse_file


def _build_two_page_pdf_bytes(page1_text: str) -> bytes:
    """构造最小合法双页 PDF（第 1 页含文本，第 2 页为空白页），零外部写 PDF 依赖。"""
    stream = f"BT /F1 12 Tf 72 720 Td ({page1_text}) Tj ET".encode("latin-1")
    objects = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 5 0 R /Resources << /Font << /F1 6 0 R >> >> >> endobj\n",
        b"4 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >> endobj\n",
        (
            f"5 0 obj << /Length {len(stream)} >> stream\n".encode("latin-1")
            + stream
            + b"\nendstream endobj\n"
        ),
        b"6 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]

    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj in objects:
        offsets.append(len(pdf))
        pdf.extend(obj)

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))

    pdf.extend(
        f"trailer << /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(pdf)


def test_parse_utf8_txt_and_markdown(tmp_path):
    txt_file = tmp_path / "guide.txt"
    txt_file.write_text("企业知识库接入指南\n第二行内容", encoding="utf-8")

    md_file = tmp_path / "faq.md"
    md_file.write_text("# 常见问题\n- 故障码 E-4023 处理方案", encoding="utf-8")

    txt_docs = parse_file(str(txt_file), "txt")
    md_docs = parse_file(str(md_file), "md")

    assert len(txt_docs) == 1
    assert "企业知识库接入指南" in txt_docs[0].page_content
    assert len(md_docs) == 1
    assert "E-4023" in md_docs[0].page_content


def test_parse_gbk_txt_fallback(tmp_path):
    gbk_file = tmp_path / "legacy_gbk.txt"
    gbk_file.write_bytes("财务报销规范：发票须在月底前提交。".encode("gbk"))

    docs = parse_file(str(gbk_file), "txt")
    assert len(docs) == 1
    assert "财务报销规范" in docs[0].page_content


def test_parse_pdf_skips_blank_pages_and_preserves_page_numbers(tmp_path):
    pdf_path = tmp_path / "manual.pdf"
    pdf_path.write_bytes(_build_two_page_pdf_bytes("Fault Code E-4023 Troubleshooting"))

    docs = parse_file(str(pdf_path), "pdf")
    assert len(docs) == 1
    assert "E-4023" in docs[0].page_content
    assert docs[0].metadata.get("page") == 0


def test_parse_unsupported_type_raises_value_error(tmp_path):
    with pytest.raises(ValueError, match="不支持的文件类型"):
        parse_file(str(tmp_path / "demo.docx"), "docx")


def test_text_splitter_chunk_boundaries_and_overlap():
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=30,
        chunk_overlap=8,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
    )
    sample = (
        "第一章考勤管理制度规定员工需按时打卡。"
        "第二章年假申请需提前三个工作日审批。"
        "第三章故障码E-4023代表主轴过流告警。"
    )
    chunks = splitter.split_text(sample)

    assert len(chunks) >= 3
    assert all(0 < len(c) <= 30 for c in chunks)
    # 末尾内容完整保留，不丢失关键故障码信息
    assert any("E-4023" in c for c in chunks)

    # 长连续文本验证 chunk_overlap 重叠保留
    long_line = "".join(f"条{i:02d}" for i in range(30))
    overlap_chunks = splitter.split_text(long_line)
    assert len(overlap_chunks) >= 2
    tail_of_first = overlap_chunks[0][-8:]
    assert overlap_chunks[1].startswith(tail_of_first)


def test_document_service_pipeline_with_stub_vector_service(tmp_path, monkeypatch):
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()

    class StubVecStore:
        def __init__(self):
            self.added = []
            self.deleted = []

        def add_texts(self, texts, metadatas):
            self.added.append((texts, metadatas))
            return [f"vec-{i}" for i in range(len(texts))]

        def delete_document_vectors(self, doc_id):
            self.deleted.append(doc_id)
            return 1

    stub_vec = StubVecStore()
    monkeypatch.setattr(VectorService, "get_instance", classmethod(lambda cls: stub_vec))

    settings = get_settings()
    monkeypatch.setattr(settings, "upload_dir", str(tmp_path / "uploads"))
    monkeypatch.setattr(settings, "vector_store_dir", str(tmp_path / "vs"))
    monkeypatch.setattr(settings, "chunk_size", 50)
    monkeypatch.setattr(settings, "chunk_overlap", 10)

    try:
        svc = DocumentService(db)
        content = (
            "企业运维手册第一条：如遇故障码 E-4023，请先断开主电源。\n\n"
            "企业运维手册第二条：待电容放电完毕后重新校准编码器参数。"
        ).encode("utf-8")

        file_path = svc.save_uploaded_file("sop.txt", content)
        doc = svc.create_document("sop.txt", "txt", len(content), file_path)
        processed = svc.process_document(doc.id)

        assert processed.status == "completed"
        assert processed.chunk_count >= 2
        assert len(stub_vec.added) == 1
        assert db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).count() == processed.chunk_count

        # 删除文档时同步触发向量清理
        VectorService._instance = stub_vec
        assert svc.delete_document(doc.id) is True
        assert stub_vec.deleted == [doc.id]
    finally:
        VectorService._instance = None
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()

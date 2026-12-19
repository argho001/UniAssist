from __future__ import annotations

import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from config import load_config, resolve_path
from embeddings import EmbeddingEncoder

UNI_MAP: dict[str, tuple[str, str]] = {
    "01_BRAC_University": ("BRACU", "BRAC University"),
    "02_IUB": ("IUB", "Independent University, Bangladesh"),
    "03_AIUB": ("AIUB", "American International University-Bangladesh"),
    "04_AUST": ("AUST", "Ahsanullah University of Science and Technology"),
    "05_uits": ("UITS", "University of Information Technology and Sciences"),
    "06_Southeast_University": ("SEU", "Southeast University"),
    "07_State_University_of_Bangladesh": ("SUB", "State University of Bangladesh"),
    "08_Uttara_University": ("UU", "Uttara University"),
    "diu": ("DIU", "Daffodil International University"),
    "ewu": ("EWU", "East West University"),
    "nsu": ("NSU", "North South University"),
    "uap": ("UAP", "University of Asia Pacific"),
    "uiu": ("UIU", "United International University"),
    "ulab": ("ULAB", "University of Liberal Arts Bangladesh"),
    "bubt": ("BUBT", "Bangladesh University of Business and Technology"),
    "gub": ("GUB", "Green University of Bangladesh"),
    "stamford": ("STAMFORD", "Stamford University Bangladesh"),
    "eu": ("EU", "Eastern University"),
    "iubat": ("IUBAT", "International University of Business Agriculture and Technology"),
    "nub": ("NUB", "Northern University Bangladesh"),
    "primeasia": ("PRIMEASIA", "Primeasia University"),
    "wub": ("WUB", "World University of Bangladesh"),
    "iiuc": ("IIUC", "International Islamic University Chittagong"),
    "city": ("CITY", "City University"),
    "miu": ("MIU", "Manarat International University"),
    "smuct": ("SMUCT", "Shanto-Mariam University of Creative Technology"),
    "prime": ("PRIME", "Prime University"),
    "presidency": ("PRESIDENCY", "Presidency University"),
    "southasia": ("SOUTHASIA", "University of South Asia"),
    "bu": ("BU", "Bangladesh University"),
}

PAGE_TITLES: dict[str, str] = {
    "01_General_Admission_Requirements": "General Admission Requirements",
    "03_Programs_and_Departments": "Programs and Departments",
    "04_Application_Process": "Application Process",
    "05_Admission_Test": "Admission Test",
    "06_Tuition_and_Other_Fees": "Tuition and Other Fees",
    "07_Scholarships_and_Waivers": "Scholarships and Waivers",
    "policies-and-procedures": "Policies and Procedures",
}


def extract_official_url(uni_dir: Path) -> str:
    readme = uni_dir / "README.md"
    if not readme.exists():
        return ""
    text = readme.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"https?://[^\s)\]>]+", text)
    return m.group(0).strip() if m else ""


def split_sentences_multilingual(text: str) -> list[str]:
    """Split on English sentence endings and Bangla danda (।)."""
    parts = re.split(r"(?<=[.!?।])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def chunk_markdown(
    text: str,
    university_code: str,
    university_name: str,
    page_title: str,
    max_words: int = 260,
    overlap_words: int = 35,
) -> list[tuple[str, str]]:
    """Structure-aware chunker preserving paragraphs, lists, and tables."""
    raw_blocks = [b.strip() for b in re.split(r"\n\s*\n", text.replace("\r\n", "\n")) if b.strip()]
    sections: list[tuple[str, list[str]]] = []
    cur_section = "Overview"
    cur_blocks: list[str] = []

    for block in raw_blocks:
        lines = block.splitlines()
        first = lines[0].strip()
        is_heading = (
            first.startswith("#")
            or (
                len(lines) == 1
                and 3 <= len(first) <= 90
                and not first.endswith((".", "।", ":", ",", ";"))
                and not re.match(r"^[-*•\d]", first)
            )
        )
        if is_heading:
            if cur_blocks:
                sections.append((cur_section, cur_blocks))
                cur_blocks = []
            cur_section = re.sub(r"^#+\s*", "", first).strip()
            if len(lines) > 1:
                cur_blocks.append("\n".join(lines[1:]).strip())
        else:
            cur_blocks.append(block)

    if cur_blocks:
        sections.append((cur_section, cur_blocks))

    chunks: list[tuple[str, str]] = []
    for section, blocks in sections:
        header = f"University: {university_name} ({university_code}) | Page: {page_title} | Section: {section}"
        buf_words: list[str] = []

        def flush_buf(keep_overlap: bool = False) -> None:
            nonlocal buf_words
            if not buf_words:
                return
            body = " ".join(buf_words).strip()
            chunks.append((section, f"{header}\n{body}"))
            buf_words = buf_words[-overlap_words:] if (keep_overlap and overlap_words > 0) else []

        for block in blocks:
            words = block.split()
            if len(words) > max_words:
                flush_buf(keep_overlap=False)
                for sent in split_sentences_multilingual(block):
                    s_words = sent.split()
                    if len(buf_words) + len(s_words) > max_words and buf_words:
                        flush_buf(keep_overlap=True)
                    buf_words.extend(s_words)
                flush_buf(keep_overlap=False)
            else:
                if len(buf_words) + len(words) > max_words and buf_words:
                    flush_buf(keep_overlap=True)
                buf_words.extend(words)

        flush_buf(keep_overlap=False)

    return chunks


def build_index() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    ret_cfg = cfg.get("retrieval", {})
    raw_root = resolve_path("data/raw/university")
    index_dir = resolve_path(ret_cfg.get("index_dir", "data/index"))
    index_dir.mkdir(parents=True, exist_ok=True)

    embedding_model = str(ret_cfg.get("embedding_model", "intfloat/multilingual-e5-small"))

    if not raw_root.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_root}")

    seen_hashes: set[str] = set()
    duplicates_skipped = 0
    stubs_skipped = 0
    records: list[dict] = []
    uni_counts: Counter[str] = Counter()

    for uni_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        folder = uni_dir.name
        uni_code, uni_name = UNI_MAP.get(folder, (folder.upper(), folder))
        official_url = extract_official_url(uni_dir)

        for md in sorted(uni_dir.rglob("*.md")):
            if md.name.lower() == "readme.md":
                continue
            content = md.read_text(encoding="utf-8", errors="replace").strip()
            if len(content) < 60:
                stubs_skipped += 1
                continue

            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                duplicates_skipped += 1
                continue
            seen_hashes.add(digest)

            stem = md.stem
            page_title = PAGE_TITLES.get(stem, stem.replace("_", " ").replace("-", " ").title())
            last_checked = time.strftime("%Y-%m-%d", time.localtime(md.stat().st_mtime))

            for idx, (section, chunk_text) in enumerate(
                chunk_markdown(content, uni_code, uni_name, page_title), start=1
            ):
                records.append(
                    {
                        "chunk_id": f"{uni_code.lower()}_{stem.lower()}_{idx:03d}",
                        "university": uni_code,
                        "university_name": uni_name,
                        "title": f"{uni_name} — {page_title}",
                        "section": section,
                        "source_url": official_url,
                        "last_checked": last_checked,
                        "source_file": str(md.relative_to(raw_root)),
                        "text": chunk_text,
                        "is_dummy": False,
                    }
                )
                uni_counts[uni_code] += 1

    print(f"Prepared {len(records)} chunks across {len(uni_counts)} universities "
          f"(skipped {duplicates_skipped} duplicates, {stubs_skipped} tiny stubs).")
    print("Chunks per university:", dict(sorted(uni_counts.items())))

    encoder = EmbeddingEncoder(model_name=embedding_model, device="cpu")
    t_emb = time.perf_counter()
    embeddings = encoder.encode_passages([r["text"] for r in records], batch_size=32)
    emb_time = time.perf_counter() - t_emb

    import faiss

    faiss.omp_set_num_threads(1)
    dim = int(embeddings.shape[1])
    ivfpq_cfg = ret_cfg.get("ivfpq", {})
    nlist = int(ivfpq_cfg.get("nlist", 16))
    m = int(ivfpq_cfg.get("m", 16))
    nbits = int(ivfpq_cfg.get("nbits", 8))
    nprobe = int(ivfpq_cfg.get("nprobe", 8))

    quantizer = faiss.IndexFlatIP(dim)
    index = faiss.IndexIVFPQ(quantizer, dim, nlist, m, nbits, faiss.METRIC_INNER_PRODUCT)
    index.train(embeddings)
    index.add(embeddings)
    index.nprobe = nprobe

    faiss.write_index(index, str(index_dir / "index.faiss"))
    EmbeddingEncoder.save(index_dir / "embeddings.npy", embeddings)
    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "index_type": "IndexIVFPQ",
        "metric": "METRIC_INNER_PRODUCT",
        "nlist": nlist,
        "m": m,
        "nbits": nbits,
        "nprobe": nprobe,
        "embedding_model": embedding_model,
        "is_e5": encoder.is_e5,
        "dim": dim,
        "num_chunks": len(records),
        "universities": dict(sorted(uni_counts.items())),
        "duplicates_skipped": duplicates_skipped,
        "stubs_skipped": stubs_skipped,
        "embed_seconds": round(emb_time, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved FAISS IndexIVFPQ ({len(records)} vectors, dim={dim}) to {index_dir}")


if __name__ == "__main__":
    build_index()

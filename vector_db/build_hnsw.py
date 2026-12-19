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

CHUNK_TOKENS = 64
OVERLAP_TOKENS = 16  # 25% of target size
MIN_TOKENS = 15

UNI_MAP: dict[str, tuple[str, str]] = {
    "01_BRAC_University": ("BRACU", "BRAC University"),
    "BRAC_University": ("BRACU", "BRAC University"),
    "01_IUBAT": ("IUBAT", "International University of Business Agriculture and Technology"),
    "iubat": ("IUBAT", "International University of Business Agriculture and Technology"),
    "02_Canadian_University_of_Bangladesh": ("CUB", "Canadian University of Bangladesh"),
    "02_IUB": ("IUB", "Independent University, Bangladesh"),
    "IUB": ("IUB", "Independent University, Bangladesh"),
    "03_AIUB": ("AIUB", "American International University-Bangladesh"),
    "AIUB": ("AIUB", "American International University-Bangladesh"),
    "03_Presidency_University": ("PRESIDENCY", "Presidency University"),
    "presidency": ("PRESIDENCY", "Presidency University"),
    "04_AUST": ("AUST", "Ahsanullah University of Science and Technology"),
    "04_Prime_University": ("PRIME", "Prime University"),
    "prime": ("PRIME", "Prime University"),
    "05_City_University": ("CITY", "City University"),
    "city": ("CITY", "City University"),
    "05_uits": ("UITS", "University of Information Technology and Sciences"),
    "06_Southeast_University": ("SEU", "Southeast University"),
    "07_State_University_of_Bangladesh": ("SUB", "State University of Bangladesh"),
    "08_Uttara_University": ("UU", "Uttara University"),
    "Dhaka Int Uni": ("DIU_DHAKA", "Dhaka International University"),
    "diu": ("DIU", "Daffodil International University"),
    "Green": ("GUB", "Green University of Bangladesh"),
    "gub": ("GUB", "Green University of Bangladesh"),
    "eastern": ("EU", "Eastern University"),
    "eu": ("EU", "Eastern University"),
    "ewu": ("EWU", "East West University"),
    "iiuc": ("IIUC", "International Islamic University Chittagong"),
    "miu": ("MIU", "Manarat International University"),
    "nsu": ("NSU", "North South University"),
    "nub": ("NUB", "Northern University Bangladesh"),
    "primeasia": ("PRIMEASIA", "Primeasia University"),
    "smuct": ("SMUCT", "Shanto-Mariam University of Creative Technology"),
    "southasia": ("SOUTHASIA", "University of South Asia"),
    "stamford": ("STAMFORD", "Stamford University Bangladesh"),
    "uap": ("UAP", "University of Asia Pacific"),
    "uiu": ("UIU", "United International University"),
    "ulab": ("ULAB", "University of Liberal Arts Bangladesh"),
    "world": ("WUB", "World University of Bangladesh"),
    "wub": ("WUB", "World University of Bangladesh"),
    "bu": ("BU", "Bangladesh University"),
    "bubt": ("BUBT", "Bangladesh University of Business and Technology"),
}


def extract_official_url(uni_dir: Path) -> str:
    readme = uni_dir / "README.md"
    if not readme.exists():
        return ""
    text = readme.read_text(encoding="utf-8", errors="replace")
    m = re.search(r"https?://[^\s)\]>]+", text)
    return m.group(0).strip() if m else ""


def chunk_by_tokens(
    text: str,
    tokenizer,
    chunk_tokens: int = CHUNK_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    min_tokens: int = MIN_TOKENS,
) -> list[str]:
    """Sliding-window token chunker matching CHUNK_TOKENS=64, OVERLAP_TOKENS=16, MIN_TOKENS=15."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    ids = tokenizer.encode(clean, add_special_tokens=False)
    if len(ids) < min_tokens:
        return []
    if len(ids) <= chunk_tokens:
        return [tokenizer.decode(ids, skip_special_tokens=True).strip()]

    step = max(1, chunk_tokens - overlap_tokens)
    chunks: list[str] = []
    for start in range(0, len(ids), step):
        window = ids[start : start + chunk_tokens]
        if len(window) < min_tokens:
            break
        chunk_text = tokenizer.decode(window, skip_special_tokens=True).strip()
        if chunk_text:
            chunks.append(chunk_text)
        if start + chunk_tokens >= len(ids):
            break
    return chunks


def build_hnsw() -> None:
    t0 = time.perf_counter()
    cfg = load_config()
    ret_cfg = cfg.get("retrieval", {})
    hnsw_cfg = ret_cfg.get("hnsw", {})
    M = int(hnsw_cfg.get("M", 32))
    ef_construction = int(hnsw_cfg.get("efConstruction", 200))
    ef_search = int(hnsw_cfg.get("efSearch", 64))

    raw_root = resolve_path("data/raw_md/raw_md")
    if not raw_root.exists():
        raise FileNotFoundError(f"raw_md directory not found: {raw_root}")

    index_dir = resolve_path(ret_cfg.get("index_dir", "data/index"))
    index_dir.mkdir(parents=True, exist_ok=True)
    embedding_model = str(ret_cfg.get("embedding_model", "intfloat/multilingual-e5-small"))

    print(f"Loading encoder & tokenizer: {embedding_model}")
    encoder = EmbeddingEncoder(model_name=embedding_model, device="cpu")
    tokenizer = encoder.model.tokenizer

    seen_hashes: set[str] = set()
    duplicates_skipped = 0
    stubs_skipped = 0
    records: list[dict] = []
    uni_counts: Counter[str] = Counter()
    uni_urls: dict[str, str] = {}

    # Collect known URLs per canonical uni code from READMEs
    for uni_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        code, _ = UNI_MAP.get(uni_dir.name, (uni_dir.name.upper(), uni_dir.name))
        url = extract_official_url(uni_dir)
        if url and code not in uni_urls:
            uni_urls[code] = url

    for uni_dir in sorted(p for p in raw_root.iterdir() if p.is_dir()):
        uni_code, uni_name = UNI_MAP.get(uni_dir.name, (uni_dir.name.upper(), uni_dir.name))
        official_url = uni_urls.get(uni_code, "")

        for md in sorted(uni_dir.rglob("*.md")):
            if md.name.lower() == "readme.md":
                continue
            content = md.read_text(encoding="utf-8", errors="replace").strip()
            if len(content) < 40:
                stubs_skipped += 1
                continue

            digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
            if digest in seen_hashes:
                duplicates_skipped += 1
                continue
            seen_hashes.add(digest)

            stem = md.stem
            page_title = stem.replace("_", " ").replace("-", " ").title()
            last_checked = time.strftime("%Y-%m-%d", time.localtime(md.stat().st_mtime))
            header = f"University: {uni_name} ({uni_code}) | Page: {page_title}"

            for idx, body in enumerate(
                chunk_by_tokens(content, tokenizer, CHUNK_TOKENS, OVERLAP_TOKENS, MIN_TOKENS),
                start=1,
            ):
                records.append(
                    {
                        "chunk_id": f"{uni_code.lower()}_{re.sub(r'[^a-z0-9]+', '_', stem.lower()).strip('_')}_{idx:03d}",
                        "university": uni_code,
                        "university_name": uni_name,
                        "title": f"{uni_name} — {page_title}",
                        "section": page_title,
                        "source_url": official_url,
                        "last_checked": last_checked,
                        "source_file": str(md.relative_to(raw_root)),
                        "text": f"{header}\n{body}",
                        "is_dummy": False,
                    }
                )
                uni_counts[uni_code] += 1

    print(
        f"Prepared {len(records)} chunks across {len(uni_counts)} universities "
        f"(CHUNK_TOKENS={CHUNK_TOKENS}, OVERLAP_TOKENS={OVERLAP_TOKENS}, MIN_TOKENS={MIN_TOKENS}; "
        f"skipped {duplicates_skipped} duplicates, {stubs_skipped} tiny stubs)."
    )
    print("Chunks per university:", dict(sorted(uni_counts.items())))

    t_emb = time.perf_counter()
    embeddings = encoder.encode_passages([r["text"] for r in records], batch_size=64)
    emb_time = time.perf_counter() - t_emb

    import faiss

    faiss.omp_set_num_threads(1)
    dim = int(embeddings.shape[1])
    t_idx = time.perf_counter()
    index = faiss.IndexHNSWFlat(dim, M, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = ef_construction
    index.hnsw.efSearch = ef_search
    index.add(embeddings)
    build_ms = (time.perf_counter() - t_idx) * 1000

    faiss.write_index(index, str(index_dir / "index.faiss"))
    EmbeddingEncoder.save(index_dir / "embeddings.npy", embeddings)
    with (index_dir / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    meta = {
        "index_type": "IndexHNSWFlat",
        "metric": "METRIC_INNER_PRODUCT",
        "M": M,
        "efConstruction": ef_construction,
        "efSearch": ef_search,
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": OVERLAP_TOKENS,
        "min_tokens": MIN_TOKENS,
        "embedding_model": embedding_model,
        "is_e5": encoder.is_e5,
        "dim": dim,
        "num_chunks": len(records),
        "universities": dict(sorted(uni_counts.items())),
        "duplicates_skipped": duplicates_skipped,
        "stubs_skipped": stubs_skipped,
        "embed_seconds": round(emb_time, 2),
        "hnsw_build_ms": round(build_ms, 2),
        "total_seconds": round(time.perf_counter() - t0, 2),
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    (index_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"Saved FAISS IndexHNSWFlat ({len(records)} vectors, dim={dim}, M={M}, "
        f"efC={ef_construction}, efS={ef_search}) in {meta['total_seconds']}s "
        f"(embed={meta['embed_seconds']}s, hnsw_build={meta['hnsw_build_ms']}ms)"
    )


if __name__ == "__main__":
    build_hnsw()

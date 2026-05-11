import os
import re
import hashlib
import numpy as np
import chromadb
import pandas as pd
from sentence_transformers import SentenceTransformer
from datetime import datetime, timezone, timedelta
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

# ══════════════════════════════════════════════════════════════════════════════
# KONFİQURASİYA
# ══════════════════════════════════════════════════════════════════════════════
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chroma_db")
DATA_PATH   = os.getenv("DATA_PATH",  "./iticket_clean_with_description.xlsx" )
MODEL_NAME  = "paraphrase-multilingual-MiniLM-L12-v2"

CATEGORY_KEYWORDS = {
    "theatre":      ["tamaşa", "teatr", "pyesa", "dram", "səhnə", "aktyor",
                     "gülməli", "komediya", "faciə", "monoloq"],
    "concerts":     ["konsert", "musiqi", "jazz", "simfon", "rok", "pop",
                     "canlı", "ifa", "orkestr", "melodiya", "mahnı"],
    "cinema":       ["film", "kino", "nümayiş", "ekran", "cizgi", "animasiya",
                     "movie", "seans"],
    "kids":         ["uşaq", "körpə", "ailə", "kukla", "kids", "child",
                     "cizgi", "nağıl", "oyun"],
    "sport":        ["idman", "futbol", "basketbol", "yarış", "müsabiqə",
                     "turnir", "çempionat"],
    "master-class": ["master", "klass", "workshop", "yaradıcı", "öyrən",
                     "kurs", "treyninq"],
    "seminar":      ["seminar", "summit", "konfrans", "təlim", "forum",
                     "panel", "mühazirə", "biznes"],
    "circus":       ["sirk", "akrobat", "hoqqabaz", "canbaz"],
}

CAT_EXTRA_KEYWORDS = {
    "concerts":     "musiqi konsert canlı ifa orkestr melodiya simfoniya",
    "theatre":      "tamaşa teatr pyesa aktyor səhnə dram komediya gülməli",
    "cinema":       "film kino nümayiş ekran cizgi animasiya",
    "kids":         "uşaq ailə körpə kukla əyləncə cizgi nağıl",
    "master-class": "master klass öyrənmək workshop yaradıcı",
    "seminar":      "seminar konfrans təlim summit bilik",
    "circus":       "sirk akrobat hoqqabaz əyləncə",
    "sport":        "idman yarış müsabiqə",
    "other":        "",
}

BLOCKED_TERMS = ["adult", "xxx", "erotic", "müstəhcən"]

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ══════════════════════════════════════════════════════════════════════════════
model_emb  = None
collection = None


# ══════════════════════════════════════════════════════════════════════════════
# DATA TƏMİZLƏMƏ
# ══════════════════════════════════════════════════════════════════════════════
def extract_age(x) -> float:
    if pd.isna(x): return 0.0
    m = re.search(r"(\d+)", str(x))
    return float(m.group(1)) if m else 0.0

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["event_starts_at"] = pd.to_datetime(df["event_starts_at"], utc=True, errors="coerce")

    now = pd.Timestamp.now(tz="UTC")
    df  = df[df["event_starts_at"] >= now].reset_index(drop=True)
    df  = df[df["available_tickets_count"] > 0].reset_index(drop=True)

    if "age_num" not in df.columns:
        age_col = "age_limit" if "age_limit" in df.columns else None
        df["age_num"] = df[age_col].apply(extract_age) if age_col else 0.0

    if "description" not in df.columns:
        df["description"] = ""

    df["description"] = df["description"].fillna("")
    df["venue_name"]  = df["venue_name"].fillna("") if "venue_name" in df.columns else ""
    return df

def event_to_text(row) -> str:
    try:
        date_str = pd.to_datetime(row["event_starts_at"]).strftime("%d.%m.%Y %H:%M")
    except:
        date_str = "Naməlum"

    cat    = str(row.get("category_slug", ""))
    cat_kw = CAT_EXTRA_KEYWORDS.get(cat, "")
    desc   = str(row.get("description", ""))
    age    = float(row.get("age_num", 0))
    venue  = str(row.get("venue_name", ""))

    if age == 0:    age_text = "bütün yaşlar üçün"
    elif age <= 6:  age_text = "körpələr və kiçik uşaqlar üçün"
    elif age <= 12: age_text = "uşaqlar və ailə üçün"
    elif age <= 16: age_text = "yeniyetmələr və gənclər üçün"
    else:           age_text = "yetkinlər üçün"

    return (
        f"{row['name']} {row['name']}\n"
        f"{desc} {desc}\n"
        f"Kateqoriya: {cat}\n"
        f"Açar sözlər: {cat_kw}\n"
        f"Tarix: {date_str}\n"
        f"Yer: {venue}\n"
        f"Qiymət: {row['min_price']}–{row['max_price']} AZN\n"
        f"Auditoriya: {age_text}\n"
        f"Bilet sayı: {row['available_tickets_count']}"
    ).strip()

def weighted_embed_batch(df: pd.DataFrame) -> list:
    names = model_emb.encode(df["name"].fillna("").tolist(),
                             batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    descs = model_emb.encode(df["description"].fillna("").tolist(),
                             batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    cats  = model_emb.encode(df["category_slug"].fillna("").tolist(),
                             batch_size=32, normalize_embeddings=True, show_progress_bar=True)
    embeddings = []
    for n_e, d_e, c_e in zip(names, descs, cats):
        combined = 0.40 * n_e + 0.40 * d_e + 0.20 * c_e
        combined = combined / np.linalg.norm(combined)
        embeddings.append(combined.tolist())
    return embeddings

def get_data_hash(df: pd.DataFrame) -> str:
    content = df[["name", "event_starts_at"]].astype(str).to_json()
    return hashlib.md5(content.encode()).hexdigest()

def setup_chromadb(df: pd.DataFrame, embeddings: list) -> chromadb.Collection:
    client       = chromadb.PersistentClient(path=CHROMA_PATH)
    current_hash = get_data_hash(df)
    hash_file    = os.path.join(CHROMA_PATH, "data_hash.txt")

    try:
        col           = client.get_collection("iticket")
        existing_hash = open(hash_file).read().strip()
        if existing_hash == current_hash:
            print(f"✅ Mövcud ChromaDB istifadə edilir ({col.count()} event)")
            return col
        else:
            print("🔄 Data dəyişib, ChromaDB yenilənir...")
            client.delete_collection("iticket")
    except Exception:
        print("🆕 ChromaDB ilk dəfə qurulur...")

    col = client.create_collection("iticket", metadata={"hnsw:space": "cosine"})

    metadatas = [{
        "category":        str(r["category_slug"]),
        "min_price":       float(r["min_price"]),
        "max_price":       float(r["max_price"]),
        "age_num":         float(r["age_num"]),
        "event_timestamp": int(pd.to_datetime(r["event_starts_at"]).timestamp()),
        "available":       int(r["available_tickets_count"]),
        "name":            str(r["name"]),
        "venue_name":      str(r.get("venue_name", "")),
    } for _, r in df.iterrows()]

    BATCH = 100
    for i in range(0, len(df), BATCH):
        end = min(i + BATCH, len(df))
        col.add(
            documents=df["text"].iloc[i:end].tolist(),
            embeddings=embeddings[i:end],
            ids=[str(j) for j in df.index[i:end]],
            metadatas=metadatas[i:end]
        )
        print(f"  {end}/{len(df)} event əlavə edildi...")

    os.makedirs(CHROMA_PATH, exist_ok=True)
    open(hash_file, "w").write(current_hash)
    print(f"✅ ChromaDB hazır: {col.count()} event")
    return col


# ══════════════════════════════════════════════════════════════════════════════
# LOAD DATA — lifespan ilə server başlayanda bir dəfə çağırılır
# ══════════════════════════════════════════════════════════════════════════════
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Server başlayanda modeli yüklə, bitəndə təmizlə."""
    global model_emb, collection
    print("📦 Model yüklənir...")
    model_emb = SentenceTransformer(MODEL_NAME)

    print("📂 Data oxunur...")
    df = pd.read_excel(DATA_PATH)
    df = clean_data(df)
    df["text"] = df.apply(event_to_text, axis=1)

    print("🔢 Embedding hesablanır...")
    embeddings = weighted_embed_batch(df)

    collection = setup_chromadb(df, embeddings)
    print("🚀 RAG sistemi hazırdır.")
    yield
    # shutdown
    print("🛑 Server dayanır...")


# ══════════════════════════════════════════════════════════════════════════════
# FASTAPI QURULUM
# ══════════════════════════════════════════════════════════════════════════════
app = FastAPI(
    title="iTicket RAG API",
    description="Azərbaycan dilli event axtarış sistemi",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ══════════════════════════════════════════════════════════════════════════════
# SORĞU PARSE + AXTARIŞ
# ══════════════════════════════════════════════════════════════════════════════
def parse_query(query: str) -> dict:
    q = query.lower().strip()
    result = {"category": None, "max_price": None, "min_price": None,
              "kids_only": False, "days_ahead": None}

    for cat, words in CATEGORY_KEYWORDS.items():
        if any(w in q for w in words):
            result["category"] = cat
            break

    if any(w in q for w in ["uşaq", "körpə", "ailə", "kids", "child", "cizgi", "nağıl"]):
        result["kids_only"] = True

    max_m = re.search(r"(\d+)\s*(manat|azn)", q)
    if max_m:
        result["max_price"] = float(max_m.group(1))
    elif "ucuz" in q:
        result["max_price"] = 15.0

    min_m = re.search(r"(\d+)\s*(manat|azn)[\s-]*(dan baha|yuxarı|dən çox)", q)
    if min_m:
        result["min_price"] = float(min_m.group(1))

    if any(w in q for w in ["bu gün", "bugun", "today", "bu axşam"]):
        result["days_ahead"] = 1
    elif any(w in q for w in ["sabah", "tomorrow"]):
        result["days_ahead"] = 2
    elif any(w in q for w in ["bu həftə", "bu hefte", "həftəsonu"]):
        result["days_ahead"] = 7
    elif any(w in q for w in ["bu ay", "this month"]):
        result["days_ahead"] = 30

    return result

def is_safe_query(query: str) -> bool:
    return not any(term in query.lower() for term in BLOCKED_TERMS)

def search_events(query: str, n: int = 3) -> list:
    if not query.strip():
        return []
    if not is_safe_query(query):
        return []

    params = parse_query(query)
    now    = datetime.now(timezone.utc)
    now_ts = int(now.timestamp())

    q_emb = model_emb.encode([query.strip()], normalize_embeddings=True)[0]
    if params["category"]:
        cat_emb  = model_emb.encode([params["category"]], normalize_embeddings=True)[0]
        combined = 0.75 * q_emb + 0.25 * cat_emb
        combined = combined / np.linalg.norm(combined)
        q_embedding = [combined.tolist()]
    else:
        q_embedding = [q_emb.tolist()]

    conditions = [{"event_timestamp": {"$gte": now_ts}}]
    if params["max_price"] is not None:
        conditions.append({"min_price": {"$lte": params["max_price"]}})
    if params["min_price"] is not None:
        conditions.append({"max_price": {"$gte": params["min_price"]}})
    if params["category"] and not params["kids_only"]:
        conditions.append({"category": {"$eq": params["category"]}})
    if params["kids_only"]:
        conditions.append({"age_num": {"$lte": 12.0}})
    if params["days_ahead"] is not None:
        cutoff_ts = int((now + timedelta(days=params["days_ahead"])).timestamp())
        conditions.append({"event_timestamp": {"$lte": cutoff_ts}})

    where = conditions[0] if len(conditions) == 1 else {"$and": conditions}

    try:
        results = collection.query(
            query_embeddings=q_embedding,
            n_results=min(n, collection.count()),
            where=where,
            include=["documents", "distances", "metadatas"]
        )
        docs      = results["documents"][0] or []
        metas     = results["metadatas"][0] or []
        distances = results["distances"][0] or []
        return list(zip(docs, metas, distances))
    except Exception as e:
        print(f"Axtarış xətası: {e}")
        return []


# ══════════════════════════════════════════════════════════════════════════════
# PYDANTIC MODELLƏR
# ══════════════════════════════════════════════════════════════════════════════
class SearchRequest(BaseModel):
    query: str
    n: int = 3

class EventResult(BaseModel):
    name: str
    category: str
    min_price: float
    max_price: float
    age_num: float
    venue_name: str
    event_date: str
    available_tickets: int
    similarity_score: float
    raw_text: str

class SearchResponse(BaseModel):
    query: str
    params: dict
    total: int
    results: list[EventResult]


# ══════════════════════════════════════════════════════════════════════════════
# ENDPOİNTLƏR
# ══════════════════════════════════════════════════════════════════════════════
@app.get("/")
def root():
    return {
        "service": "iTicket RAG API",
        "status":  "running",
        "docs":    "/docs",
    }

@app.get("/health")
def health():
    if collection is None or model_emb is None:
        raise HTTPException(status_code=503, detail="Model hələ yüklənməyib")
    return {
        "status":       "ok",
        "total_events": collection.count(),
        "model":        MODEL_NAME,
    }

@app.post("/search", response_model=SearchResponse)
def search(req: SearchRequest):
    if collection is None or model_emb is None:
        raise HTTPException(status_code=503, detail="Model hələ yüklənməyib")
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Sorğu boş ola bilməz")
    if not is_safe_query(req.query):
        raise HTTPException(status_code=400, detail="Bu axtarış üçün nəticə göstərilə bilməz")

    raw_results = search_events(req.query, n=req.n)
    params      = parse_query(req.query)

    events = []
    for doc, meta, dist in raw_results:
        # event_timestamp → oxunaqlı tarix
        try:
            dt = datetime.fromtimestamp(meta["event_timestamp"], tz=timezone.utc)
            date_str = dt.strftime("%d.%m.%Y %H:%M")
        except:
            date_str = "Naməlum"

        events.append(EventResult(
            name=meta.get("name", ""),
            category=meta.get("category", ""),
            min_price=meta.get("min_price", 0),
            max_price=meta.get("max_price", 0),
            age_num=meta.get("age_num", 0),
            venue_name=meta.get("venue_name", ""),
            event_date=date_str,
            available_tickets=meta.get("available", 0),
            similarity_score=round(1 - dist, 4),   # cosine distance → similarity
            raw_text=doc,
        ))

    return SearchResponse(
        query=req.query,
        params=params,
        total=len(events),
        results=events,
    )

@app.get("/search")
def search_get(
    q: str = Query(..., description="Axtarış sorğusu"),
    n: int = Query(3,   description="Nəticə sayı", ge=1, le=20),
):
    """GET ilə sürətli axtarış — brauzerdən birbaşa test üçün."""
    return search(SearchRequest(query=q, n=n))

@app.get("/stats")
def stats():
    if collection is None:
        raise HTTPException(status_code=503, detail="Model hələ yüklənməyib")
    return {
        "total_events": collection.count(),
        "chroma_path":  CHROMA_PATH,
        "data_path":    DATA_PATH,
        "model":        MODEL_NAME,
    }


# ══════════════════════════════════════════════════════════════════════════════
# LOKAL İŞLƏTMƏ
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("rag_server:app", host="0.0.0.0", port=8000, reload=False)

# uvicorn rag_server:app --host 0.0.0.0 --port 8000 --reload

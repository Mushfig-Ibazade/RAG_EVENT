# 🎯 iTicket RAG — Event Axtarış Sistemi

Azərbaycan dilində event axtarışı üçün **RAG (Retrieval-Augmented Generation)** sistemi.  
İstifadəçi natural dildə sorğu yazır ("uşaqlar üçün tamaşa"), sistem ən uyğun eventləri tapır.

---

## 📁 Layihə Strukturu

```
EVENT/
├── rag_server.py          ← FastAPI server (əsas fayl)
├── rag_demo.ipynb         ← Test və debug üçün notebook
├── data/
│   └── iticket_clean.csv  ← Event dataları
└── chroma_db/             ← Avtomatik yaranır (vector DB)
    └── data_hash.txt
```

---

## ⚡ Sürətli Başlanğıc

### 1. Asılılıqları quraşdır
```bash
pip install fastapi uvicorn sentence-transformers chromadb pandas numpy
```

### 2. Serveri işlət
```bash
uvicorn rag_server:app --host 0.0.0.0 --port 8000 --reload
```

### 3. Test et
- Swagger UI: http://localhost:8000/docs
- Brauzer: http://localhost:8000/search?q=konsert&n=3

---

## 🔌 API Endpointləri

| Method | URL | Nə edir |
|--------|-----|---------|
| GET | `/` | Server statusu |
| GET | `/health` | Model + event sayı |
| POST | `/search` | Əsas axtarış (JSON body) |
| GET | `/search?q=...&n=3` | Sürətli axtarış (URL param) |
| GET | `/stats` | DB statistikası |

### POST /search — Nümunə

**Request:**
```json
{
  "query": "uşaqlar üçün tamaşa",
  "n": 3
}
```

**Response:**
```json
{
  "query": "uşaqlar üçün tamaşan",
  "params": {
    "category": "theatre",
    "kids_only": true,
    "max_price": null,
    "days_ahead": null
  },
  "total": 3,
  "results": [
    {
      "name": "Kəpənək",
      "category": "theatre",
      "min_price": 8.0,
      "max_price": 15.0,
      "age_num": 6.0,
      "venue_name": "Gənc Tamaşaçılar Teatrı",
      "event_date": "15.05.2025 18:00",
      "available_tickets": 42,
      "similarity_score": 0.9123,
      "raw_text": "..."
    }
  ]
}
```

---

## 🧠 Sorğu Nümunələri

```
uşaqlar üçün tamaşa
20 manatdan ucuz konsert
bu həftə teatr
ailə ilə gedə bilərik?
gülməli tamaşa
dostlarla əyləncə
romantik axşam
```

---

## ⚙️ Mühit Dəyişənləri

```bash
DATA_PATH=./data/iticket_clean.csv   # CSV faylının yolu
CHROMA_PATH=./chroma_db              # Vector DB qovluğu
```

---

## 🗂️ CSV Faylında Lazımi Sütunlar

| Sütun | Tip | Açıqlama |
|-------|-----|---------|
| `name` | string | Event adı |
| `description` | string | Təsvir |
| `category_slug` | string | theatre, concerts, kids... |
| `event_starts_at` | datetime | Başlama tarixi |
| `min_price` | float | Minimum qiymət (AZN) |
| `max_price` | float | Maksimum qiymət (AZN) |
| `available_tickets_count` | int | Mövcud bilet sayı |
| `age_limit` | string | Yaş həddi (məs: "6+") |
| `venue_name` | string | Məkan adı |

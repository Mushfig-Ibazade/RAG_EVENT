# 📘 iTicket RAG — Texniki Dokumentasiya

---

## 1. Sistem Nədir?

**RAG (Retrieval-Augmented Generation)** — istifadəçinin natural dil sorğusunu götürüb vektor bazasından ən uyğun nəticəni tapan sistemdir.

```
İstifadəçi sorğusu
       ↓
  [Parse & Filter]       ← Qiymət, tarix, kateqoriya çıxarılır
       ↓
  [Embedding]            ← Sorğu rəqəmsal vektora çevrilir
       ↓
  [ChromaDB Axtarış]     ← Ən yaxın event vektorları tapılır
       ↓
  [Nəticə Formatlanır]   ← JSON cavab qaytarılır
```

---

## 2. Fayllar və Məsuliyyətləri

### `rag_server.py`
Bütün iş bu fayldadır. 7 əsas bloka bölünür:

| Blok | Funksiya(lar) | Nə edir |
|------|--------------|---------|
| Konfiqurasiya | — | Path-lər, model adı, kateqoriya sözləri |
| Data təmizlənməsi | `clean_data()`, `extract_age()` | CSV oxuyur, keçmiş/biletsiz eventləri silir |
| Embedding mətni | `event_to_text()` | Hər event üçün axtarış mətni yaradır |
| Weighted Embedding | `weighted_embed_batch()` | Event vektoru: 40% ad + 40% desc + 20% kateqoriya |
| ChromaDB | `setup_chromadb()` | Vektorları saxlayır, hash ilə dəyişiklik yoxlayır |
| Axtarış | `search_events()`, `parse_query()` | Sorğunu parse edib ChromaDB-dən nəticə tapır |
| FastAPI | `app`, endpointlər | HTTP API təmin edir |

---

## 3. Başlama Axını — Addım-Addım

Server işə düşəndə (`uvicorn rag_server:app`) bu ardıcıllıq baş verir:

```
1. lifespan() başlayır
        ↓
2. SentenceTransformer modeli yüklənir
   ("paraphrase-multilingual-MiniLM-L12-v2")
        ↓
3. iticket_clean.csv oxunur
        ↓
4. clean_data() — keçmiş + biletsiz eventlər silinir
        ↓
5. event_to_text() — hər event üçün axtarış mətni yaranır
        ↓
6. weighted_embed_batch() — hər event vektora çevrilir
        ↓
7. setup_chromadb():
     - Əgər chroma_db/ varsa və hash eynidir → mövcud DB istifadə edilir ✅
     - Əgər data dəyişibsə → DB silinib yenidən qurulur 🔄
     - Əgər ilk dəfədirsə → yeni DB yaranır 🆕
        ↓
8. "RAG sistemi hazırdır" — server sorğu qəbul edir
```

---

## 4. `clean_data()` — Data Təmizlənməsi

```python
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
```

| Əməliyyat | Səbəb |
|-----------|-------|
| `event_starts_at` → datetime çevir | Tarix müqayisəsi üçün |
| Keçmiş eventləri sil (`< now`) | Köhnə event göstərmə |
| `available_tickets_count == 0` olanları sil | Biletsiz event lazım deyil |
| `age_num` hesabla | "6+" → 6.0 (filter üçün) |
| NaN-ları doldur | Embedding xətasının qarşısını al |

---

## 5. `event_to_text()` — Embedding Mətni

Hər event üçün axtarış mətni yaradılır. Ad və description **2x** təkrarlanır — çünki bu sahələr daha vacibdir, modelin diqqəti onlara daha çox yönəlir.

```
Kəpənək Kəpənək
Uşaqlar üçün maraqlı tamaşa... Uşaqlar üçün maraqlı tamaşa...
Kateqoriya: theatre
Açar sözlər: tamaşa teatr pyesa aktyor səhnə dram komediya gülməli
Tarix: 15.05.2025 18:00
Yer: Gənc Tamaşaçılar Teatrı
Qiymət: 8.0–15.0 AZN
Auditoriya: uşaqlar və ailə üçün
Bilet sayı: 42
```

---

## 6. `weighted_embed_batch()` — Ağırlıqlı Vektor

Hər event üçün 3 ayrı embedding hesablanır, sonra birləşdirilir:

```python
combined = 0.40 * name_embedding
         + 0.40 * description_embedding
         + 0.20 * category_embedding
```

**Niyə belə?**
- Ad ən vacibdir — birbaşa event haqqında
- Description məzmun verir
- Kateqoriya tipi dəqiqləşdirir

Son olaraq `normalize` edilir (unit vector) → cosine similarity düzgün işləsin.

---

## 7. `setup_chromadb()` — Vector Bazası

**ChromaDB** — yerli işləyən vektor bazasıdır, heç bir xarici servis lazım deyil.

```
chroma_db/
├── [chroma faylları]
└── data_hash.txt    ← CSV-nin MD5 hashi saxlanır
```

**Hash mexanizmi:** hər dəfə server başlayanda CSV-nin `name + event_starts_at` sütunlarından MD5 hash hesablanır. Əgər `data_hash.txt`-dəki ilə eynidir → embedding yenidən hesablanmır (sürətli başlama). Fərqlidirsə → tam yenilənir.

**Metadata olaraq saxlananlar:**
```python
{
  "category":        "theatre",
  "min_price":       8.0,
  "max_price":       15.0,
  "age_num":         6.0,
  "event_timestamp": 1747123200,   # Unix timestamp
  "available":       42,
  "name":            "Kəpənək",
  "venue_name":      "Gənc Tamaşaçılar Teatrı"
}
```

---

## 8. `parse_query()` — Sorğu Analizi

İstifadəçi sorğusundan filter parametrləri çıxarılır:

```python
parse_query("uşaqlar üçün 15 manatdan ucuz tamaşa bu həftə")

# Nəticə:
{
  "category":   "theatre",   # "tamaşa" sözündən
  "kids_only":  True,        # "uşaqlar" sözündən
  "max_price":  15.0,        # "15 manat" regex ilə
  "min_price":  None,
  "days_ahead": 7            # "bu həftə" sözündən
}
```

**Regex ilə qiymət çıxarımı:**
```python
re.search(r"(\d+)\s*(manat|azn)", query)   # "15 manat" → 15.0
```

**Tarix açar sözləri:**
```
"bu gün" / "today"    → days_ahead = 1
"sabah"               → days_ahead = 2
"bu həftə"            → days_ahead = 7
"bu ay"               → days_ahead = 30
```

---

## 9. `search_events()` — Axtarış Mexanizmi

```python
def search_events(query: str, n: int = 3) -> list:
```

**Addım 1 — Query embedding:**
```python
q_emb = model.encode([query])

# Əgər kateqoriya müəyyən olunubsa, embedding birləşdirilir:
combined = 0.75 * query_emb + 0.25 * category_emb
```

**Addım 2 — ChromaDB filter (metadata üzərindən):**
```python
# Həmişə tətbiq olunur:
{"event_timestamp": {"$gte": now_ts}}      # Keçmiş deyil

# Şərtidir (sorğuya görə):
{"min_price":  {"$lte": max_price}}        # Qiymət həddi
{"category":   {"$eq": "theatre"}}        # Kateqoriya
{"age_num":    {"$lte": 12.0}}            # Uşaq filter
{"event_timestamp": {"$lte": cutoff_ts}}  # Tarix aralığı
```

**Addım 3 — Vektor axtarış:**
ChromaDB sorğu vektoruna ən yaxın `n` nəticəni tapır (cosine similarity).

**Nəticə:** `[(doc_text, metadata, distance), ...]`
- `distance` → 0-a yaxın = daha oxşar
- `similarity = 1 - distance`

---

## 10. FastAPI Endpointləri

### POST /search

```http
POST /search
Content-Type: application/json

{
  "query": "uşaqlar üçün tamaşa",
  "n": 3
}
```

Response `EventResult` modelindən ibarətdir:

```python
class EventResult(BaseModel):
    name:               str     # Event adı
    category:           str     # Kateqoriya
    min_price:          float   # Min qiymət
    max_price:          float   # Max qiymət
    age_num:            float   # Yaş həddi (0 = hamı üçün)
    venue_name:         str     # Məkan
    event_date:         str     # "15.05.2025 18:00"
    available_tickets:  int     # Mövcud bilet sayı
    similarity_score:   float   # 0.0–1.0 (yüksək = daha uyğun)
    raw_text:           str     # Embedding mətni
```

### GET /search

```http
GET /search?q=konsert&n=5
```

POST ilə eyni nəticə, sadəcə URL parametrləri ilə. Brauzerdən test üçün rahatdır.

---

## 11. Kateqoriyalar və Açar Sözlər

| Kateqoriya | Açar sözlər |
|-----------|------------|
| `theatre` | tamaşa, teatr, pyesa, dram, komediya, aktyor... |
| `concerts` | konsert, musiqi, jazz, rok, pop, orkestr... |
| `cinema` | film, kino, ekran, animasiya, cizgi... |
| `kids` | uşaq, körpə, ailə, kukla, nağıl... |
| `sport` | idman, futbol, basketbol, yarış, turnir... |
| `master-class` | master, klass, workshop, kurs... |
| `seminar` | seminar, konfrans, forum, mühazirə... |
| `circus` | sirk, akrobat, hoqqabaz, canbaz |

---

## 12. Model Haqqında

**paraphrase-multilingual-MiniLM-L12-v2**

| Xüsusiyyət | Dəyər |
|-----------|-------|
| Dil dəstəyi | 50+ dil (Azərbaycan daxil) |
| Embedding ölçüsü | 384 |
| Ağırlıq | ~120 MB |
| Sürət | Sürətli (CPU-da da işləyir) |
| Məqsəd | Semantik oxşarlıq |

Model ilk dəfə işlədildikdə HuggingFace-dən endirilir, sonra lokal cache-dən oxunur.

---

## 13. Ümumi Axın Diaqramı

```
CSV fayl
   │
   ▼
clean_data()          → keçmiş/biletsiz eventlər silinir
   │
   ▼
event_to_text()       → hər event üçün mətn yaranır
   │
   ▼
weighted_embed_batch() → [name×0.4 + desc×0.4 + cat×0.2] vektoru
   │
   ▼
setup_chromadb()      → vektorlar + metadata saxlanır
   │
   ▼
─────────────── SERVER HAZIRDIR ───────────────
   │
   ▼
HTTP sorğu gəlir
   │
   ▼
parse_query()         → {category, price, age, date} çıxarılır
   │
   ▼
search_events()       → ChromaDB-dən ən yaxın n event tapılır
   │
   ▼
EventResult[]         → JSON cavab göndərilir
```

---

## 14. Tez-Tez Rast Gəlinən Problemlər

| Problem | Səbəb | Həll |
|---------|-------|------|
| `FileNotFoundError: iticket_clean.csv` | Yanlış qovluq | `cd EVENT` et, sonra serveri işlət |
| `503 Model hələ yüklənməyib` | Server tam başlamayıb | 30-60 saniyə gözlə |
| Nəticə boş gəlir | Filter çox sərtdir | Sorğunu sadələşdir |
| Server yavaş başlayır | Embedding ilk dəfə hesablanır | Növbəti dəfə hash eyni olsa sürətli olur |
| HF_TOKEN xəbərdarlığı | Token yoxdur | Zərərsizdir, ignore et |

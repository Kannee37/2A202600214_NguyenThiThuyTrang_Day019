# Neo4j GraphRAG Pipeline

Pipeline này dựng đủ luồng từ indexing tới truy vấn đa bước:

- **FlatRAG**: chunk tài liệu, embed vào ChromaDB, truy vấn bằng vector search.
- **GraphRAG**: dùng cùng vector seeds, sau đó mở rộng bằng Neo4j Knowledge Graph qua entity và relation multi-hop.
- **Benchmark**: so sánh FlatRAG vs GraphRAG theo score, latency, số path graph, và lưu case FlatRAG trả sai hoặc thiếu bằng chứng.

## 1. Cài đặt

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Nếu cần Neo4j local:

```powershell
docker compose up -d neo4j
```

Neo4j Browser: <http://localhost:7474>

## 2. Cấu hình

Sửa `.env` để dùng Gemini:

```env
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=password123
LLM_PROVIDER=gemini
EMBEDDING_PROVIDER=local
GEMINI_API_KEYS=key1,key2,key3
GEMINI_MODEL=gemini-2.5-flash
```

`GEMINI_API_KEYS` nhận nhiều key, phân tách bằng dấu phẩy. Khi Gemini trả lỗi quota/rate limit cho key hiện tại, pipeline tự thử key kế tiếp theo thứ tự. Nếu bạn chỉ có một key, có thể dùng `GEMINI_API_KEY=...`.

Thiết lập này dùng Gemini để extract graph, còn embedding chạy local bằng `sentence-transformers`, nên ổn định hơn và không phụ thuộc API embedding.

Bạn vẫn có thể đổi provider:

```env
LLM_PROVIDER=openai
EMBEDDING_PROVIDER=openai
OPENAI_API_KEY=...
```

Hoặc chạy offline smoke test:

```env
LLM_PROVIDER=heuristic
EMBEDDING_PROVIDER=local
```

Chế độ offline chỉ để kiểm tra pipeline, chất lượng GraphRAG thật nên dùng Gemini hoặc OpenAI.

## 3. Thêm dữ liệu

Thả file vào:

```text
data/raw/
```

Hỗ trợ: `.txt`, `.md`, `.csv`, `.json`, `.jsonl`.

Hoặc lấy sẵn 10 bài Wikipedia về công ty AI:

```powershell
python -m src.cli fetch-wikipedia-ai-companies
```

Nếu muốn tải xong rồi index luôn vào Chroma + Neo4j:

```powershell
python -m src.cli fetch-wikipedia-ai-companies --index-after --reset
```

## 4. Indexing

```powershell
python -m src.cli doctor
python -m src.cli index --reset
```

Indexing làm 4 việc:

1. Load file trong `data/raw/`.
2. Split thành chunk.
3. Upsert chunk embeddings vào ChromaDB.
4. Extract entity/relation và ghi vào Neo4j:
   - `(Document)-[:HAS_CHUNK]->(Chunk)`
   - `(Chunk)-[:MENTIONS]->(Entity)`
   - `(Entity)-[:RELATED]->(Entity)`
   - `(Chunk)-[:SUPPORTS]->(relation)`

## 5. Query

FlatRAG:

```powershell
python -m src.cli query-flat "Câu hỏi của bạn?"
```

GraphRAG:

```powershell
python -m src.cli query-graph "Câu hỏi multi-hop của bạn?"
```

GraphRAG retrieval gồm:

1. Vector search lấy seed chunks liên quan nhất.
2. Từ seed chunks tìm entity được mention.
3. Mở rộng entity qua Neo4j theo multi-hop path.
4. Lấy supporting chunks và path làm context.
5. Sinh câu trả lời dựa trên context hợp nhất.

## 6. Benchmark FlatRAG vs GraphRAG

Tạo file:

```text
data/benchmarks/questions.jsonl
```

Mỗi dòng:

```json
{"question":"...","answer":"đáp án chuẩn...","expected_entities":["..."],"tags":["multi-hop"]}
```

Chạy:

```powershell
python -m src.cli benchmark
```

Kết quả lưu ở:

```text
reports/benchmark.jsonl
```

## Khác biệt FlatRAG và GraphRAG

| Tiêu chí | FlatRAG | GraphRAG |
|---|---|---|
| Retrieval | Top-k chunk theo vector similarity | Vector seed + entity/relation expansion |
| Mạnh ở | Câu hỏi single-hop, tìm đoạn gần nghĩa | Câu hỏi multi-hop, cần nối người-dự án-quyết định-tài liệu |
| Yếu ở | Dễ bỏ lỡ bằng chứng nằm ở nhiều chunk xa nhau | Tốn indexing, phụ thuộc extraction/schema |
| Latency | Thấp hơn | Cao hơn do graph traversal và context merge |
| Chi phí | Thấp hơn | Cao hơn nếu dùng LLM để extract graph |
| Explainability | Chủ yếu dựa vào chunk | Có thể inspect path trong Neo4j |

Mục tiêu benchmark là ghi lại các case FlatRAG bị ảo giác hoặc trả thiếu vì chỉ nhìn thấy chunk gần nghĩa, trong khi GraphRAG trả đúng nhờ path nhiều bước.

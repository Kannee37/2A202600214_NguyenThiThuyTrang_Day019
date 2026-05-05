# Báo cáo Deliverables
## 2. Đồ thị tri thức đã xây dựng

![visualisation](../image/visualisation.png)

## 3. Bảng so sánh kết quả

### GraphRAG Benchmark Report

| Metric | FlatRAG | GraphRAG |
|---|---:|---:|
| Average answer score | 59.43% | 62.82% |
| Average latency | 0.02s | 0.04s |
| Estimated total cost | $0.005218 | $0.010609 |
| Accuracy delta | - | +3.39% |

#### FlatRAG Failures Recovered By GraphRAG

##### Which company focuses on AI safety and was founded by former OpenAI employees?

- Expected: Anthropic focuses on AI safety and was founded by former OpenAI employees.
- FlatRAG score: 30.00%
- GraphRAG score: 90.00%
- Graph paths: 8

**FlatRAG answer**

Evidence-based draft: Brockman met with Yoshua Bengio, one of the "founding fathers" of deep learning, and drew up a list of great AI researchers. Brockman was able to hire nine of them as the first employees in December 2015. OpenAI did not pay AI researchers salaries comparable to those of Facebook or Google. It also did not pay stock options which AI researchers typically get. Nevertheless, OpenAI spent $7 million on its first 52 employees in 2016. OpenAI's potential and mission drew these research OpenAI Global, LLC is an American artificial intelligence (AI) research organization consisting of a for-profit public benefit corporation (PBC) and a nonprofit foundation, headquartered in San Francisco. OpenAI developed the generative pre-trained transformer (GPT) family of large language models, the DALL-E series of text-to-image models, and the Sora series of text-to-video models, which have influenced indus

**GraphRAG answer**

Evidence-based draft: - Anthropic Source: https://en.wikipedia.org/wiki/Anthropic Anthropic is an American artificial intelligence (AI) company headquartered in San Francisco. It has developed a range of large language models (LLMs) named Claude and focuses on AI safety. Anthropic was founded in 2021 by former members of OpenAI, including siblings Daniela Amodei and Dario Amodei, who are president and CEO, respectively. The company is privately held and, as of February 2026, had an estimated value of $380 billion. == History == -[HEADQUARTERED_IN]-> San Francisco | evidence: headquartered in San Francisco Anthropic Source: https://en.wikipedia.org/wiki/Anthropic Anthropic is an American artificial intelligence (AI) company headquartered in San Francisco. It has developed a range of large language models (LLMs) named Claude and focuses on AI safety. Anthropic was founded in 2021 by former members of OpenAI, in


## 4. Phân tích ngắn gọn về chi phí (Token usage, time) khi xây dựng đồ thị
Chi phí xây dựng đồ thị gồm hai phần chính: tạo embedding cho các chunk và trích xuất entity-relation để ghi vào Neo4j. Trong cấu hình hiện tại, embedding dùng local `sentence-transformers`, nên gần như không tốn chi phí API, chủ yếu tốn thời gian xử lý trên máy.

Phần tốn nhiều thời gian hơn là graph extraction. Sau khi giảm dữ liệu xuống 5 công ty, hệ thống tạo khoảng 115 chunk; số chunk càng nhiều thì số lần gọi mô hình để trích xuất quan hệ càng tăng, nên thời gian và token usage cũng tăng gần tuyến tính. Hiện tại code chưa log token indexing theo từng chunk, nên phần này chỉ nên báo cáo ở mức ước lượng.

Ở pha benchmark truy vấn, GraphRAG đạt điểm cao hơn FlatRAG `+3.39%`, nhưng chi phí prompt/response cũng cao hơn (`$0.010609` so với `$0.005218`). Độ trễ trung bình tăng nhẹ từ `0.02s` lên `0.04s`, vẫn ở mức chấp nhận được. Điều này cho thấy GraphRAG đổi thêm chi phí để lấy ngữ cảnh liên kết tốt hơn, nhưng chưa làm hệ thống chậm đáng kể.

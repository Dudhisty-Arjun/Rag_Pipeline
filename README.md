# 🤖 Agentic RAG Pipeline for Multi-Document Question Answering

An end-to-end **Agentic Retrieval-Augmented Generation (RAG)** system capable of answering complex, multi-hop questions over large document corpora. The pipeline integrates a fine-tuned BERT-based retriever with a generative LLM, orchestrated via a LangChain agent that dynamically decides when to retrieve, re-rank, or synthesize — complete with a **self-reflection loop** for iterative answer refinement.

---

## 📌 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [Pipeline Details](#pipeline-details)
- [Evaluation](#evaluation)
- [Contributing](#contributing)
- [License](#license)

---

## Overview

Traditional RAG pipelines retrieve once and generate. This system goes further — it uses an **agentic loop** where the LLM acts as an orchestrator, dynamically deciding:

- When to retrieve more context
- How to re-rank retrieved chunks for relevance
- Whether to synthesize a final answer or loop back and refine

This enables accurate, grounded answers even for multi-hop questions that require reasoning across multiple documents.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Query                               │
└────────────────────────────┬────────────────────────────────────┘
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                     LangChain Agent                             │
│        (Orchestrates retrieval, re-ranking & synthesis)         │
└──────┬──────────────────────────────────────────────────┬───────┘
       ▼                                                   ▼
┌──────────────────┐                          ┌───────────────────┐
│  Hybrid Search   │                          │  Generative LLM   │
│ Dense + Sparse   │                          │ (OpenAI / LLaMA)  │
│  (FAISS + BM25)  │                          └────────┬──────────┘
└──────┬───────────┘                                   │
       ▼                                               ▼
┌──────────────────┐                        ┌──────────────────────┐
│  BERT Re-ranker  │◄───────────────────────│  Self-Reflection     │
│  (Fine-tuned)    │                        │  & Critique Loop     │
└──────────────────┘                        └──────────────────────┘
                             ▼
                    ┌─────────────────┐
                    │   Final Answer  │
                    └─────────────────┘
```

---

## Features

| Feature | Description |
|---|---|
| **Agentic Orchestration** | LangChain agent dynamically decides retrieval and synthesis steps |
| **Hybrid Search** | Combines dense (FAISS + Sentence-Transformers) and sparse (BM25) retrieval |
| **Fine-tuned BERT Re-ranker** | Cross-encoder for high-precision chunk re-ordering |
| **Multi-hop Reasoning** | Iteratively retrieves supporting evidence across multiple documents |
| **Self-Reflection Loop** | Agent critiques its own answer and refines if confidence is low |
| **Flexible Chunking** | Fixed-size, sentence-level, and semantic chunking strategies |
| **Pluggable LLM Backend** | Swap between OpenAI GPT-4 and local LLaMA with a config flag |
| **Document Corpus Support** | Handles PDFs, `.txt`, `.docx`, `.md`, and web-scraped content |

---

## Tech Stack

| Component | Technology |
|---|---|
| Language | Python 3.9+ |
| Agent Orchestration | LangChain |
| LLM Backend | OpenAI GPT-4 / LLaMA (via HuggingFace) |
| Dense Retrieval | FAISS + Sentence-Transformers |
| Sparse Retrieval | BM25 (`rank_bm25`) |
| Re-ranker | Fine-tuned BERT cross-encoder (HuggingFace Transformers) |
| Model Training | PyTorch |
| Vector Store | FAISS |

---

## Project Structure

```
agentic-rag-pipeline/
│
├── data/
│   ├── raw/                    # Raw documents (PDFs, txt)
│   └── processed/              # Chunked & embedded docs
│
├── src/
│   ├── ingestion/
│   │   ├── loader.py           # Document loaders (PDF, txt, docx, web)
│   │   ├── chunker.py          # Fixed / sentence / semantic chunking
│   │   └── embedder.py         # Embedding generation + FAISS storage
│   │
│   ├── retrieval/
│   │   ├── dense_retriever.py  # FAISS-based dense retrieval
│   │   ├── sparse_retriever.py # BM25-based sparse retrieval
│   │   ├── hybrid_search.py    # Reciprocal Rank Fusion (RRF) fusion
│   │   └── reranker.py         # BERT cross-encoder re-ranker
│   │
│   ├── agent/
│   │   ├── agent.py            # AgenticRAGPipeline — top-level orchestrator
│   │   ├── tools.py            # Custom LangChain tools
│   │   └── reflection.py       # Self-reflection & critique loop
│   │
│   ├── generation/
│   │   ├── llm.py              # LLM wrapper (OpenAI / LLaMA)
│   │   └── prompts.py          # Prompt templates
│   │
│   └── evaluation/
│       └── evaluate.py         # Evaluation metrics (EM, F1, Recall@K)
│
├── configs/
│   └── config.yaml             # Pipeline configuration
│
├── tests/
│   └── test_pipeline.py        # Unit + integration tests
│
├── main.py                     # CLI entry point
├── requirements.txt
├── .env.example
└── README.md
```

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/your-username/agentic-rag-pipeline.git
cd agentic-rag-pipeline
```

### 2. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Set up environment variables

```bash
cp .env.example .env
# Edit .env with your API keys
```

---

## Configuration

Edit `configs/config.yaml` to customise the pipeline:

```yaml
# LLM Backend
llm:
  provider: "openai"         # "openai" or "llama"
  model: "gpt-4"
  temperature: 0.2
  max_tokens: 1024

# Retrieval
retrieval:
  chunk_size: 512
  chunk_overlap: 64
  chunking_strategy: "semantic"   # "fixed", "sentence", or "semantic"
  top_k: 10
  hybrid_alpha: 0.5               # 0 = pure sparse, 1 = pure dense

# Re-ranking
reranker:
  model: "cross-encoder/ms-marco-MiniLM-L-6-v2"
  top_n: 3

# Agent
agent:
  max_iterations: 5
  reflection_enabled: true
  reflection_threshold: 0.7
```

---

## Usage

### Ingest Documents

```python
from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import Chunker
from src.ingestion.embedder import Embedder

loader = DocumentLoader("data/raw/")
documents = loader.load()

chunker = Chunker(strategy="semantic", chunk_size=512)
chunks = chunker.chunk(documents)

embedder = Embedder()
embedder.embed_and_store(chunks, index_path="data/processed/faiss_index")
```

### Run the Agent

```python
from src.agent.agent import AgenticRAGPipeline

pipeline = AgenticRAGPipeline(config_path="configs/config.yaml")

question = "What were the key findings of the 2023 climate report, and how do they compare to IPCC projections?"
result = pipeline.run(question)

print(result.answer)
print(f"Confidence: {result.confidence:.2f}")
print(f"Sources: {result.sources}")
```

### CLI

```bash
# Ingest documents
python main.py --ingest --config configs/config.yaml

# Ask a question
python main.py --query "Your multi-hop question here"

# Run evaluation
python main.py --evaluate --dataset data/eval/hotpotqa_sample.json --output results/eval_results.json
```

---

## Pipeline Details

### Chunking Strategies

| Strategy | Description | Best For |
|---|---|---|
| `fixed` | Split by character count with overlap | General use |
| `sentence` | Split at sentence boundaries | Narrative text |
| `semantic` | Group sentences by cosine similarity | Technical docs |

### Hybrid Search Fusion (RRF)

Dense and sparse scores are combined using **Reciprocal Rank Fusion**:

```
RRF_score(d) = α × Σ 1/(k + rank_dense(d))  +  (1-α) × Σ 1/(k + rank_sparse(d))
```

where `k = 60` is the standard smoothing constant (Cormack et al., 2009).

### Self-Reflection Loop

1. Agent generates an initial answer from retrieved context
2. A critique prompt evaluates factual grounding and completeness
3. If `confidence < threshold`, follow-up queries are issued and new retrieval begins
4. Repeats up to `max_iterations` times
5. Final answer is returned with a confidence score and source citations

---

## Evaluation

Run the evaluation suite on a QA benchmark:

```bash
python main.py --evaluate \
  --dataset data/eval/hotpotqa_sample.json \
  --output results/eval_results.json
```

Or programmatically:

```bash
python src/evaluation/evaluate.py \
  --dataset data/eval/hotpotqa_sample.json \
  --output results/eval_results.json
```

Metrics reported:

- **Exact Match (EM)** — strict string equality after normalisation
- **Token F1** — token-overlap F1 between prediction and gold answer
- **Retrieval Recall@K** — fraction of relevant sources in top-K retrieved
- **Faithfulness** — answer grounded in retrieved context (LLM-judged, optional)

---

## Contributing

Contributions are welcome! Please open an issue to discuss your idea before submitting a PR.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -m 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

---

## License

This project is licensed under the **MIT License**. See `LICENSE` for details.

---

*Built with ❤️ using LangChain, HuggingFace, FAISS, and PyTorch.*

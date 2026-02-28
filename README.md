# Rag-system
Built an Agentic RAG system using BERT, FAISS, and LangChain for multi-document QA, with hybrid search and self-reflection for improved accuracy.


Agentic RAG Pipeline for Multi-Document Question Answering

An end-to-end Agentic Retrieval-Augmented Generation (RAG) system capable of answering complex, multi-hop questions over large document corpora. The pipeline integrates a fine-tuned BERT-based retriever with a generative LLM, orchestrated via a LangChain agent that dynamically decides when to retrieve, re-rank, or synthesize — complete with a self-reflection loop for iterative answer refinement.
📌 Table of Contents
# Overview

Architecture
Features
Tech Stack
Project Structure
Installation
Configuration
Usage
Pipeline Details
Evaluation
Contributing
License


# Overview

Traditional RAG pipelines retrieve once and generate. This system goes further — it uses an agentic loop where the LLM acts as an orchestrator, dynamically deciding:
When to retrieve more context
How to re-rank retrieved chunks for relevance
Whether to synthesize a final answer or loop back and refine
This enables accurate, grounded answers even for multi-hop questions that require reasoning across multiple documents.
Architecture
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
## Features
Agentic Orchestration — LangChain agent dynamically decides retrieval and synthesis steps
Hybrid Search — Combines dense (FAISS + Sentence-Transformers) and sparse (BM25) retrieval for best-of-both-worlds recall
Fine-tuned BERT Retriever — Domain-adapted BERT model for high-precision chunk retrieval
Multi-hop Reasoning — Iteratively retrieves supporting evidence across multiple documents
Self-Reflection Loop — The agent critiques its own answer and refines it if confidence is low
Flexible Chunking Strategies — Supports fixed-size, sentence-level, and semantic chunking
Pluggable LLM Backend — Swap between OpenAI GPT-4 and local LLaMA with a config flag
Document Corpus Support — Handles PDFs, text files, and web-scraped documents

## Tech Stack

Component
Technology
Language
Python 3.9+
Agent Orchestration
LangChain
LLM Backend
OpenAI GPT-4 / LLaMA (via Hugging Face)
Retriever (Dense)
FAISS + Sentence-Transformers
Retriever (Sparse)
BM25 (rank_bm25)
Re-ranker
Fine-tuned BERT (HuggingFace Transformers)
Model Training
PyTorch
Embeddings
Sentence-Transformers
Vector Store
FAISS

### Project Structure

agentic-rag-pipeline/
│
├── data/
│   ├── raw/                    # Raw documents (PDFs, txt)
│   └── processed/              # Chunked & embedded docs
│
├── src/
│   ├── ingestion/
│   │   ├── loader.py           # Document loaders
│   │   ├── chunker.py          # Chunking strategies
│   │   └── embedder.py         # Embedding generation
│   │
│   ├── retrieval/
│   │   ├── dense_retriever.py  # FAISS-based dense retrieval
│   │   ├── sparse_retriever.py # BM25-based sparse retrieval
│   │   ├── hybrid_search.py    # Hybrid search fusion
│   │   └── reranker.py         # BERT-based re-ranker
│   │
│   ├── agent/
│   │   ├── agent.py            # LangChain agent definition
│   │   ├── tools.py            # Custom agent tools
│   │   └── reflection.py       # Self-reflection & critique loop
│   │
│   ├── generation/
│   │   ├── llm.py              # LLM wrapper (OpenAI / LLaMA)
│   │   └── prompts.py          # Prompt templates
│   │
│   └── evaluation/
│       └── evaluate.py         # Evaluation metrics
│
├── notebooks/
│   ├── 01_data_ingestion.ipynb
│   ├── 02_retrieval_experiments.ipynb
│   └── 03_agent_demo.ipynb
│
├── configs/
│   └── config.yaml             # Configuration file
│
├── tests/
│   └── test_pipeline.py
│
├── requirements.txt
├── .env.example
└── README.md


## Installation
1. Clone the repository
git clone https://github.com/your-username/agentic-rag-pipeline.git
cd agentic-rag-pipeline
2. Create a virtual environment
python -m venv venv
source venv/bin/activate        # Linux/macOS
venv\Scripts\activate           # Windows
3. Install dependencies
pip install -r requirements.txt
4. Set up environment variables
cp .env.example .env
# Edit .env with your API keys
Configuration
Edit configs/config.yaml to customize the pipeline:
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
  reflection_threshold: 0.7       # Confidence below this triggers re-retrieval
Usage
Ingest Documents
from src.ingestion.loader import DocumentLoader
from src.ingestion.chunker import Chunker
from src.ingestion.embedder import Embedder

loader = DocumentLoader("data/raw/")
documents = loader.load()

chunker = Chunker(strategy="semantic", chunk_size=512)
chunks = chunker.chunk(documents)

embedder = Embedder()
embedder.embed_and_store(chunks, index_path="data/processed/faiss_index")
Run the Agent
from src.agent.agent import AgenticRAGPipeline

pipeline = AgenticRAGPipeline(config_path="configs/config.yaml")

question = "What were the key findings of the 2023 climate report, and how do they compare to projections from the IPCC?"
answer = pipeline.run(question)

print(answer)
CLI
python main.py --query "Your multi-hop question here" --config configs/config.yaml
Pipeline Details
Chunking Strategies
Strategy
Description
Best For
fixed
Split by token count with overlap
General use
sentence
Split at sentence boundaries
Narrative text
semantic
Group sentences by semantic similarity
Technical docs
Hybrid Search Fusion
Dense and sparse scores are combined using Reciprocal Rank Fusion (RRF):
RRF_score(d) = Σ 1 / (k + rank_i(d))
where k=60 is a smoothing constant.
Self-Reflection Loop
Agent generates an initial answer
A critique prompt evaluates factual grounding and completeness
If confidence score < threshold, the agent issues new retrieval queries
This repeats up to max_iterations times
Final answer is returned with a confidence score and source citations

#  Evaluation

Run the evaluation suite on a QA benchmark:
python src/evaluation/evaluate.py \
  --dataset data/eval/hotpotqa_sample.json \
  --output results/eval_results.json
Metrics reported:
Exact Match (EM)
F1 Score
Faithfulness (answer grounded in retrieved context)
Answer Relevance
Retrieval Recall@K
Contributing
Contributions are welcome! Please open an issue to discuss your idea before submitting a PR.
Fork the repository
Create a feature branch (git checkout -b feature/my-feature)
Commit your changes (git commit -m 'Add my feature')
Push to the branch (git push origin feature/my-feature)
Open a Pull Request
Built with ❤️ using LangChain, HuggingFace, FAISS, and PyTorch.

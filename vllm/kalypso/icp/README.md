# ICP retrieval service

## BioDEX (default vector DB, FAISS)

No download or build needed: the BioDEX client sends the rows to index at run time, and the
service embeds them with `intfloat/e5-base-v2` into an in-memory FAISS index.

    python -m vllm.kalypso.icp.vector_service --port 8080

## FEVER (ColBERT index)

### 1. Download

    git clone https://github.com/stanford-futuredata/ColBERT

Download `wikipedia.tsv.gz` from https://drive.google.com/drive/folders/1N2UvdBGyHPgq5FjdA_FDtCegItCdC8pd and unzip it:

    mkdir -p /path/to/colbert_indexes/collections
    gunzip -c wikipedia.tsv.gz > /path/to/colbert_indexes/collections/wikipedia.tsv

### 2. Build the index

    python colbert_build.py \
      --collection   /path/to/colbert_indexes/collections/wikipedia.tsv \
      --colbert-root /path/to/ColBERT \
      --index-root   /path/to/colbert_indexes

### 3. Start the service

    python -m vllm.kalypso.icp.vector_service --port 8082 --backend colbert \
      --colbert-root            /path/to/ColBERT \
      --colbert-experiment-root /path/to/colbert_indexes \
      --colbert-collection      /path/to/colbert_indexes/collections/wikipedia.tsv

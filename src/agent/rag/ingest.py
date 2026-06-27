#!/usr/bin/env python3
"""CLI for ingesting documents into the RAG knowledge base."""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from agent.config import load_config
from agent.rag.document_store import DocumentStore


def main():
    parser = argparse.ArgumentParser(description="Import documents into the RAG knowledge base")
    parser.add_argument("--collection", required=True, help="Collection name (e.g., manual, report)")
    parser.add_argument("--source", required=True, help="Source file or directory path")
    parser.add_argument("--config", default="config.yaml", help="Config file path")
    args = parser.parse_args()

    config = load_config(args.config)
    store = DocumentStore(config.rag.document_store)

    source = os.path.abspath(args.source)

    if os.path.isfile(source):
        n = store.ingest_file(source, args.collection)
        print(f"Ingested {source}: {n} chunks → collection '{args.collection}'")
    elif os.path.isdir(source):
        stats = store.ingest_directory(source, args.collection)
        print(f"Ingested {source}: {stats['files']} files, {stats['chunks']} chunks → collection '{args.collection}'")
    else:
        print(f"Error: {source} does not exist")
        sys.exit(1)


if __name__ == "__main__":
    main()

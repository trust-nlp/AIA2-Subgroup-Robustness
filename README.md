# AIA²: Attribute-Agnostic Imbalance Augmentation for Subgroup Robustness

A framework for improving text classification and named entity recognition (NER) models through **slice-aware data augmentation**. The method identifies underperforming data slices and generates targeted augmentations using LLMs.

## Overview

This project implements an iterative training pipeline that:

1. **Trains** a classifier/NER model and exports predictions
2. **Slices** the training data using semantic embeddings + prediction behavior via Leiden clustering
3. **Identifies gaps** where slice-level label distributions deviate from global distributions
4. **Augments** high-loss samples in gap slices using LLM generation
5. **Repeats** for multiple rounds

## Project Structure

```
├── CLS_Method/          # Text Classification
│   ├── train_cls.py     # Train classifier, export logits/labels
│   ├── slicing.py       # BGE embeddings + Leiden clustering
│   ├── gap_gen.py       # Identify slices needing augmentation
│   ├── augment.py       # LLM-based text augmentation
│   └── run_cls.sh       # End-to-end pipeline script
│
├── NER_Method/          # Named Entity Recognition
│   ├── train_ner.py     # Train NER model, export predictions
│   ├── slicing.py       # Slice NER data
│   ├── gap_gen.py       # Gap detection for NER
│   ├── augment.py       # Entity-preserving augmentation
│   └── run_all.sh       # End-to-end pipeline script
```

## Key Features

- **Slice Discovery**: Combines BGE semantic embeddings with model prediction probabilities, then applies Leiden community detection
- **Gap-Based Selection**: Targets slices where local label distribution differs from global, prioritizing high-loss samples
- **LLM Augmentation**: 
  - **CLS**: Rewrites text while preserving label semantics
  - **NER**: Uses entity placeholders to ensure tag alignment
- **Quality Filtering**: Filters candidates by classifier/NER confidence and semantic diversity

## Requirements

```bash
pip install torch transformers datasets evaluate seqeval
pip install scikit-learn igraph leidenalg
pip install numpy tqdm
```

## Usage

### Classification

```bash
# Configure paths in run_cls.sh, then:
sbatch CLS_Method/run_cls.sh
```

Key parameters:
- `ROUNDS`: Number of train-augment iterations
- `THRESHOLD`: Gap detection threshold
- `AUG_PER_SEED`: Augmentations per selected sample

### NER

```bash
# Configure paths in run_all.sh, then:
sbatch NER_Method/run_all.sh
```

## Data Format

**Classification** (JSON):
```json
{"id": "1", "text": "sample text", "label": "positive"}
```

**NER** (JSONL):
```json
{"doc_id": "1", "tokens": ["John", "lives", "in", "NYC"], "ner_tags": ["B-PER", "O", "O", "B-LOC"]}
```

## Supported Models

- **Classifiers**: DeBERTa, ModernBERT, etc.
- **Embeddings**: BGE-large-en-v1.5
- **LLMs**: Qwen3, Phi-4


# RLVR-Structured-Information-Extraction

## Overview

RLVR-Structured-Information-Extraction is an AI research project focused on training a sub-4B parameter Large Language Model (LLM) for high-accuracy structured information extraction using **Reinforcement Learning with Verifiable Rewards (RLVR)** and **GRPO (Group Relative Policy Optimization)**.

The project aims to match or outperform frontier models such as GPT-4o, Claude Opus, and Gemini Pro on public benchmark datasets by designing a robust composite reward system that prevents reward hacking and improves extraction reliability.

---

## Problem Statement

Traditional structured information extraction systems often struggle with:

- Hallucinated field values
- Format-only valid but content-empty outputs
- Poor handling of partial correctness
- High dependency on large frontier models

This project addresses these challenges by training a smaller language model using a **non-gameable composite reward framework** that ensures both correctness and reliability.

---

## Key Features

- Sub-4B parameter LLM optimization
- RLVR-based structured information extraction
- GRPO training using Hugging Face TRL
- Composite reward framework with:
  - Schema Validation
  - Field-Level F1 Scoring
  - Hallucination Penalty
- Reward hacking detection and mitigation
- Benchmarking against frontier models
- NVIDIA GPU training on Azure Virtual Machines

---

## Tech Stack

### Languages
- Python

### Frameworks & Libraries
- Hugging Face Transformers
- TRL
- PEFT
- LoRA
- PyTorch

### Training Methods
- Reinforcement Learning
- RLHF Concepts
- RLVR
- GRPO
- Fine-tuning LLMs

### Infrastructure
- Azure Virtual Machines
- NVIDIA GPU Training
- Azure AI Services

### Evaluation
- Benchmarking
- Model Evaluation
- Reward Tracing
- Hallucination Detection

---

## Project Architecture

```text
Input Documents
      ↓
Base LLM (Qwen2.5-3B / Similar)
      ↓
GRPO Training Loop (TRL)
      ↓
Composite Reward Verifier
 ├── Schema Validation
 ├── Field-Level F1 Score
 └── Hallucination Penalty
      ↓
Optimized Structured Output
      ↓
Benchmarking vs Frontier models

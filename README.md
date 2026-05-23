<div align="center">

# Ollama Catalog

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Complete Ollama model catalog: cloud API, OCI registry, and local instance. No model downloads required.**

[Getting Started](#getting-started) | [Usage](#usage) | [Architecture](#architecture) | [How It Works](#how-it-works)

</div>

---

## Table of Contents

- [The Problem](#the-problem)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Architecture](#architecture)
- [Getting Started](#getting-started)
  - [Prerequisites](#prerequisites)
  - [Installation](#installation)
  - [Configuration](#configuration)
- [Usage](#usage)
- [How It Works](#how-it-works)
- [Results](#results)
- [Architectural Decisions](#architectural-decisions)
- [Project Structure](#project-structure)
- [Related Projects](#related-projects)
- [License](#license)
- [Author](#author)

## The Problem

### Discovering Ollama Models Without Downloading Them

The Ollama ecosystem spans 200+ model families across three disjoint sources: a curated cloud API at `ollama.com`, a full OCI registry at `registry.ollama.ai`, and whatever is pulled to a local instance. Each source exposes different metadata and requires different access patterns. Models range from 500 MB to 100+ GB, making brute-force discovery prohibitively slow.

### The Solution

Ollama Catalog probes OCI registry manifests and small metadata blobs (100 B to 5 KB) to extract parameter counts, quantization, architecture, and capability signals - no weight layer ever fetched. The three sources are merged into a single structured catalog with a CLI table view and an interactive HTML browser.

## Features

- **Three data sources** - cloud API (32 curated models), OCI registry (200+ families, 370+ tags), and local instance
- **No weight downloads** - registry metadata extracted from manifest and config blobs (~100 B to 5 KB each); weight layers never fetched
- **Capability detection** - tools, vision, and thinking support identified via chat template blob pattern matching
- **Async, concurrent fetching** - `asyncio` + `httpx` with a concurrency limit of 10 parallel registry probes
- **Interactive HTML browser** - filter by source, family, size, and capabilities from a self-contained `catalog.html`
- **Rich CLI tables** - parameter count, quantization, size, capabilities, and cross-source availability per model

## Tech Stack

| Component | Technology |
|-----------|------------|
| Language | Python 3.12+ |
| HTTP client | httpx (async) |
| CLI output | Rich |
| Config | python-dotenv |
| Data sources | Ollama Cloud API, OCI registry (`registry.ollama.ai`), Ollama local REST |

## Architecture

```mermaid
graph TD
    subgraph Sources
        A["Cloud API<br/><code>ollama.com/api</code>"]
        B["OCI Registry<br/><code>registry.ollama.ai</code>"]
        C["Local instance<br/><code>localhost:11434</code>"]
    end

    D["models/library.json<br/>197 families, 378 tags"]

    D --> E["fetch_registry.py<br/>manifest + blob probe"]
    E --> F["results/registry.json<br/>378 raw entries"]

    A --> G["build_catalog.py<br/>merge + capability detect"]
    F --> G
    C --> G

    G --> H["results/catalog.json<br/>392 unified models"]
    G --> I["results/catalog.html<br/>interactive browser"]

    style Sources fill:#0f3460,stroke:#16213e,stroke-width:1px,color:#fff
    style A fill:#0f3460,color:#fff
    style B fill:#0f3460,color:#fff
    style C fill:#0f3460,color:#fff
    style D fill:#16213e,color:#fff
    style E fill:#16213e,color:#fff
    style F fill:#16213e,color:#fff
    style G fill:#533483,color:#fff
    style H fill:#0f3460,color:#fff
    style I fill:#0f3460,color:#fff
```

## Getting Started

### Prerequisites

- Python 3.12+
- Ollama Cloud API key (optional - for cloud source)
- Ollama running locally (optional - for local source)

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/adityonugrohoid/ollama-catalog.git
   cd ollama-catalog
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Configuration

```bash
cp .env.example .env
```

Edit `.env` with your settings:

<details>
<summary>Full configuration reference</summary>

```bash
# Ollama Cloud API (ollama.com): 32 curated models
OLLAMA_CLOUD_HOST=https://ollama.com
OLLAMA_API_KEY=your-ollama-cloud-key-here

# Ollama Local (localhost): whatever is pulled
OLLAMA_LOCAL_HOST=http://localhost:11434
```

</details>

## Usage

```bash
# Generate catalog from all sources (cloud + local + registry)
python scripts/build_catalog.py

# Registry only, no Ollama instance needed at all
python scripts/build_catalog.py --source registry

# Cloud + registry (no local Ollama needed)
python scripts/build_catalog.py --source cloud --source registry

# Fetch raw registry blobs only (low-level probe)
python scripts/fetch_registry.py
python scripts/fetch_registry.py --models gemma3:1b,llama3.2:1b
python scripts/fetch_registry.py --smallest
```

Open `results/catalog.html` in a browser after running to explore the interactive model browser.

## How It Works

### 1. OCI Registry Blob Probing

Model weights are 1 GB to 100+ GB. The registry exposes separate blob layers for manifests, config, template, and params. Only the small layers are fetched:

| Metadata | Blob source | Typical size |
|---|---|---|
| Weight size | Manifest `layers[].size` field | 0 (manifest only) |
| Parameter count (e.g., "3.2B") | Config blob `model_type` | ~100 B |
| Family / architecture | Config blob `model_family` | ~100 B |
| Quantization | Config blob `file_type` | ~100 B |
| Capabilities | Template blob pattern match | 1 KB to 5 KB |
| Runtime params | Params blob | ~100 B |

### 2. Capability Detection

Capabilities are inferred from chat template blobs via pattern matching:

- **Tools**: `{{ .Tools }}`, `{{ if .Tools }}`, `[AVAILABLE_TOOLS]`, `"tool_calls"`
- **Vision**: `{{ .Images }}`, `{{ if .Images }}`, `image_url`
- **Thinking**: `{{ if .ThinkingEnabled }}`, `{{ .ThinkingEnabled }}`, `<think>`, `reasoning_content`
- **Completion**: all models

### 3. Source Merge and Priority

When a model appears in multiple sources, cloud or local metadata takes priority (richer fields from `/api/show`). Registry entries are cross-referenced via an `also_available_on` field. The async fetcher runs up to 10 concurrent registry probes to keep total catalog generation under a few minutes for all 378 tags.

## Results

| Catalog dimension | Count |
|---|---|
| Cloud API models | 32 curated |
| OCI registry families | 197 |
| OCI registry tags | 378 |
| Unified catalog entries | 392 |
| Raw registry blob entries | 378 |

Capability detection runs on all registry models. Models with tool-calling, vision, or thinking capability are flagged and filterable in the HTML browser.

## Architectural Decisions

### 1. Blob probing over full model download

**Decision:** Fetch only manifest, config, template, and params blobs from the OCI registry. Never pull weight layers.

**Reasoning:** Weight layers are 1 GB to 100+ GB each. Probing the small metadata layers (typically under 5 KB per model tag) gives all discoverable metadata without local storage or bandwidth cost. This makes full registry scans practical on any machine.

### 2. `library.json` as the registry index

**Decision:** Maintain a static `models/library.json` file (197 families, 378 tags) as the source of registry model names rather than scraping `ollama.com/library` at runtime.

**Reasoning:** The registry does not expose a top-level listing endpoint. A curated local index allows reproducible catalog runs and enables offline use of the OCI probe path. The `scrape_library.py` script updates the index when new families are added.

### 3. Async `httpx` with bounded concurrency

**Decision:** All HTTP calls use `asyncio` + `httpx.AsyncClient` with a semaphore-capped concurrency of 10.

**Reasoning:** Registry blob probing involves 3 to 5 round trips per model tag across 378 tags. Sequential fetching would take 15 to 30 minutes; unbounded concurrency would risk rate-limiting. A limit of 10 gives sub-5-minute full runs without triggering server-side limits.

## Project Structure

```
ollama-catalog/
├── docs/
│   └── ollama-api-guide.md        # Ollama REST API reference (894 lines)
├── models/
│   └── library.json               # Model families + tags (197 models, 378 tags)
├── results/
│   ├── catalog.json               # Unified catalog (392 models)
│   ├── registry.json              # Raw registry metadata (378 entries)
│   └── catalog.html               # Interactive HTML browser
├── scripts/
│   ├── build_catalog.py           # Main catalog generator (async, 3 sources)
│   └── scrape_library.py          # Scrapes ollama.com/library to update library.json
├── .env.example                   # Configuration template
└── requirements.txt               # httpx, rich, python-dotenv
```

## Related Projects

| Project | Description |
|---------|-------------|
| [ollama-tool-calling-research](https://github.com/adityonugrohoid/ollama-tool-calling-research) | 32-model, 1,792-run benchmark of Ollama tool calling across native and text-based extraction layers |
| [nim-explorer](https://github.com/adityonugrohoid/nim-explorer) | NVIDIA NIM model catalog and capability probe with tool, JSON, and thinking support per model |
| [vllm-explorer](https://github.com/adityonugrohoid/vllm-explorer) | vLLM server API probe and benchmark with 22-endpoint reference plus TTFT and throughput measurements |
| [llm-voxel-arena](https://github.com/adityonugrohoid/llm-voxel-arena) | Interactive arena where open-source LLMs compete by building voxel structures via tool calling in a ReAct loop |
| [voxel-architect](https://github.com/adityonugrohoid/voxel-architect) | Agentic voxel builder with a 5-tool grid API, 128x128x128 sparse world, and layer-aware response parsing |
| [spatial-llm](https://github.com/adityonugrohoid/spatial-llm) | QLoRA fine-tuning of a 1.2B model on 7x7 grid spatial-design tasks, beating 1T+ baselines via memorization training |
| [open-layer](https://github.com/adityonugrohoid/open-layer) | Open spec for LLM inference I/O with NIM, DeepSeek, and Groq adapters plus a conformance test suite |

## License

This project is licensed under the [MIT License](LICENSE).

## Author

**Adityo Nugroho** ([@adityonugrohoid](https://github.com/adityonugrohoid))

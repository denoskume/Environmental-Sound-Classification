# Getting started

## Installation

### Prerequisites

- Python 3.12 (tested runtime)
- Git (optional when downloading the ZIP archive)

### Clone the Repository

```bash
git clone https://github.com/denoskume/Environmental-Sound-Classification.git
cd Environmental-Sound-Classification
```

Alternatively, download and extract the repository ZIP archive.

### Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Linux / macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

Linux installs the CPU builds of PyTorch, torchaudio and torchvision by default, matching the Streamlit deployment and the automated inference checks. The audio encoder dependencies are pinned to the validated environment. For CPU-only inference, install the matching PyTorch CPU wheels before installing the remaining dependencies.

See [requirements.txt](../requirements.txt) for the complete dependency list.

## Usage

### Verify Results and Regenerate Reports

```bash
python scripts/verify_results.py
python scripts/run_pipeline.py --recorded
```

### Full Model Inference

```bash
python scripts/run_pipeline.py
```

### Optional Embedding Cache

```bash
python scripts/run_pipeline.py --cached
```

### Launch the Application

```bash
python -m streamlit run streamlit_app.py
```

The pipeline downloads the dataset if necessary. New runs are written to separate directories under `outputs/runs/`, including per-class precision, recall and F1, error pairs, family and fold accuracy, rank distributions and margin-coverage tables. Each inference run records the checkpoint hash, dependency versions and timing measurements. The Python pipeline generates the evaluation tables and figures directly.

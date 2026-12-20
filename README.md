# Environmental Sound Classification (ESC)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml) [![PyTorch](https://img.shields.io/badge/PyTorch-CLAP-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://environmental-sound-classification-esc.streamlit.app/)

A zero-shot environmental sound classification pipeline using pretrained CLAP audio-text embeddings to evaluate ten prompt strategies on the ESC-50 dataset.

Recorded best-prompt Top-1 accuracy: **91.15%** (class-only baseline: 83.05%). Prompt selection and evaluation use the same 2,000 ESC-50 recordings.

<a href="https://denoskume.github.io/portfolio/#/esc" target="_blank" rel="noopener noreferrer">Read the project report</a>

## Quick start

```bash
git clone https://github.com/denoskume/Environmental-Sound-Classification.git
cd Environmental-Sound-Classification
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

<a href="https://denoskume.github.io/portfolio/#/esc/methodology/implementation" target="_blank" rel="noopener noreferrer">Reproduction steps</a>

## Project documentation

<a href="https://denoskume.github.io/portfolio/#/esc/overview" target="_blank" rel="noopener noreferrer">Overview</a> · <a href="https://denoskume.github.io/portfolio/#/esc/data" target="_blank" rel="noopener noreferrer">Data</a> · <a href="https://denoskume.github.io/portfolio/#/esc/methodology" target="_blank" rel="noopener noreferrer">Methodology</a> · <a href="https://denoskume.github.io/portfolio/#/esc/results" target="_blank" rel="noopener noreferrer">Results</a> · <a href="https://denoskume.github.io/portfolio/#/esc/discussion" target="_blank" rel="noopener noreferrer">Discussion</a>

<a href="https://environmental-sound-classification-esc.streamlit.app/" target="_blank" rel="noopener noreferrer">Live application</a> · <a href="https://denoskume.github.io/portfolio/#/esc/discussion/references" target="_blank" rel="noopener noreferrer">References and credits</a>

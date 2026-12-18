# Environmental Sound Classification (ESC)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![Regression tests](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/denoskume/Environmental-Sound-Classification/actions/workflows/tests.yml) [![PyTorch](https://img.shields.io/badge/PyTorch-CLAP-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/) [![Streamlit](https://img.shields.io/badge/Streamlit-Application-FF4B4B?logo=streamlit&logoColor=white)](https://environmental-sound-classification-esc.streamlit.app/)

A zero-shot environmental sound classification pipeline using pretrained CLAP audio-text embeddings to evaluate ten prompt strategies on the ESC-50 dataset.

Recorded best-prompt Top-1 accuracy: **91.15%** (class-only baseline: 83.05%). Prompt selection and evaluation use the same 2,000 ESC-50 recordings.

## Quick start

```bash
git clone https://github.com/denoskume/Environmental-Sound-Classification.git
cd Environmental-Sound-Classification
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

See the [getting started guide](https://denoskume.github.io/Environmental-Sound-Classification/getting-started.html) for environment setup and experiment commands.

## Links

- [Documentation](https://denoskume.github.io/Environmental-Sound-Classification/)
- [Dataset](https://denoskume.github.io/Environmental-Sound-Classification/dataset.html)
- [Methodology](https://denoskume.github.io/Environmental-Sound-Classification/approach.html)
- [Results and limitations](https://denoskume.github.io/Environmental-Sound-Classification/results.html)
- [Developer guide](https://denoskume.github.io/Environmental-Sound-Classification/developer-guide.html)
- [Demo](https://denoskume.github.io/Environmental-Sound-Classification/demo.html) · [Live application](https://environmental-sound-classification-esc.streamlit.app/)
- [References and credits](https://denoskume.github.io/Environmental-Sound-Classification/references.html)

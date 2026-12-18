# Application demo

The Streamlit application presents figures, tables and audio-level results through seven views:

| View | What to explore |
|---|---|
| [Overview](https://environmental-sound-classification-esc.streamlit.app/?view=overview) | Key metrics, prompt performance and Top-k accuracy |
| [Dataset](https://environmental-sound-classification-esc.streamlit.app/?view=dataset) | Sound-family distribution, PCA of 2,000 CLAP audio embeddings, audio player, waveform and spectrogram |
| [Live Classification](https://environmental-sound-classification-esc.streamlit.app/?view=live%20classification) | Inference workspace for new WAV uploads or microphone clips; custom candidate classes, predefined/custom prompts and sensitivity analysis |
| [Classification](https://environmental-sound-classification-esc.streamlit.app/?view=classification) | Top-10 predictions, per-recording prompt similarity gains, audio signal analysis and correct/incorrect filters |
| [Prompts](https://environmental-sound-classification-esc.streamlit.app/?view=prompts) | Prompt accuracy and gain over the baseline |
| [Analytics](https://environmental-sound-classification-esc.streamlit.app/?view=analytics) | Precision–recall, F1, error pairs, rank distribution, coverage, confusion matrix and AudioSet correlations |
| [Benchmark](https://environmental-sound-classification-esc.streamlit.app/?view=benchmark) | Execution timings, time breakdown and prediction agreement |

Live Classification supports new WAV uploads and microphone recordings, predefined or custom candidate classes, and prompt sensitivity analysis. The recorded views present the ESC-50 evaluation; the full benchmark is available through the command-line pipeline.

**[Open the live Streamlit application](https://environmental-sound-classification-esc.streamlit.app/)**

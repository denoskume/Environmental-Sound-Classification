# Architecture

The package `esc` separates acquisition, model loading, prompt construction, embedding inference, evaluation and reporting. The pipeline has two modes: full CLAP inference and report generation from recorded predictions. Each invocation writes to a new run directory; tracked tables and figures remain intact. The notebook documents the experimental workflow. The dashboard reads the evaluation tables and provides interactive signal and performance analysis.

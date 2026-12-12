# Architecture

The package `esc` separates acquisition, model loading, prompt construction, embedding inference, evaluation and reporting. The pipeline has two modes: full CLAP inference and report generation from recorded predictions. Each invocation writes to a new run directory; tracked tables and figures remain intact. The dashboard reads the evaluation tables and provides interactive signal and performance analysis.

## Source conventions

Scientific modules describe the problem (Need), the chosen method (Approach), and the main processing stages (Workflow). Public numerical functions use type annotations and NumPy-style Parameters, Returns, Raises and Notes where useful. Small helpers and presentation functions use concise docstrings. Inline comments explain non-obvious mathematical decisions, data conventions and numerical safeguards rather than repeating the code. Processing, evaluation, reporting and presentation remain separate.

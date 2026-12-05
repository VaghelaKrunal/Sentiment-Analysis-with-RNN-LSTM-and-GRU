# Sentiment Analysis on IMDB Movie Reviews: ANN, RNN, LSTM and GRU

Practical Report 5 (PR 5) for Deep Learning. The project classifies 50,000 IMDB movie reviews as positive or negative. It compares an order-blind ANN baseline with three recurrent cells (SimpleRNN, LSTM and GRU), and it explains *why* recurrent networks behave as they do: weight sharing, backpropagation through time (BPTT), vanishing and exploding gradients, and gating.

Everything is in one notebook, `DL_PR5.ipynb`, as required by the project definition.

## Repository contents

| File | Purpose |
|---|---|
| `DL_PR5.ipynb` | Full solution: Tasks 1–7, Markdown explanations, code, plots |
| `DL_PR5.html` | HTML export of the executed notebook (created by you, see *Run*) |
| `plots/` | Figures written by the notebook (see *Figures*) |
| `requirements.txt` | Python libraries |
| `VIDEO_SCRIPT.md` | Outline for the 5–10 minute face-and-screen video |
| `.gitignore` | Keeps the Kaggle CSV out of the repository |

## Results (reference run)

Test set: 9,917 reviews. Seed 42, one run per model.

| Model | Parameters | Time per epoch (s)* | Accuracy | F1 | ROC-AUC |
|---|---|---|---|---|---|
| ANN baseline | 1,522,305 | see notebook | 0.8674 | 0.8690 | 0.9418 |
| SimpleRNN | 326,273 | 31.99 | 0.7922 | 0.7814 | 0.8643 |
| LSTM | 344,897 | 16.63 | 0.8779 | 0.8780 | 0.9458 |
| Stacked LSTM | 357,281 | 22.55 | 0.8839 | 0.8830 | 0.9506 |
| **GRU** | 338,881 | 17.60 | **0.8893** | **0.8922** | **0.9511** |

\*Timing depends on hardware and warm-up; treat it as indicative only.

**Recommendation: GRU** for a production sentiment service. It is the most accurate model, has fewer parameters than the LSTM and stacked LSTM, and degrades least on long reviews among the recurrent models (accuracy drops 1.6 points from short to long reviews, against 4.6 for the SimpleRNN).

## Key findings

- **Gating matters.** The SimpleRNN is about 9 accuracy points behind the GRU and 9 behind the LSTM on the same data and schedule.
- **Order-blind ANN is a strong baseline.** The recurrent models gain about two accuracy points over it.
- **The SimpleRNN is unstable.** Its validation accuracy swings between 61% and 79% across epochs, and its validation loss is best at epoch 3 (see Task 3.4).
- **Errors come from context.** The GRU misreads negation ("This film is not good." is predicted positive) and some mixed reviews with a late turn ("however", "unfortunately").
- **Gated cells do not preserve gradients at initialisation.** With default initial weights, the LSTM forget gate starts near 0.73 and the GRU update gate near 0.5, so their gradients decay faster per step than the SimpleRNN's. The gating advantage appears only after training, which is why the notebook measures gradient flow both at initialisation and after training (Tasks 4.3, 5.6 and 6.5).

## Setup and run

1. **Get the data.** Download `IMDB Dataset.csv` from Kaggle (`lakshmi25npathi/imdb-dataset-of-50k-movie-reviews`) and place it in the project folder. The CSV is not included in this repository.
2. **Install libraries.**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the notebook.** Open `DL_PR5.ipynb` in Jupyter or Google Colab and choose **Kernel → Restart & Run All**. The notebook takes a while on CPU; a GPU is recommended. All figures are saved to `plots/`.
4. **Export HTML.** Use **File → Download as → HTML** and save the file as `DL_PR5.html`.

## Task map

| Task | Notebook section | Topic |
|---|---|---|
| 1 | 1.1–1.7 | Loading, duplicate removal before the split, cleaning, length analysis, tokenisation, padding, sequence vs bag-of-words |
| 2 | 2.1–2.6 | ANN baseline, RNN intuition, NumPy forward pass verified against Keras, parameter formula, RNN vs ANN table |
| 3 | 3.1–3.6 | Four RNN types, SimpleRNN sentiment model, training, evaluation, embedding layer |
| 4 | 4.1–4.6 | BPTT, vanishing and exploding gradients, gradient flow, sequence length, clipping, problems table |
| 5 | 5.1–5.7 | LSTM theory and gradients, parameter count, manual LSTM step, LSTM model, gradient comparison, stacked LSTM |
| 6 | 6.1–6.6 | GRU theory and comparison, parameter count, GRU model, gradient flow of all three cells, hidden-unit sensitivity |
| 7 | 7.1–7.7 | Results table, ROC curves, length robustness, error analysis, `predict_sentiment()`, recommendation, quality checks |

## Figures in `plots/`

`length_distribution.png`, `length_by_sentiment_boxplot.png`, `rnn_forward_heatmap.png`, `gradient_norm_simplernn.png`, `gradient_norms_rnn_vs_lstm.png`, `gradient_norms_all_cells.png`, `gradient_norms_after_training.png`, `training_curves_simplernn.png`, `training_curves_lstm.png`, `training_curves_gru.png`, `training_curves_rnn_lstm_gru.png`, `confusion_matrix_simplernn.png`, `confusion_matrix_lstm.png`, `confusion_matrix_gru.png`, `exploding_gradient_clipping.png`, `accuracy_vs_sequence_length.png`, `hidden_units_accuracy.png`, `hidden_units_parameters.png`, `roc_curves.png`, `accuracy_by_length.png`, `results_table.png`, and `final_results.csv`.

## Notes and limitations

- **Numbers in the text come from the reference run.** Your run uses the same seed but may differ slightly, because of GPU non-determinism and library versions. The Markdown describes the reference numbers; update them if your run differs.
- **Gradient measurement.** Watching the layer output and slicing its last step gives exactly zero gradient for every earlier step. The notebook therefore unrolls the recurrence by hand and computes in float64 (see the note in Task 4.3).
- **Single seed.** Differences below about half an accuracy point are not conclusive.
- **No pretrained embeddings.** Pretrained embeddings or transformers are out of scope for this practical.
- **One-directional reading.** SimpleRNN, LSTM and GRU read left to right only.

## Video

Video link: *(paste the Google Drive or YouTube link here)*

File name: `DL_PR5_YourName_GRID.mp4`. See `VIDEO_SCRIPT.md` for the outline.

## Suggested commit history

Make at least three meaningful commits, for example:

1. `Add text loading, cleaning, tokenisation and padding pipeline`
2. `Add manual RNN forward pass, BPTT gradient-norm analysis and LSTM/GRU models`
3. `Add comparison table, ROC analysis, inference function and recommendation`

## Tools

Python 3.13, TensorFlow / Keras, scikit-learn, pandas, NumPy, Matplotlib, Seaborn, Jupyter.

## Dataset and citation

IMDB Dataset of 50K Movie Reviews (Kaggle). Originally assembled by Maas et al. (2011).

> Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., & Potts, C. (2011). Learning Word Vectors for Sentiment Analysis. *Proceedings of ACL-HLT 2011*.

The dataset is freely available for research and educational use.

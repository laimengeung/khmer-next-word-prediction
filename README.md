# Khmer Next-Word Prediction

Word-level next-word prediction for Khmer. An LSTM language model is trained on Khmer Wikipedia, which is segmented into words with `khmer-nltk`. It is then compared with a fine-tuned `xlm-roberta-base` and with bigram and trigram baselines.

## Repository layout

| Path | What it is |
|---|---|
| `notebooks/train_lstm.ipynb` | Data cleaning, word segmentation, train/val/test split, LSTM training, evaluation and the n-gram baselines. **Run this first.** |
| `notebooks/finetune_xlmr.ipynb` | Fine-tunes XLM-R over the LSTM's vocabulary and compares the two models on the same examples. |
| `docs/` | Web demo that runs entirely in the browser (LSTM or trigram), served with GitHub Pages. |

## Running the notebooks

The notebooks are written for **Google Colab with a GPU** (Runtime → Change runtime type → GPU).

1. Open `notebooks/train_lstm.ipynb` in Colab and run all cells.
   - It mounts Google Drive and saves everything to `MyDrive/khmer-autocomplete/`, so a dropped session can resume.
   - It installs its own packages and downloads Khmer Wikipedia (`wikimedia/wikipedia`, `20231101.km`) from Hugging Face.
   - It also downloads the khPOS corpus from GitHub to score the segmentation.
   - Every setting is in the `Config` dataclass in section 0. For example, `max_articles` sets how many articles to use (default: all), and `extra_docs` adds FineWeb-2 Khmer text to the training split.
   - Output: `MyDrive/khmer-autocomplete/lstm/checkpoints_<tag>/main/best.pt`, `lstm/test_results_<tag>.json`, and a segmentation cache, `data/segmented_<tag>.jsonl`.
2. Open `notebooks/finetune_xlmr.ipynb` in Colab, with the same Google account, and run all cells.
   - It loads the LSTM checkpoint and segmentation cache from step 1, then rebuilds the same split and vocabulary.
   - Set `lstm_run_tag` in `XLMRConfig` to match the LSTM run. The default is `nall`, which means all articles and no extra text.
   - Output: `MyDrive/khmer-autocomplete/xlmr/<model>_<tag>/`, which holds the checkpoint, the metrics and `eval_positions.json`.

Running locally also works if you have a GPU. In that case the files are saved to `artifacts/` instead of Drive.

## Web demo

The demo is at `https://laimengeung.github.io/khmer-next-word-prediction/` (GitHub Pages, served from `docs/` on `main`).

It downloads the exported LSTM (`lstm.onnx`), the vocabulary and the trigram table from the Hugging Face model repo [`laimengeung/khmer-lstm-nextword`](https://huggingface.co/laimengeung/khmer-lstm-nextword). It then runs the models in the browser with `onnxruntime-web`, and keeps working offline after the first visit.

To run it locally, serve the folder with any static server and open http://localhost:8000:

```bash
python -m http.server 8000 -d docs
```

## Evaluation notes

- **Accuracy metrics:** top-1, top-3 and top-5 accuracy on the held-out test articles. The split is made by article, so no article appears in more than one split.
- **Headline numbers:** they leave out targets that are `<unk>` or `<eos>`.
- **Comparing perplexities:** only compare perplexities between runs that share the same vocabulary.

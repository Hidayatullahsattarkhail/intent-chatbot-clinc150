# ML-Based Intent Text Chatbot for a Smart-Device Assistant

Complex Computing Problem (CCP) for **COMP-240 Machine Learning**, Fall 2026, Pak-Austria Fachhochschule (PAF-IAST).

**Naqeeb ur Rehman - B24F0270CE044 - BS Computer Engineering (BCE24F)**

An offline text chatbot for a smart-home / car assistant. A machine-learning model decides which of **150 intents**
a typed request belongs to, or refuses it as **out-of-scope**. Seven classical models (TF-IDF features) are compared
with my own 1D Text-CNN on the [CLINC150](https://archive.ics.uci.edu/dataset/570/clinc150) dataset under the limits
of an embedded board: **10 ms per query** and a **10 MB** model.

No API key and no online AI service is used anywhere: every model is trained in the notebook.

## Files

| File | What it is |
|---|---|
| `NaqeebUrRehman_B24F0270CE044_CCP.ipynb` | The notebook: data analysis, all models, evaluation, decision matrix and the chatbot |
| `NaqeebUrRehman_B24F0270CE044_CCP.pdf` | The report (max 12 pages) |
| `requirements.txt` | Python packages |
| `web/` | The same trained Text-CNN as a web page: the model runs in the browser, no server |

## Results (test set, scenario S1)

| Model | In-scope accuracy % | Out-of-scope recall % | Macro-F1 % | Latency ms | Size MB |
|---|---|---|---|---|---|
| **Text-CNN (deployed)**, mean ± std of 5 seeds | 88.7 ± 0.8 | 75.6 ± 3.4 | 89.1 ± 0.2 | 0.88 | 1.78 |
| Logistic Regression | 90.2 | 81.3 | 90.7 | 0.96 | 32.50 |
| Logistic Regression (compact) | 88.9 | 84.5 | 90.5 | 2.09 | 8.27 |
| Linear SVM | 88.6 | 83.3 | 90.1 | 0.88 | 8.10 |
| Naive Bayes | 83.0 | 73.5 | 85.6 | 11.15 | 5.13 |
| MLP | 84.0 | 86.0 | 87.4 | 0.42 | 35.64 |
| Random Forest | 85.4 | 75.4 | 85.9 | 4.52 | 17.56 |
| k-NN | 74.5 | 81.9 | 80.5 | 40.15 | 13.98 |
| Decision Tree | 72.6 | 40.4 | 72.2 | 0.94 | 0.45 |

The Text-CNN works on character trigrams, so it stays usable with typing errors
(84.1 % in-scope accuracy when 10 % of the words contain a typo).
Logistic Regression is more accurate but too large for the 10 MB limit. The full comparison, the statistical test and the
decision matrix are in the report.

## How to run (Google Colab)

1. Open [colab.research.google.com](https://colab.research.google.com), choose **File > Upload notebook** and upload `NaqeebUrRehman_B24F0270CE044_CCP.ipynb`.
2. Keep the default CPU runtime. The 10 ms latency limit is defined on a CPU, and the reported numbers come from a CPU run.
3. Choose **Runtime > Run all**. The dataset is downloaded automatically from the UCI repository.
4. Wait for the run to finish (about 41 minutes on a 2-core CPU).
5. Scroll to **Section 6 - Live chatbot** and click the public link that Gradio prints.

To check that everything works without waiting, set `QUICK_TEST = True` in the first code cell. This runs a much
smaller version in a few minutes; its numbers are not the real results.

## Web version (optional)

The folder `web/` holds a static page (`index.html`, `chatbot.js`) and the exported model (`model.bin`, `model.json`).
The page repeats the notebook's steps in JavaScript: trigram tokens, embedding, three convolutions, max pooling,
softmax, then the same two thresholds and replies. It was checked against the Keras model on 408 messages
(same top intent every time, probabilities equal to six decimals). Nothing is sent to a server.

* **Run it locally:** `cd web` then `python -m http.server 8000` and open `http://localhost:8000`.
* **Put it online with Vercel:** import this repository at vercel.com, set **Root Directory** to `web`,
  leave the framework preset on **Other**, and deploy.

## How it works

* **Scenarios:** S1 standard, S2 half the training data, S3 typing noise in 10 % and 20 % of the words (fixed seed).
* **Out-of-scope handling:** a confidence threshold tuned on validation data, compared with an extra "oos" class.
* **Protocol:** official train / validation / test splits; all tuning on validation; the test set is used once.
* **Chatbot:** loads the saved model, then answers with an intent reply, a clarifying question (medium confidence)
  or "Sorry, I can't help with that" (low confidence).

Software used for the reported results: Python 3.13.18, TensorFlow 2.22.1,
scikit-learn 1.9.1.

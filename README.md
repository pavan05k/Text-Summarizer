# Text Summarizer (FastAPI + T5)

A web-based text summarization project built with **FastAPI**, **Hugging Face Transformers**, and **PyTorch**.

The app serves a simple HTML UI where you can paste text and get an AI-generated summary.

## What This Project Does

- Loads a local T5 summarization model from `saved_summary_model/`
- Exposes a REST API endpoint to summarize input text
- Serves a browser UI from `index.html`
- Uses beam search decoding for better summary quality
- Falls back to a simple extractive summary if model output is empty

## Project Structure

```text
TextSummarizer/
├── app.py
├── index.html
├── requirements.txt
├── .gitignore
└── saved_summary_model/
    ├── config.json
    ├── generation_config.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    └── model.safetensors   # required at runtime
```

## Dependencies

This project uses:

- `fastapi`
- `uvicorn`
- `transformers`
- `torch`
- `sentencepiece`

Install them with:

```bash
pip install -r requirements.txt
```

## Setup

1. Clone the repository.
2. Create and activate a virtual environment.
3. Install dependencies.
4. Ensure `saved_summary_model/model.safetensors` exists.

### Windows (PowerShell)

```powershell
git clone <your-repo-url>
cd TextSummarizer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## How To Run

Run the FastAPI server with Uvicorn:

```bash
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Then open:

- App UI: `http://127.0.0.1:8000`
- API docs (Swagger): `http://127.0.0.1:8000/docs`

## API

### `POST /summarize/`

Request body:

```json
{
  "dialogue": "Your long text here"
}
```

Response:

```json
{
  "summary": "Generated summary text"
}
```

## Important Note About Model Weights

`model.safetensors` is large and usually excluded from GitHub in `.gitignore`.

If someone else clones your repo, they must place the correct `model.safetensors` file into:

- `saved_summary_model/model.safetensors`

Otherwise the app will fail to start when loading the model.

## Tech Stack

- Python 3.10+
- FastAPI
- Uvicorn
- Hugging Face Transformers
- PyTorch
- HTML/CSS/JavaScript (frontend)

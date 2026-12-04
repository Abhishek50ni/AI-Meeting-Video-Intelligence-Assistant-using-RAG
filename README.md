# AI Meeting & Video Intelligence Assistant (RAG)

Turn any meeting or video into a transcript, a structured summary, action items, key decisions and open questions, then **chat with it** using Retrieval-Augmented Generation (RAG).

## Features
- Input: YouTube URL or a local audio/video file
- Speech-to-text: **Whisper** (English, runs locally) and **Sarvam AI** (Hinglish, translated to English)
- LLM tasks with **Mistral** via LangChain: title, map-reduce summary, action items (task / owner / deadline), key decisions, open questions
- **RAG chat** over the transcript using sentence embeddings and a **FAISS** vector index
- Streamlit web app with live pipeline status and chat history

## How it works
```
YouTube URL / file
   -> yt-dlp + FFmpeg / pydub -> 16 kHz mono WAV -> 10-minute chunks
   -> Whisper (english) or Sarvam AI (hinglish) -> transcript
        |-> Mistral: title, summary (map-reduce), action items, decisions, open questions
        |-> split (500 chars, 50 overlap) -> all-MiniLM-L6-v2 embeddings -> FAISS index
                -> retriever (top-4 similarity) -> prompt + Mistral -> answer
```

## Why FAISS
FAISS (Facebook AI Similarity Search) is a library for fast nearest-neighbour search over dense vectors.
- Very fast, in-memory search, ideal for one transcript at a time and CPU-only machines
- Simple: one dependency (`faiss-cpu`), no database server
- A **new index is built for every video**, so answers never mix with a previous meeting
- The latest index is saved to `faiss_index/` and can be reloaded with `load_vector_store()`
- Trade-off: FAISS stores vectors only (metadata is kept by the LangChain wrapper) and has no built-in metadata filtering; for large multi-document collections a full vector database would be a better fit

## Project structure
```
.
├── app.py                  # Streamlit UI
├── main.py                 # CLI version of the pipeline
├── core/
│   ├── transcriber.py      # Whisper / Sarvam speech-to-text
│   ├── summarizer.py       # title + map-reduce summary
│   ├── extractor.py        # action items, decisions, open questions
│   ├── vector_store.py     # chunking, embeddings, FAISS build/save/load
│   └── rag_engine.py       # LCEL RAG chain + question answering
├── utils/audio_processor.py  # download, convert, chunk audio
├── Requirements.txt
└── .env                    # API keys (not committed)
```

## Setup
1. Install FFmpeg and make sure it is on your PATH.
2. Install dependencies:
   ```bash
   pip install -r Requirements.txt
   ```
3. Create a `.env` file:
   ```
   MISTRAL_API_KEY=your_key
   SARVAM_API_KEY=your_key      # only needed for Hinglish
   WHISPER_MODEL=small          # optional
   ```
4. Run:
   ```bash
   streamlit run app.py         # web app
   python main.py               # command line
   ```
The first run downloads the Whisper and `all-MiniLM-L6-v2` models.

## Key settings
| Setting | Value |
|---|---|
| Whisper model | `small` (configurable) |
| Audio chunk | 10 minutes, 16 kHz mono |
| Summary chunks | 3000 chars, 200 overlap (map-reduce) |
| RAG chunks | 500 chars, 50 overlap |
| Embeddings | `all-MiniLM-L6-v2` (384-dim, CPU) |
| Retrieval | FAISS similarity search, k = 4 |
| LLM | `mistral-small-latest` (temperature 0.2 extraction, 0.3 summary / chat) |

## Limitations and future work
- No speaker diarization or timestamps in answers
- Chat has no memory of previous questions (each question is independent)
- Hybrid search (BM25 + embeddings) and re-ranking could improve retrieval
- Formal RAG evaluation (hit rate, faithfulness) on a labelled question set
- `load_vector_store()` uses pickle deserialization, so only load indexes this app created

## Tech stack
Python, LangChain, Mistral AI, FAISS, Sentence Transformers, Whisper, PyTorch, Streamlit, FFmpeg, pydub, NumPy

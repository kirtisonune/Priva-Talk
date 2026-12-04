# 🔒 Priva-Talk — Privacy-First Offline Meeting Intelligence

**B.Tech Honors Project | Working Prototype**

Priva-Talk is a local meeting intelligence application that transcribes audio recordings, identifies speakers, stores meeting transcripts in a vector database, and allows users to ask questions about meeting content using a locally hosted Large Language Model (LLM).

The application is designed to keep meeting processing and querying on the user's machine, reducing dependence on cloud-based AI inference services.

## 🧠 System Architecture

Priva-Talk follows a multi-stage audio processing and Retrieval-Augmented Generation (RAG) pipeline.

1. **Transcription — Faster-Whisper**
   - Converts meeting audio into text segments.
   - Uses the Whisper Base model with CPU-based inference and INT8 computation.

2. **Speaker Diarization — Pyannote.audio**
   - Identifies different speakers in the recording.
   - Uses speaker diarization results to associate transcript segments with speaker labels based on temporal overlap.

3. **Transcript Storage — ChromaDB**
   - Stores timestamped transcript segments and speaker labels.
   - Uses persistent vector storage to support semantic retrieval.

4. **Local AI Inference — Ollama and Llama 3.2**
   - Retrieves relevant transcript segments based on user queries.
   - Uses the retrieved meeting context to generate responses through a locally hosted LLM.

5. **User Interface — Streamlit**
   - Provides audio upload, processing controls, transcript review, and an interactive question-answering interface.

## 🛠️ Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python |
| Speech Recognition | Faster-Whisper |
| Speaker Diarization | Pyannote.audio |
| Vector Database | ChromaDB |
| LLM Runtime | Ollama |
| Language Model | Llama 3.2 |
| User Interface | Streamlit |
| Audio Processing | SciPy, NumPy, PyTorch |
| Retrieval Approach | Retrieval-Augmented Generation (RAG) |

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.10 or higher
- Ollama installed locally
- Llama 3.2 model downloaded through Ollama
- Hugging Face account and access to the required Pyannote model
- A Hugging Face read token with permission to access the model

### 1. Clone the repository

```bash
git clone https://github.com/kirtisonune/Priva-Talk.git
cd Priva-Talk
```

### 2. Create a virtual environment

**Windows:**
```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Hugging Face authentication

Create a file named `secrets.toml` inside the `.streamlit` directory.

```toml
HF_TOKEN = "your_hugging_face_token"
```

Keep this file private. It is excluded from Git through `.gitignore`.

You must also accept the applicable model terms on Hugging Face and ensure your token has access to the diarization model.

### 5. Download the local LLM

```bash
ollama pull llama3.2
```

Ensure Ollama is running on your machine before launching the application.

### 6. Run Priva-Talk

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## 🔐 Privacy Considerations

- Speech transcription and LLM inference are performed locally.
- Meeting transcripts are stored in a local ChromaDB persistent database.
- Audio processing uses a temporary local file.
- Hugging Face authentication is required for access to the diarization model, including initial model retrieval when needed.
- The application does not currently implement encryption of stored audio or transcript data. Users should protect their local files and credentials appropriately.

## ⚠️ Current Limitations

- Audio input currently supports uncompressed WAV files.
- Processing is CPU-intensive and performance depends on local hardware.
- Speaker diarization requires Hugging Face model access.
- The application uses a local LLM and retrieves a limited number of transcript segments for answering questions.
- The current prototype is designed for local use rather than multi-user deployment.

## 👩‍💻 Project

**Priva-Talk**  
A privacy-oriented meeting intelligence prototype exploring local speech processing, speaker diarization, vector search, and Retrieval-Augmented Generation.

**Author:** Kirti Sonawane  
**GitHub:** https://github.com/kirtisonune

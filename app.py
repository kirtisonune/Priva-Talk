import streamlit as st
from faster_whisper import WhisperModel
import chromadb
import ollama
import tempfile
import os
import torch
from pyannote.audio import Pipeline
from scipy.io import wavfile
import numpy as np

# --- 1. CONFIGURATION (NO CUSTOM CSS) ---
st.set_page_config(page_title="Priva-Talk", page_icon="🔒", layout="wide")

st.title("Priva-Talk")
st.markdown("Analyze your offline meetings with zero cloud dependency.")
st.divider()

# --- 2. SIDEBAR (INFO & CONTROLS) ---
with st.sidebar:
    st.header("Controls")
    if st.button("Clear Chat Memory", use_container_width=True):
        st.session_state.messages = []
        st.rerun()
    
    st.divider()
    st.subheader("About Priva-Talk")
    st.info("**Architecture:** Faster-Whisper (ASR) + Pyannote 4.0 (Diarization) + Llama 3.2 (LLM).")
    st.info("**Flow:** Upload a uncompressed WAV file. The system processes it locally and indexes it into ChromaDB for secure querying.")
    st.warning("**Note:** Processing is CPU-bound. Slower processing times are expected on local hardware.")

# --- 3. LOAD MODELS ---
@st.cache_resource(show_spinner=False)
def load_whisper():
    return WhisperModel("base", device="cpu", compute_type="int8")

@st.cache_resource(show_spinner=False)
def init_db():
    client = chromadb.PersistentClient(path="./privatalk_db")
    return client.get_or_create_collection(name="meeting_memory")

whisper_model = load_whisper()
db_collection = init_db()

# --- 4. MAIN LAYOUT (TWO COLUMNS) ---
col1, col2 = st.columns(2, gap="large")

# LEFT COLUMN: INGESTION
with col1:
    st.subheader(" Meeting Ingestion")
    uploaded_file = st.file_uploader("Upload Audio (.wav)", type=["wav"])
    
    if uploaded_file and st.button("Process & Index Audio", type="primary", use_container_width=True):
        with st.status("Running Local AI Engines...", expanded=True) as status:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            st.write("Transcribing audio (Whisper)...")
            segments_generator, _ = whisper_model.transcribe(tmp_path, beam_size=5)
            segments = list(segments_generator) 
            
            st.write("Diarizing speakers (Pyannote)...")
            # --- !!! PASTE YOUR TOKEN HERE !!! ---
            pipeline = Pipeline.from_pretrained(
           "pyannote/speaker-diarization-3.1",
            token=st.secrets["HF_TOKEN"]
            )
            pipeline.to(torch.device("cpu"))
            
            st.write("Processing pure math (SciPy)...")
            sample_rate, data = wavfile.read(tmp_path)
            if data.ndim == 1: data = data.reshape(-1, 1)
            if data.dtype == np.int16: data = data.astype(np.float32) / 32768.0
                
            waveform = torch.tensor(data, dtype=torch.float32).T
            diarization = pipeline({"waveform": waveform, "sample_rate": sample_rate})
            
            st.write("Aligning transcripts...")
            transcript_list = []
            for i, seg in enumerate(segments):
                max_overlap = 0
                assigned_speaker = "Unknown"
                for turn, _, speaker in diarization.speaker_diarization.itertracks(yield_label=True):
                    overlap = max(0, min(seg.end, turn.end) - max(seg.start, turn.start))
                    if overlap > max_overlap:
                        max_overlap = overlap
                        assigned_speaker = speaker
                
                line = f"[{int(seg.start//60):02d}:{int(seg.start%60):02d}] {assigned_speaker}: {seg.text.strip()}"
                transcript_list.append(line)

            db_collection.upsert(documents=transcript_list, ids=[f"seg_{i}" for i in range(len(transcript_list))])
            os.remove(tmp_path)
            status.update(label="Audio processed and indexed locally!", state="complete", expanded=False)
        
        with st.expander("Review Raw Transcript"):
            st.text("\n".join(transcript_list))

# RIGHT COLUMN: CHAT
with col2:
    st.subheader("Intelligence Chat")
    
    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "assistant", "content": "Memory loaded. Ask me about the meeting."}]

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat Input
    if user_query := st.chat_input("Ask Priva-Talk..."):
        st.session_state.messages.append({"role": "user", "content": user_query})
        with st.chat_message("user"): 
            st.markdown(user_query)
        
        with st.chat_message("assistant"):
            with st.spinner("Searching local memory..."):
                results = db_collection.query(query_texts=[user_query], n_results=3)
                if not results['documents'][0]:
                    msg = "Memory bank is currently empty. Please process a meeting first."
                else:
                    context = " ".join(results['documents'][0])
                    prompt = f"System: You are a helpful assistant. Use ONLY this context: {context}. Question: {user_query}"
                    
                    try:
                        response = ollama.chat(model='llama3.2', messages=[{'role': 'user', 'content': prompt}])
                        msg = response['message']['content']
                    except Exception:
                        msg = "Error: Please ensure Ollama is running in your terminal."
                        
            st.markdown(msg)
            st.session_state.messages.append({"role": "assistant", "content": msg})
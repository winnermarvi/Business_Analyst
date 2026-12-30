from dotenv import load_dotenv
import os

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
HF_TOKEN = os.getenv("HF_TOKEN")
BACKEND_URL = os.getenv("BACKEND_URL")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
EMBED_API_KEY = os.getenv("EMBED_API_KEY")
EMBED_URL = os.getenv("EMBED_URL")
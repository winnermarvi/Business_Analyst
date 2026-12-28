from groq import Groq
from src.config import GROQ_API_KEY, GEMINI_API_KEY


def generate_narrative(prompt):

    try:

        client = Groq(api_key=GROQ_API_KEY)
        response = client.chat.completions.create(
            model="qwen/qwen3.8-27b",
            messages=[
            {
                "role": "user",
                "content": prompt
            }
            ],
            temperature=0.2,
            max_completion_tokens=2048,
            top_p=0.95,
            reasoning_effort="default",
            stream=False,
            stop=None
        )

        return {
            "narrative": response.choices[0].message.content,
            "model": "qwen/qwen3.8-27b"
        }

    except Exception as e:

        return {
            "narrative": f"LLM generation failed: {str(e)}",
            "model": "qwen/qwen3.8-27b"
        }
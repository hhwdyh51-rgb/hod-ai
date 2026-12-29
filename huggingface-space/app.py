import os
import torch
import gradio as gr
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "HuggingFaceTB/SmolLM2-360M-Instruct")
MAX_NEW_TOKENS = 256

SYSTEM_MESSAGE = (
    "You are HOD AI, a helpful, respectful assistant. "
    "Reply in the language used by the user, especially Hebrew or English. "
    "Be clear and age-appropriate. Do not claim to have performed actions "
    "you have not performed. Do not ask for passwords, verification codes, "
    "or unnecessary personal information."
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
)
model.eval()


def respond(message, history):
    if not message or not message.strip():
        return "כתבו הודעה כדי להתחיל."

    messages = [{"role": "system", "content": SYSTEM_MESSAGE}]
    for item in (history or [])[-8:]:
        if isinstance(item, dict):
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                messages.append({"role": role, "content": content})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_text, assistant_text = item
            if user_text:
                messages.append({"role": "user", "content": str(user_text)})
            if assistant_text:
                messages.append({"role": "assistant", "content": str(assistant_text)})

    messages.append({"role": "user", "content": message.strip()})

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.08,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(generated, skip_special_tokens=True).strip()
    return answer or "לא הצלחתי לנסח תשובה הפעם. אפשר לנסות שוב."


demo = gr.ChatInterface(
    fn=respond,
    title="HOD AI",
    description=(
        "עוזר AI ניסיוני בעברית ובאנגלית. "
        "המודל פועל על משאבי CPU חינמיים ולכן התשובות עשויות להתעכב."
    ),
    examples=[
        "שלום! מי אתה?",
        "תן לי רעיון לפרויקט יצירתי.",
        "Explain what artificial intelligence is in simple terms.",
    ],
    cache_examples=False,
)

if __name__ == "__main__":
    demo.launch()

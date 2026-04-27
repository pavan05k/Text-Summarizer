from fastapi import FastAPI, Request
from pydantic import BaseModel # to validate the request 
from transformers import T5ForConditionalGeneration, T5Tokenizer
import torch
import re
from fastapi.responses import HTMLResponse, FileResponse # to return the html response

#initialize our fast api app

app = FastAPI(title="Text Summarizer", description="A simple text summarization app using T5 model", version="1.0")

#load the T5 model and tokenizer
model = T5ForConditionalGeneration.from_pretrained("./saved_summary_model")
tokenizer = T5Tokenizer.from_pretrained("./saved_summary_model")

#device 

if torch.backends.mps.is_available():
    device = torch.device("mps")
elif torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")
model.to(device)

# Input Schema for dialogue

class DialogueInput(BaseModel):
    dialogue: str

def clean_data(text):
    text = re.sub(r"\r\n", " ", text) #lines
    text = re.sub(r"\r\n", " ", text) #spaces
    text = re.sub(r"<.*?>", " ", text) #html tags 
    text = text.strip().lower()
    return text

def fallback_summary(text: str) -> str:
    text = re.sub(r"\bperson\s+\d+\s*:\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    if not sentences:
        return text[:300].strip()
    return " ".join(sentences[:2]).strip()[:300]

def summarize_dialogue(dialogue : str) -> str:
    dialogue = clean_data(dialogue) # Clean
    prompt = f"summarize: {dialogue}"

    # tokenize
    inputs = tokenizer (
        prompt,
        padding="max_length",
        truncation=True,
        max_length=512,
        return_tensors="pt"
    ).to(device)
    

    #Generate the summary => token ids
    model.to(device)
    targets = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=60,
        num_beams=4, 
        no_repeat_ngram_size=2,
        early_stopping=True
    )

    # token ids convert to text summary  => decoding
    summary = tokenizer.decode(targets[0], skip_special_tokens=True) # EOS, SEP
    if not summary.strip():
        summary = fallback_summary(dialogue)
    return summary

# API Endpoints

@app.post("/summarize/")
async def summarize(dialogue_input: DialogueInput):
    summary =summarize_dialogue(dialogue_input.dialogue)
    return {"summary": summary}

@app.get("/" , response_class=HTMLResponse)
async def home(request: Request):
    return FileResponse("index.html")




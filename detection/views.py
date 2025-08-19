from django.shortcuts import render
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig
import torch

# Define labels
id2label = {0: "negative", 1: "positive"}
label2id = {"negative": 0, "positive": 1}

cache_dir = "./.cache"

# Load tokenizer
tokenizer = AutoTokenizer.from_pretrained(
    "hassan4830/xlm-roberta-base-finetuned-urdu",
    cache_dir=cache_dir
)

# 🚨 instead of loading from_pretrained, build a fresh config
config = AutoConfig.from_pretrained(
    "xlm-roberta-base",   # base model config, not the broken fine-tuned one
    num_labels=2,
    id2label=id2label,
    label2id=label2id
)

# Load model with our fixed config
model = AutoModelForSequenceClassification.from_pretrained(
    "hassan4830/xlm-roberta-base-finetuned-urdu",
    config=config
)
model.eval()

def predict_emotion(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)
    predicted_class = torch.argmax(probs, dim=1).item()
    predicted_label = id2label[predicted_class]
    return predicted_label, probs.tolist()

def detection(request):
    prediction = None
    text = None

    if request.method == "POST":
        text = request.POST.get("text", "").strip()
        if text:
            label, probs = predict_emotion(text)
            prediction = {"label": label, "probs": probs}

    return render(request, "myfirst.html", {"text": text, "prediction": prediction})

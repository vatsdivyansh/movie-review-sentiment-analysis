from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import torch
import torch.nn as nn
from pydantic import BaseModel
import re
import pickle
import numpy as np
import joblib
from transformers import pipeline

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Load Vocabulary
try:
    with open('../model/vocab.pkl', 'rb') as f:
        vocab = pickle.load(f)
except FileNotFoundError:
    vocab = {"<PAD>": 0, "<UNK>": 1}

VOCAB_SIZE = len(vocab)
EMBEDDING_DIM = 100
HIDDEN_DIM = 256
OUTPUT_DIM = 2 
N_LAYERS = 2
DROPOUT = 0.5
MAX_LEN = 150

# Architecture definition
class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, dropout, embedding_matrix=None):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        if embedding_matrix is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(embedding_matrix))
            self.embedding.weight.requires_grad = False
            
        self.lstm = nn.LSTM(embedding_dim, 
                            hidden_dim, 
                            num_layers=n_layers, 
                            bidirectional=True, 
                            dropout=dropout, 
                            batch_first=True)
        self.fc = nn.Linear(hidden_dim * 2, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text):
        embedded = self.dropout(self.embedding(text))
        output, (hidden, cell) = self.lstm(embedded)
        hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        return self.fc(hidden)

model_lstm = SentimentLSTM(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, N_LAYERS, DROPOUT)
try:
    model_lstm.load_state_dict(torch.load('../model/lstm_model.pt', map_location=torch.device('cpu'), weights_only=True))
    model_lstm.eval()
except Exception as e:
    print(f"Warning: LSTM Model could not be loaded - {e}")

# Load Logistic Regression
try:
    tfidf_vectorizer = joblib.load('../model/tfidf_vectorizer.pkl')
    model_logreg = joblib.load('../model/logreg_model.pkl')
except Exception as e:
    print(f"Warning: LogReg Model could not be loaded - {e}")
    tfidf_vectorizer, model_logreg = None, None

# Load Transformer
try:
    # Try loading the local fine-tuned model first
    transformer_pipeline = pipeline("sentiment-analysis", model="../model/distilbert_model", tokenizer="../model/distilbert_model", top_k=None)
except Exception:
    # adding fault tolerance-->Fallback to pre-trained off-the-shelf if the user hasn't finished fine-tuning yet
    print("Warning: Local DistilBERT not found. Loading pretrained 'distilbert-base-uncased-finetuned-sst-2-english' as fallback...")
    try:
        transformer_pipeline = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english", top_k=None)
    except Exception as e:
        print(f"Warning: Transformer Model could not be loaded - {e}")
        transformer_pipeline = None

def predict_sentiment_lstm(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    tokens = text.split()
    encoded = [vocab.get(word, 1) for word in tokens]
    
    if len(encoded) > MAX_LEN:
        encoded = encoded[:MAX_LEN]
    
    if len(encoded) == 0:
        encoded = [1]
        
    tensor = torch.tensor([encoded], dtype=torch.long)
    with torch.no_grad():
        prediction = torch.softmax(model_lstm(tensor), dim=1).detach().numpy()[0]
        
        sentiment_map = {0: "Negative", 1: "Positive"}
        predicted_class = int(np.argmax(prediction))
        
        return {
            "sentiment": sentiment_map[predicted_class],
            "confidence_neg": float(prediction[0]) * 100,
            "confidence_pos": float(prediction[1]) * 100
        }

def predict_sentiment_logreg(text):
    if not model_logreg or not tfidf_vectorizer:
        return {"sentiment": "Unknown (Model Not Loaded)", "confidence_neg": 50, "confidence_pos": 50}
    
    vec = tfidf_vectorizer.transform([text])
    prediction = model_logreg.predict_proba(vec)[0]
    
    sentiment_map = {0: "Negative", 1: "Positive"}
    predicted_class = int(np.argmax(prediction))
    
    return {
        "sentiment": sentiment_map[predicted_class],
        "confidence_neg": float(prediction[0]) * 100,
        "confidence_pos": float(prediction[1]) * 100
    }

def predict_sentiment_transformer(text):
    if not transformer_pipeline:
        return {"sentiment": "Unknown (Model Not Loaded)", "confidence_neg": 50, "confidence_pos": 50}
        
    raw = transformer_pipeline(text)
    if isinstance(raw[0], list):
        results = raw[0]
    else:
        results = raw
        
    pos_score = 0
    neg_score = 0
    for r in results:
        label = r['label'].upper()
        if 'POS' in label or label == 'LABEL_1':
            pos_score = r['score']
        elif 'NEG' in label or label == 'LABEL_0':
            neg_score = r['score']
            
    if pos_score > 0 and neg_score == 0:
        neg_score = 1.0 - pos_score
    elif neg_score > 0 and pos_score == 0:
        pos_score = 1.0 - neg_score
            
    sentiment = "Positive" if pos_score > neg_score else "Negative"
    
    return {
        "sentiment": sentiment,
        "confidence_neg": float(neg_score) * 100,
        "confidence_pos": float(pos_score) * 100
    }

class ReviewRequest(BaseModel):
    text: str
    model_type: str = "DistilBERT"

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")

@app.post("/api/predict")
async def api_predict(req: ReviewRequest):
    if req.model_type == "LogReg":
        return predict_sentiment_logreg(req.text)
    elif req.model_type == "LSTM":
        return predict_sentiment_lstm(req.text)
    else:
        return predict_sentiment_transformer(req.text)

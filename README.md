Demo Link: **https://huggingface.co/spaces/divyanshvats2004/movie-sentiment-analysis**

Project Highlights & Architecture: 
1. Web Scraping Data Collection: Utilized BeautifulSoup4 to programmatically scrape raw, unstructured user movie reviews directly from the web to simulate real-world text inference.
2. EDA & Preprocessing: Built a Data Science pipeline utilizing Pandas and regex to heavily clean noisy HTML artifacts, standardize casing, strip special characters, and mathematically tokenize the vocabulary.
3. Three Tiered Model Training: Designed and trained three entirely different ML architectures to compare capabilities:
Logistic Regression (TF-IDF) (Validation Acc: ~89%) — Fast, algorithmic baseline.
Custom PyTorch Bi-LSTM (Validation Acc: ~88%) — Deep learning sequential mapping.
HuggingFace DistilBERT (Validation Acc: ~91.5%) — State-of-the-Art Transformer providing complex syntactic context.
4. Architectural Comparison: When testing contextual edge-cases like "Not a good movie", both Logistic Regression and standard LSTMs failed by heavily predicting the word "good". The DistilBERT model cleanly succeeded, utilizing its Self-Attention mechanism to properly link the negation ("not") to the adjective, resolving the redundancy pipeline entirely.
5. Production Interface: The selected models are wrapped behind a high-performance FastAPI Python web server, which seamlessly routes requests from a custom-built, modern HTML & CSS dark-glassmorphism user interface.
  

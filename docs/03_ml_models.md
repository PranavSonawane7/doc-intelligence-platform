# Machine Learning Models - Deep Dive

## Overview

The ML layer provides three core capabilities:
1. **Embedding Generation** - Convert text to vectors
2. **Document Classification** - Categorize documents
3. **Anomaly Detection** - Find unusual patterns

## 1. Embedding Generation

### What are Embeddings?

Embeddings are dense vector representations of text that capture semantic meaning. Similar texts have similar vectors.

```
"The cat sat on the mat" → [0.12, -0.45, 0.78, ..., 0.23]  (1536 dimensions)
"A feline rested on a rug" → [0.11, -0.44, 0.79, ..., 0.22]  (similar vector!)
```

### How It Works (`ml/embeddings/generator.py`)

```python
class EmbeddingGenerator:
    EMBEDDING_DIM = 1536  # text-embedding-ada-002
    
    async def generate_embedding(self, text: str) -> np.ndarray:
        # 1. Send text to Azure OpenAI
        response = await self.client.get_embeddings([text])
        # 2. Get back 1536-dimensional vector
        return np.array(response.embeddings[0])
```

### Bosch Azure OpenAI Integration

```python
# Configuration from .env
BASE_URL = "https://aoai-farm.bosch-temp.com/api/openai"
EMBEDDING_DEPLOYMENT = "text-embedding-ada-002"

# API call
embedding_url = f"{BASE_URL}/deployments/{EMBEDDING_DEPLOYMENT}/embeddings"
headers = {"Authorization": f"Bearer {API_KEY}"}

response = requests.post(embedding_url, 
    headers=headers,
    json={"model": EMBEDDING_DEPLOYMENT, "input": texts}
)
```

### Local Fallback (sentence-transformers)

For development without API access:
```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer('all-MiniLM-L6-v2')  # 384 dimensions
embeddings = model.encode(texts)
```

### Caching

```python
# Avoid re-computing embeddings
def _cache_key(self, text: str) -> str:
    return hashlib.md5(text.encode()).hexdigest()

# Check cache before API call
if cache_key in self._cache:
    return self._cache[cache_key]
```

## 2. FAISS Vector Store

### What is FAISS?

FAISS (Facebook AI Similarity Search) is a library for efficient similarity search of dense vectors.

### How It Works (`ml/embeddings/faiss_store.py`)

```python
import faiss

# Create index
index = faiss.IndexFlatIP(1536)  # Inner product similarity
index = faiss.IndexIDMap(index)  # Enable custom IDs

# Add vectors
vectors = np.array(embeddings, dtype=np.float32)
faiss.normalize_L2(vectors)  # For cosine similarity
index.add_with_ids(vectors, ids)

# Search
query = np.array([query_embedding])
faiss.normalize_L2(query)
scores, ids = index.search(query, top_k=5)
```

### Why FAISS?

1. **Fast** - Millisecond search on millions of vectors
2. **Memory efficient** - Optimized storage
3. **No infrastructure** - File-based, no database needed
4. **Proven** - Used by Facebook, Google, etc.

### Index Types

```python
# Exact search (small datasets)
index = faiss.IndexFlatIP(dim)

# Approximate search (large datasets)
index = faiss.IndexIVFFlat(quantizer, dim, nlist)

# Fast approximate (very large)
index = faiss.IndexHNSWFlat(dim, M)
```

### Persistence

```python
# Save
faiss.write_index(index, "vectors.faiss")

# Load
index = faiss.read_index("vectors.faiss")
```

## 3. Document Classification

### Algorithm Choice: Logistic Regression + Embeddings

**Why not deep learning?**
- Embeddings already capture semantics
- Logistic regression is interpretable
- Easy to explain predictions
- Fast training and inference
- Works well with small datasets

### Categories

```python
CATEGORIES = [
    "report",      # Business reports, analyses
    "invoice",     # Financial documents
    "contract",    # Legal agreements
    "email",       # Email content
    "legal",       # Legal documents
    "technical",   # Technical documentation
    "other"        # Everything else
]
```

### Training Pipeline (`ml/document_classifier/train.py`)

```python
# Step 1: Prepare data
training_data = [
    {"text": "Quarterly report...", "label": "report"},
    {"text": "Invoice #123...", "label": "invoice"},
    ...
]

# Step 2: Generate embeddings
embeddings = await generator.generate_embeddings(texts)

# Step 3: Train classifier
from sklearn.linear_model import LogisticRegression

model = LogisticRegression(
    max_iter=1000,
    multi_class='multinomial',
    class_weight='balanced'  # Handle imbalanced data
)
model.fit(embeddings, labels)

# Step 4: Evaluate
accuracy = model.score(X_test, y_test)
```

### Inference

```python
async def classify(text: str) -> ClassificationResult:
    # 1. Generate embedding
    embedding = await generator.generate_embedding(text)
    
    # 2. Get probabilities
    probas = model.predict_proba(embedding.reshape(1, -1))[0]
    
    # 3. Get prediction
    pred_idx = np.argmax(probas)
    pred_class = label_encoder.inverse_transform([pred_idx])[0]
    
    return ClassificationResult(
        predicted_class=pred_class,
        confidence=float(probas[pred_idx]),
        all_probabilities={...}
    )
```

### Model Storage

```python
import pickle

# Save
with open("classifier.pkl", "wb") as f:
    pickle.dump({
        "model": model,
        "label_encoder": label_encoder,
        "version": "1.0.0"
    }, f)

# Load
with open("classifier.pkl", "rb") as f:
    data = pickle.load(f)
    model = data["model"]
```

## 4. Anomaly Detection

### Algorithm: Isolation Forest

**How It Works:**
1. Build random binary trees
2. Isolate observations by random splits
3. Anomalies are isolated faster (shorter paths)
4. Score based on average path length

```
Normal point: Many splits needed to isolate
Anomaly: Few splits needed to isolate
```

### Why Isolation Forest?

1. **Unsupervised** - No labeled anomalies needed
2. **Fast** - O(n log n) complexity
3. **Handles high dimensions** - Works with embeddings
4. **Interpretable** - Score indicates anomaly severity

### Implementation (`ml/anomaly_detector/model.py`)

```python
from sklearn.ensemble import IsolationForest

detector = IsolationForest(
    contamination=0.1,    # Expected % of anomalies
    n_estimators=100,     # Number of trees
    random_state=42
)

# Fit on normal data
detector.fit(embeddings)

# Predict
predictions = detector.predict(new_data)  # -1 = anomaly, 1 = normal
scores = detector.decision_function(new_data)  # Anomaly score
```

### Two Detection Approaches

**1. Content-Based (Embeddings)**
```python
# Detect semantically unusual documents
embedding = await generator.generate_embedding(text)
prediction = content_detector.predict(embedding)
```

**2. Statistical (Text Features)**
```python
features = TextAnomalyFeatures.extract(text)
# Features: word_count, sentence_length, vocabulary_diversity, etc.
prediction = stats_detector.predict(features)
```

### Feature Extraction

```python
class TextAnomalyFeatures:
    @staticmethod
    def extract(text: str) -> np.ndarray:
        return np.array([
            len(text),                           # char_count
            len(text.split()),                   # word_count
            len(text.split('.')),               # sentence_count
            np.mean([len(w) for w in words]),   # avg_word_length
            len(set(words)) / len(words),       # vocabulary_diversity
            special_char_ratio,
            digit_ratio,
            uppercase_ratio,
        ])
```

### Anomaly Analysis

```python
def _analyze_features(self, features: np.ndarray) -> List[Dict]:
    details = []
    for i, (value, z_score, name) in enumerate(zip(...)):
        if abs(z_score) > 2.0:  # >2 standard deviations
            details.append({
                "feature": name,
                "value": value,
                "z_score": z_score,
                "severity": "high" if abs(z_score) > 3.0 else "medium"
            })
    return details
```

## Model Evaluation

### Classification Metrics

```python
from sklearn.metrics import classification_report

report = classification_report(y_test, y_pred, output_dict=True)
# Precision, Recall, F1-score for each class
```

### Anomaly Detection Metrics

```python
# If you have labeled anomalies:
from sklearn.metrics import roc_auc_score, precision_recall_curve

auc = roc_auc_score(y_true, scores)
precision, recall, thresholds = precision_recall_curve(y_true, scores)
```

## Training Tips

### 1. Data Quality

```python
# Clean training data
texts = [clean_text(t) for t in texts]

# Remove duplicates
unique_texts = list(set(texts))

# Balance classes
from sklearn.utils import resample
balanced_data = resample_to_balance(data)
```

### 2. Hyperparameter Tuning

```python
from sklearn.model_selection import GridSearchCV

param_grid = {
    'C': [0.1, 1, 10],
    'max_iter': [500, 1000, 2000]
}

grid_search = GridSearchCV(LogisticRegression(), param_grid, cv=5)
grid_search.fit(X, y)
best_model = grid_search.best_estimator_
```

### 3. Cross-Validation

```python
from sklearn.model_selection import cross_val_score

scores = cross_val_score(model, X, y, cv=5)
print(f"Accuracy: {scores.mean():.2f} (+/- {scores.std()*2:.2f})")
```

## Production Considerations

### 1. Model Versioning

```python
from mlops.model_registry import ModelRegistry

registry = ModelRegistry()
registry.register_model(
    model_name="classifier",
    version="1.0.0",
    source_path="./models/classifier.pkl",
    metrics={"accuracy": 0.95}
)
```

### 2. Monitoring

```python
from mlops.monitoring import ModelMonitor

monitor = ModelMonitor()
monitor.log_prediction(
    model_name="classifier",
    prediction="report",
    confidence=0.95,
    latency_ms=50
)
```

### 3. Retraining

```python
# Scheduled retraining
@celery_app.task
def retrain_classifier():
    # 1. Load recent labeled data
    # 2. Generate embeddings
    # 3. Train new model
    # 4. Evaluate against current
    # 5. Deploy if better
```

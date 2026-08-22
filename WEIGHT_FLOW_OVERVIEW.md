# Federated Learning Weight Flow - Complete Overview

## Architecture Components

### Storage Backends (NEW!)
The framework now supports **two storage backends**:

1. **HTTP Backend API** (Original)
   - Stores weights via REST API calls to FastAPI backend
   - Backend stores in MongoDB collections

2. **Direct MongoDB Storage** (NEW)
   - Bypasses HTTP layer entirely
   - Direct database read/write from FL framework
   - Enabled via `FL_USE_MONGODB=true`

### Core Components
- **FL Server** (`fl-server-service/server_main.py`) - Orchestrates training rounds
- **FL Client** (`fl-client-service/client_main.py`) - Edge devices with local data
- **FL Framework** (`fl-framework/`) - Core library
- **MongoDB** - Weight storage (via API or direct)
- **SQS** - Event messaging (round triggers, notifications)
- **WastePredictor Model** - Ensemble model (NN + tree models)

---

## Complete Weight Flow

### Phase 1: Initialization

#### Server Startup
```
server_main.py:main()
  ├─> Creates FLConfig(use_mongodb=true/false)
  ├─> Creates FLServer instance
  │    └─> Initializes storage backend:
  │         ├─> if use_mongodb: MongoStorage(config)
  │         └─> else: WeightTransport(config)
  └─> Starts SQS listener on server queue
```

#### Client Startup
```
client_main.py:main()
  ├─> Creates WastePredictorFLModel
  │    ├─> Loads initial model from .pkl file
  │    │    ├─> Searches local paths
  │    │    └─> Downloads from backend if not found
  │    └─> Extracts initial NN weights (PyTorch params)
  ├─> Creates FLClient with model
  │    └─> Initializes storage backend (MongoDB or HTTP)
  └─> Starts SQS listener on client queue
```

---

### Phase 2: Round Start (Server → Clients)

#### 2.1 Server Broadcasts Round
```
server_main.py:run_fl_training_session()
  └─> server.start_round(round_=1, global_weights=None, local_epochs=50)
       │
       └─> fl_server.py:start_round()
            ├─> Creates FLEvent.round_start() with:
            │    ├─> model_id="waste_predictor_v4"
            │    ├─> round=1
            │    ├─> global_weights=None (first round)
            │    └─> local_epochs=50
            │
            └─> Broadcasts to all client SQS queues:
                 ├─> sqs://edge_client_1.fifo
                 ├─> sqs://edge_client_2.fifo
                 └─> ... (for each client)
```

**SQS Message Content:**
```json
{
  "event": "ROUND_START",
  "model_id": "waste_predictor_v4",
  "round": 1,
  "client_id": "*",
  "weights": null,
  "extra": {
    "local_epochs": 50
  }
}
```

---

### Phase 3: Client Training (Parallel on Each Edge Device)

#### 3.1 Client Receives Round Start
```
fl_client.py:_on_round_start()
  │
  ├─> 1. Apply Global Weights (if provided)
  │    ├─> if event.weights: model.set_weights(weights)
  │    └─> elif event.weights_ref:
  │         └─> storage.get_global_weights(round)
  │              ├─> [MongoDB]: SELECT * FROM fl_global_weights WHERE round=1
  │              └─> [HTTP API]: GET /fl/weights/latest?round=1
  │
  ├─> 2. Load Training Data
  │    └─> train_df = load_training_data()
  │         └─> load_dataframe(google_sheets_url)
  │              └─> Returns: [325 rows × 50 cols]
  │
  ├─> 3. Local Training
  │    └─> waste_predictor_adapter.py:train()
  │         │
  │         ├─> Extract NN from ensemble model
  │         ├─> Apply feature engineering to raw data
  │         ├─> Scale features: X_scaled = scaler.transform(X)
  │         ├─> Split train/val (85%/15%)
  │         ├─> Train for 50 epochs:
  │         │    └─> for epoch in range(50):
  │         │         ├─> Forward pass: pred = model(X_train)
  │         │         ├─> Compute loss: HuberLoss(pred, y_train)
  │         │         ├─> Backward pass: loss.backward()
  │         │         ├─> Update weights: optimizer.step()
  │         │         └─> Validate: val_loss = loss(model(X_val), y_val)
  │         │
  │         └─> Returns: {train_loss: 0.15, val_loss: 0.18, num_samples: 325}
  │
  ├─> 4. Evaluate Model
  │    └─> model.evaluate(eval_df)
  │         ├─> y_pred = ensemble.predict(data)  # Uses updated NN + tree models
  │         ├─> Calculate metrics: r2_score, mae
  │         └─> Returns: {r2: 0.9928, mae: 1027.3, num_samples: 325}
  │
  ├─> 5. Extract Updated Weights
  │    └─> updated_weights = model.get_weights()
  │         └─> waste_predictor_adapter.py:get_weights()
  │              └─> Returns: {
  │                   'hidden.0.weight': np.array([...]),
  │                   'hidden.0.bias': np.array([...]),
  │                   'hidden.4.weight': np.array([...]),
  │                   ...
  │                   'output.weight': np.array([...]),
  │                   'output.bias': np.array([...])
  │                 }
  │
  ├─> 6. Send Weights to Storage
  │    └─> storage.send_weights(weights, round=1, num_samples=325, metrics)
  │         │
  │         ├─> [MongoDB Mode]:
  │         │    └─> mongo_storage.py:save_client_weights()
  │         │         ├─> Encode weights: base64(pickle(weights))
  │         │         └─> INSERT INTO fl_client_weights:
  │         │              {
  │         │                model_id: "waste_predictor_v4",
  │         │                round: 1,
  │         │                client_id: "edge_client_1",
  │         │                weights: "<base64_encoded>",
  │         │                num_samples: 325,
  │         │                metrics: {r2: 0.9928, mae: 1027.3},
  │         │                timestamp: "2026-03-02T08:49:20Z"
  │         │              }
  │         │
  │         └─> [HTTP API Mode]:
  │              └─> POST /fl/weights
  │                   Body: {same structure as above}
  │
  └─> 7. Notify Server (SQS)
       └─> Send WEIGHTS_SUBMIT event to server queue
            └─> Message: {
                 event: "WEIGHTS_SUBMIT",
                 model_id: "waste_predictor_v4",
                 round: 1,
                 client_id: "edge_client_1",
                 num_samples: 325,
                 weights: null,  # Already in storage
                 metrics: {r2: 0.9928, mae: 1027.3}
               }
```

**Weight Structure (22 parameters):**
```python
{
  'input_bn.weight': array([...]),      # Batch norm layer
  'input_bn.bias': array([...]),
  'hidden.0.weight': array([...]),      # 1st hidden layer (256 units)
  'hidden.0.bias': array([...]),
  'hidden.4.weight': array([...]),      # 2nd hidden layer (128 units)
  'hidden.4.bias': array([...]),
  'hidden.5.weight': array([...]),      # Batch norm
  'hidden.5.bias': array([...]),
  'hidden.8.weight': array([...]),      # 3rd hidden layer (64 units)
  'hidden.8.bias': array([...]),
  'hidden.9.weight': array([...]),      # Batch norm
  'hidden.9.bias': array([...]),
  'hidden.12.weight': array([...]),     # 4th hidden layer (32 units)
  'hidden.12.bias': array([...]),
  'hidden.13.weight': array([...]),     # Batch norm
  'hidden.13.bias': array([...]),
  'skip.weight': array([...]),          # Skip connection
  'skip.bias': array([...]),
  'output.weight': array([...]),        # Output layer (5 targets)
  'output.bias': array([...])
}
```

---

### Phase 4: Server Aggregation

#### 4.1 Server Collects Submissions
```
fl_server.py:_on_weights_submit()
  │
  ├─> Receives WEIGHTS_SUBMIT from SQS
  │
  ├─> If weights not in message:
  │    └─> storage.get_client_weights(model_id, round=1)
  │         │
  │         ├─> [MongoDB]:
  │         │    └─> SELECT * FROM fl_client_weights
  │         │         WHERE model_id='waste_predictor_v4' AND round=1
  │         │         RETURNS: [
  │         │           {client_id: "edge_client_1", weights: {...}, num_samples: 325, ...},
  │         │           {client_id: "edge_client_2", weights: {...}, num_samples: 280, ...},
  │         │           ...
  │         │         ]
  │         │
  │         └─> [HTTP API]:
  │              └─> GET /fl/weights/round/1/clients?model_id=waste_predictor_v4
  │
  ├─> Adds to pending_updates buffer
  │
  └─> When len(updates) >= min_clients_for_aggregation:
       └─> Triggers aggregation
```

#### 4.2 FedAvg Aggregation
```
fl_server.py:_aggregate_and_broadcast()
  │
  └─> aggregator.aggregate(updates)
       │
       └─> aggregator.py:aggregate()
            │
            ├─> Calculate sample-weighted averages:
            │    ├─> Client 1: 325 samples (53.8%)
            │    ├─> Client 2: 280 samples (46.2%)
            │    └─> weights = [0.538, 0.462]
            │
            ├─> For each weight parameter (e.g., 'hidden.0.weight'):
            │    └─> aggregated[key] = 0.538 * client1[key] + 0.462 * client2[key]
            │
            └─> Returns aggregated_weights: {
                 'hidden.0.weight': np.array([...]),  # Weighted average
                 'hidden.0.bias': np.array([...]),    # Weighted average
                 ...
                 'output.weight': np.array([...]),
                 'output.bias': np.array([...])
               }
```

**FedAvg Formula:**
```
For each parameter θ:
  θ_global = Σ(n_i / N_total) * θ_i

Where:
  n_i = number of samples from client i
  N_total = total samples across all clients
  θ_i = parameter value from client i
```

#### 4.3 Store Global Weights
```
fl_server.py:_aggregate_and_broadcast() (continued)
  │
  ├─> storage.send_weights(aggregated, round=1, num_samples=605, metrics)
  │    │
  │    ├─> [MongoDB]:
  │    │    └─> mongo_storage.py:save_global_weights()
  │    │         └─> INSERT INTO fl_global_weights:
  │    │              {
  │    │                model_id: "waste_predictor_v4",
  │    │                round: 1,
  │    │                client_id: "fl-server",
  │    │                weights: "<base64_encoded_aggregated_weights>",
  │    │                metrics: {
  │    │                  r2: 0.9928,
  │    │                  mae: 1027.3,
  │    │                  num_samples: 605,
  │    │                  clients: 2
  │    │                },
  │    │                timestamp: "2026-03-02T08:49:25Z"
  │    │              }
  │    │
  │    └─> [HTTP API]:
  │         └─> POST /fl/weights (same structure)
  │
  ├─> Broadcast MODEL_BROADCAST to all clients
  │    └─> SQS Message: {
  │         event: "MODEL_BROADCAST",
  │         model_id: "waste_predictor_v4",
  │         round: 1,
  │         weights: null,  # Fetch from storage
  │         metrics: {...}
  │       }
  │
  └─> Call on_round_complete callback
       └─> server_main.py:on_round_complete()
            └─> Updates database: fl_rounds collection
```

---

### Phase 5: Model Broadcast (Server → Clients)

#### 5.1 Clients Apply Aggregated Weights
```
fl_client.py:_on_model_broadcast()
  │
  ├─> Fetch global weights from storage:
  │    └─> storage.get_global_weights(round=1)
  │         │
  │         ├─> [MongoDB]:
  │         │    └─> SELECT * FROM fl_global_weights
  │         │         WHERE model_id='waste_predictor_v4' AND round=1
  │         │         RETURNS: {weights: {...}, metrics: {...}}
  │         │
  │         └─> [HTTP API]:
  │              └─> GET /fl/weights/latest?model_id=waste_predictor_v4&round=1
  │
  └─> model.set_weights(aggregated_weights)
       └─> waste_predictor_adapter.py:set_weights()
            └─> Updates PyTorch NN parameters:
                 for name, param in nn.named_parameters():
                   param.copy_(torch.tensor(weights[name]))
```

---

## Round 2+ Flow

### Round 2 Initialization
```
server_main.py:run_fl_training_session()
  └─> server.start_round(round_=2, global_weights=round1_aggregated, local_epochs=50)
       │
       └─> Broadcasts ROUND_START with global weights from Round 1
            └─> Clients receive and start with improved global model
                 ├─> Apply round1_aggregated weights
                 ├─> Train on local data (50 epochs)
                 ├─> Submit improved weights
                 └─> Server aggregates again → even better global model
```

**Iterative Improvement:**
```
Round 1: Local models → Aggregated → Global Model v1
Round 2: Global v1 → Local training → Aggregated → Global Model v2
Round 3: Global v2 → Local training → Aggregated → Global Model v3
...
Round N: Global v(N-1) → Local training → Aggregated → Global Model vN
```

---

## Storage Backend Comparison

### MongoDB Direct (NEW)
**Advantages:**
- ✅ No HTTP overhead
- ✅ Faster weight storage/retrieval
- ✅ Direct database access
- ✅ Simpler architecture
- ✅ Automatic reconnection handling

**Collections Used:**
1. `fl_client_weights` - Individual client submissions per round
2. `fl_global_weights` - Aggregated global weights per round
3. `fl_models` - Initial model weights and metadata

### HTTP Backend API (Original)
**Advantages:**
- ✅ REST API access for external systems
- ✅ Authentication/authorization layer
- ✅ Request validation
- ✅ Audit logging via API

**Endpoints:**
- `POST /fl/weights` - Store weights
- `GET /fl/weights/latest` - Get global weights
- `GET /fl/weights/round/{round}/clients` - Get client submissions

---

## Configuration

### Enable MongoDB Direct Storage

**fl-server-service/.env:**
```bash
FL_USE_MONGODB=true
FL_MONGO_URI=mongodb+srv://user:pass@cluster.mongodb.net/
FL_MONGO_DB=waste_valorization
```

**fl-client-service/.env:**
```bash
FL_USE_MONGODB=true
FL_MONGO_URI=mongodb+srv://user:pass@cluster.mongodb.net/
FL_MONGO_DB=waste_valorization
```

### Keep HTTP API Backend (Default)

**fl-server-service/.env:**
```bash
FL_USE_MONGODB=false  # or omit
BACKEND_URL=http://localhost:8000
```

---

## Key Insights

### Weight Updates
1. **Only Neural Network is Federated**
   - Tree models (RandomForest, XGBoost) remain static
   - NN weights are extracted, aggregated, and updated
   - Ensemble combines updated NN + static trees

2. **22 Weight Parameters Synchronized**
   - 4 hidden layers + batch norms + skip connection + output
   - Total: ~500KB per client submission (encoded)

3. **Sample-Weighted Aggregation**
   - Clients with more data have higher influence
   - Formula: `global = Σ(samples_i / total_samples) * weights_i`

### Performance
- **Training**: 50 epochs × 325 samples ≈ 5-10 seconds per client
- **Aggregation**: Weighted average of weights ≈ 100ms
- **Storage**: MongoDB insert/query ≈ 50-200ms
- **Total Round Time**: ~10-30 seconds (depends on slowest client)

### Data Flow Summary
```
Client Local Data (325 rows)
  ↓ feature_engineering
Features (50 columns)
  ↓ scaling
Normalized Features
  ↓ train(50 epochs)
Updated NN Weights (22 params)
  ↓ encode + store
MongoDB/Backend
  ↓ fetch all clients
Server Aggregation
  ↓ FedAvg (weighted average)
Global Weights (22 params)
  ↓ broadcast
Client Models Updated
  ↓ next round
Improved Global Model
```

---

## Debugging Tips

### Check Weight Storage (MongoDB)
```javascript
// In MongoDB shell
use waste_valorization

// View client submissions
db.fl_client_weights.find({model_id: "waste_predictor_v4", round: 1})

// View global weights
db.fl_global_weights.find({model_id: "waste_predictor_v4", round: 1})

// Count submissions per round
db.fl_client_weights.aggregate([
  {$match: {model_id: "waste_predictor_v4"}},
  {$group: {_id: "$round", count: {$sum: 1}}}
])
```

### Check Weight Storage (HTTP API)
```bash
# Get global weights
curl "http://localhost:8000/fl/weights/latest?model_id=waste_predictor_v4&round=1"

# Get client submissions
curl "http://localhost:8000/fl/weights/round/1/clients?model_id=waste_predictor_v4"
```

### Verify Weight Consistency
```python
# In client code
initial_weights = model.get_weights()
print(f"Weight keys: {list(initial_weights.keys())}")
print(f"hidden.0.weight shape: {initial_weights['hidden.0.weight'].shape}")

# After training
updated_weights = model.get_weights()
diff = np.abs(updated_weights['hidden.0.weight'] - initial_weights['hidden.0.weight']).mean()
print(f"Average weight change: {diff}")
```

---

## Next Steps

1. **Add Initial Model Storage in MongoDB**
   - Store base model weights in `fl_models` collection
   - Clients fetch initial weights from MongoDB instead of .pkl files

2. **Implement Weight Versioning**
   - Track model versions per round
   - Enable rollback to previous rounds

3. **Add Differential Privacy**
   - Add noise to client weights before aggregation
   - Protect individual client data privacy

4. **Optimize Weight Encoding**
   - Use protobuf instead of pickle+base64
   - Reduce storage size by 50-70%

5. **Add Async Aggregation**
   - Don't wait for all clients
   - Aggregate with available clients after timeout

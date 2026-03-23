# Azure ML Deployment Guide (Random Forest REST API)

This guide documents every step to deploy a scikit-learn Random Forest classifier as a real-time REST endpoint in Azure Machine Learning.

---

## 1. Azure Setup

### 1.1 Create Azure for Students account
1. Visit Azure for Students and click **Start free**.
2. Sign in with your academic email and complete verification.
3. Confirm the subscription appears in the Azure portal.

### 1.2 Create an Azure ML Workspace (Portal)
1. Open the Azure portal and search for **Azure Machine Learning**.
2. Click **Create** → **Workspace**.
3. Fill in:
   - Subscription
   - Resource Group
   - Workspace Name
   - Region
4. Review and create.

### 1.3 Concepts
**Workspace**: The top-level Azure ML resource that organizes assets (data, models, environments, compute, and endpoints).

**Compute instance**: A single VM for interactive development and debugging.

**Compute cluster**: An autoscaling cluster used for training or batch jobs.

**Interview Q&A**
- What is the difference between batch inference and real-time inference?
- How would you monitor a deployed model for performance degradation?
- What is MLflow and how does it relate to Azure ML?

---

## 2. Model Registration

### 2.1 Save the trained model
Use joblib to persist the model:

```python
import joblib
joblib.dump(trained_model, "azureml_deployment/model/model.joblib")
```

### 2.2 Register the model
Use the v2 SDK script:
```bash
python azureml_deployment/scripts/register_model.py
```

**Why register models?**
Registration creates a versioned, centralized model registry so you can track lineage, compare versions, and roll back safely.

**Interview Q&A**
- Why does model versioning matter in regulated environments?

---

## 3. Inference Script (`score.py`)

File: `azureml_deployment/src/score.py`

- `init()` loads the model once when the container starts.
- `run()` is called for every request.
- Includes input validation and error handling.

**Interview Q&A**
- How would you handle schema changes in incoming data?

---

## 4. Environment & Deployment

### 4.1 Environment
`azureml_deployment/environment/conda.yaml` defines runtime dependencies.

### 4.2 Deploy to a real-time endpoint (Managed Online Endpoint)
```bash
az ml online-endpoint create --file azureml_deployment/deployment/endpoint.yml
az ml online-deployment create --file azureml_deployment/deployment/deployment.yml --all-traffic
```

### 4.3 ACI vs AKS
- **ACI** is fast and serverless, great for dev/test.
- **AKS** is production-grade Kubernetes with scaling, resilience, and advanced networking.

**Interview Q&A**
- What tradeoffs would you consider when choosing AKS over ACI?

---

## 5. Testing the Endpoint

### 5.1 JSON input format
```json
{"data": [[5.1, 3.5, 1.4, 0.2]]}
```

### 5.2 Example test (Python)
```bash
python azureml_deployment/scripts/invoke_endpoint.py
```

### 5.3 Sample results (example)
```json
{"predictions": [0]}
```

---

## 6. CI/CD Concept (MLOps)

**CI/CD in MLOps** means automating the lifecycle from data checks → training → evaluation → registration → deployment.

**GitHub Actions retraining pipeline outline**
1. Trigger: schedule or data drift alert.
2. Train: run training workflow.
3. Evaluate: compare to baseline.
4. Register: store model with version.
5. Deploy: update endpoint if metrics improve.

**What triggers retraining?**
- Data drift (input distributions shift)
- Performance degradation (accuracy drop)
- Business changes (new products, new regulations)

**What is model drift?**
Model drift is a mismatch between training data patterns and real-world production data.

**Interview Q&A**
- What is model drift and how would you detect it?

---

## 7. Cost & Cleanup

### 7.1 Cleanup
- Delete the endpoint.
- Delete the workspace resource group (if you want to remove all resources).

### 7.2 Estimate monthly cost
Estimate = (vCPU cost/sec + memory cost/sec) * total_seconds.

For a 24/7 endpoint:
```
total_seconds = 60 * 60 * 24 * 30 = 2,592,000
monthly_cost = (vCPU_rate + memory_rate) * total_seconds
```

Get **current regional rates** from the Retail Prices API and plug them in:
```
https://prices.azure.com/api/retail/prices?api-version=2023-01-01-preview&$filter=serviceName eq 'Container Instances' and armRegionName eq 'eastus' and priceType eq 'Consumption'
```

Use Azure Pricing Calculator if you prefer a UI.

**Interview Q&A**
- What are the biggest hidden costs in MLOps pipelines?

---

## 8. Lessons Learned / What I'd Add Next

**Lessons Learned**
- A registry with versioning makes rollbacks safe and auditable.
- Input validation prevents silent inference errors.

**Next Steps**
- Data drift detection and performance monitoring
- A/B testing and canary deployments
- Automated retraining with human approval gates

# Azure ML Random Forest REST API Deployment

This project shows how to deploy a trained **scikit-learn Random Forest classifier** as a **real-time REST API** using **Azure Machine Learning**. It includes step-by-step setup, model registration, deployment, testing, and MLOps concepts that are credible for interview discussion at a financial institution.

---

**Architecture**
```mermaid
flowchart LR
  A["Data (CSV/DB)"] --> B["Train Model (sklearn)"]
  B --> C["Model Registry (Azure ML)"]
  C --> D["Online Endpoint"]
  D --> E["Client App / API Consumer"]
```

---

## 1. Azure Setup (Documented Steps)

### Create Azure for Students account
1. Go to Azure for Students and sign up with your academic email.
2. Verify eligibility and complete identity verification.
3. Confirm that the subscription is created (you will see it in the Azure portal).

### Create Azure ML Workspace
1. In Azure Portal, search for **Azure Machine Learning**.
2. Click **Create** → **Workspace**.
3. Pick subscription, resource group, workspace name, and region.
4. Review and create.

### What is a workspace?
A workspace is the top-level Azure ML resource that organizes **data assets, models, environments, compute, and endpoints**.

### Compute Instance vs Compute Cluster
- **Compute instance**: a single, user-managed VM for interactive development.
- **Compute cluster**: a scalable, multi-node cluster for distributed training and batch jobs.

**Interview Q&A**
- What is the difference between batch inference and real-time inference?
- How would you monitor a deployed model for performance degradation?
- What is MLflow and how does it relate to Azure ML?

---

## 2. Model Registration

### Save model using joblib
See `azureml_deployment/scripts/save_model.py` for a template.

### Register the model
Use the v2 SDK example in `azureml_deployment/scripts/register_model.py`.

**Why register models?**
Model registration gives you a **central, versioned registry** so you can track lineage, compare versions, and safely deploy/rollback.

**Interview Q&A**
- Why does model versioning matter in regulated environments?

---

## 3. Inference Script (`score.py`)

See `azureml_deployment/src/score.py`.

- `init()` loads the model into memory once when the container starts.
- `run()` is called on every request, validates input, and returns predictions.
- Errors are captured and returned as JSON.

**Interview Q&A**
- How would you handle schema changes in incoming data?

---

## 4. Environment & Deployment

### Environment
`azureml_deployment/environment/conda.yaml` defines the dependencies.

### Deploy (Managed Online Endpoint)
```bash
az ml online-endpoint create --file azureml_deployment/deployment/endpoint.yml
az ml online-deployment create --file azureml_deployment/deployment/deployment.yml --all-traffic
```

### ACI vs AKS (when to use which)
- **ACI**: fast, serverless containers for **dev/test** and simple workloads.
- **AKS**: production-grade orchestration with scaling, resilience, and advanced networking.

**Interview Q&A**
- What tradeoffs would you consider when choosing AKS over ACI?

---

## 5. Test the Endpoint

Use `azureml_deployment/scripts/invoke_endpoint.py`.

Example payload:
```json
{"data": [[5.1, 3.5, 1.4, 0.2]]}
```

---

## 6. CI/CD Concept (MLOps)

See `azureml_deployment/docs/azure_ml_deployment_guide.md` for a full explanation.

---

## 7. Cost & Cleanup

See `azureml_deployment/docs/azure_ml_deployment_guide.md` for cost estimate and cleanup steps.

---

## 8. Lessons Learned / Next Steps

**Lessons Learned**
- Clear model lineage reduces deployment risk.
- Input validation at inference prevents silent failures.

**What I'd add next**
- Monitoring (data drift + performance metrics)
- A/B testing and canary rollout
- Automated retraining pipeline

"""
Register the model in Azure ML Model Registry using the v2 SDK.
Requires environment variables:
  AZURE_SUBSCRIPTION_ID
  AZURE_RESOURCE_GROUP
  AZURE_WORKSPACE_NAME
"""
import os

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.identity import DefaultAzureCredential


def register_model(model_path: str, model_name: str, description: str = "") -> None:
    subscription_id = os.getenv("AZURE_SUBSCRIPTION_ID")
    resource_group = os.getenv("AZURE_RESOURCE_GROUP")
    workspace_name = os.getenv("AZURE_WORKSPACE_NAME")

    if not all([subscription_id, resource_group, workspace_name]):
        raise ValueError(
            "Missing one or more required env vars: "
            "AZURE_SUBSCRIPTION_ID, AZURE_RESOURCE_GROUP, AZURE_WORKSPACE_NAME"
        )

    ml_client = MLClient(
        DefaultAzureCredential(),
        subscription_id,
        resource_group,
        workspace_name,
    )

    model = Model(
        path=model_path,
        name=model_name,
        description=description,
        type="custom_model",
    )
    ml_client.models.create_or_update(model)
    print(f"Registered model: {model_name}")


if __name__ == "__main__":
    register_model(
        model_path="../model",
        model_name="rf-classifier",
        description="Random Forest classifier for tabular data",
    )

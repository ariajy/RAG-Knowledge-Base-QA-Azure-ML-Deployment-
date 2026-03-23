import json
import os
import requests


def main() -> None:
    endpoint_url = os.getenv("AZURE_ENDPOINT_URL")
    endpoint_key = os.getenv("AZURE_ENDPOINT_KEY")
    if not endpoint_url or not endpoint_key:
        raise ValueError("Set AZURE_ENDPOINT_URL and AZURE_ENDPOINT_KEY.")

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {endpoint_key}",
    }

    test_payloads = [
        {"data": [[5.1, 3.5, 1.4, 0.2]]},
        {"data": [[6.2, 3.4, 5.4, 2.3]]},
        {"data": [[5.9, 3.0, 5.1, 1.8]]},
        {"data": [[4.7, 3.2, 1.3, 0.2]]},
        {"data": [[6.0, 2.2, 4.0, 1.0]]},
    ]

    for i, payload in enumerate(test_payloads, start=1):
        response = requests.post(endpoint_url, headers=headers, data=json.dumps(payload))
        print(f"Test {i} status: {response.status_code}")
        print(response.text)


if __name__ == "__main__":
    main()

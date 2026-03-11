import instructor
import os
from openai import AzureOpenAI
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv(), override=True)


def check_env():
    required_vars = [
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_VERSION",
        "MODEL_NAME",
    ]
    missing_vars = [var for var in required_vars if var not in os.environ]
    if missing_vars:
        raise EnvironmentError(
            f"Missing required environment variables: {', '.join(missing_vars)}"
        )


def get_client():
    check_env()
    return instructor.from_openai(
        AzureOpenAI(
            api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
        )
    )


client = get_client()

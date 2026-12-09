"""SmartPredict Streamlit dashboard entrypoint.

Architecture: Streamlit → HTTPX Client → FastAPI → SmartPredict Core.
This layer never loads model artifacts or computes predictions.
"""

from __future__ import annotations

import streamlit as st

from dashboard.api_client import SmartPredictApiClient
from dashboard.config import MissingConfigurationError, make_api_client

_PROJECT_DESCRIPTION = (
    "A server-side Streamlit presentation layer for the SmartPredict FastAPI "
    "churn inference service. All predictions pass through FastAPI; no model "
    "artifacts or preprocessing are loaded in this app."
)


@st.cache_resource(
    show_spinner=False,
    on_release=lambda client: client.close(),
)
def get_api_client() -> SmartPredictApiClient:
    """Cache only the reusable HTTPX client; never cache predictions or secrets."""
    return make_api_client()


def main() -> None:
    """Configure app chrome and run multipage navigation."""
    st.set_page_config(
        page_title="SmartPredict",
        page_icon=":material/analytics:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.sidebar.title("SmartPredict")
    st.sidebar.caption("Customer Churn Prediction")
    st.sidebar.divider()
    st.sidebar.markdown(
        "Streamlit → HTTPX Client → FastAPI → SmartPredict Core. "
        "API keys are server-side; no model artifacts are loaded here."
    )
    st.sidebar.divider()

    pages = [
        st.Page(
            "pages/1_Overview.py",
            title="Overview",
            icon=":material/dashboard:",
        ),
        st.Page(
            "pages/2_Customer_Prediction.py",
            title="Customer Prediction",
            icon=":material/person_search:",
        ),
        st.Page(
            "pages/3_Batch_Prediction.py",
            title="Batch Prediction",
            icon=":material/upload_file:",
        ),
        st.Page(
            "pages/4_Model_Information.py",
            title="Model Information",
            icon=":material/model_training:",
        ),
    ]
    navigation = st.navigation(pages)
    navigation.run()


def render_configuration_error(error: MissingConfigurationError) -> None:
    """Render configuration guidance without displaying secret values."""
    st.error(str(error))
    st.info(
        "Set SMARTPREDICT_API_KEY in `.streamlit/secrets.toml` or the "
        "server environment. Never put secrets in page inputs or URLs."
    )


def project_description() -> str:
    """Return static product description."""
    return _PROJECT_DESCRIPTION


if __name__ == "__main__":
    main()

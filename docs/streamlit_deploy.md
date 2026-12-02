# Deploy the Banking 1A demo on Streamlit

[Open the live Banking 1A demo](https://banking-1a-review.streamlit.app/).

The Streamlit edition runs from committed reports and synthetic examples. It shows the blind-test review policies, matching and alternate queue selections, and archived model performance. It starts without a Kaggle download, API credentials, or a model bundle.

## Streamlit Community Cloud

1. Use the public Banking 1A repository if you have GitHub admin access and Streamlit is authorized for the organization. Otherwise, create a public fork you control and clear **Copy the default branch only** so it includes the branch below. [GitHub fork guide](https://docs.github.com/en/pull-requests/how-tos/work-with-forks/fork-a-repo#forking-a-repository)
2. [Open the prefilled Streamlit deploy form](https://share.streamlit.io/deploy?repository=Break-Through-Tech%2FBanking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data&branch=feat%2Ffinal-review-workbench&mainModule=cloud_demo%2Fstreamlit_app.py). For a fork, enter its repository name and branch in the form. You can also start from **Create app** in Community Cloud and enter these values manually.

| Field | Value |
|---|---|
| Repository | `Break-Through-Tech/Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data` or your fork |
| Branch | `feat/final-review-workbench` or the branch containing these files on your fork |
| Main file path | `cloud_demo/streamlit_app.py` |
| Python | 3.12 in **Advanced settings** |

Deploy and share the `.streamlit.app` address Streamlit assigns. The app uses the dependencies next to its entry point. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Dependency discovery](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies)

## Run the same edition from a clone

From the repository root in a Python 3.12 virtual environment:

```sh
python -m pip install -r cloud_demo/requirements.txt
python -m streamlit run cloud_demo/streamlit_app.py
```

Open **Review policy** and confirm the 1% fixed-count comparison shows 868 reviews per ranking and 39.2% versus 16.0% fraud-dollar capture. In **Sample queue**, choose one slot and switch rankings. The first payment should change from DEMO-102 to DEMO-101.

The [local full demo](dashboard.md) adds the frozen-model transaction scorer and batch scoring API.

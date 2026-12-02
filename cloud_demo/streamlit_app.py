"""Public Streamlit walkthrough using archived results and synthetic samples."""

import sys
from pathlib import Path

import streamlit as st

# The package lives under src/ and Cloud opens this script from a fresh checkout.
src = str(Path(__file__).resolve().parents[1] / "src")
if src not in sys.path:
    sys.path.insert(0, src)

from fraud.dashboard_data import ROOT, load_blind_test_archive, load_validation_archive
from fraud.dashboard_review import policy_lab, queue_walkthrough, validation_performance


VIDEO_DOWNLOAD_URL = (
    "https://raw.githubusercontent.com/Break-Through-Tech/"
    "Banking-1A-online-payment-fraud-detection-using-high-dimensional-transaction-data/"
    "258ba22362a4a36f2387f08443a7ef1a523d05ee/docs/demo/banking-1a-demo.mp4"
)


def demo_recording():
    st.subheader("Narrated walkthrough")
    video = ROOT / "docs" / "demo" / "banking-1a-demo.mp4"
    captions = video.with_suffix(".vtt")
    if video.is_file():
        st.video(
            video,
            subtitles={"English": captions} if captions.is_file() else None,
            alt="Banking 1A dashboard walkthrough with model scores and a ranked review queue",
        )
    st.link_button("Download MP4", VIDEO_DOWNLOAD_URL)


def main():
    st.set_page_config(page_title="Banking 1A · Fraud Review", layout="wide")
    st.caption("BANKING 1A  /  BREAK THROUGH TECH AI STUDIO")
    st.title("Payment fraud review")
    st.info("Public walkthrough · Explore archived results and an illustrative review queue. "
            "Live scoring is available through the local dashboard.")

    blind = load_blind_test_archive()
    policy, walkthrough, performance, recording = st.tabs(
        ["Review policy", "Sample queue", "Model performance", "Demo video"]
    )
    with policy:
        policy_lab(blind, ROOT)
    with walkthrough:
        queue_walkthrough(blind)
    with performance:
        validation_performance(load_validation_archive())
    with recording:
        demo_recording()


if __name__ == "__main__":
    main()

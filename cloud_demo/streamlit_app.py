"""Public Streamlit walkthrough using archived results and synthetic samples."""

import sys
from pathlib import Path

import streamlit as st

# The package lives under src/ and Cloud opens this script from a fresh checkout.
src = str(Path(__file__).resolve().parents[1] / "src")
if src not in sys.path:
    sys.path.insert(0, src)

from fraud.dashboard_data import ROOT, load_blind_test_archive, load_validation_archive
from fraud.dashboard_review import app_header, policy_lab, queue_walkthrough, validation_performance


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
        st.download_button("Download MP4", video.read_bytes(), file_name=video.name,
                           mime="video/mp4", on_click="ignore")
    else:
        st.info("The narrated video is unavailable in this checkout.")


def main():
    st.set_page_config(page_title="Banking 1A · Fraud Review", layout="wide")
    app_header(public=True)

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

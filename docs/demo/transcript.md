# Banking 1A Demo Transcript

The walkthrough shows the local Streamlit dashboard and frozen XGBoost API. Transaction examples are synthetic. Policy results are archived IEEE-CIS blind-test aggregates. The narration uses the [Piper LJSpeech voice](https://huggingface.co/rhasspy/piper-voices/raw/main/en/en_US/ljspeech/high/MODEL_CARD).

1. **Same workload.** Banking One A asks a practical question. Which payments should analysts review first? On the blind month, we gave two rankings the same workload. With eight hundred sixty-eight reviews each, expected loss captured thirty-nine point two percent of fraud dollars. Fraud probability captured sixteen percent.
2. **Cutoff drift.** Switch to the frozen cutoff. It caught forty-four point one percent of fraud dollars, but it required nine hundred fifty-three reviews. A daily quota makes this staffing trade-off visible.
3. **Expected-loss queue.** In the sample queue, expected loss puts this six hundred twenty dollar payment first.
4. **Probability queue.** Switch to fraud probability, and a forty-five dollar payment takes the slot. The table shows which payments each ranking selected at the same capacity.
5. **Real scoring.** Now score a synthetic payment with the actual frozen X G Boost model. The calibrated probability is four point four one percent. On this larger payment, that is one hundred thirty-three dollars and fourteen cents of expected loss. It exceeds the cutoff, and Tree Shap lists the model signals that raised the score.
6. **Analyst handoff.** The batch view ranks the payments and exports the selected rows with the ranking, model, and cutoff. The analyst receives a queue sized to the available review slots.

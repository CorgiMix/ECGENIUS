# Product

ECG Guardian reads 12-lead ECGs for 17 findings. When it is sure, it answers alone. When it is not, it sends the ECG to the cardiologist.

- **For:** cardiologists who have more ECGs than time.
- **Main result to report:** the share of ECGs answered alone, and the share of those with a mistake.
- **Research project:** it is a course project (Data Science in Healthcare, Tel Aviv University), not a medical device.
- **Team:** Dan Ben-Ezra, Lauren Albandak, Melea Ohayon.

## Rules

- Fold 10 of PTB-XL is opened once, at the very end.
- Report weak and negative results as clearly as good ones.
- Give every result a 95% confidence interval.
- Do not say that one model is best when the intervals overlap.
- Hermes, the language-model agent, never changes the main result.

# Parkinson's speech pipeline

This project builds a subject-level speech classification pipeline for PD detection from MDVR-KCL audio files.

## Run

```bash
python Parkinsons.py
```

## Notes
- The pipeline uses grouped subject splits so the same subject never appears in both train and test.
- H&Y staging is not fabricated; if no reliable per-file label is found, experiments run in binary mode.
- The default run is a lightweight smoke test that still produces figures and logs under outputs/.

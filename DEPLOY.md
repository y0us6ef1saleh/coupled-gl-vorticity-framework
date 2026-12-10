# Running the interface without Streamlit Cloud limits

Streamlit Community Cloud gives ~1 GB RAM and a shared CPU, and drops idle or long sessions. The solver needs minutes (fast, unswept) to 15–30 min (swept), so live runs there can fail. Options, in order of effort:

1. **Read the precomputed reports** (instant): `boundary_layer_solver/tool/example_outputs/*_report.txt` (the app's "load example" shows the same). These are real runs of the shipped example cases.
2. **Colab** (no deployment): open `notebooks/run_tool_colab.ipynb` in Google Colab, run the cells. More RAM, sessions of hours.
3. **Hugging Face Spaces** (same app, higher limits: ~16 GB RAM, 2 vCPU free): create a Space with SDK "Streamlit", push this repository (`app.py` at root, `requirements.txt` present). Not tested by me; the free CPU is still slow for swept cases.
4. **Your own computer** (no limit): `pip install -r requirements.txt` then `streamlit run app.py` from the repository root.

Run times are those of the solver, not of the interface: moving the interface does not make the solver faster.

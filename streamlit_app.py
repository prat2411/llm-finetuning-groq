"""Demo app. It reads saved results and calls Groq; it never loads the fine-tuned model."""

import os

import pandas as pd
import streamlit as st
from groq import APIError, Groq

import config
from pricer.groq_price import ask_groq
from pricer.parsing import parse_price
from pricer.prompts import build_prompt
from pricer.results import RESULT_FILES, load_json

GITHUB_REPO = "prat2411/LLM-FineTuning-Groq"
COLAB_URL = (
    f"https://colab.research.google.com/github/{GITHUB_REPO}/blob/main/notebooks/colab_train.ipynb"
)
TBD = "TBD after training run"
BLUE, ORANGE = "#257de0", "#f47230"


def get_secret(name: str) -> str:
    """Read a key from .env (laptop) or from Streamlit secrets (cloud)."""
    if os.getenv(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, "")
    except FileNotFoundError:  # no secrets.toml on the laptop, which is fine
        return ""


def show_results(all_results: dict, log: dict | None):
    st.markdown(
        f"A small open model (`{config.BASE_MODEL}`) is fine-tuned with **QLoRA** to predict a "
        "product's price from its title and description. The base model is loaded in 4 bits and "
        "stays frozen; only a small LoRA adapter is trained, on a free Google Colab T4 GPU. "
        "All models below are tested on the same held-out products."
    )
    links = [f"[Colab notebook]({COLAB_URL})"]
    if log:
        links.append(f"[Model on Hugging Face](https://huggingface.co/{log['adapter_repo']})")
    st.markdown(" | ".join(links))

    table, errors = [], {}
    for label, results in all_results.items():
        metrics = results["metrics"] if results else None
        if metrics is None or metrics["mae"] is None:
            table.append({"Model": label, "Average error (MAE)": TBD})
            continue
        errors[label] = metrics["mae"]
        table.append(
            {
                "Model": label,
                "Average error (MAE)": f"${metrics['mae']:.2f}",
                "Median error": f"${metrics['median_abs_error']:.2f}",
                "Within 20%": f"{metrics['pct_within_20']}%",
                "Test items": str(metrics["n_items"]),
                "Skipped": str(metrics["n_skipped"]),
                "Date": results["date"],
            }
        )
    st.subheader("Comparison")
    st.dataframe(pd.DataFrame(table).fillna(""), hide_index=True)

    if errors:
        st.caption("Average error in dollars (lower is better)")
        st.bar_chart(pd.Series(errors, name="MAE ($)"), horizontal=True, color=BLUE, height=200)

    st.subheader("Training loss")
    if log is None:
        st.info(TBD)
        return
    history = pd.DataFrame(log["history"]).set_index("step")
    # Training and validation loss are logged in separate rows, so merge them by step.
    losses = history[["loss", "eval_loss"]].groupby("step").first()
    losses.columns = ["Training loss", "Validation loss"]
    st.line_chart(losses.interpolate(limit_area="inside"), color=[BLUE, ORANGE])


def show_try_it():
    st.caption(
        "Groq baseline model (the fine-tuned adapter runs in the Colab notebook). "
        "The free demo server has no GPU, so it cannot run the fine-tuned model."
    )
    title = st.text_input("Product title", placeholder="Wireless noise cancelling headphones")
    description = st.text_area("Description", placeholder="Bluetooth, 30 hours battery life")
    if not st.button("Estimate price", type="primary"):
        return
    if not title.strip():
        st.warning("Please enter a product title.")
        return
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        st.info("The live demo needs a GROQ_API_KEY. The other tabs work without it.")
        return

    try:
        with st.spinner("Asking the Groq model..."):
            client = Groq(api_key=api_key, max_retries=0)
            answer = ask_groq(client, config.GROQ_MODEL, build_prompt(title, description))
    except APIError:  # wrong key, no connection, server error...
        st.error("The Groq request failed. Please try again later.")
        return

    if answer is None:
        st.warning("The free Groq limit is reached. Please try again later.")
        return
    price = parse_price(answer)
    if price is None:
        st.warning("The model did not answer with a price. Try a longer description.")
    else:
        st.metric(f"Estimate from {config.GROQ_MODEL}", f"${price:,.2f}")


def show_examples(all_results: dict):
    available = {label: r["predictions"] for label, r in all_results.items() if r}
    if not available:
        st.info(TBD)
        return
    first = next(iter(available.values()))[:10]
    table = pd.DataFrame(
        {"Product": [p["title"] for p in first], "True price": [p["true_price"] for p in first]}
    )
    # All result files list the same test items in the same order.
    for label, predictions in available.items():
        table[label] = [p["prediction"] for p in predictions[:10]]
    st.caption("The first 10 test products. An empty cell means the model gave no usable answer.")
    st.dataframe(table.style.format("${:,.2f}", subset=table.columns[1:], na_rep=""), hide_index=True)


st.set_page_config(page_title="Price estimator", page_icon="🏷️")
st.title("Product price estimator")

saved_results = {
    label: load_json(config.RESULTS_DIR / file_name) for file_name, label in RESULT_FILES.items()
}
training_log = load_json(config.RESULTS_DIR / "training_log.json")

results_tab, try_tab, examples_tab = st.tabs(["Results", "Try it", "Examples"])
with results_tab:
    show_results(saved_results, training_log)
with try_tab:
    show_try_it()
with examples_tab:
    show_examples(saved_results)

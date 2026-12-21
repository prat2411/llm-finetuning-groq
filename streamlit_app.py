"""Demo app. It reads saved results and calls Groq; it never loads the fine-tuned model."""

import os
from html import escape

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
BLUE, ORANGE = "#257de0", "#f47230"

EXAMPLES = {
    "Headphones": (
        "Wireless noise cancelling headphones",
        "Over-ear Bluetooth headphones, 30 hours battery life, fast charging, foldable, carry case.",
    ),
    "Desk lamp": (
        "LED desk lamp with USB charging port",
        "Adjustable arm, 5 brightness levels, touch control, black aluminium.",
    ),
    "Cordless drill": (
        "20V cordless drill and driver kit",
        "Two lithium batteries, charger, 30 drill bits and a carrying bag.",
    ),
}


def get_secret(name: str) -> str:
    """Read a key from .env (laptop) or from Streamlit secrets (cloud)."""
    if os.getenv(name):
        return os.environ[name]
    try:
        return st.secrets.get(name, "")
    except FileNotFoundError:  # no secrets.toml on the laptop, which is fine
        return ""


def price_label(title: str, price: str, note: str):
    """Draw the answer as a yellow shelf label."""
    # escape() keeps text typed by a visitor from being read as HTML.
    st.html(
        f"""
        <div style="background:#ffd21f; color:#1c1b19; border-radius:6px; padding:20px 24px;
                    min-height:260px; display:flex; flex-direction:column;
                    justify-content:space-between; overflow-wrap:anywhere;">
          <div style="font-size:1.05rem; font-weight:600; line-height:1.3;">{escape(title[:90])}</div>
          <div style="font-family:'Barlow Condensed',sans-serif; font-weight:700;
                      font-size:4.25rem; line-height:1;">{escape(price)}</div>
          <div style="border-top:2px solid #1c1b19; padding-top:8px; font-size:0.875rem;">
            {escape(note)}</div>
        </div>
        """
    )


def show_results(all_results: dict, log: dict | None):
    # Keep only finished runs, i.e. files that exist and contain an error number.
    metrics = {
        label: r["metrics"]
        for label, r in all_results.items()
        if r and r["metrics"]["mae"] is not None
    }

    st.subheader("Average error per product")
    for column, label in zip(st.columns(len(all_results)), all_results):
        if label not in metrics:
            column.metric(label, "TBD", border=True, height="stretch")
            continue
        delta = None
        if label != "Base model" and "Base model" in metrics:
            delta = f"{metrics[label]['mae'] - metrics['Base model']['mae']:+.2f} vs base model"
        # "inverse": a lower error is better, so a negative change is green.
        column.metric(
            label,
            f"${metrics[label]['mae']:.2f}",
            delta,
            delta_color="inverse",
            border=True,
            height="stretch",
        )

    if metrics:
        st.caption("Mean absolute error (MAE) in US dollars. Lower is better.")
        errors = pd.Series({label: m["mae"] for label, m in metrics.items()}, name="MAE ($)")
        st.bar_chart(errors, horizontal=True, color=BLUE, height=200)
        table = [
            {
                "Model": label,
                "Average error (MAE)": f"${m['mae']:.2f}",
                "Median error": f"${m['median_abs_error']:.2f}",
                "Within 20%": f"{m['pct_within_20']}%",
                "Test items": str(m["n_items"]),
                "Skipped": str(m["n_skipped"]),
                "Date": all_results[label]["date"],
            }
            for label, m in metrics.items()
        ]
        st.dataframe(pd.DataFrame(table), hide_index=True)
    else:
        st.info("The training run has not been done yet. The numbers will appear here after it.")

    st.subheader("How the fine-tuning works")
    st.markdown(
        f"`{config.BASE_MODEL}` learns to predict a price from a title and a description with "
        "**QLoRA**: the base model is loaded in 4 bits and stays frozen, and only a small LoRA "
        "adapter is trained, on a free Google Colab T4 GPU. All models are tested on the same "
        "products, which are never used in training."
    )

    if log is None:
        return
    st.subheader("Training loss")
    history = pd.DataFrame(log["history"]).set_index("step")
    # Training and validation loss are logged in separate rows, so merge them by step.
    losses = history[["loss", "eval_loss"]].groupby("step").first()
    losses.columns = ["Training loss", "Validation loss"]
    st.line_chart(
        losses.interpolate(limit_area="inside"), color=[BLUE, ORANGE], x_label="Training step"
    )


def fill_example():
    """Copy the chosen example into the two input fields."""
    if st.session_state.example:
        st.session_state.title, st.session_state.description = EXAMPLES[st.session_state.example]


def show_try_it():
    st.pills("Start from an example", list(EXAMPLES), key="example", on_change=fill_example)
    form, label = st.columns(2, gap="large")
    with form:
        title = st.text_input("Product title", key="title")
        description = st.text_area("Description", key="description", height=120)
        clicked = st.button("Estimate price", type="primary", width="stretch")
        price = estimate_price(title, description) if clicked else None
    with label:
        note = f"Estimated by {config.GROQ_MODEL} on Groq" if price else "No estimate yet"
        price_label(title or "Your product", price or "$ –", note)

    st.caption(
        "Groq baseline model (the fine-tuned adapter runs in the Colab notebook). "
        "The free demo server has no GPU, so it cannot run the fine-tuned model."
    )


def estimate_price(title: str, description: str) -> str | None:
    """Return a price like "$45.00", or show a message and return None."""
    if not title.strip():
        st.warning("Please enter a product title.")
        return None
    api_key = get_secret("GROQ_API_KEY")
    if not api_key:
        st.info("The live demo needs a GROQ_API_KEY. The other tabs work without it.")
        return None

    try:
        with st.spinner("Asking the Groq model..."):
            client = Groq(api_key=api_key, max_retries=0)
            answer = ask_groq(client, config.GROQ_MODEL, build_prompt(title, description))
    except APIError:  # wrong key, no connection, server error...
        st.error("The Groq request failed. Please try again later.")
        return None

    if answer is None:
        st.warning("The free Groq limit is reached. Please try again later.")
        return None
    price = parse_price(answer)
    if price is None:
        st.warning("The model did not answer with a price. Try a longer description.")
        return None
    return f"${price:,.2f}"

def show_examples(all_results: dict):
    available = {label: r["predictions"] for label, r in all_results.items() if r}
    if not available:
        st.info("Predictions for 10 test products will appear here after the training run.")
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
st.title("What does it cost?")
st.markdown("Can a small language model learn to guess a product's price from its description?")

saved_results = {
    label: load_json(config.RESULTS_DIR / file_name) for file_name, label in RESULT_FILES.items()
}
training_log = load_json(config.RESULTS_DIR / "training_log.json")

with st.container(horizontal=True):
    st.link_button("GitHub", f"https://github.com/{GITHUB_REPO}")
    st.link_button("Colab notebook", COLAB_URL)
    if training_log:
        st.link_button("Model on Hugging Face", f"https://huggingface.co/{training_log['adapter_repo']}")

results_tab, try_tab, examples_tab = st.tabs(["Results", "Try it", "Examples"])
with results_tab:
    show_results(saved_results, training_log)
with try_tab:
    show_try_it()
with examples_tab:
    show_examples(saved_results)

import os

import streamlit as st

from agent import run_agent
from retriever import PolicyRetriever
import tools as biz_tools

st.set_page_config(page_title="Cedar Valley Community Bank — Dispute Resolution Assistant", page_icon="🏦", layout="wide")

DEFAULT_ANTHROPIC_MODEL = "claude-haiku-4-5"
DEFAULT_OLLAMA_MODEL = "llama3.1"

SAMPLE_PROMPTS = [
    "Customer Priya Sharma says she was charged twice for the same Amazon order. Transaction TXN1002 looks like a duplicate of TXN1001.",
    "Customer Wei Chen (CUST005) doesn't recognize two charges, TXN1007 and TXN1008, from merchants he's never heard of. He filed this dispute on 2026-06-14.",
    "Customer Daniel Osei (CUST002) cancelled his StreamFlix subscription but was billed again on transaction TXN1004.",
    "Customer James Whitfield used the ATM (TXN1006) and only received $150 in cash out of the $200 his account was debited for. He reported it on 2026-07-05.",
]

# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------


@st.cache_resource
def get_retriever():
    return PolicyRetriever()


retriever = get_retriever()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

if "display_messages" not in st.session_state:
    st.session_state.display_messages = []  # list of {role, content, trace?}
if "api_conversation" not in st.session_state:
    st.session_state.api_conversation = []  # Anthropic-format messages
if "pending_prompt" not in st.session_state:
    st.session_state.pending_prompt = None

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Setup")
    provider = st.radio(
        "Model provider",
        options=["anthropic", "ollama"],
        format_func=lambda p: "Anthropic API (cloud)" if p == "anthropic" else "Ollama (local, no API key)",
        help="Ollama needs to be installed and running locally, with a tool-calling model pulled (e.g. `ollama pull llama3.1`).",
    )

    # Reset the running conversation if the provider changes, since the two
    # providers use different message formats internally.
    if st.session_state.get("_last_provider") not in (None, provider):
        st.session_state.display_messages = []
        st.session_state.api_conversation = []
    st.session_state["_last_provider"] = provider

    api_key = ""
    ollama_host = ""
    if provider == "anthropic":
        api_key = st.text_input(
            "Anthropic API key",
            value=os.environ.get("ANTHROPIC_API_KEY", ""),
            type="password",
            help="Read from the ANTHROPIC_API_KEY environment variable by default. Never stored anywhere except this session.",
        )
        model = st.text_input("Model", value=DEFAULT_ANTHROPIC_MODEL, help="Any valid Claude model string your account can access.")
    else:
        st.caption("Make sure `ollama serve` is running and the model below has been pulled.")
        model = st.text_input("Model", value=DEFAULT_OLLAMA_MODEL, help="e.g. llama3.1, qwen2.5, mistral-nemo — must support tool calling.")
        ollama_host = st.text_input(
            "Ollama host (optional)",
            value=os.environ.get("OLLAMA_HOST", ""),
            placeholder="http://localhost:11434",
            help="Leave blank to use Ollama's default local address.",
        )

    ready_to_chat = bool(api_key) if provider == "anthropic" else True

    st.divider()
    st.subheader("💡 Try a sample dispute")
    for i, prompt in enumerate(SAMPLE_PROMPTS):
        if st.button(prompt[:70] + ("…" if len(prompt) > 70 else ""), key=f"sample_{i}", use_container_width=True):
            st.session_state.pending_prompt = prompt

    st.divider()
    if st.button("🗑️ Reset conversation", use_container_width=True):
        st.session_state.display_messages = []
        st.session_state.api_conversation = []
        st.session_state.pending_prompt = None
        st.rerun()

    st.divider()
    with st.expander("📄 Sample transactions in the demo DB"):
        st.dataframe(biz_tools.list_all_transactions(), use_container_width=True, hide_index=True)

    with st.expander("📚 Policy knowledge base files"):
        for fname in sorted(os.listdir(os.path.join(os.path.dirname(__file__), "data", "policies"))):
            st.markdown(f"- `{fname}`")

# ---------------------------------------------------------------------------
# Main layout
# ---------------------------------------------------------------------------

st.title("🏦 Cedar Valley Community Bank — Dispute Resolution Assistant")
st.caption(
    "Agentic RAG demo — retrieves Cedar Valley Community Bank policy (Regulation E, chargeback codes, "
    "escalation rules) and looks up real transaction/dispute-history data before drafting a "
    "recommendation. Local demo data only — no real customer data, no auth. "
    "All outputs are recommendations for human sign-off, not final decisions."
)

if not ready_to_chat:
    st.info(
        "Enter an Anthropic API key in the sidebar to start (or set the ANTHROPIC_API_KEY "
        "environment variable before launching Streamlit) — or switch the provider to "
        "Ollama in the sidebar to run entirely locally with no API key.",
        icon="🔑",
    )

# Render chat history
for msg in st.session_state.display_messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("trace"):
            with st.expander("🔍 Agent reasoning trace (tool calls made)", expanded=False):
                for step_num, step in enumerate(msg["trace"], start=1):
                    st.markdown(f"**Step {step_num}: `{step['tool']}`**")
                    st.code(str(step["input"]), language="python")
                    st.markdown("Result:")
                    st.code(str(step["output"])[:2000], language="python")

# Chat input
user_input = st.chat_input("Describe the customer's dispute…", disabled=not ready_to_chat)
if st.session_state.pending_prompt and not user_input:
    user_input = st.session_state.pending_prompt
    st.session_state.pending_prompt = None

if user_input and ready_to_chat:
    st.session_state.display_messages.append({"role": "user", "content": user_input})
    st.session_state.api_conversation.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Searching policy, looking up records, and reasoning…"):
            try:
                final_text, updated_conversation, trace = run_agent(
                    provider=provider,
                    model=model,
                    conversation=st.session_state.api_conversation,
                    retriever=retriever,
                    api_key=api_key,
                    ollama_host=ollama_host or None,
                )
                st.session_state.api_conversation = updated_conversation
            except Exception as e:  # noqa: BLE001
                final_text = f"⚠️ Error calling the model: {e}"
                trace = []

        st.markdown(final_text)
        if trace:
            with st.expander("🔍 Agent reasoning trace (tool calls made)", expanded=True):
                for step_num, step in enumerate(trace, start=1):
                    st.markdown(f"**Step {step_num}: `{step['tool']}`**")
                    st.code(str(step["input"]), language="python")
                    st.markdown("Result:")
                    st.code(str(step["output"])[:2000], language="python")

    st.session_state.display_messages.append(
        {"role": "assistant", "content": final_text, "trace": trace}
    )

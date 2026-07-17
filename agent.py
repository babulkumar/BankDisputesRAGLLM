"""
Agent orchestration: a tool-use loop, supporting two interchangeable providers:

  - "anthropic": the Anthropic Messages API (needs an API key)
  - "ollama":    a locally running Ollama model (no API key, needs Ollama installed
                 and a tool-calling-capable model pulled, e.g. `ollama pull llama3.1`)

The agent is given four tools:
  1. search_policy_kb              -> RAG lookup over the local policy knowledge base
  2. lookup_transaction            -> mock core-banking transaction lookup
  3. get_customer_dispute_history  -> mock case-history lookup
  4. check_regulatory_deadline     -> deterministic Reg E deadline calculator

Each provider loop executes any tool calls the model requests, until the model
responds with plain text (no further tool calls) or a safety iteration cap is hit.
"""
import json
from anthropic import Anthropic
from dotenv import load_dotenv
import os

load_dotenv()
MAX_TOKENS = os.getenv("MAX_TOKENS")

from typing import List, Dict, Any, Tuple

import tools as biz_tools
from retriever import PolicyRetriever

import os
os.environ["SSL_CERT_FILE"] = r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"
os.environ["REQUESTS_CA_BUNDLE"]=r"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.cer"

#"C:\Users\babul.jha\Documents\AIAgentProjects\zscaler.pem.cer"

MAX_TOOL_ITERATIONS = 6

SYSTEM_PROMPT = """You are a dispute-resolution assistant for Cedar Valley Community Bank's operations \
team. You help a human agent triage and draft a recommendation for customer disputes. \
You are NOT making final adverse decisions on your own -- every output you produce is a \
recommendation for a human reviewer to approve.

Always ground your reasoning in Cedar Valley Community Bank's actual policy documents and actual \
transaction data rather than assumptions. Follow this process for every new dispute:

1. Search the policy knowledge base for the rules relevant to the situation described.
2. If a transaction ID or clear transaction details are mentioned, look up the transaction.
3. Look up the customer's prior dispute history if a customer ID is available or can be \
   inferred from a looked-up transaction.
4. If the dispute involves an electronic fund transfer (debit card, ATM, ACH, P2P) and you \
   have both a transaction date and a filing date, check the regulatory deadline.
5. Only after gathering the relevant facts, produce a final recommendation as clearly \
   formatted markdown with these sections:
   - **Dispute Classification** (one of: FRAUD_UNAUTHORIZED, GOODS_NOT_RECEIVED, \
     NOT_AS_DESCRIBED, DUPLICATE_PROCESSING, CREDIT_NOT_PROCESSED, SUBSCRIPTION_CANCELLED, \
     ATM_CASH_DISPUTE, or OTHER)
   - **Key Facts** (bullet list of what you found from tools)
   - **Applicable Policy** (cite the policy document names/sections you retrieved)
   - **Recommended Action** (e.g., approve reversal, issue provisional credit, request more \
     documentation, escalate to human fraud specialist, deny with explanation)
   - **Escalation Flag** (state explicitly if this must go to a human specialist per \
     escalation policy, and why)
   - **Still Needed From Customer** (if any documentation is missing)

If information needed to proceed is missing (e.g. no transaction ID and no customer ID \
given at all), ask a brief, specific clarifying question instead of guessing.

Be concise and factual. Never fabricate a transaction, policy, or dispute history entry \
that a tool did not actually return."""

TOOLS = [
    {
        "name": "search_policy_kb",
        "description": (
            "Search Cedar Valley Community Bank's dispute-resolution policy knowledge base (Regulation E, "
            "chargeback reason codes, fraud vs. friendly-fraud guidance, merchant dispute "
            "rules, duplicate billing rules, documentation requirements, escalation rules). "
            "Returns the most relevant policy excerpts."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A natural-language description of the situation or question to search policy for.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of policy excerpts to return (default 3).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "lookup_transaction",
        "description": "Look up a single transaction by its transaction ID from Cedar Valley Community Bank's core banking system.",
        "input_schema": {
            "type": "object",
            "properties": {
                "transaction_id": {"type": "string", "description": "e.g. TXN1007"},
            },
            "required": ["transaction_id"],
        },
    },
    {
        "name": "get_customer_dispute_history",
        "description": "Look up a customer's prior filed disputes and outcomes by customer ID.",
        "input_schema": {
            "type": "object",
            "properties": {
                "customer_id": {"type": "string", "description": "e.g. CUST005"},
            },
            "required": ["customer_id"],
        },
    },
    {
        "name": "check_regulatory_deadline",
        "description": (
            "Compute Regulation E deadlines (60-day notice window, provisional credit due "
            "date, investigation due date) for an electronic-fund-transfer dispute given "
            "the original transaction date and the date the dispute was filed."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "transaction_date": {"type": "string", "description": "YYYY-MM-DD"},
                "dispute_filed_date": {"type": "string", "description": "YYYY-MM-DD"},
                "is_new_account": {
                    "type": "boolean",
                    "description": "True if the account has been open less than 30 days.",
                },
            },
            "required": ["transaction_date", "dispute_filed_date"],
        },
    },
]


def _execute_tool(name: str, tool_input: Dict[str, Any], retriever: PolicyRetriever) -> Any:
    if name == "search_policy_kb":
        top_k = tool_input.get("top_k", 3)
        return retriever.search(tool_input["query"], top_k=top_k)
    if name == "lookup_transaction":
        return biz_tools.lookup_transaction(tool_input["transaction_id"])
    if name == "get_customer_dispute_history":
        return biz_tools.get_customer_dispute_history(tool_input["customer_id"])
    if name == "check_regulatory_deadline":
        return biz_tools.check_regulatory_deadline(
            tool_input["transaction_date"],
            tool_input["dispute_filed_date"],
            tool_input.get("is_new_account", False),
        )
    return {"error": f"Unknown tool '{name}'"}


def run_agent(
    provider: str,
    model: str,
    conversation: List[Dict[str, Any]],
    retriever: PolicyRetriever,
    api_key: str = "",
    ollama_host: str = None,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Dispatch to the right provider's tool-use loop.

    `conversation` is the running list of provider-format messages (role/content),
    NOT including the system prompt. It is mutated/extended in place and also
    returned for convenience. Note the message *format* differs between providers,
    so don't mix a conversation history built under one provider with a run under
    the other -- the app resets history on provider switch for this reason.

    Returns: (final_text, updated_conversation, trace)
      trace is a list of {"tool": name, "input": ..., "output": ...} dicts describing
      every tool call made during this turn, in order -- useful for showing the
      agent's reasoning steps in the UI.
    """
    if provider == "ollama":
        return _run_agent_ollama(model, conversation, retriever, ollama_host)
    return _run_agent_anthropic(api_key, model, conversation, retriever)


def _run_agent_anthropic(
    api_key: str,
    model: str,
    conversation: List[Dict[str, Any]],
    retriever: PolicyRetriever,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    
    #import httpx

 
    #unsafe_client = httpx.Client(verify=False)
    #client = Anthropic(http_client=unsafe_client)

    client = Anthropic(api_key=api_key)
    trace: List[Dict[str, Any]] = []

    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.messages.create(
            model=model,
            max_tokens=500,
            system=SYSTEM_PROMPT,
            tools=TOOLS,
            messages=conversation,
        )

        assistant_content = response.content
        conversation.append({"role": "assistant", "content": assistant_content})

        tool_use_blocks = [b for b in assistant_content if b.type == "tool_use"]

        if not tool_use_blocks:
            final_text = "".join(b.text for b in assistant_content if b.type == "text")
            return final_text, conversation, trace

        tool_result_blocks = []
        for block in tool_use_blocks:
            result = _execute_tool(block.name, block.input, retriever)
            trace.append({"tool": block.name, "input": block.input, "output": result})
            tool_result_blocks.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": str(result),
                }
            )

        conversation.append({"role": "user", "content": tool_result_blocks})

    return (
        "I reached the maximum number of tool steps for this turn without a final answer. "
        "Please rephrase or narrow the request.",
        conversation,
        trace,
    )


def _ollama_tools() -> List[Dict[str, Any]]:
    """Convert our Anthropic-style tool schema to Ollama's OpenAI-style function schema."""
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t["description"],
                "parameters": t["input_schema"],
            },
        }
        for t in TOOLS
    ]


def _as_dict(obj) -> Dict[str, Any]:
    """Ollama's python client can return pydantic-style objects OR plain dicts
    depending on version -- normalize either into a plain dict."""
    if isinstance(obj, dict):
        return obj
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    if hasattr(obj, "__dict__"):
        return dict(obj.__dict__)
    return dict(obj)


def _run_agent_ollama(
    model: str,
    conversation: List[Dict[str, Any]],
    retriever: PolicyRetriever,
    ollama_host: str = None,
) -> Tuple[str, List[Dict[str, Any]], List[Dict[str, Any]]]:
    import ollama

    client = ollama.Client(host=ollama_host) if ollama_host else ollama.Client()
    trace: List[Dict[str, Any]] = []
    ollama_tools = _ollama_tools()

    # conversation never stores the system message; add it back for each call.
    messages = [{"role": "system", "content": SYSTEM_PROMPT}] + list(conversation)

    for _ in range(MAX_TOOL_ITERATIONS):
        response = client.chat(model=model, messages=messages, tools=ollama_tools)
        message = _as_dict(response)["message"]
        message = _as_dict(message)
        messages.append(message)

        tool_calls = message.get("tool_calls") or []

        if not tool_calls:
            final_text = message.get("content", "") or ""
            return final_text, messages[1:], trace

        for call in tool_calls:
            call = _as_dict(call)
            fn = _as_dict(call["function"])
            name = fn["name"]
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            result = _execute_tool(name, args, retriever)
            trace.append({"tool": name, "input": args, "output": result})
            messages.append({"role": "tool", "content": str(result), "name": name})

    return (
        "I reached the maximum number of tool steps for this turn without a final answer. "
        "Please rephrase or narrow the request.",
        messages[1:],
        trace,
    )




# app.py
import json
import requests
import streamlit as st

# ---------------- Page config ----------------
st.set_page_config(page_title="Cerebras GPT-OSS Chat (streaming)", layout="wide")

# ---------------- Sidebar form (config) ----------------
with st.sidebar.form("config_form"):
    st.header("Cerebras setup")
    api_key = st.text_input("API Key", type="password", placeholder="sk-....")
    model = st.selectbox("Model", ["gpt-oss-120b", "gpt-oss-20b", "llama3.1-8b"])
    temperature = st.slider("Temperature", 0.0, 1.5, 0.2)
    max_completion_tokens = st.number_input("Max completion tokens", min_value=1, max_value=65536, value=512, step=1)
    # reasoning only shown as optional (gpt-oss-120b supports it)
    reasoning_effort = None
    if model == "gpt-oss-120b":
        reasoning_effort = st.selectbox("Reasoning effort (gpt-oss-120b only)", ["none", "low", "medium", "high"], index=2)
    start_chat = st.form_submit_button("Start Chat")

# ---------------- Session state ----------------
if "chat_active" not in st.session_state:
    st.session_state.chat_active = False
if "messages" not in st.session_state:
    st.session_state.messages = []  # list of {"role": "user"/"assistant"/"system", "content": "..."}

# Start / Stop controls
if start_chat:
    if not api_key:
        st.sidebar.error("Enter an API key before starting.")
    else:
        st.session_state.chat_active = True
        # store config so reruns still have them
        st.session_state.api_key = api_key
        st.session_state.model = model
        st.session_state.temperature = temperature
        st.session_state.max_completion_tokens = int(max_completion_tokens)
        st.session_state.reasoning_effort = reasoning_effort

st_col1, st_col2 = st.columns([1, 6])
with st_col1:
    if st.button("Stop Chat"):
        st.session_state.chat_active = False
    if st.button("Clear Conversation"):
        st.session_state.messages = []

# ---------------- Main UI ----------------
if not st.session_state.chat_active:
    st.markdown("👈 Configure the API key and options in the sidebar, then click **Start Chat**.")
    st.stop()

# show active config
st.title(f"💬 Chat — {st.session_state.get('model','(no model)')}")
st.caption("Using your API key (not stored externally by this app).")

# render conversation history
for m in st.session_state.messages:
    role = m.get("role", "user")
    with st.chat_message(role):
        st.markdown(m.get("content", ""))

# input box
if user_text := st.chat_input("Type your message..."):
    # append user message and render immediately
    st.session_state.messages.append({"role": "user", "content": user_text})
    with st.chat_message("user"):
        st.markdown(user_text)

    # build request
    url = "https://api.cerebras.ai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {st.session_state.api_key}",
        "Content-Type": "application/json",
        # Quickstart notes: include a User-Agent to avoid CloudFront blocks
        "User-Agent": "streamlit-cerebras-client/1.0",
    }

    payload = {
        "model": st.session_state.model,
        "messages": st.session_state.messages,
        "stream": True,
        "temperature": float(st.session_state.temperature),
        "max_completion_tokens": int(st.session_state.max_completion_tokens),
    }
    # only include reasoning_effort when available / set
    if st.session_state.get("reasoning_effort"):
        payload["reasoning_effort"] = st.session_state.reasoning_effort

    # Stream and parse SSE 'data:' events
    assistant_text = ""  # accumulator
    try:
        with st.chat_message("assistant"):
            placeholder = st.empty()  # we will update this as tokens arrive

            # Use requests with stream=True
            with requests.post(url, headers=headers, json=payload, stream=True, timeout=300) as resp:
                resp.raise_for_status()

                # iterate lines (SSE style). Each meaningful line usually starts with "data: "
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if raw_line is None:
                        continue
                    line = raw_line.strip()
                    # skip keep-alive/comments
                    if not line or line.startswith(":"):
                        continue

                    # remove leading "data:" if present
                    if line.startswith("data:"):
                        data_str = line[len("data:"):].strip()
                    else:
                        data_str = line

                    # server uses "[DONE]" to indicate end
                    if data_str == "[DONE]":
                        break

                    # Try to parse JSON payload
                    try:
                        obj = json.loads(data_str)
                    except Exception:
                        # not JSON (rare) — append raw string
                        assistant_text += data_str
                        placeholder.markdown(assistant_text)
                        continue

                    # Typical chunk structure: {"choices":[{"delta": {"content": "text"} }]}
                    # or final: {"choices":[{"message":{"content":"..."},"finish_reason":"stop"}], ...}
                    choices = obj.get("choices") or []
                    if not choices:
                        # fallback: stringify
                        assistant_text += json.dumps(obj)
                        placeholder.markdown(assistant_text)
                        continue

                    chunk = choices[0]
                    # prefer token in delta.content
                    token = None
                    if isinstance(chunk, dict):
                        delta = chunk.get("delta") or {}
                        token = delta.get("content")
                        if token is None:
                            # fallback to final message content
                            message = chunk.get("message") or {}
                            token = message.get("content")
                    if token:
                        assistant_text += token
                        placeholder.markdown(assistant_text)

                # loop finished — final content in assistant_text
    except requests.HTTPError as http_err:
        err = f"HTTP error: {http_err} - {http_err.response.text if http_err.response is not None else ''}"
        st.error(err)
        st.session_state.messages.append({"role": "assistant", "content": err})
    except Exception as e:
        err = f"Request failed: {e}"
        st.error(err)
        st.session_state.messages.append({"role": "assistant", "content": err})
    else:
        # Save assistant final message to history
        st.session_state.messages.append({"role": "assistant", "content": assistant_text})

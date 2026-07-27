import streamlit as st
import requests

API_URL = "http://127.0.0.1:8000/ask"

st.set_page_config(
    page_title="Offline Newspaper RAG",
    page_icon="📰",
    layout="wide"
)

st.title("Offline Newspaper RAG")

st.write("Ask questions from your newspaper PDF")

question = st.text_input(
    "Ask a question from the newspaper PDF:"
)

if st.button("Ask"):

    if not question.strip():
        st.warning("Please enter a question.")

    else:

        with st.spinner("Searching newspaper content..."):

            try:
                # Ignore any system proxy settings
                session = requests.Session()
                session.trust_env = False

                response = session.post(
                    API_URL,
                    json={
                        "question": question
                    },
                    timeout=60
                )

                response.raise_for_status()

                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                st.subheader("Confidence")
                st.write(f"{result['confidence']}%")

                st.subheader("Grounding Gate")
                st.json(result["grounding_gate"])

                st.subheader("Hallucination Check")
                st.json(result["hallucination_check"])

                st.subheader("Sources")

                for source in result["sources"]:

                    st.markdown(
                        f"**Page {source['page']} | Chunk {source['chunk_id']} | Score {source['score']:.4f}**"
                    )

                    st.write(source["text"][:1000])

                    st.divider()

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FastAPI server. Start FastAPI first."
                )

            except requests.exceptions.Timeout:
                st.error(
                    "Request timed out."
                )

            except Exception as e:
                st.error(
                    f"Error: {str(e)}"
                )
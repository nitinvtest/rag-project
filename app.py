import os
import streamlit as st
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# Page config
st.set_page_config(
    page_title="Java Interview Bot",
    page_icon="☕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .stChatMessage {
        padding: 1rem;
        border-radius: 0.5rem;
        margin: 0.5rem 0;
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.title("⚙️ Settings")
    st.write("---")
    
    api_key = st.text_input("Enter your Groq API Key", type="password")
    model_choice = st.selectbox(
        "Choose Model",
        [
            "groq/compound-mini",
            "groq/compound",
            "qwen/qwen3.6-27b",
            "openai/gpt-oss-20b",
        ]
    )
    temperature = st.slider("Response Temperature", 0.0, 1.0, 0.1)
    num_results = st.slider("Number of sources to retrieve", 1, 5, 3)
    
    st.write("---")
    st.info("💡 Tip: Higher temperature = more creative answers. Lower = more focused.")

# Title
st.title("☕ Java Interview Q&A Bot")
st.subheader("Ask anything about Java from your PDF")

# Load vectorstore and embeddings
@st.cache_resource
def load_vectorstore():
    """Load FAISS vectorstore (cached to avoid reloading)"""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.load_local(
        "java_interview_faiss", # Changed from D:\ path to relative path
        embeddings,
        allow_dangerous_deserialization=True
    )
    return vectorstore

# Initialize LLM
def load_llm(api_key, temp, selected_model):
    if not api_key:
        return None
    os.environ["GROQ_API_KEY"] = api_key
    # Pass the selected_model variable instead of hardcoding
    return ChatGroq(model=selected_model, temperature=temp)


# Main logic
if not api_key:
    st.warning("⚠️ Please enter your Groq API Key in the sidebar to get started.")
else:
    try:
        # Load resources
        vectorstore = load_vectorstore()
        llm = load_llm(api_key, temperature, model_choice) # Pass the model_choice here

        
        # Chat container
        st.write("---")
        
        # Initialize session state for chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []
        
        # Display chat history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Input
        user_query = st.chat_input("Ask a Java question...")
        
        if user_query:
            # Add user message to history
            st.session_state.messages.append({"role": "user", "content": user_query})
            
            # Display user message
            with st.chat_message("user"):
                st.markdown(user_query)
            
            # Generate answer
            with st.chat_message("assistant"):
                with st.spinner("🔍 Searching knowledge base..."):
                    # Retrieve documents
                    results = vectorstore.similarity_search(user_query, k=num_results)
                    context = "\n\n".join([doc.page_content for doc in results])
                    
                    # Create prompt
                    prompt = f"""You are a helpful Java interview assistant.
Answer the question ONLY from the context below.
If the answer is not in the context, say "I couldn't find this in the document."

Context:
{context}

Question:
{user_query}
"""
                    
                    # Get response
                    response = llm.invoke(prompt)
                    answer = response.content
                    
                    # Display answer
                    st.markdown(answer)
                    
                    # Add to history
                    st.session_state.messages.append({"role": "assistant", "content": answer})
                    
                    # Show sources in expandable section
                    with st.expander("📚 View Sources"):
                        for i, doc in enumerate(results, 1):
                            st.write(f"**Source {i}:**")
                            st.text(doc.page_content[:300] + "...")
                            st.divider()
    
    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
        st.info("Make sure your FAISS vectorstore exists at: `D:\\rag-project\\java_interview_faiss`")

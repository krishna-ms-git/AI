from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
import gradio as gr
import uuid


#Load the HR Policy PDF document
print("Loading PDF...")
loader = PyPDFLoader("C:\\Users\\Dell\\Downloads\\HR-Policy.pdf")
documents = loader.load()
print(f"PDF loaded: {len(documents)} pages")

#split the document into smaller chunks for better processing
print("Splitting documents into chunks...")
text_splitter = RecursiveCharacterTextSplitter (
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", " ", ""]
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks")

#Create a Chroma vector store from the document chunks

print("Initializing Chroma vector store...")
vector_store = Chroma(
    embedding_function=OllamaEmbeddings(model="qwen3-embedding"),
    persist_directory="HR-Policy-chroma_db",
    collection_name="HR-Policy-chroma_collection"
)


# Only add documents if the collection appears empty.
# Try a few access patterns depending on the Chroma/LangChain wrapper available.
count = 0
try:
    if hasattr(vector_store, "_collection") and hasattr(vector_store._collection, "count"):
        count = int(vector_store._collection.count())
    elif hasattr(vector_store, "get") and callable(getattr(vector_store, "get")):
        info = vector_store.get()
        if isinstance(info, dict):
            if "ids" in info and info.get("ids") is not None:
                count = len(info.get("ids"))
            elif "documents" in info and info.get("documents") is not None:
                count = len(info.get("documents"))
except Exception:
    count = 0

if count == 0:
    print(f"Adding {len(chunks)} documents to vector store (this may take a few minutes)...")
    vector_store.add_documents(chunks)
    print("Documents added successfully!")
else:
    print(f"Vector store already contains {count} documents; skipping add_documents.")

# Create a retriever from the vector store for RAG-style lookups.
# Use as_retriever when available; otherwise fall back to similarity_search.
retriever = None
try:
    if hasattr(vector_store, "as_retriever"):
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    elif hasattr(vector_store, "as_retriever") is False and hasattr(vector_store, "similarity_search"):
        # keep retriever as None and rely on similarity_search in helper below
        retriever = None
except Exception:
    retriever = None

def get_relevant_docs(query, k=4):
    """Return a list of relevant Document-like objects for a query."""
    if retriever is not None:
        try:
            return retriever.get_relevant_documents(query)
        except Exception:
            pass
    # fallback
    if hasattr(vector_store, "similarity_search"):
        try:
            return vector_store.similarity_search(query, k=k)
        except Exception:
            return []
    return []

HR_CONTEXT_KEYWORDS = {
    "hr", "human resources", "policy", "work", "hours", "daily", "schedule",
    "shift", "leave", "attendance", "employee", "employment", "conduct",
    "harassment", "discipline", "benefits", "payroll", "vacation", "termination",
    "recruitment", "hiring", "resignation", "remote work", "work from home",
    "overtime", "compensation"
}

def should_use_context(question: str) -> bool:
    """Return True only when the user question is likely related to HR policy context."""
    lower = question.lower()
    return any(keyword in lower for keyword in HR_CONTEXT_KEYWORDS)

#Initialize in-memory chat history
store = {}

def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


#Function to handle user input and generate responses with session management
def chat_bot(user_input, history_state,session_id):
    #check for empty question
    if not user_input or user_input.strip() == "":
        error_message = "Please enter a valid question."
        if history_state is None:
            history_state = []
        history_state.append((user_input, error_message))
        return error_message, history_state, session_id
    
    #Setup llam3.2 with Ollama with selected temperature
    llm = ChatOllama(
        model="llama3.2:latest"
    )
    
    # Retrieve relevant chunks from the vector store and build context
    use_context = should_use_context(user_input)
    docs = get_relevant_docs(user_input, k=4) if use_context else []
    context = "\n\n".join([
        (getattr(d, "page_content", None) or getattr(d, "content", str(d)))
        for d in docs
    ]) if docs else ""

    #Create a prompt template that includes retrieved context only when relevant
    prompt = ChatPromptTemplate(    
        messages = [
            ("system", "You are a helpful assistant called ZenBot. Use the retrieved context only if it is directly relevant to the user's question. If the context is unrelated, ignore it and answer the question based only on your knowledge."),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{context_section}Question: {question_input}\n\nAnswer:" )        
        ]
    )

    if context:
        context_section = f"Context:\n{context}\n\n"
    else:
        context_section = ""
    
    #Setup the chain with message history        
    chain = RunnableWithMessageHistory(
        runnable=prompt | llm,
        get_session_history=get_session_history,
        input_messages_key="question_input",
        history_messages_key="chat_history"
    )
    
    #Process valid input
    session_id = str(session_id)  # Ensure session ID is a string
    response = chain.invoke(
        {"question_input": user_input, "context": context, "context_section": context_section}, 
        config={"configurable": {"session_id": session_id}}
    )
    formatted_response = response.content if hasattr(response, 'content') else str(response)
    
    if history_state is None:
        history_state = []
    history_state.append((user_input, formatted_response))
    
    return formatted_response, history_state, session_id, context

#Function to clear the chat history for a given session
def clear_history(session_id):
    if session_id in store:
        store[session_id].clear()

    # Reset the UI state and create a fresh session for the next chat.
    return None, str(uuid.uuid4()), "", ""

#Setup gradio interface
with gr.Blocks() as demo:
    gr.Markdown("## Hi There, How can I help you?")
    history_state = gr.State(value=None)
    session_id = gr.State(value=str(uuid.uuid4()))
    question_input = gr.Textbox(label="Ask your question here", placeholder="Type your question and press submit")
    answer_output = gr.Textbox(label="Answer",interactive=False)
    context_output = gr.Textbox(label="Retrieved Context", interactive=False)
    
    with gr.Row():
        submit_button = gr.Button("Submit")
        clear_button = gr.Button("Clear History")

    submit_button.click(
        fn=chat_bot,
        inputs=[question_input, history_state, session_id],
        outputs=[answer_output,history_state, session_id, context_output]
    )

    clear_button.click(
        fn=clear_history,
        inputs=[session_id],
        outputs=[history_state, session_id, answer_output, question_input]
    )

#launch the gradio interface
print("Launching Gradio interface...")
demo.launch()
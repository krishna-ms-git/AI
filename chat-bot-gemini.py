#from langchain_ollama import ChatOllama
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import gradio as gr
from dotenv import load_dotenv
import uuid

#Setup llam3.2 with Ollama
#llm = ChatOllama(    model="llama3.2:latest", temperature=0.8)

load_dotenv(override=True)

#Setup googleGemini
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash-lite",
    temperature=0.7,
)

#Create a prompt template
prompt = ChatPromptTemplate(    
    messages = [
        ("system", "You are a helpful assistant called ZenBot, with greetings 'Hi I am Krishna's AI assistant, How can I help you? Answer questions in a best way'"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question_input}")        
    ]
)

#Initialize in-memory chat history
store = {}

def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]
    
#chain = prompt | llm
        
chain = RunnableWithMessageHistory(
    runnable=prompt | llm,
    get_session_history=get_session_history,
    input_messages_key="question_input",
    history_messages_key="chat_history"
)

# #Function to ask questions to the bot and get answers
# def chat_with_zen_bot(question):
#     response = chain.invoke({"question": question})
#     if question.strip() == "":
#         return "Please enter a valid question."
#     return response.content

def chat_bot(question_input, history_state,session_id=str(uuid.uuid4())):
    session_id = str(session_id)  # Ensure session ID is a string
    response = chain.invoke(
        {"question_input": question_input}, 
        config={"configurable": {"session_id": session_id}}
    ).content
    
    if question_input.strip() == "":
        return "Please enter a valid question.", history_state
    
    if history_state is None:
        history_state = []
    history_state.append((question_input, response))
    
    return history_state, history_state, session_id


#Setup gradio interface

with gr.Blocks() as demo:
    gr.Markdown("## Hi There, How can I help you?")
    history_state = gr.State(value=None)
    session_id = gr.State(value=str(uuid.uuid4()))
    question_input = gr.Textbox(label="Ask your question here")
    answer_output = gr.Textbox(label="Answer",interactive=False)
    submit_button = gr.Button("Submit")

    submit_button.click(
        fn=chat_bot,
        inputs=[question_input, history_state, session_id],
        outputs=[answer_output,history_state, session_id]
    )

#launch the gradio interface
demo.launch()
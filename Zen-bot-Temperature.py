from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
import gradio as gr
import uuid


#Initialize in-memory chat history
store = {}

def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]


#Function to handle user input and generate responses with session management
def chat_bot(user_input, history_state,session_id,temperature):
    #check for empty question
    if not user_input or user_input.strip() == "":
        error_message = "Please enter a valid question."
        if history_state is None:
            history_state = []
        history_state.append((user_input, error_message))
        return error_message, history_state, session_id
    
    #Setup llam3.2 with Ollama with selected temperature
    llm = ChatOllama(
        model="llama3.2:latest",
        temperature=temperature
    )
    
    #Create a prompt template
    prompt = ChatPromptTemplate(    
        messages = [
            ("system", "You are a helpful assistant called ZenBot, with greetings 'Hi I am Krishna's AI assistant, How can I help you? Answer questions in a best way'"),
            MessagesPlaceholder(variable_name="chat_history"),
            ("human", "{question_input}")        
        ]
    )
    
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
        {"question_input": user_input}, 
        config={"configurable": {"session_id": session_id}}
    )
    formatted_response = response.content if hasattr(response, 'content') else str(response)
    
    if history_state is None:
        history_state = []
    history_state.append((user_input, formatted_response))
    
    return formatted_response, history_state, session_id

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
    temperature_slider = gr.Slider(
        label="Temperature", 
        minimum=0.0, 
        maximum=1.0, 
        value=0.7, 
        step=0.1
    )
    
    with gr.Row():
        submit_button = gr.Button("Submit")
        clear_button = gr.Button("Clear History")

    submit_button.click(
        fn=chat_bot,
        inputs=[question_input, history_state, session_id, temperature_slider],
        outputs=[answer_output,history_state, session_id]
    )

    clear_button.click(
        fn=clear_history,
        inputs=[session_id],
        outputs=[history_state, session_id, answer_output, question_input]
    )

#launch the gradio interface
demo.launch()
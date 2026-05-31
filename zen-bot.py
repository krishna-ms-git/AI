from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
import gradio as gr

#Setup llam3.2 with Ollama
llm = ChatOllama(
    model="llama3.2:latest",
    temperature=0.7
)

#Create a prompt template
prompt = ChatPromptTemplate(
    
    messages = [
        ("system", "You are a helpful assistant called Zen-Bot, answer questions in a best way"),
        ("human", "{question}")        
    ]
)

chain = prompt | llm

#Function to ask questions to the bot and get answers
def chat_with_zen_bot(question):
    response = chain.invoke({"question": question})
    if question.strip() == "":
        return "Please enter a valid question."
    return response.content

#Setup gradio interface

with gr.Blocks() as demo:
    gr.Markdown("## Hi There, How can I help you?")
    question_input = gr.Textbox(label="Ask your question here")
    answer_output = gr.Textbox(label="Answer",interactive=False)
    submit_button = gr.Button("Submit")

    submit_button.click(
        fn=chat_with_zen_bot,
        inputs=question_input,
        outputs=answer_output
    )

#launch the gradio interface
demo.launch()
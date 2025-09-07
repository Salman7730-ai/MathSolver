import streamlit as st
from langchain_groq import ChatGroq
from langchain.chains import LLMMathChain, LLMChain
from langchain.prompts import PromptTemplate
from langchain_community.utilities import WikipediaAPIWrapper
from langchain.agents.agent_types import AgentType
from langchain.agents import Tool, initialize_agent
from langchain_community.callbacks.streamlit import StreamlitCallbackHandler

st.set_page_config(page_title="Text to Math Problem Solver and Data Search Assistant")
st.title("Text To Math Problem Solver Using Google Gemma 2!")

groq_api_key = st.sidebar.text_input(label="Groq API Key", type="password")

if not groq_api_key:
    st.info("Please add your API key")
    st.stop()

LLM = ChatGroq(model="Gemma2-9b-It", groq_api_key=groq_api_key)

# Wikipedia Search Tool
wikipedia_wrapper = WikipediaAPIWrapper()
wikipedia_tool = Tool(
    name="Wikipedia Search",
    func=wikipedia_wrapper.run,
    description="A tool for searching Wikipedia to answer general knowledge questions.",
)

# Math Problem Solver
math_chain = LLMMathChain.from_llm(llm=LLM)
calculator = Tool(
    name="Calculator",
    func=math_chain.run,
    description="A tool for solving mathematical expressions and equations.",
)

# Reasoning & Math Solver Prompt
prompt_template = PromptTemplate(
    input_variables=["question"],
    template="""
You are an AI agent specialized in solving mathematical problems.
Logically arrive at the solution and provide a detailed explanation, formatted point-wise.

Question: {question}

Answer:
"""
)

chain = LLMChain(llm=LLM, prompt=prompt_template)

reasoning_tool = Tool(
    name="Reasoning Tool",
    func=chain.run,
    description="A tool for answering logical and reasoning-based questions.",
)

# Initialize Assistant Agent
assistant_agent = initialize_agent(
    tools=[wikipedia_tool, calculator, reasoning_tool],
    llm=LLM,
    agent=AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    verbose=False,
    handle_parsing_errors=True
)

# Initialize Chat History
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role": "assistant", "content": "Hi, I am a Math chatbot. I can help you solve math problems!"}
    ]

# Display Previous Messages
for msg in st.session_state["messages"]:
    st.chat_message(msg["role"]).write(msg["content"])

# User Input
question = st.text_area("Enter your math problem or query:")

if st.button("Find My Answer"):
    if question:
        with st.spinner("Generating response..."):
            st.session_state.messages.append({"role": "user", "content": question})
            st.chat_message("user").write(question)

            # Streamlit Callback Handler
            st_cb = StreamlitCallbackHandler(st.container(), expand_new_thoughts=False)

            # Invoke Assistant
            response = assistant_agent.invoke({"input": question})

            # Store and Display Response
            st.session_state.messages.append({"role": "assistant", "content": response})
            st.chat_message("assistant").write(response)

            st.write("### Response:")
            st.success(response['output'])
    else:
        st.warning("Please enter a question.")

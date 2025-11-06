# uv add streamlit langchain-mcp-adapters langgraph

import streamlit as st
import asyncio

from langchain_ollama import ChatOllama

# Create server parameters for stdio connection
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools

# use only when you are using langchain and langgraph v0.3
from langchain.agents import create_agent
## use following agent if you are using langchain v1
# from langchain.agents import create_agent

# Make sure to update to the full absolute path to your server.py file
server_params = StdioServerParameters(
    command="uv",
    args=["--directory",
            "C:\\Users\\i7tuf\\Downloads\\laxmimerit MCP-Mastery-with-Langchain\\",
            "run",
            "server.py"])

st.title(":brain: Streamlit App for MCP RAG with Ollama LLM")
st.write("LEARN LLM @ KGP Talkie: https://www.youtube.com/kgptalkie")

# model = OllamaLLM(model="phi3:latest", base_url="http://localhost:11434/", format="json")
model = ChatOllama(
    model="qwen3:1.7b", 
    base_url="http://localhost:11434/", 
    validate_model_on_init=True)

llm = model.bind_tools([])

# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state['chat_history'] = []

with st.form("llm-form"):
    text = st.text_area("Enter your question here.")
    submit = st.form_submit_button("Submit")
    new_chat = st.form_submit_button("New Chat")
    debug_info = st.checkbox("Show Debug Info")

async def generate_response_async(user_message):
    """Async function to generate response using MCP tools"""
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize the connection
            await session.initialize()

            # Get tools
            tools = await load_mcp_tools(session)
            
            # Create and run the agent
            agent = create_agent(llm, tools)
            
            
            try:
                st.write("### Debug Info: Preparing Ollama call")
                st.write(f"Model: {model.model}")
                st.write(f"Base URL: {model.base_url}")
                st.write(f"User Message: {user_message[:300]}")

                agent_response = await agent.ainvoke({
                    "messages": [{"role": "user", "content": user_message}]
                })

                st.write("### Raw Agent Response Object:")
                st.json(agent_response if isinstance(agent_response, dict) else str(agent_response))

                response = None
                if isinstance(agent_response, dict):
                    messages = agent_response.get("messages", [])
                    if messages:
                        last_msg = messages[-1]
                        # If it's a LangChain Message object
                        if hasattr(last_msg, "content"):
                            response = last_msg.content
                        else:
                            # If it's a dict-like fallback
                            response = last_msg.get("content", None)
                else:
                    # In some cases, `agent_response` is directly an AIMessage
                    if hasattr(agent_response, "content"):
                        response = agent_response.content
                    else:
                        response = str(agent_response)

                return response or "No response generated."

            except Exception as e:
                import traceback
                st.error("### ❌ Ollama Chat Failed")
                st.code(traceback.format_exc())
                raise



            st.write(agent_response)
            if debug_info:
                st.write("### Debug - Agent Response")
                st.write(agent_response)
            
            response = agent_response.get('messages')[-1].content
            return response

def generate_response(user_message):
    """Synchronous wrapper for the async function"""
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    
    return loop.run_until_complete(generate_response_async(user_message))

# Handle form submission
if submit and text:
    with st.spinner("Generating response..."):
        try:
            response = generate_response(text)
            st.session_state['chat_history'].append({'user': text, 'assistant': response})
            st.success("Response generated successfully!")
        except Exception as e:
            st.error(f"Error generating response: {str(e)}")

# Handle new chat button
if new_chat:
    st.session_state['chat_history'] = []
    st.success("Chat history cleared!")

# Display chat history
if st.session_state['chat_history']:
    st.write('## Chat History')
    for chat in reversed(st.session_state['chat_history']):
        st.write(f"**:adult: User**: {chat['user']}")
        st.write(f"**:brain: Assistant**: {chat['assistant']}")
        st.write("---")

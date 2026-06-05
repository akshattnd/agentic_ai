import os
import getpass
from langchain_groq import ChatGroq
from dotenv import load_dotenv
from tools import tools
from pydantic import BaseModel
from typing import Optional, Annotated
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from langchain_core.runnables import RunnableConfig
from langgraph.store.base import BaseStore
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

load_dotenv()
from prompts import (
    prompt_template,
    user_summary_prompt,
    agent_summary_prompt
)

if not os.environ.get("GROQ_API_KEY"):
     os.environ["GROQ_API_KEY"] = getpass.getpass("Enter API key for Groq: ")

llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    temperature=0,
    max_tokens=None,
    timeout=None,
    max_retries=2,
)

tool_node = ToolNode(tools)
llm_with_tools = llm.bind_tools(tools)
chain = prompt_template | llm_with_tools
user_summary_chain = user_summary_prompt | llm
agent_summary_chain = agent_summary_prompt | llm

class State(BaseModel):
    # Messages have the type "list". The `add_messages` function
    # in the annotation defines how this state key should be updated
    # (in this case, it appends messages to the list, rather than overwriting them)
    messages: Annotated[list, add_messages]
    language: Optional[str] = None
    flights: Optional[str] = None
    hotels: Optional[str] = None
    activities: Optional[str] = None
    weather: Optional[str] = None

graph_builder = StateGraph(State)
user_summary_namespace="User's Summary"
agent_summary_namespace="Agent's Summary"

def llm_call(state: State, config: RunnableConfig, *, store: BaseStore):
    # Get the user id from the config
    user_id = config["configurable"]["user_id"]
    # Namespace the memory
    user_namespace = (user_id, user_summary_namespace)
    # Get the summary from the store
    user_summary = store.search(user_namespace)
    # Concatenate the memories
    user_summary_str = concatenate_memories(user_summary)
    # Get the agent summary from the store
    agent_summary = store.search((user_id, agent_summary_namespace))
    # Concatenate the memories
    agent_summary_str = concatenate_memories(agent_summary)
    print("\n")
    print(state.messages)
    new_messages=chain.invoke(
        {
            "messages": state.messages, 
            "language": state.language, 
            "user_summary": user_summary_str, 
            "agent_summary": agent_summary_str,
            "flights": state.flights,
            "hotels": state.hotels,
            "activities": state.activities,
            "weather": state.weather
        })
    return {"messages": [new_messages]}

def concatenate_memories(items):
    return "\n".join(
        item.dict()["value"]["memory"]
        for item in items
        if "memory" in item.dict().get("value", {})
    )

def update_user_memory(state: State, config: RunnableConfig, *, store: BaseStore):
    # Get the user id from the config
    user_id = config["configurable"]["user_id"]
    # Namespace the memory
    namespace = (user_id, user_summary_namespace)
    # Create a new memory ID
    memory_id = f"{user_id}-summary"
    # fetch previous summary
    prev_summary=store.search(namespace)
    # concatenate previous summary
    prev_summary_str = concatenate_memories(prev_summary)
    # get human messages
    human_messages = [msg for msg in state.messages if isinstance(msg, HumanMessage)]
    # generate new summary
    memory = user_summary_chain.invoke({"messages": human_messages, "summary": prev_summary_str})
    memory_text = memory.content if hasattr(memory, "content") else memory
    print("\n")
    print("User Summary:")
    print(memory_text)
    # store new summary inside namespace and InMemoryStore.
    store.put(namespace, memory_id, {"memory": memory_text})

def update_agent_memory(state: State, config: RunnableConfig, *, store: BaseStore):
    # Get the user id from the config
    user_id = config["configurable"]["user_id"]
    # Namespace the memory
    namespace = (user_id, agent_summary_namespace)
    # Summarize the conversation
    # Create a new memory ID
    memory_id = f"{user_id}-agent-summary"
    # We create a new memory
    prev_summary=store.search(namespace)
    prev_summary_str = concatenate_memories(prev_summary)
    memory = agent_summary_chain.invoke({"messages": state.messages, "agent_summary": prev_summary_str})
    memory_text = memory.content if hasattr(memory, "content") else memory
    print("\n")
    print("Agent Summary:")
    print(memory_text)
    store.put(namespace, memory_id, {"memory": memory_text})

def go_to(state: State):
    messages = state.messages
    last_message = messages[-1]
    if last_message.tool_calls:
        return "tools"
    return ["update_user_memory", "update_agent_memory"]


#Add nodes
graph_builder.add_node("llm_call", llm_call)
graph_builder.add_node("tools", tool_node)
graph_builder.add_node("update_user_memory", update_user_memory)
graph_builder.add_node("update_agent_memory", update_agent_memory)

#Add edges
graph_builder.add_edge(START, "llm_call")
graph_builder.add_conditional_edges(
    "llm_call", 
    go_to, 
    ["tools", "update_user_memory", "update_agent_memory"]
)
graph_builder.add_edge("tools", "llm_call")
graph_builder.add_edge("update_user_memory", END)
graph_builder.add_edge("update_agent_memory", END)

memory=InMemorySaver()
in_memory_store = InMemoryStore()
graph = graph_builder.compile(checkpointer=memory, store=in_memory_store)

config = {"configurable": {"thread_id": "1", "user_id": "1"}}
config_2 = {"configurable": {"thread_id": "2", "user_id": "1"}}

response = graph.invoke({ "messages": [
    HumanMessage(content="My name is Varun"),
], "language": "English"}, config=config)

response = graph.invoke({ "messages": [
    HumanMessage(content="Hi, how are you? Do you remember my name"),
], "language": "English"}, config=config_2)

for message in response["messages"]:
    print(message.content)

# response = graph.invoke({ "messages": [
#     HumanMessage(content="Hi can you tell me about the weather in bali from 25th July 2025 to 30th July 2025?"),
# ], "language": "English"}, config=config)

# for message in response["messages"]:
#     print(message.content)

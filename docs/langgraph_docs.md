# LangGraph Documentation

## Introduction

LangGraph is a library for building stateful, multi-actor applications with LLMs, built on top of (and intended to be used with) LangChain. It extends the LangChain Expression Language with the ability to coordinate multiple chains (or actors) across multiple steps of computation in a cyclic manner.

LangGraph is inspired by Pregel and Apache Beam. The public interface draws inspiration from NetworkX.

## Key Concepts

### StateGraph

The main abstraction in LangGraph is the `StateGraph`. This is a graph that you can add nodes and edges to, and then compile into a runnable.

```python
from langgraph.graph import StateGraph, END
from typing import TypedDict

class AgentState(TypedDict):
    messages: list
    next: str

workflow = StateGraph(AgentState)
```

### Nodes

Nodes are functions (or runnables) that take a state and return an updated state:

```python
def my_node(state: AgentState) -> AgentState:
    # process state
    return {"messages": state["messages"] + ["new message"]}

workflow.add_node("my_node", my_node)
```

### Edges

Edges connect nodes and define the flow:

```python
# Simple edge
workflow.add_edge("node_a", "node_b")

# Edge from START
from langgraph.graph import START
workflow.add_edge(START, "first_node")

# Edge to END
workflow.add_edge("last_node", END)
```

### Conditional Edges

Conditional edges route to different nodes based on state:

```python
def route_function(state: AgentState) -> str:
    if state["some_condition"]:
        return "node_a"
    else:
        return "node_b"

workflow.add_conditional_edges(
    "decision_node",       # source node
    route_function,        # function that returns next node name
    {
        "node_a": "node_a",   # mapping of return values to node names
        "node_b": "node_b",
    }
)
```

## Building a Simple Agent

```python
from langgraph.graph import StateGraph, END, START
from typing import TypedDict, Annotated
import operator

class State(TypedDict):
    messages: Annotated[list, operator.add]

def call_model(state: State):
    response = model.invoke(state["messages"])
    return {"messages": [response]}

def should_continue(state: State):
    if state["messages"][-1].tool_calls:
        return "tools"
    return END

workflow = StateGraph(State)
workflow.add_node("agent", call_model)
workflow.add_edge(START, "agent")
workflow.add_conditional_edges("agent", should_continue)

app = workflow.compile()
```

## Checkpointing and Persistence

LangGraph supports checkpointing to persist state between runs:

```python
from langgraph.checkpoint.memory import MemorySaver

memory = MemorySaver()
app = workflow.compile(checkpointer=memory)

# Use thread_id for persistent sessions
config = {"configurable": {"thread_id": "user_123"}}
result = app.invoke({"messages": [...]}, config)
```

## Streaming

LangGraph supports streaming output:

```python
for chunk in app.stream({"messages": [HumanMessage("hello")]}):
    for key, value in chunk.items():
        print(f"Node: {key}")
        print(f"Value: {value}")
```

## RAG with LangGraph

Example self-corrective RAG pattern:

```python
from typing import TypedDict, List
from langchain_core.documents import Document

class RAGState(TypedDict):
    question: str
    retrieved_docs: List[Document]
    relevant_docs: List[Document]
    answer: str
    retries: int

def retrieve(state: RAGState) -> RAGState:
    docs = vectorstore.similarity_search(state["question"])
    return {**state, "retrieved_docs": docs}

def grade_documents(state: RAGState) -> RAGState:
    relevant = [d for d in state["retrieved_docs"] if is_relevant(d, state["question"])]
    return {**state, "relevant_docs": relevant}

def route_after_grading(state: RAGState) -> str:
    if state["relevant_docs"]:
        return "generate"
    elif state["retries"] < 2:
        return "rewrite"
    return "fallback"
```

## Prebuilt Components

LangGraph provides prebuilt agents:

```python
from langgraph.prebuilt import create_react_agent

agent = create_react_agent(model, tools)
result = agent.invoke({"messages": [HumanMessage("what is the weather?")]})
```

## Error Handling

Nodes can raise exceptions; use interrupt_before and interrupt_after for human-in-the-loop:

```python
app = workflow.compile(interrupt_before=["sensitive_node"])
```

## Multi-Agent Systems

LangGraph supports hierarchical and collaborative multi-agent patterns using the `Command` primitive to transfer control between agents.

```python
from langgraph.types import Command

def supervisor(state):
    # decide which agent to call
    return Command(goto="research_agent", update={"task": "..."})
```

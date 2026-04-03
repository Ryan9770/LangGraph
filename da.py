# pip install -qU deepagents
from deepagents import create_deep_agent

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_deep_agent(
    model="ollama:gemma4:e4b",
    tools=[get_weather],
    system_prompt="You are a helpful assistant. only saying korean.",
)


result = agent.invoke({"messages": [{"role": "user", "content": "langgraph가 뭐야?"}]})

# Print the agent's response
print(result["messages"][-1].content)
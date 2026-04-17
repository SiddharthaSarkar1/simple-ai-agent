from langgraph.prebuilt import create_react_agent          # ✅ moved here in v1.x
from langchain_classic.chains import LLMMathChain          # ✅ moved to langchain-classic
from langchain_core.tools import Tool                       # ✅ Tool lives in langchain-core
from langchain_community.tools import DuckDuckGoSearchRun  # ✅ free search, no API key
from langchain_mistralai import ChatMistralAI

import os
from dotenv import load_dotenv

load_dotenv()

# LLM
llm = ChatMistralAI(model="mistral-small-2506", temperature=0)

# Tool 1: Web Search (DuckDuckGo — free, no API key needed)
search_tool = DuckDuckGoSearchRun()

# Tool 2: Math
math_chain = LLMMathChain.from_llm(llm=llm, verbose=True)
math_tool = Tool(
    name="Calculator",
    func=math_chain.run,
    description="Useful for math questions. Input should be a math expression or word problem.",
)

tools = [search_tool, math_tool]

# Agent — langgraph's create_react_agent does NOT need a separate prompt or AgentExecutor
agent = create_react_agent(model=llm, tools=tools)

# Run
response = agent.invoke({
    "messages": [{"role": "user", "content": "What is the capital of India? What about the population of India?"}]
})

# Print the final AI message
print(response["messages"][-1].content)
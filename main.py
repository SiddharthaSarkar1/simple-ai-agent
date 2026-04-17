from langgraph.prebuilt import create_react_agent
from langchain_community.agent_toolkits.load_tools import load_tools
from langchain_mistralai import ChatMistralAI

import os
from dotenv import load_dotenv

load_dotenv()

#llm
llm = ChatMistralAI(model="mistral-small-2506", temperature=0)

#tools
tools = load_tools(["serpapi", "llm-math"], llm=llm)

#agent
agent = create_react_agent(llm, tools)

#agent executor
response = agent.invoke({
    "messages": [{"role": "user", "content": "What is the capital of India? What about the population of India?"}]
})

print(response)
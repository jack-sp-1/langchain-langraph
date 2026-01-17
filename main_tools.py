from typing import List
#function/tool calling
#structured  output from llm(model) to call a function/tool with  its arguments
#well structured output from llm
#not all llm support function calling
#structured and reliable integration (json output, schema strict, easy parsing)
#opaque reasonsing process(all things are internal)
#who do we blame
#name, description, input_schema of  type object and properties.
#switching models is easy
#react agent--> prompt is required, llm aCts as a reasoning engine. llm output is action and action_input which langchain to parse
#full control and full details are with react
#bind_tools-> to bind the tool to the llm
#tool_calls ->which tools to call
#create_tool_calling_agent -> any model
#reasoning goes to function calling


#scratch format_scratchpad import format_log_to_str is gone as tools do not provide observations
#reactsingleinputoutputparser --> regex it will not give output in the form of output parser but json only
#agentacrion,agentfinish --> not required intool calling , as all things we are getting from tool response, if empty then we will recieve as it is
#prompt template --> shifting responsibility of getting the correct tool from agent to llm
#render_text -> description of tools
#stop arguemnt is also removed as it was used for hallucinations, we do not need in tool calling

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, ToolMessage  
from langchain.tools import tool, BaseTool
from langchain_openai import ChatOpenAI

from callbacks import AgentCallbackHandler

load_dotenv()

#humanmessage -> aimessage ->toolmessage -> aimessage -->branching


@tool
def get_text_length(text: str) -> int:
    """Returns the length of a text by characters"""
    print(f"get_text_length enter with {text=}")
    text = text.strip("'\n").strip(
        '"'
    )  # stripping away non alphabetic characters just in case

    return len(text)


def find_tool_by_name(tools: List[BaseTool], tool_name: str) -> BaseTool:
    for tool in tools:
        if tool.name == tool_name:
            return tool
    raise ValueError(f"Tool wtih name {tool_name} not found")


if __name__ == "__main__":
    print("Hello LangChain Tools (.bind_tools)!")
    tools = [get_text_length]

    llm = ChatOpenAI(
        temperature=0,
        callbacks=[AgentCallbackHandler()],
    )
    llm_with_tools = llm.bind_tools(tools) #langchain tools with tools it prepares tools schema information

    # Start conversation
    messages = [HumanMessage(content="What is the length of the word: DOG")]  #agent_scratchpad this one for tools calling

    while True:
        ai_message = llm_with_tools.invoke(messages)

        # If the model decides to call tools, execute them and return results
        tool_calls = getattr(ai_message, "tool_calls", None) or []  #tool_calls is a special field if it is empty then it is result
        if len(tool_calls) > 0:
            messages.append(ai_message)
            for tool_call in tool_calls:
                # tool_call is typically a dict with keys: id, type, name, args
                tool_name = tool_call.get("name")
                tool_args = tool_call.get("args", {})
                tool_call_id = tool_call.get("id")

                tool_to_use = find_tool_by_name(tools, tool_name)  #structured_tool
                observation = tool_to_use.invoke(tool_args)  
                print(f"observation={observation}")

                messages.append(
                    ToolMessage(content=str(observation), tool_call_id=tool_call_id)
                )
            # Continue loop to allow the model to use the observations
            continue

        # No tool calls -> final answer
        print(type(ai_message))  #<class 'langchain_core.messages.ai.AIMessage'>
        print(ai_message.content)
        break
    
    
    ############
    '''
    ***Prompt to LLM was:***
Human: What is the length of the word: DOG
*********
***LLM Response:***

*********
get_text_length enter with text='DOG'
observation=3
***Prompt to LLM was:***
Human: What is the length of the word: DOG
AI: [{'name': 'get_text_length', 'args': {'text': 'DOG'}, 'id': 'call_EpkZ30NHy8JgfEkg2T2dTeFH', 'type': 'tool_call'}]
Tool: 3
*********
***LLM Response:***
The length of the word "DOG" is 3 characters.
*********
<class 'langchain_core.messages.ai.AIMessage'>
The length of the word "DOG" is 3 characters.
'''
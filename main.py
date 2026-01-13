#agentexecutor  ---fancy while  loop ..which has got information of the llms and tools. if llms says to  run tool again , it  runs
#it also interprets  which is the best tool to run


from dotenv import load_dotenv
load_dotenv()
from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.tools.render import render_text_description
from langchain_classic.agents.output_parsers import ReActSingleInputOutputParser
from typing  import List
from typing import TypedDict, Annotated, List, Union
from langchain_core.agents import AgentAction, AgentFinish
from langchain_classic.agents.format_scratchpad import format_log_to_str

@tool
def get_length(text:str)->int:
    """returns the length  of the text by number of characters"""
    print(f"value coming  is {text=}")
    return len(text.strip("\n").strip('"'))#stripping non alphabetic characters

def find_tool(tools:List[tool],tool_name:str):
    for tool in tools:
        if tool.name ==tool_name:
            return tool
    raise ValueError("issue in tools")
def new_func(intermediate_steps, agent_step, observation):
    intermediate_steps.append((agent_step,observation))
    #agent action is an langchain object , llm does not understand

if __name__=='__main__':
    #main()
    #print(get_length("dog"))
    tools = [get_length]
    template = """
Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought: {agent_scratchpad}
"""
    
    #agentexecutor --prompts+tools->llm  , llm response which tool to run, llm decides which tool to use , 
    #respnse + 
    
    
    prompt = PromptTemplate.from_template(template=template).partial(tools=render_text_description(tools),
                                                                 tool_names=', '.join([t.name for t in tools]))

    llm = ChatOpenAI(temperature = 0,stop = ["\nObservation"])    #stop is different based on models.
    intermediate_steps = []
    agent = ({"input":lambda x:x["input"],"agent_scratchpad":lambda x:format_log_to_str(x["agent_scratchpad"])}
    |prompt|
    llm|
    ReActSingleInputOutputParser())   #( to understand what is going on in the chain)
    #llm output till this moment 
    #res=agent.invoke({"input":"what is the text length of  'DOG' in characters?"})
    ##print(res)
    #content="I should use the get_length function to determine the length of the text.\nAction: get_length\nAction Input: 'DOG'" additional_kwargs={'refusal': None} response_metadata={'token_usage': {'completion_tokens': 28, 'prompt_tokens': 162, 'total_tokens': 190, 'completion_tokens_details': {'accepted_prediction_tokens': 0, 'audio_tokens': 0, 'reasoning_tokens': 0, 'rejected_prediction_tokens': 0}, 'prompt_tokens_details': {'audio_tokens': 0, 'cached_tokens': 0}}, 'model_provider': 'openai', 'model_name': 'gpt-3.5-turbo-0125', 'system_fingerprint': None, 'id': 'chatcmpl-Cxcue59HqGXWIDIqyDt7MGUQvsOuT', 'service_tier': 'default', 'finish_reason': 'stop', 'logprobs': None} id='lc_run--019bb880-34d0-70a0-8cab-7bc228d00570-0' usage_metadata={'input_tokens': 162, 'output_tokens': 28, 'total_tokens': 190, 'input_token_details': {'audio': 0, 'cache_read': 0}, 'output_token_details': {'audio': 0, 'reasoning': 0}}
    #above is this is the  output of parser
    ##this  output will be fed and given as structured  output
    
    #new_res = res|ReActSingleInputOutputParser() #
    #TypeError: Expected a Runnable, callable or dict.Instead got an unsupported type: <class 'langchain_core.messages.ai.AIMessage'>


     #print(new_res)
    #\nAction: get_length\nAction Input:'DOG'  #after using parser below
    #tool='get_length' tool_input="'DOG'" log="I should use the get_length function to determine the length of the text 'DOG'.\nAction: get_length\nAction Input: 'DOG'"
    
    agent_step:Union[AgentAction,AgentFinish]=agent.invoke(
        {"input":"what is the text length of  DOG in characters?",
         "agent_scratchpad":intermediate_steps})
    print(agent_step)
    
    if isinstance(agent_step,AgentAction):
        tool_name = agent_step.tool
        tool_to_use = find_tool(tools,tool_name)
        tool_input = agent_step.tool_input
        
        observation = tool_to_use.func(str(tool_input))
        print(f"observation is {observation}")  #after the tool execution
        
        #now use the observarion
        new_func(intermediate_steps, agent_step, observation)
    
    agent_step:Union[AgentAction,AgentFinish]=agent.invoke(
        {"input":"what is the text length of  DOG in characters?",
         "agent_scratchpad":intermediate_steps})
    print(agent_step)
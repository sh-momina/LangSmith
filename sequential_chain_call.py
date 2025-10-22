from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
import os

# setting project name here, this will override the one given in .env file and create a seperate project for this one 
os.environ["LANGCHAIN_PROJECT"] = "Sequential_chain"

load_dotenv()

prompt1 = PromptTemplate(
    template='Generate a short report on {topic}',
    input_variables=['topic']
)

prompt2 = PromptTemplate(
    template='Generate a 5 pointer summary from the following text \n {text}',
    input_variables=['text']
)

model1 = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)
model2 = ChatOpenAI(model="gpt-4o", temperature=0.4)


parser = StrOutputParser()

chain = prompt1 | model1 | parser | prompt2 | model2 | parser

# add tags by yourself

config = {
    
    # the name shown as RunnableSequences .. 
    "run_name" : "sequential_chain",
    "tags" : ["llm_app", "report_generation", "summarization"],
    "metadata" : {
        "parser" : "string_output_parser",
        "model1 " : "gpt-4o-mini",
        "model2" : "gpt-4o"
    }
}

result = chain.invoke({'topic': 'The era of artifitial intelligence'}, config=config)

print(result)
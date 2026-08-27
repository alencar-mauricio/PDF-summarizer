#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
# Copyright 2026
# Author: Mauricio R.d.S. Alencar. All rights reserved
# This software and associated files were developed for the purpose of studies and should not be employed for academic purposess
# Unauthorized copying or distribution is not authorized
#~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

import os #Imports OS module (handling environment variables, file paths, etc.)
from dotenv import load_dotenv #Imports function to load API key from env file

from langchain_classic.chains.summarize import load_summarize_chain #Imports langchain to summarize
from langchain_community.document_loaders import PyPDFLoader #Import langchain loader for reading & parsing
from langchain_anthropic import ChatAnthropic #Imports Anthropic Chat Model

load_dotenv() #Loads local .env file and loads API Key
#print("Key loaded:", os.getenv("ANTHROPIC_API_KEY")) #line for debugging

def summarize_pdf(file_path, custom_prompt=""): #Main function deficnition, parameters are file path and prompt string
	loader = PyPDFLoader(file_path) #Assigns to loader the loaded PDF document
	docs = loader.load_and_split() #Reads the PDF file and splits it into pages
	llm = ChatAnthropic(temperature=0, model_name="claude-haiku-4-5-20251001") #Loads AI model with temperature set to 0 for precision and outdated version for stability 
	chain = load_summarize_chain(llm, chain_type='map_reduce') #Summarization using map_reduce (ideal for longer texts)
	summary = chain.invoke(docs) #Passes the docs, contaning the split PDF, to the chain wrapper

	return summary #returns processed summary

if __name__ == '__main__': #Ensures the 
	file_name = input("Type the name of the PDF file (e.g.: example.pdf): ") #Prompts end user and captures their input to identify file
	if not file_name.lower().endswith('.pdf'): #If the user's input assigned to file_name, after everything is in lower case, does not end with .pdf, the following code block is executed
		file_name += ".pdf" #Adds .pdf file extension
	summary = summarize_pdf(file_name) #Triggers function defined above passing the user's input
	
	print('\nSummary: ') #Displays the summary on a new line
	print(summary['output_text']) #With the JSON object, targets the string key inside the resulting dictionary and outputs it

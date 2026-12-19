from dotenv import load_dotenv
load_dotenv()

# import all neccessary lib
from pathlib import Path
from  langchain_community.document_loaders import PyPDFLoader,PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import InMemoryVectorStore
from langchain.agents import create_agent
from langchain.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
import streamlit as st

# data in  st session
if "document_uploaded" not in st.session_state:
   st.session_state.document_uploaded= False

if "agent" not in st.session_state:
    st.session_state.agent=None


if "vector_store" not in st.session_state:
    st.session_state.vector_store = None 

if "messages" not in st.session_state:
    st.session_state.messages=[]

# define the function to process
def process_document(path):

    # load the dcoument 

    loader= PyPDFDirectoryLoader(path)
    docs= loader.load()

    # split the document
    splitter =RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)
    docs = splitter.split_documents(documents=docs)

    # embedding and Vector Db

    embeddings= GoogleGenerativeAIEmbeddings(model="gemini-embedding-2-preview")

    vector_db= InMemoryVectorStore.from_documents(
        documents=docs,
        embedding=embeddings
    )

    # create agent-> tool ,llm prompt

    llm =ChatGroq(
        model="openai/gpt-oss-20b"
    )

    @tool
    def retreive_context(query:str):
        """Retrieve document relevent to a query from the knowledge Base."""
        context=""

        docs =vector_db.similarity_search(query=query,k=3)
        for doc in docs:
            context= doc.page_content + "\n\n"

        return context

    system_prompt = """You are a helpful assistant that answers questions using retrieved context. 
            My knowledge base consists of the details from the uploaded document. 
            ALWAYS use the `retrieve_context` tool for questions requiring external knowledge."""


    memory= InMemorySaver()
    # create agent now
    agent= create_agent(
        model=llm,
        tools=[retreive_context],
        system_prompt=system_prompt,
        checkpointer=memory
    )

    st.session_state.agent=agent
    st.session_state.document_uploaded=True



# upload ui


if not st.session_state.document_uploaded:
    uploaded_files = st.file_uploader(
        label="Select PDF Files",
        type=["pdf"],  # lowercase is standard; Streamlit matches case-insensitively
        accept_multiple_files=True,
    )
    if uploaded_files:
        with st.spinner("Processing ..."):
            save_dir = Path("./docs_files")
            save_dir.mkdir(parents=True, exist_ok=True)

            for file in uploaded_files:
                safe_name = Path(file.name).name
                target = save_dir / safe_name
                target.write_bytes(file.getvalue())

            process_document(str(save_dir))
            st.session_state.document_uploaded = True
            st.rerun()

# chat ui
if st.session_state.document_uploaded and st.session_state.agent:
    # here we will print previous chat
    for message in st.session_state.messages:
        role= message.get("role")
        content =message.get("content")
        st.chat_message(role).markdown(content)

    query= st.chat_input("Ask anything related to uploaded documents ....")
    if query:
        st.session_state.messages.append({"role":"user","content":query})
        st.chat_message("user").markdown(query)
        response= st.session_state.agent.invoke(
            {"messages":[{"role":"user","content":query}]},
            {"configurable":{"thread_id":1}}
        )

        answer= response["messages"][-1].content
        st.session_state.messages.append({"role":"ai","content":answer})

        st.chat_message("ai").markdown(answer)


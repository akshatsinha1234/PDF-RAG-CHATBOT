from langchain_ollama import ChatOllama , OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.prompts import PromptTemplate
from langchain_chroma import Chroma
from langchain_core.runnables import RunnableBranch , RunnableParallel , RunnablePassthrough , RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import AIMessage , HumanMessage , SystemMessage
from langchain_classic.retrievers import EnsembleRetriever , BM25Retriever


loader = PyPDFLoader('(claude) LangChain_Prompts_Detailed_Code_Notes.pdf')
docs = loader.load()


splitter = RecursiveCharacterTextSplitter(
    chunk_size = 1000 , 
    chunk_overlap = 100
)
# split_documents() expects a list of Document objects, not a string.

chunks = splitter.split_documents(docs)

embedding_model  = OllamaEmbeddings(model='qwen3-embedding:0.6b')

model = ChatOllama(model='qwen3:8b')

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db",
    collection_name="pdf_collection"
)

chroma_retreiver  = vector_store.as_retriever(
    search_type = 'similarity' ,
    search_kwargs = {'k' : 6 }
)

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 5

en_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, chroma_retreiver],
    weights=[0.5, 0.5]
)



chat_history = []



prompt = PromptTemplate(
    template="""
You are a helpful PDF information extraction assistant.

Answer the user's question using ONLY the provided PDF context.

Instructions:
1. Never guess or invent information.
2. If the question asks for multiple items, extract ALL relevant items from the context.
3. Do not skip any relevant records.
4. Preserve names, subject codes, dates and timings exactly as written.
5. If a field is missing, mention "Not specified".
6. For multiple records, organize the answer in a table.
7. If the requested information is not available in the context, clearly say so.

PDF Context:
{content}

Question:
{query}

chat history:
{chat_history}

Answer:
""",
    input_variables=["content", "query" , 'chat_history']
)

parser  = StrOutputParser()

def format(document):
    return '\n\n'.join(
    doc.page_content for doc in document
)

parrallel_chain = RunnableParallel({
    'query' : RunnablePassthrough(),
    'content' : en_retriever | RunnableLambda(format) ,
    'chat_history' : lambda x: chat_history

})

chain = parrallel_chain | prompt | model | parser

while True:
    query = input('ask anything regarding then pdf : ')

    if query == 'exit':
        break

    result = chain.invoke(query)

    print(result)

    chat_history.append(HumanMessage(content=query))
    chat_history.append(AIMessage(content=result))













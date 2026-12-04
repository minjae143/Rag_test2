# 교재 493~499쪽 rag_test4.py + 이전 대화 기억 기능(교재 376~379쪽 방식) 추가
import streamlit as st
import tiktoken
from loguru import logger

from langchain_core.messages import ChatMessage

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import Docx2txtLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.output_parsers import StrOutputParser

from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langserve import RemoteRunnable

# 대화 기억 기능 (교재 376쪽 5~8라인)
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory

# ★ ngrok에서 발급받은 본인 도메인 (끝에 /llm/ 붙이기)
LLM_URL = "https://cami-unarticulated-dalila.ngrok-free.dev/llm/"


def tiktoken_len(text):
    tokenizer = tiktoken.get_encoding("cl100k_base")
    tokens = tokenizer.encode(text)
    return len(tokens)


def get_text(docs):

    doc_list = []

    for doc in docs:
        file_name = doc.name  # doc 객체의 이름을 파일 이름으로 사용
        with open(file_name, "wb") as file:  # 파일을 doc.name으로 저장
            file.write(doc.getvalue())
            logger.info(f"Uploaded {file_name}")
        if '.pdf' in doc.name:
            loader = PyPDFLoader(file_name)
            documents = loader.load_and_split()
        elif '.docx' in doc.name:
            loader = Docx2txtLoader(file_name)
            documents = loader.load_and_split()

        doc_list.extend(documents)
    return doc_list


def get_text_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=900,
        chunk_overlap=100,
        length_function=tiktoken_len
    )
    chunks = text_splitter.split_documents(text)
    return chunks


def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(
                                        model_name="jhgan/ko-sroberta-multitask",
                                        model_kwargs={'device': 'cpu'},
                                        encode_kwargs={'normalize_embeddings': True}
                                        )
    vectordb = FAISS.from_documents(text_chunks, embeddings)

    return vectordb


def main():

    global retriever

    st.set_page_config(
    page_title="Streamlit_remote_RAG",
    page_icon=":books:")

    st.title("_RAG_test4 :red[Q/A Chat]_ :books:")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    #채팅 대화기록을 점검
    if "store" not in st.session_state:
        st.session_state["store"] = dict()

    def print_history():
        for msg in st.session_state.messages:
            st.chat_message(msg.role).write(msg.content)

    def add_history(role, content):
        st.session_state.messages.append(ChatMessage(role=role, content=content))

    # 대화 기록(history) 객체를 session_id별로 저장 (교재 377쪽 30~33라인)
    def get_session_history(session_ids: str) -> BaseChatMessageHistory:
        if session_ids not in st.session_state["store"]:
            st.session_state["store"][session_ids] = ChatMessageHistory()
        return st.session_state["store"][session_ids]

    if "processComplete" not in st.session_state:
        st.session_state.processComplete = None

    if "retriever" not in st.session_state:
        st.session_state.retriever = None

    with st.sidebar:
        uploaded_files = st.file_uploader("Upload your file", type=['pdf', 'docx'], accept_multiple_files=True)
        process = st.button("Process")

    if process:

        files_text = get_text(uploaded_files)
        text_chunks = get_text_chunks(files_text)
        vectorstore = get_vectorstore(text_chunks)
        retriever = vectorstore.as_retriever(search_type='mmr', verbose=True)
        st.session_state['retriever'] = retriever

        st.session_state.processComplete = True

    def format_docs(docs):
    # 검색한 문서 결과를 하나의 문단으로 합쳐줍니다.
        return "\n\n".join(doc.page_content for doc in docs)

    RAG_PROMPT_TEMPLATE = """당신은 박민재의 개인 비서 AI 입니다.
                        검색된 문맥을 사용하여 질문에 맞는 답변을 30단어 이내로 하세요.
                        답을 모르면 모른다고 답변하세요.
                        Context: {context}"""

    print_history()

    if user_input := st.chat_input("메세지를 입력해 주세요"):
        #사용자가 입력한 내용
        add_history("user", user_input)
        st.chat_message("user").write(f"{user_input}")
        with st.chat_message("assistant"):

            llm = RemoteRunnable(LLM_URL, headers={"ngrok-skip-browser-warning": "true"})
            chat_container = st.empty()

            if st.session_state.processComplete == True:
                prompt1 = ChatPromptTemplate.from_messages(
                    [
                        ("system", RAG_PROMPT_TEMPLATE),
                        MessagesPlaceholder(variable_name="history"),   # 이전 대화
                        ("user", "{question}"),
                    ]
                )

                retriever = st.session_state['retriever']
                # 체인을 생성합니다.
                rag_chain = (
                    RunnablePassthrough.assign(
                        context=lambda x: format_docs(retriever.invoke(x["question"]))
                    )
                    | prompt1
                    | llm
                    | StrOutputParser()
                )
                chain = rag_chain

            else:
                prompt2 = ChatPromptTemplate.from_messages(
                    [
                        ("system", "다음의 질문에 간결하게 답변해 주세요."),
                        MessagesPlaceholder(variable_name="history"),   # 이전 대화
                        ("user", "{question}"),
                    ]
                )

                # 체인을 생성합니다.
                chain = prompt2 | llm | StrOutputParser()

            # 이전 대화를 기억하는 체인 (교재 378쪽 59~66라인)
            chain_with_memory = RunnableWithMessageHistory(
                chain,
                get_session_history,
                input_messages_key="question",
                history_messages_key="history",
            )

            answer = chain_with_memory.stream(
                {"question": user_input},
                config={"configurable": {"session_id": "abc123"}},
            )
            chunks = []
            for chunk in answer:
                chunks.append(chunk)
                chat_container.markdown("".join(chunks))
            add_history("ai", "".join(chunks))


if __name__ == '__main__':
    main()

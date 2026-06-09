import json
from io import BytesIO

import streamlit as st

from database import SimpleDatabase
from encoders import HuggingFaceEncoder
from generative import LocalLLM
from parsers import parse_pdf


#%% Page config has to be first
st.set_page_config(
    page_title="My LLM PDF App",
    page_icon="🧊",
    layout="wide",
)


#%% Initialization
@st.cache_resource
def get_encoder():
    """Load the HF encoder once and share across sessions."""
    return HuggingFaceEncoder(model_name='sentence-transformers/all-mpnet-base-v2')


@st.cache_resource
def get_llm():
    """Load the local LLM client once and share across sessions."""
    return LocalLLM(model_name='mistral')


def init():
    """Initialize session state variables."""
    st.session_state['database'] = SimpleDatabase()
    st.session_state['encoder'] = get_encoder()
    st.session_state['LLM'] = get_llm()
    st.session_state['files'] = {}
    reset()


def reset():
    """Reset chat history."""
    st.session_state['chat_history'] = []


if 'database' not in st.session_state:
    init()


#%% Sidebar layout
bar = st.sidebar
with bar:
    st.title("BULOU TIAN's LLM PDF App")
    clear_chat = st.button("Clear chat")
    st.markdown('---')
    files = st.file_uploader(
        label='## Upload a PDF',
        type='pdf',
        accept_multiple_files=True,
    )
    st.markdown('---\n\n## Debug Info')
    debug_container = st.container()

# Main chat and input areas
chat_input = st.chat_input()
chat_container = st.container()


#%% Function definitions
def user_message(text):
    chat_container.chat_message('user').write(text)
    st.session_state['chat_history'].append({'role': 'user', 'content': text})


def assistant_message(generator):
    # st.write_stream both renders the stream and returns the final joined text
    with chat_container.chat_message('assistant'):
        text = st.write_stream(generator)
    st.session_state['chat_history'].append({'role': 'assistant', 'content': text})


def debug_message(*args):
    with debug_container.chat_message('system'):
        st.write(*args)


def run_parser(file):
    """Parse a PDF and add its content to the database."""
    pages = parse_pdf(BytesIO(file.getvalue()))
    st.session_state['database'].add_documents(
        pages,
        st.session_state['encoder'].encode(pages),
    )
    st.session_state['files'][file.name] = True
    debug_message(f'File `{file.name}` loaded to database')


def get_top_documents_for_RAG(query, n=3):
    """Retrieve the top matching documents for the query."""
    query_vector = st.session_state['encoder'].encode([query])
    database_response = st.session_state['database'].retrieve_documents(query_vector, n=n)

    if database_response:
        context = '\n\n'.join(f'''"""{d}"""''' for d in database_response)
        context_for_visual_debug = (
            f"PDF snippets\n```json\n{json.dumps(database_response, indent=2)}\n```"
        )
    else:
        context, context_for_visual_debug = '', 'No Documents Available'

    debug_message(context_for_visual_debug)
    return context


def add_context_to_query(context: str, user_input: str):
    """Combine PDF snippets and user input for the LLM prompt."""
    user_with_context = (
        "-----------------------PDF snippets------------------------\n"
        + context
        + '\n\n-----------------------User Question-----------------------\n'
        + user_input
    )
    return [{'role': 'user', 'content': user_with_context}]


#%% Running the application
if clear_chat:
    reset()

# Show history
for message in st.session_state['chat_history']:
    chat_container.chat_message(message['role']).write(message['content'])

# Upload + parse new files
for file in files:
    if not st.session_state['files'].get(file.name):
        run_parser(file)

debug_message(
    f"There are {len(st.session_state['database'].documents)} document snippets in the database"
)

# Respond to user query
if chat_input:
    context = get_top_documents_for_RAG(chat_input)
    if context:
        SYSTEM_PROMPT = {
            'role': 'system',
            'content': (
                "You are a highly knowledgeable and precise assistant specialized in "
                "processing PDF documents. Answer the user's questions based on retrieved "
                "snippets from the PDF. Only use the retrieved snippets to generate answers; "
                "do not include any outside knowledge or assumptions. If the snippets do not "
                "contain sufficient information to answer the question, respond with: "
                "'The information provided in the PDF snippets is not sufficient to answer "
                "your question.' Maintain a professional and concise tone in your responses."
            ),
        }
        new_messages = add_context_to_query(context, chat_input)
    else:
        SYSTEM_PROMPT = {
            'role': 'system',
            'content': 'You are a helpful AI assistant',
        }
        new_messages = [{'role': 'user', 'content': chat_input}]

    messages = [SYSTEM_PROMPT] + st.session_state['chat_history'] + new_messages

    user_message(chat_input)
    LLM_response = st.session_state['LLM'].generate(messages)
    assistant_message(LLM_response)


# Greeting message
if not st.session_state['chat_history']:
    with chat_container.chat_message('assistant'):
        st.write(
            '''
            **Welcome to My LLM PDF App!** 🎉

            - Upload PDF files using the sidebar.
            - Ask questions based on the uploaded content.
            - Clear the chat history at any time with the "Clear chat" button.

            **Start by uploading a PDF or asking a question.**
            '''
        )

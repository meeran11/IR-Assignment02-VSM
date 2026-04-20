import streamlit as st
import pandas as pd

# Import your VSM module functions
from vsm import load_all_indexes, retrieve, ALPHA

# --- Page Configuration ---
st.set_page_config(
    page_title="VSM Query Processor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Load Data with Caching ---
# @st.cache_resource ensures the indexes are only loaded once into memory 
# when the app starts, rather than reloading on every UI interaction.
@st.cache_resource
def load_vsm_indexes():
    try:
        tfidf, idf, inverted_idx, doc_names = load_all_indexes()
        return tfidf, idf, inverted_idx, doc_names, True, ""
    except Exception as e:
        return None, None, None, None, False, str(e)

# Load the indexes
tfidf, idf, inverted_idx, doc_names, indexes_loaded, error_msg = load_vsm_indexes()

if not indexes_loaded:
    st.error(f"Failed to load indexes:\n{error_msg}")
    st.stop()

# --- App Header ---
st.title("🔍 Vector Space Model - Query Processor")
st.markdown("Search your document corpus using TF-IDF and Cosine Similarity.")
st.divider()

# --- Corpus Information Metrics ---
st.subheader("Corpus Information")
col1, col2, col3 = st.columns(3)

with col1:
    st.metric(label="Total Documents", value=len(doc_names))
with col2:
    st.metric(label="Vocabulary Size", value=len(idf))
with col3:
    st.metric(label="Similarity Threshold (α)", value=ALPHA)

st.divider()

# --- Search Section ---
st.subheader("Search")

# A form ensures the app only reruns when the user hits "Search" or presses Enter
with st.form(key="search_form"):
    query = st.text_input("Enter your search query:", placeholder="Type your query here...")
    
    col_submit, col_empty = st.columns([1, 8])
    with col_submit:
        submit_button = st.form_submit_button(label="Search", type="primary")

# --- Results Processing ---
if submit_button:
    if not query.strip():
        st.warning("Please enter a query before searching.")
    else:
        with st.spinner("Searching..."):
            try:
                # Call the retrieval function from your vsm.py
                results = retrieve(query.strip(), tfidf, idf, inverted_idx, doc_names, ALPHA)
                
                if not results:
                    st.info(f"No documents match your query '{query}' above the threshold (α={ALPHA}).")
                else:
                    st.success(f"Found {len(results)} result(s) for: **{query}**")
                    
                    # Convert results to a list of dictionaries for Pandas
                    df_data = []
                    for rank, (doc_id, filename, score) in enumerate(results, 1):
                        df_data.append({
                            "Rank": rank,
                            "Score": f"{score:.6f}",
                            "Document ID": doc_id,
                            "Filename": filename
                        })
                    
                    df = pd.DataFrame(df_data)
                    
                    # Display as an interactive dataframe
                    st.dataframe(
                        df,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "Rank": st.column_config.NumberColumn("Rank", width="small"),
                            "Score": st.column_config.TextColumn("Similarity Score", width="medium"),
                            "Document ID": st.column_config.TextColumn("Doc ID", width="small"),
                            "Filename": st.column_config.TextColumn("Filename", width="large"),
                        }
                    )
            except Exception as e:
                st.error(f"An error occurred during search:\n{str(e)}")
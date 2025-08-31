import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer

# --- Your functions (simplified) ---
def sort_coo_matrix(coo_matrix):
    tuples = zip(coo_matrix.col, coo_matrix.data)
    return sorted(tuples, key=lambda x: (x[1], x[0]), reverse=True)

def get_top_keywords(feature_names, sorted_items, topn=10):
    top_items = sorted_items[:topn]
    return {feature_names[idx]: round(score,3) for idx, score in top_items}

def extract_keywords_from_doc(doc, cv, tfidf_tran, feature_names, topn=10):
    tfidf_vector = tfidf_tran.transform(cv.transform([doc]))
    sorted_items = sort_coo_matrix(tfidf_vector.tocoo())
    return get_top_keywords(feature_names, sorted_items, topn)

# --- Streamlit App ---
st.title("Keyword Extractor App")

# Input text
doc = st.text_area("Paste your text here:")

if st.button("Extract Keywords"):
    # Prepare TF-IDF model (in practice: train once and load!)
    corpus = [doc]  # normally you'd have a big training corpus
    cv = CountVectorizer(stop_words='english')
    word_count_vector = cv.fit_transform(corpus)
    tfidf_tran = TfidfTransformer()
    tfidf_tran.fit(word_count_vector)

    keywords = extract_keywords_from_doc(doc, cv, tfidf_tran, cv.get_feature_names_out(), topn=10)
    st.write("### Top Keywords")
    st.json(keywords)

import nltk
import numpy as np
from nltk.tokenize import sent_tokenize

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

from rouge_score import rouge_scorer
from bert_score import score as bert_score

import streamlit as st

nltk.download('punkt')

# Load BERT model for sentence embeddings
model = SentenceTransformer('all-MiniLM-L6-v2')  # Lightweight and fast

def summarize_text(text, num_sentences=3):
    # Tokenize the text into sentences
    sentences = sent_tokenize(text)
    
    if len(sentences) <= num_sentences:
        return text

    # Generate BERT embeddings for each sentence
    sentence_embeddings = model.encode(sentences)
    
    # Compute similarity matrix
    sim_matrix = cosine_similarity(sentence_embeddings)
    
    # Get the scores for each sentence based on the sum of similarities
    sentence_scores = sim_matrix.sum(axis=1)
    
    # Get the indices of the top sentences
    top_sentence_indices = np.argsort(sentence_scores)[-num_sentences:] # tells to take the last num_sentences indices
    
    # Sort indices to maintain original order
    top_sentence_indices.sort()
    
    # Return the summarized text
    summary = ' '.join([sentences[i] for i in top_sentence_indices])
    return summary

def evaluate_summary(reference, generated):
    # ROUGE
    rouge = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    rouge_scores = rouge.score(reference, generated)

    # BERTScore
    P, R, F1 = bert_score([generated], [reference], lang='en', verbose=False)
    bert_f1 = F1[0].item()

    return rouge_scores, bert_f1

# Streamlit UI
st.title("📝 BERT-based Extractive Text Summarizer")
st.markdown("Enter a long text below, and select how many key sentences you want in your summary.")

# Input text box
text_input = st.text_area("📄 Enter your text here:", height=250)

# Select number of sentences
num_sentences = st.slider("🔢 Number of sentences in summary", min_value=1, max_value=10, value=3)

# Optional: reference summary
reference_summary = st.text_area("📌 Optional: Enter a **reference summary** for evaluation (written by human):", height=150) 

# Button to generate summary
if st.button("✨ Summarize"):
    if not text_input.strip():
        st.warning("Please enter some text.")
    else:
        summary = summarize_text(text_input, num_sentences)
        st.subheader("🧾 Summary:")
        st.write(summary)

    if reference_summary.strip():
        with st.spinner("Evaluating summary..."):
            rouge_scores, bert_f1 = evaluate_summary(reference_summary, summary)

        st.subheader("📊 Evaluation Results")
        st.markdown("### ROUGE Scores:")
        st.write({
                "ROUGE-1 F1": round(rouge_scores['rouge1'].fmeasure, 4),
                "ROUGE-2 F1": round(rouge_scores['rouge2'].fmeasure, 4),
                "ROUGE-L F1": round(rouge_scores['rougeL'].fmeasure, 4)
            })

        st.markdown("### BERTScore:")
        st.write(f"**BERTScore F1**: {round(bert_f1, 4)}")
    else:
        st.info("Enter a reference summary above to see evaluation metrics.")
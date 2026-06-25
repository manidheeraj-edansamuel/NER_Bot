# app.py

import streamlit as st
from transformers import pipeline
import pandas as pd

# Load NER model
@st.cache_resource
def load_model():
    return pipeline(
        "ner",
        model="dslim/bert-base-NER",
        aggregation_strategy="simple"
    )

ner = load_model()

# Streamlit UI
st.set_page_config(page_title="NER Bot", page_icon="🤖")

st.title("🤖 Named Entity Recognition (NER) Bot")
st.write("Enter text and identify entities such as Persons, Organizations, Locations, and more.")

# User Input
text = st.text_area(
    "Enter Text",
    height=200,
    placeholder="Example: Sundar Pichai is the CEO of Google and lives in California."
)

# Analyze Button
if st.button("Extract Entities"):

    if text.strip():

        entities = ner(text)

        if entities:

            data = []

            for entity in entities:
                data.append({
                    "Entity": entity["word"],
                    "Type": entity["entity_group"],
                    "Confidence": round(entity["score"], 4)
                })

            df = pd.DataFrame(data)

            st.success(f"Found {len(df)} entities")
            st.dataframe(df, use_container_width=True)

            # Display entities separately
            st.subheader("Detected Entities")

            for _, row in df.iterrows():
                st.write(
                    f"🔹 **{row['Entity']}** → "
                    f"**{row['Type']}** "
                    f"(Confidence: {row['Confidence']})"
                )

        else:
            st.warning("No entities found.")

    else:
        st.warning("Please enter some text.")
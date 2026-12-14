
import streamlit as st
import joblib

# Load trained model
model = joblib.load("spam_model.pkl")

# Page configuration
st.set_page_config(
    page_title="AI Spam Message Detector",
    page_icon="📩",
    layout="centered"
)

# Title
st.title("📩 AI Spam Message Detector")

st.write(
    "Enter a message below to check whether it is Spam or Not Spam."
)

# Message input
message = st.text_area(
    "Enter your message:",
    placeholder="Type your SMS message here..."
)

# Predict button
if st.button("Check Message"):

    if message.strip():

        # Get prediction probabilities
        probabilities = model.predict_proba([message])[0]

        not_spam_probability = probabilities[0] * 100
        spam_probability = probabilities[1] * 100

        prediction = model.predict([message])[0]

        st.subheader("📊 Analysis Results")

        if prediction == 1:
            st.error("⚠️ This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")

        st.write("**Not Spam Score**")
        st.progress(float(not_spam_probability / 100))
        st.write(f"{not_spam_probability:.2f}%")

        st.write("**Spam Score**")
        st.progress(float(spam_probability / 100))
        st.write(f"{spam_probability:.2f}%")

    else:
        st.warning("Please enter a message first.")

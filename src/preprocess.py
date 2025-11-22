import re, string
def clean_text(text):
    text=text.lower()
    text=re.sub(r"http\S+","",text)
    text=text.translate(str.maketrans('','',string.punctuation))
    text=re.sub(r"\d+","",text)
    return text.strip()

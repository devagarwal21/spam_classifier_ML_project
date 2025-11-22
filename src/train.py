import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from utils import load_dataset
from preprocess import clean_text

data = load_dataset("data/spam.csv")
data['text']=data['text'].apply(clean_text)

y=data['label']
x=data['text']

vectorizer=TfidfVectorizer()
x_vec=vectorizer.fit_transform(x)

x_train,x_test,y_train,y_test=train_test_split(x_vec,y,test_size=0.2,random_state=42)

model=LogisticRegression()
model.fit(x_train,y_train)

joblib.dump(model,"models/spam_classifier.pkl")
joblib.dump(vectorizer,"models/vectorizer.pkl")

print("Model trained.")

import joblib
from utils import load_dataset
from preprocess import clean_text
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split

data=load_dataset("data/spam.csv")
data['text']=data['text'].apply(clean_text)

y=data['label']
x=data['text']

model=joblib.load("models/spam_classifier.pkl")
vectorizer=joblib.load("models/vectorizer.pkl")

x_vec=vectorizer.transform(x)
_,x_test,_,y_test=train_test_split(x_vec,y,test_size=0.2,random_state=42)

y_pred=model.predict(x_test)
print("Accuracy:",accuracy_score(y_test,y_pred))
print("Confusion Matrix:\n",confusion_matrix(y_test,y_pred))

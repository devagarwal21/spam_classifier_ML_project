import pandas as pd
def load_dataset(path):
    data = pd.read_csv(path, encoding='latin-1')
    data = data[['v1','v2']]
    data.columns=['label','text']
    return data

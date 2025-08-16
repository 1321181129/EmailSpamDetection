#!/usr/bin/env python
# coding: utf-8

# In[7]:


import pandas as pd
import numpy as np
import pickle
import re
import nltk
import matplotlib.pyplot as plt
import seaborn as sns
get_ipython().run_line_magic('matplotlib', 'inline')

from sklearn.metrics import accuracy_score,fbeta_score,classification_report
from wordcloud import WordCloud
from nltk.tokenize import word_tokenize

from nltk.corpus import stopwords
nltk.download('stopwords')
stop=stopwords.words("english")

from nltk.stem.porter import PorterStemmer
from nltk.stem import SnowballStemmer
ss = SnowballStemmer("english")
ps = PorterStemmer()

msg_df = pd.read_csv('spam.csv', sep='\t', names=["label", "message"])
msg_df.shape


# In[8]:


stop


# In[9]:


msg_df = pd.read_csv('spam.csv', sep='\t', names=["label", "message"])
msg_df.shape
msg_df.head(5)


# In[10]:


msg_df.describe()


# In[11]:


msg_df.groupby('label').describe().T


# In[12]:


msg_df["label"].value_counts()


# In[13]:


msg_df["label"].value_counts().plot(kind = 'pie', explode = [0, 0.1], figsize = (6, 6), autopct = '%1.2f%%')
plt.ylabel("Spam vs Ham")
plt.legend(["Ham", "Spam"])
plt.show()


# In[14]:


msg_df.groupby("message")["label"].agg([len, np.max]).sort_values(by = "len", ascending = False).head(n = 10)


# In[15]:


msg_df['length']=msg_df['message'].apply(len)
msg_df.head()


# In[16]:


msg_df.length.describe()


# In[17]:


msg_df[msg_df['length']==910]['message'].iloc[0]


# In[18]:


msg_df.hist(column='length', by='label', bins=50,figsize=(11,5))


# Looks like the lengthy is the message, more likely it is a spam. Let's not forget this
# 

#  # Text Transformation
# Data Cleaning (Removing unimportant data/ Stopwords/ Stemming)

# In[19]:


msg_df.head(4)


# In[20]:


import string
def cleanText(message):
    #message = message.translate(str.maketrans('ranjan', 'ranjan', string.punctuation))
    message = re.sub('[^a-zA-Z]', ' ', message)
    message = message.lower()
    message = message.split()
    words = [ss.stem(word) for word in message if word not in stop]
    return " ".join(words)

msg_df["message"] = msg_df["message"].apply(cleanText)
msg_df.head(n = 10)



# In[21]:


spam_messages = msg_df[msg_df["label"] == "spam"]["message"]
ham_messages = msg_df[msg_df["label"] == "ham"]["message"]


# In[22]:


spam_messages


# In[26]:


nltk.download('punkt')


# In[27]:


spam_words = []
ham_words = []

def extractSpamWords(spamMessages):
    global spam_words
    words = [word for word in word_tokenize(spamMessages)]
    spam_words = spam_words + words
    
def extractHamWords(hamMessages):
    global ham_words
    words = [word for word in word_tokenize(hamMessages) ]
    ham_words = ham_words + words

spam_messages.apply(extractSpamWords)
ham_messages.apply(extractHamWords)


# In[28]:


ham_words


# In[29]:


spam_wordcloud = WordCloud(width=600, height=400).generate(" ".join(spam_words))
plt.figure( figsize=(10,8), facecolor='k')
plt.imshow(spam_wordcloud)
plt.axis("off")
plt.tight_layout(pad=0)
plt.show()


# In[30]:


ham_wordcloud = WordCloud(width=600, height=400).generate(" ".join(ham_words))
plt.figure( figsize=(10,8), facecolor='k')
plt.imshow(ham_wordcloud)
plt.axis("off")
plt.tight_layout(pad=0)
plt.show()


# In[31]:


msg_df


# In[32]:


def encodeCategory(cat):
    if cat == "spam":
        return 1
    else:
        return 0
        
msg_df["label"] = msg_df["label"].apply(encodeCategory)


# In[33]:


msg_df


# 
# Lets convert our clean text into a representation that a machine learning model can understand.
# Bag of Words
# Techiniques are :
# #TFIDF
# #Count Vectorizer
# 

# In[34]:


from sklearn.feature_extraction.text import TfidfVectorizer
vec = TfidfVectorizer(encoding = "latin-1", strip_accents = "unicode")
features = vec.fit_transform(msg_df["message"])
print(features.shape)


# In[35]:


from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer()
X=cv.fit_transform(msg_df["message"])
print (X.shape)


# In[36]:


cv = CountVectorizer()

X=cv.fit(msg_df["message"])
X.vocabulary_
X.get_feature_names()


# In[37]:


X = cv.fit_transform(msg_df["message"]).toarray()
X


# In[38]:


df = pd.DataFrame(X,columns=cv.get_feature_names())
df
df['len']=msg_df['length']
df


# In[39]:


df


# In[40]:


print(X)


# In[41]:


df.head()


# In[42]:


y=msg_df['label']


# In[ ]:





# In[43]:


from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(df, y, test_size = 0.20, random_state = 0)

# Training model using Naive bayes classifier

from sklearn.naive_bayes import MultinomialNB
spam_detect_model = MultinomialNB().fit(X_train, y_train)

y_pred=spam_detect_model.predict(X_test)


# In[44]:


print(accuracy_score(y_test,y_pred))
print(fbeta_score(y_test,y_pred,beta =0.5))


# In[45]:


y_pred


# In[46]:


print (classification_report(y_test,y_pred))


# In[47]:


saved_model=pickle.dumps(spam_detect_model)


# In[48]:


modelfrom_pickle = pickle.loads(saved_model) 


# In[49]:


y_pred=modelfrom_pickle.predict(X_test)


# In[50]:


print(accuracy_score(y_test,y_pred))


# In[51]:


import joblib


# In[55]:


joblib.dump(spam_detect_model,'pickle.pkl')


# In[56]:


joblib.dump(X,'tranform.pkl')


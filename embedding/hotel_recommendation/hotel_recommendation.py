import pandas as pd
from sklearn.metrics.pairwise import linear_kernel
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
import re
pd.options.display.max_columns = 30
import matplotlib.pyplot as plt
# Support Chinese characters
plt.rcParams['font.sans-serif'] = ['SimHei']  # Used to display Chinese labels properly
df = pd.read_csv('Seattle_Hotels.csv', encoding="latin-1")
# Data exploration
print(df.head())
print('Number of hotels in dataset:', len(df))


# Create English stop words list
ENGLISH_STOPWORDS = {
    'i', 'me', 'my', 'myself', 'we', 'our', 'ours', 'ourselves', 'you', "you're", "you've", "you'll", "you'd", 'your',
    'yours', 'yourself', 'yourselves', 'he', 'him', 'his', 'himself', 'she', "she's", 'her', 'hers', 'herself', 'it',
    "it's", 'its', 'itself', 'they', 'them', 'their', 'theirs', 'themselves', 'what', 'which', 'who', 'whom', 'this',
    'that', "that'll", 'these', 'those', 'am', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had',
    'having', 'do', 'does', 'did', 'doing', 'a', 'an', 'the', 'and', 'but', 'if', 'or', 'because', 'as', 'until', 'while',
    'of', 'at', 'by', 'for', 'with', 'about', 'against', 'between', 'into', 'through', 'during', 'before', 'after', 'above',
    'below', 'to', 'from', 'up', 'down', 'in', 'out', 'on', 'off', 'over', 'under', 'again', 'further', 'then', 'once',
    'here', 'there', 'when', 'where', 'why', 'how', 'all', 'any', 'both', 'each', 'few', 'more', 'most', 'other', 'some',
    'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than', 'too', 'very', 's', 't', 'can', 'will', 'just', 'don',
    "don't", 'should', "should've", 'now', 'd', 'll', 'm', 'o', 're', 've', 'y', 'ain', 'aren', "aren't", 'couldn',
    "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn',
    "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'shouldn', "shouldn't",
    'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'wouldn', "wouldn't"
}


def print_description(index):
    example = df[df.index == index][['desc', 'name']].values[0]
    if len(example) > 0:
        print(example[0])
        print('Name:', example[1])
print('Description of the 10th hotel:')
print_description(10)


# Get top K n-gram features from hotel descriptions
def get_top_n_words(corpus, n=1, k=None):
    # Count n-gram word frequency matrix, using custom stop words list
    vec = CountVectorizer(ngram_range=(n, n), stop_words=list(ENGLISH_STOPWORDS)).fit(corpus)
    bag_of_words = vec.transform(corpus)
    """
    print('feature names:')
    print(vec.get_feature_names())
    print('bag of words:')
    print(bag_of_words.toarray())
    """
    sum_words = bag_of_words.sum(axis=0)
    words_freq = [(word, sum_words[0, idx]) for word, idx in vec.vocabulary_.items()]
    # Sort by word frequency in descending order
    words_freq =sorted(words_freq, key = lambda x: x[1], reverse=True)
    return words_freq[:k]
common_words = get_top_n_words(df['desc'], 3, 20)
#print(common_words)
df1 = pd.DataFrame(common_words, columns = ['desc' , 'count'])
df1.groupby('desc').sum()['count'].sort_values().plot(kind='barh', title='Top 20 words in hotel descriptions after removing stop words')
plt.show()


# Text preprocessing
REPLACE_BY_SPACE_RE = re.compile('[/(){}\[\]\|@,;]')
BAD_SYMBOLS_RE = re.compile('[^0-9a-z #+_]')
# Use custom English stop words list instead of nltk stopwords
STOPWORDS = ENGLISH_STOPWORDS
# Clean the text
def clean_text(text):
    # Convert to lowercase
    text = text.lower()
    # Replace special symbols like punctuation with spaces
    text = REPLACE_BY_SPACE_RE.sub(' ', text)
    # Remove BAD_SYMBOLS_RE
    text = BAD_SYMBOLS_RE.sub('', text)
    # Remove stop words from text
    text = ' '.join(word for word in text.split() if word not in STOPWORDS)
    return text
# Clean the desc column, apply works on a specific column
df['desc_clean'] = df['desc'].apply(clean_text)
#print(df['desc_clean'])


# Modeling
df.set_index('name', inplace = True)
# Extract text features using TF-IDF with custom stop words list
tf = TfidfVectorizer(analyzer='word', ngram_range=(1, 3), min_df=0.01, stop_words=list(ENGLISH_STOPWORDS))
# Extract TF-IDF from desc_clean
tfidf_matrix = tf.fit_transform(df['desc_clean'])
print('TFIDF feature names:')
#print(tf.get_feature_names_out())
print(len(tf.get_feature_names_out()))
#print('tfidf_matrix:')
#print(tfidf_matrix)
#print(tfidf_matrix.shape)
# Calculate cosine similarity between hotels (linear kernel)
cosine_similarities = linear_kernel(tfidf_matrix, tfidf_matrix)
#print(cosine_similarities)å
print(cosine_similarities.shape)
indices = pd.Series(df.index) # df.index contains hotel names


# Recommend top 10 hotels based on similarity matrix and given hotel name
def recommendations(name, cosine_similarities = cosine_similarities):
    recommended_hotels = []
    # Find the index of the queried hotel name
    idx = indices[indices == name].index[0]
    print('idx=', idx)
    # Sort the cosine similarity vector for the hotel at idx in descending order
    score_series = pd.Series(cosine_similarities[idx]).sort_values(ascending = False)
    # Get top 10 most similar (excluding itself)
    top_10_indexes = list(score_series.iloc[1:11].index)
    # Add to recommendation list
    for i in top_10_indexes:
        recommended_hotels.append(list(df.index)[i])
    return recommended_hotels
print(recommendations('Hilton Seattle Airport & Conference Center'))
print(recommendations('The Bacon Mansion Bed and Breakfast'))
#print(result)


import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

movies = {
    'title': [
        'Titanic',
        'Avatar',
        'The Notebook',
        'Avengers',
        'Iron Man',
        'Romeo Juliet',
        'Spider Man'
    ],
    'genre': [
        'romance drama',
        'sci-fi action',
        'romance drama',
        'action superhero',
        'action superhero',
        'romance drama',
        'action superhero'
    ]
}

df = pd.DataFrame(movies)

tfidf = TfidfVectorizer()
tfidf_matrix = tfidf.fit_transform(df['genre'])

similarity = cosine_similarity(tfidf_matrix)

def recommend(movie_name):
    if movie_name not in df['title'].values:
        print("Movie not found")
        return
    
    index = df[df['title'] == movie_name].index[0]
    scores = list(enumerate(similarity[index]))
    
    scores = sorted(scores, key=lambda x: x[1], reverse=True)[1:4]
    
    print("\nMovies similar to", movie_name, ":")
    for i in scores:
        print(df.iloc[i[0]]['title'])

movie = input("Enter a movie name: ")
recommend(movie)
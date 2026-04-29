from flask import Flask, render_template, request
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# --- PERSIAPAN DATA ---
try:
    df = pd.read_csv('mesin_pencari/data_esg_processed.csv')
    df['Description'] = df['Description'].fillna('')
except FileNotFoundError:
    print("Error: File 'data_esg_processed.csv' tidak ditemukan!")

# --- INISIALISASI TF-IDF & VSM ---
tfidf_vectorizer = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf_vectorizer.fit_transform(df['Description'])

# ==========================================================
# 1 & 2. PENAMBAHAN PRINT BOBOT KATA DAN MATRIKS TF-IDF
# ==========================================================

print("\n" + "="*50)
print("PENGATURAN TF-IDF & VSM SELESAI")
print("="*50)

# 1. Menampilkan Bobot Kata (IDF) - Semakin tinggi nilai, semakin unik kata tersebut
print("\n[1] DAFTAR BOBOT KATA (IDF) - 20 Kata Pertama:")
feature_names = tfidf_vectorizer.get_feature_names_out()
idf_values = tfidf_vectorizer.idf_
for word, score in list(zip(feature_names, idf_values))[:20]: # Menampilkan 20 kata saja agar terminal tidak penuh
    print(f"Kata: {word:<15} | Bobot IDF: {score:.4f}")

# 2. Menampilkan Matriks TF-IDF (VSM)
print("\n[2] MATRIKS TF-IDF (Dokumen dipetakan ke Vektor/VSM):")
print(f"Ukuran Matriks: {tfidf_matrix.shape} (Jumlah Dokumen x Jumlah Kosakata)")
# Menampilkan 5 baris pertama dalam bentuk array padat (dense matrix)
print(tfidf_matrix[:5].toarray()) 
print("="*50 + "\n")

# ==========================================================

@app.route('/', methods=['GET', 'POST'])
def index():
    results = []
    query = ""
    
    if request.method == 'POST':
        query = request.form.get('query')
        if query:
            query_vec = tfidf_vectorizer.transform([query])
            
            # Print Bobot TF-IDF untuk Query yang dimasukkan user
            print(f"\n--- Analisis Query: '{query}' ---")
            print(f"Vektor Query (VSM):\n{query_vec.toarray()}")
            
            cosine_sim = cosine_similarity(query_vec, tfidf_matrix).flatten()
            related_docs_indices = cosine_sim.argsort()[:-11:-1]
            
            for i in related_docs_indices:
                if cosine_sim[i] > 0:
                    results.append({
                        'name': df.iloc[i]['Name'],
                        'description': df.iloc[i]['Description'],
                        'score': round(cosine_sim[i] * 100, 2)
                    })

    return render_template('index.html', results=results, query=query)

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
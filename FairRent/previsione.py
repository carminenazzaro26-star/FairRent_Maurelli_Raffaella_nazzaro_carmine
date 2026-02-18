import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

# 1. CARICAMENTO DATI
file_csv = os.path.join('apartments_for_rent_classified_100K', 'apartments_for_rent_classified_100K.csv')

df_raw = pd.read_csv(file_csv, sep=';', encoding='cp1252', low_memory=False)

# 2. PULIZIA E FILTRAGGIO
df = df_raw.copy()
df['price'] = pd.to_numeric(df['price'], errors='coerce')
# Filtro 500-3000$ per massimizzare la precisione
df = df[(df['price'] >= 500) & (df['price'] <= 3000)].dropna(subset=['price'])

# 3. FEATURE ENGINEERING
# Creazione variabili binarie per servizi e animali
df['pets_ok'] = df['pets_allowed'].fillna('None').apply(lambda x: 1 if 'Cats' in x or 'Dogs' in x else 0)
df['has_pool'] = df['amenities'].fillna('None').str.contains('pool', case=False).astype(int)
df['has_washer'] = df['amenities'].fillna('None').str.contains('washer|dryer', case=False).astype(int)

# Gestione valori nulli con la mediana per evitare bias
for col in ['bathrooms', 'bedrooms', 'square_feet']:
    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(df[col].median())

# Riduzione citta alle top 100 per stabilita statistica
top_cities = df['cityname'].value_counts().head(100).index
df['city_cleaned'] = df['cityname'].apply(lambda x: x if x in top_cities else 'Other')

# 4. TRAINING
features = ['bathrooms', 'bedrooms', 'square_feet', 'state', 'has_pool', 'has_washer', 'fee', 'city_cleaned', 'pets_ok']
X = pd.get_dummies(df[features], drop_first=True)
y = df['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Random Forest con 50 alberi
model = RandomForestRegressor(n_estimators=50, n_jobs=-1, random_state=42)
model.fit(X_train, y_train)

# 5. VALUTAZIONE E SALVATAGGIO
mae = mean_absolute_error(y_test, model.predict(X_test))
print(f"Modello completato. Errore medio : {mae:.2f}$")

# Salvataggio file necessari per l'app di previsione
joblib.dump(model, 'modello_100k_limitato.pkl')
joblib.dump(X.columns, 'colonne_100k_limitato.pkl')
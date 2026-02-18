import pandas as pd
import joblib
import os
from datetime import datetime


NOME_MODELLO = 'modello_100k_limitato.pkl'
NOME_COLONNE = 'colonne_100k_limitato.pkl'
FILE_EXCEL = 'storico_previsioni.xlsx'

model = joblib.load(NOME_MODELLO)
model_columns = joblib.load(NOME_COLONNE)

def salva_stima_excel(dati):
    if os.path.exists(FILE_EXCEL):
        df_storico = pd.read_excel(FILE_EXCEL)
        df_nuovo = pd.concat([df_storico, pd.DataFrame([dati])], ignore_index=True)
    else:
        df_nuovo = pd.DataFrame([dati])
    df_nuovo.to_excel(FILE_EXCEL, index=False)

def avvia_valutazione():
    print(" VALUTATORE IMMOBILIARE USA ")
    try:
        mq = float(input("Metri Quadri (mq): "))
        camere = int(input("Camere: "))
        bagni = float(input("Bagni: "))
        stato = input("Stato : ").upper()
        citta = input("Citta: ").title()

        # Conversione e preparazione input
        sqft = mq * 10.76
        pool = 1 if input("Piscina? (s/n): ").lower() == 's' else 0
        washer = 1 if input("Lavatrice? (s/n): ").lower() == 's' else 0

        data_in = {
            'bathrooms': [bagni], 'bedrooms': [camere], 'square_feet': [sqft],
            'state': [stato], 'has_pool': [pool], 'has_washer': [washer],
            'fee': ['No'], 'city_cleaned': [citta], 'pets_ok': [1]
        }

        # Allineamento colonne con il modello originale
        df_proc = pd.get_dummies(pd.DataFrame(data_in)).reindex(columns=model_columns, fill_value=0)
        prezzo_finale = model.predict(df_proc)[0]

        print(f"\nPREZZO STIMATO: ${prezzo_finale:.2f}")
        print(f"RANGE (MAE 192$): ${prezzo_finale - 192:.0f} - ${prezzo_finale + 192:.0f}")

        # Salvataggio su file Excel
        salva_stima_excel({
            'Orario': datetime.now().strftime("%H:%M"),
            'Citta': citta, 'Stato': stato, 'MQ': mq,
            'Stima ($)': round(prezzo_finale, 2)
        })
    except ValueError:
        print("Errore: inserire valori numerici corretti.")

if __name__ == "__main__":
    while True:
        avvia_valutazione()
        if input("\nAltra valutazione? (s/n): ").lower() != 's':
            break
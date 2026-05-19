import pandas as pd

csv_path = r"C:\Users\zinfo\Desktop\donnée brute\product.csv"

# Lire sans paramètres pour voir le problème
df_test = pd.read_csv(csv_path)
print("Colonnes lues :", df_test.columns.tolist())
print(df_test.head())
import pandas as pd
from sqlalchemy import create_engine, text
import urllib.parse

DB_USER = "root"
DB_PASSWORD = ""
DB_HOST = "localhost"
DB_PORT = "3306"
DB_NAME = "pfe_db"

connection_string = f"mysql+pymysql://{DB_USER}:{urllib.parse.quote_plus(DB_PASSWORD)}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(connection_string)

csv_path = r"C:\Users\zinfo\Desktop\donnée brute\product.csv"

# Lecture CORRECTE du CSV
# sep=';' car ton fichier utilise le point-virgule
# header=0 car la première ligne contient les noms des colonnes
df = pd.read_csv(csv_path, sep=',', header=0, encoding='utf-8')

print(f"✅ {len(df)} lignes lues")
print(f"Colonnes : {df.columns.tolist()}")
print("\nAperçu :")
print(df.head())

# Nettoyer les noms de colonnes (enlever espaces)
df.columns = df.columns.str.strip()

# Supprimer l'ancienne table
with engine.connect() as conn:
    conn.execute(text("DROP TABLE IF EXISTS product"))
    conn.commit()

# Recréer la table
with engine.connect() as conn:
    conn.execute(text("""
        CREATE TABLE product (
            ref_product INT PRIMARY KEY,
            name VARCHAR(255),
            sub_category_id INT
        )
    """))
    conn.commit()

# Importer les données
df.to_sql('product', engine, if_exists='append', index=False)

print("✅ Table product importée avec succès")

# Vérifier
result = pd.read_sql("SELECT COUNT(*) FROM product", engine)
print(f"Lignes dans product : {result.iloc[0,0]}")
import pandas as pd
from sqlalchemy import create_engine, text
import urllib.parse

# ============================================
# CONNEXION À MySQL
# ============================================

DB_USER = "root"
DB_PASSWORD = "" 
DB_HOST = "localhost"
DB_PORT = "3306"
DB_NAME = "pfe_db"

connection_string = f"mysql+pymysql://{DB_USER}:{urllib.parse.quote_plus(DB_PASSWORD)}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
engine = create_engine(connection_string)

# ============================================
# 1. SUPPRIMER L'ANCIENNE TABLE
# ============================================

print("🗑️ Suppression de l'ancienne table...")
with engine.connect() as conn:
    conn.execute(text("DROP TABLE IF EXISTS sales"))
    conn.commit()
print("✅ Ancienne table supprimée")

# ============================================
# 2. CRÉER LA TABLE AVEC LA BONNE STRUCTURE
# ============================================

print("\n📋 Création de la table...")

create_table_sql = """
CREATE TABLE sales (
    order_id INT,
    ref_product INT,
    is_pack TINYINT,
    first_order TINYINT,
    freeproduct TINYINT,
    price DECIMAL(10,3),
    depot_id INT,
    date_time DATETIME
)
"""

with engine.connect() as conn:
    conn.execute(text(create_table_sql))
    conn.commit()
print("✅ Table créée")

# ============================================
# 3. LIRE LE CSV PAR PETITS MORCEAUX (CHUNKS)
# ============================================

csv_path = r"C:\Users\zinfo\Desktop\donnée brute\sales.csv"

print(f"\n📖 Lecture du fichier par lots : {csv_path}")

chunk_size = 10000  # 10 000 lignes par lot
total_rows = 0

for chunk in pd.read_csv(csv_path, sep=",", encoding='utf-8', chunksize=chunk_size):
    
    # Importer le lot
    chunk.to_sql('sales', engine, if_exists='append', index=False)
    
    total_rows += len(chunk)
    print(f"   ✅ Lot importé : {total_rows:,} lignes au total")

print(f"\n✅ IMPORT TERMINÉ : {total_rows:,} lignes")

# ============================================
# 4. VÉRIFICATION
# ============================================

print("\n📊 VÉRIFICATION :")
with engine.connect() as conn:
    result = conn.execute(text("SELECT COUNT(*) FROM sales"))
    count = result.fetchone()[0]
    print(f"   - Lignes dans la table : {count:,}")
    
    result = conn.execute(text("SELECT MIN(date_time), MAX(date_time) FROM sales"))
    min_date, max_date = result.fetchone()
    print(f"   - Période : {min_date} → {max_date}")
    
    result = conn.execute(text("SELECT SUM(price) FROM sales"))
    ca = result.fetchone()[0]
    print(f"   - CA total : {ca:,.2f} €")

print("\n=== IMPORT TERMINÉ ===")
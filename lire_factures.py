import pandas as pd

# Charger le fichier CSV
factures = pd.read_csv("factures.csv")

# Détecter les informations obligatoires manquantes
colonnes_obligatoires = [
    "invoice_id",
    "supplier_id",
    "department_id",
    "invoice_date",
    "amount",
    "description",
    "status",
]

print("Valeurs manquantes par colonne :")
print(factures[colonnes_obligatoires].isna().sum())

# Convertir les colonnes vers les bons formats
factures["invoice_date"] = pd.to_datetime(
    factures["invoice_date"],
    errors="coerce"
)
factures["amount"] = pd.to_numeric(
    factures["amount"],
    errors="coerce"
)

# Construire les listes d'erreurs de qualité
identifiant_manquant = factures["invoice_id"].isna()
fournisseur_manquant = factures["supplier_id"].isna()
service_manquant = factures["department_id"].isna()
date_invalide = factures["invoice_date"].isna()
montant_invalide = factures["amount"].isna() | (factures["amount"] <= 0)
statut_manquant = factures["status"].isna()

identifiant_duplique = factures.duplicated("invoice_id", keep=False)

rapport_erreurs = factures.assign(
    identifiant_manquant=identifiant_manquant,
    fournisseur_manquant=fournisseur_manquant,
    service_manquant=service_manquant,
    date_invalide=date_invalide,
    montant_invalide=montant_invalide,
    statut_manquant=statut_manquant,
    identifiant_duplique=identifiant_duplique,
)

colonnes_erreurs = [
    "identifiant_manquant",
    "fournisseur_manquant",
    "service_manquant",
    "date_invalide",
    "montant_invalide",
    "statut_manquant",
    "identifiant_duplique",
]

factures_a_corriger = rapport_erreurs[
    rapport_erreurs[colonnes_erreurs].any(axis=1)
]

print("\nFactures contenant une erreur de qualité :")
print(factures_a_corriger[
    ["invoice_id", "supplier_id", "amount", "invoice_date"]
    + colonnes_erreurs
])

# Détecter les possibles doublons après conversion des types
colonnes_doublon = ["supplier_id", "amount", "description"]
doublons = factures[
    factures.duplicated(subset=colonnes_doublon, keep=False)
]

print("\nFactures potentiellement en doublon :")
print(doublons[["invoice_id", "supplier_id", "amount", "description"]])

print("\nNombre de factures :", len(factures))
print("Montant total :", factures["amount"].sum(), "FCFA")

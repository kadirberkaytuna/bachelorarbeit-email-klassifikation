"""Schritt 6: Few-Shot-Klassifikation mit der OpenAI API (Abschnitt 5.3 der Arbeit).

Modell, Einstellungen und Systemprompt (V1) sind dieselben wie in 02_llm_zero_shot.py. Zusätzlich
erhält das Modell vor jedem Ticket ein Beispiel je Kategorie, also fünf Beispiele. Jedes Beispiel
ist ein Nachrichtenpaar: das Beispielticket als Nachricht des Nutzers und die richtige Kategorie
als JSON-Antwort des Modells.

Das Skript läuft in zwei Durchgängen:
1. Auswahl der Beispiele (kein API-Aufruf): Solange in BEISPIELE nicht für jede Kategorie eine ID
   eingetragen ist, listet das Skript nur Kandidaten auf. Die Kandidaten stammen aus den 1.200
   Trainingstickets ohne die 53 geprüften Tickets der Stichprobe. Sie werden je Kategorie mit dem
   Seed 42 zufällig gemischt und in dieser Reihenfolge (Rang) manuell geprüft. Der erste Kandidat,
   dessen Label zum Inhalt passt, wird in BEISPIELE eingetragen. Die Kandidaten davor gelten als
   verworfen (Anzahl = Rang - 1).
2. Klassifikation: Sind alle fünf IDs eingetragen, klassifiziert das Skript die 300 Testtickets und
   die 89 geprüften Tickets, die nicht im Testset liegen. Für die übrigen 11 geprüften Tickets wird
   die Antwort aus dem Lauf auf dem Testset verwendet. Jede Antwort wird sofort in
   results/few_shot.csv geschrieben. Bricht der Lauf ab, macht ein erneuter Aufruf beim nächsten
   fehlenden Ticket weiter. Ist die Datei vollständig, wird die API nicht erneut aufgerufen und nur
   ausgewertet.
"""
import json, os, sys, time
import pandas as pd
from openpyxl.styles import Alignment
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

MODELL = "gpt-6-luna"     # wie in 02_llm_zero_shot.py
SEED = 42                 # wie in 01_baseline.py
ANZAHL_KANDIDATEN = 30    # angezeigte Kandidaten je Kategorie; passt keiner, Wert erhöhen
KATEGORIEN = ["Rechnung/Zahlung", "Reklamation/Rückgabe", "Vertriebsanfrage",
              "Kundenservice", "Technischer Support"]
KURZ = {"Rechnung/Zahlung": "RZ", "Reklamation/Rückgabe": "RR", "Vertriebsanfrage": "VA",
        "Kundenservice": "KS", "Technischer Support": "TS"}
PREIS_EINGABE = 0.10      # US-Dollar pro 1 Mio. Eingabetokens (wie in 05_auswertung.py)
PREIS_AUSGABE = 0.50      # US-Dollar pro 1 Mio. Ausgabetokens

SYSTEM_PROMPT = (         # Prompt V1, unverändert aus 02_llm_zero_shot.py
    "Du bist ein System zur Klassifikation von Kunden-E-Mails eines Unternehmens. "
    f"Ordne die E-Mail genau einer dieser Kategorien zu: {', '.join(KATEGORIEN)}. "
    'Antworte ausschließlich als JSON im Format {"kategorie": "<Kategorie>"}.'
)

# Nach der manuellen Prüfung eintragen: je Kategorie die ID des ersten passenden Kandidaten
BEISPIELE = {
    "Rechnung/Zahlung": 13264,
    "Reklamation/Rückgabe": 749,
    "Vertriebsanfrage": 6332,
    "Kundenservice": 16578,
    "Technischer Support": 11013,
}

KANDIDATEN_DATEI = "results/few_shot_kandidaten.xlsx"
BEISPIEL_DATEI = "results/few_shot_beispiele.csv"
ERGEBNIS_DATEI = "results/few_shot.csv"


def nachricht(ticket):
    """Ticket als Nachricht des Nutzers, im selben Format wie in 02_llm_zero_shot.py."""
    return f"Betreff: {ticket['Betreff']}\n\n{ticket['Text']}"


# 1. Daten laden (leere Felder als leeren Text, wie in 02_llm_zero_shot.py)
train = pd.read_csv("data/trainset.csv")
test = pd.read_csv("data/testset.csv")
stichprobe = pd.read_csv("data/stichprobe_100.csv")
tickets = pd.read_csv("data/tickets_de.csv")[["ID", "Betreff", "Text"]]
stichprobe = stichprobe.merge(tickets, on="ID", how="left")
for daten in (train, test, stichprobe):
    daten[["Betreff", "Text"]] = daten[["Betreff", "Text"]].fillna("")

# 2. Kandidaten: Trainingstickets ohne die geprüften Tickets, je Kategorie zufällig gemischt.
# Der Rang gibt die Reihenfolge der Ziehung an. random_state=SEED: immer dieselbe Reihenfolge
pool = train[~train["ID"].isin(stichprobe["ID"])]
teile = []
for k in KATEGORIEN:
    gemischt = pool[pool["Kategorie"] == k].sample(frac=1, random_state=SEED)
    gemischt["Rang"] = range(1, len(gemischt) + 1)
    teile.append(gemischt)
kandidaten = pd.concat(teile)
print(f"Kandidaten: {len(kandidaten)} Trainingstickets "
      f"({len(train) - len(pool)} geprüfte Tickets ausgeschlossen)")

# ------------------------------------------------------------ Durchgang 1: Kandidaten auflisten
offen = [k for k in KATEGORIEN if BEISPIELE[k] is None]
if offen:
    liste = kandidaten[kandidaten["Kategorie"].isin(offen) & (kandidaten["Rang"] <= ANZAHL_KANDIDATEN)]
    for k in offen:
        print(f"\n{'=' * 25} {k} {'=' * 25}")
        for _, t in liste[liste["Kategorie"] == k].iterrows():
            print(f"\n--- Rang {t['Rang']}, ID {t['ID']} ---\n{nachricht(t)}")
    os.makedirs("results", exist_ok=True)
    liste = liste[["Kategorie", "Rang", "ID", "Betreff", "Text"]].assign(**{"Label passt": ""})
    with pd.ExcelWriter(KANDIDATEN_DATEI, engine="openpyxl") as writer:  # Spaltenbreiten und Zeilenumbruch zum Lesen
        liste.to_excel(writer, index=False, sheet_name="Kandidaten")
        blatt = writer.sheets["Kandidaten"]
        for spalte, breite in zip("ABCDEF", [22, 6, 7, 35, 100, 12]):
            blatt.column_dimensions[spalte].width = breite
        for zeile in blatt.iter_rows(min_row=2):
            for zelle in zeile:
                zelle.alignment = Alignment(wrap_text=True, vertical="top")
    print(f"\nKandidaten gespeichert in {KANDIDATEN_DATEI}")
    print("Kandidaten je Kategorie in der Reihenfolge des Rangs prüfen. Die ID des ersten Kandidaten,")
    print("dessen Label zum Inhalt passt, in BEISPIELE eintragen und das Skript erneut ausführen.")
    sys.exit()

# ------------------------------------------------------------ Durchgang 2: Klassifikation
# Eingetragene IDs prüfen und die Beispiele in der Reihenfolge der Kategorien zusammenstellen
beispiele = []
for k in KATEGORIEN:
    zeile = kandidaten[(kandidaten["ID"] == BEISPIELE[k]) & (kandidaten["Kategorie"] == k)]
    if zeile.empty:
        sys.exit(f"ID {BEISPIELE[k]} ist kein Kandidat der Kategorie {k}.")
    beispiele.append(zeile)
beispiele = pd.concat(beispiele)
beispiele["Verworfen"] = beispiele["Rang"] - 1

print("\n===== Beispiele (verworfen = Kandidaten vor dem gewählten Ticket) =====")
for _, b in beispiele.iterrows():
    print(f"{b['Kategorie']:22s} ID {b['ID']:>5}   Rang {b['Rang']:>3}   verworfen {b['Verworfen']:>3}")
print(f"Verworfene Ziehungen gesamt: {beispiele['Verworfen'].sum()}")

# Wurden die Beispiele nach einem begonnenen Lauf geändert, passen die Antworten nicht zusammen
if os.path.exists(ERGEBNIS_DATEI) and os.path.exists(BEISPIEL_DATEI):
    if pd.read_csv(BEISPIEL_DATEI)["ID"].tolist() != beispiele["ID"].tolist():
        sys.exit(f"Die Beispiele wurden geändert. {ERGEBNIS_DATEI} löschen und neu starten.")
os.makedirs("results", exist_ok=True)
beispiele[["Kategorie", "ID", "Rang", "Verworfen", "Betreff", "Text"]].to_csv(
    BEISPIEL_DATEI, index=False, lineterminator="\n")

# Die fünf Beispiele als Nachrichtenpaare: Ticket (user) und richtige Antwort (assistant)
beispiel_nachrichten = []
for _, b in beispiele.iterrows():
    beispiel_nachrichten.append({"role": "user", "content": nachricht(b)})
    beispiel_nachrichten.append({"role": "assistant",
                                 "content": json.dumps({"kategorie": b["Kategorie"]}, ensure_ascii=False)})

# Zu klassifizieren: 300 Testtickets und die 89 geprüften Tickets außerhalb des Testsets
zusatz = stichprobe[~stichprobe["ID"].isin(test["ID"])]
auftraege = pd.concat([
    test.rename(columns={"Kategorie": "Label"}).assign(Menge="Testset"),
    zusatz.assign(Menge="Stichprobe"),
])[["ID", "Menge", "Label", "Betreff", "Text"]]

# Bereits gespeicherte Antworten überspringen (Fortsetzen nach einem Abbruch)
erledigt = pd.read_csv(ERGEBNIS_DATEI)["ID"] if os.path.exists(ERGEBNIS_DATEI) else pd.Series(dtype=int)
fehlend = auftraege[~auftraege["ID"].isin(erledigt)]
print(f"\nZu klassifizieren: {len(auftraege)} Tickets (300 Testset, {len(zusatz)} Stichprobe), "
      f"davon noch offen: {len(fehlend)}")

if len(fehlend):
    from openai import OpenAI
    client = OpenAI()  # liest den API-Schlüssel aus der Umgebungsvariable OPENAI_API_KEY
    for nr, (_, ticket) in enumerate(fehlend.iterrows(), start=len(auftraege) - len(fehlend) + 1):
        start = time.perf_counter()
        antwort = client.chat.completions.create(
            model=MODELL,
            reasoning_effort="none",
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": SYSTEM_PROMPT}]
                     + beispiel_nachrichten
                     + [{"role": "user", "content": nachricht(ticket)}],
        )
        sekunden = time.perf_counter() - start
        rohantwort = antwort.choices[0].message.content
        try:
            kategorie = json.loads(rohantwort)["kategorie"]
        except (json.JSONDecodeError, KeyError, TypeError):
            kategorie = "UNGÜLTIG"
        if kategorie not in KATEGORIEN:  # gültiges JSON, aber keine der fünf Kategorien
            kategorie = "UNGÜLTIG"
        zeile = pd.DataFrame([{
            "ID": ticket["ID"],
            "Menge": ticket["Menge"],
            "Label": ticket["Label"],
            "Vorhersage": kategorie,
            "Rohantwort": rohantwort,
            "Modell": antwort.model,
            "Input_Tokens": antwort.usage.prompt_tokens,
            "Output_Tokens": antwort.usage.completion_tokens,
            "Sekunden": round(sekunden, 2),
        }])
        # Sofort anhängen, damit bei einem Abbruch nichts verloren geht
        zeile.to_csv(ERGEBNIS_DATEI, mode="a", header=not os.path.exists(ERGEBNIS_DATEI),
                     index=False, lineterminator="\n")
        print(f"{nr}/{len(auftraege)}  {ticket['ID']}: {kategorie}")
else:
    print(f"Alle Antworten liegen in {ERGEBNIS_DATEI} vor (kein neuer API-Aufruf)")

# ------------------------------------------------------------ Auswertung
df = pd.read_csv(ERGEBNIS_DATEI)
fs = df[df["Menge"] == "Testset"]
zs = pd.read_csv("results/zero_shot.csv") if os.path.exists("results/zero_shot.csv") else None


def kennzahlen(d):
    """Genauigkeit, Makro-F1, Kosten pro 1.000 E-Mails und Ø Antwortzeit eines Laufs."""
    kosten = d["Input_Tokens"].sum() * PREIS_EINGABE / 1e6 + d["Output_Tokens"].sum() * PREIS_AUSGABE / 1e6
    return (accuracy_score(d["Label"], d["Vorhersage"]),
            f1_score(d["Label"], d["Vorhersage"], labels=KATEGORIEN, average="macro", zero_division=0),
            d["Input_Tokens"].mean(), kosten / len(d) * 1000, d["Sekunden"].mean())


print("\n===== Few-Shot, 300 Testtickets (gemessen am Label des Datensatzes) =====")
print(f"Modell: {', '.join(fs['Modell'].unique())}")
print(f"Accuracy: {accuracy_score(fs['Label'], fs['Vorhersage']):.3f}")
print(f"Ungültige Antworten: {(fs['Vorhersage'] == 'UNGÜLTIG').sum()} von {len(fs)}")
# labels=KATEGORIEN: "UNGÜLTIG" zählt als Fehler, nicht als sechste Kategorie
print(classification_report(fs["Label"], fs["Vorhersage"], labels=KATEGORIEN, digits=3, zero_division=0))
print(f"Tokens gesamt: {fs['Input_Tokens'].sum()} Input, {fs['Output_Tokens'].sum()} Output")
print(f"Ø Antwortzeit: {fs['Sekunden'].mean():.2f} s pro E-Mail")

print(f"\n{'Vergleich (300 Testtickets)':28s} {'Accuracy':>9s} {'Makro-F1':>9s} {'Ø Input-Tok.':>13s} "
      f"{'US-$/1.000':>11s} {'Ø Sek.':>7s}")
laeufe = {"Zero-Shot": zs, "Few-Shot": fs} if zs is not None else {"Few-Shot": fs}
for name, d in laeufe.items():
    acc, f1, tok, kosten, sek = kennzahlen(d)
    print(f"{name:28s} {acc:9.1%} {f1:9.3f} {tok:13.0f} {kosten:11.3f} {sek:7.2f}")

print("\nKonfusionsmatrix Few-Shot (Zeilen = Label, Spalten = Vorhersage)")
namen = [KURZ[k] for k in KATEGORIEN]
print(pd.DataFrame(confusion_matrix(fs["Label"], fs["Vorhersage"], labels=KATEGORIEN),
                   index=namen, columns=namen).to_string())

# 100 geprüfte Tickets: 11 Antworten aus dem Testset, 89 aus dem Zusatzlauf
sp = stichprobe[["ID", "Label", "Manuell"]].merge(
    df[["ID", "Vorhersage"]].rename(columns={"Vorhersage": "Few-Shot"}), on="ID")
if os.path.exists("results/stichprobe.csv"):  # Zero-Shot-Antworten aus 04_stichprobe.py
    sp = sp.merge(pd.read_csv("results/stichprobe.csv")[["ID", "LLM"]].rename(columns={"LLM": "Zero-Shot"}),
                  on="ID")
verfahren = [v for v in ["Zero-Shot", "Few-Shot"] if v in sp.columns]

print(f"\n===== Genauigkeit auf den {len(sp)} geprüften Tickets =====")
print(f"{'Verfahren':12s} {'gegen Label':>12s} {'gegen Manuell':>14s}")
for name in verfahren:
    print(f"{name:12s} {accuracy_score(sp['Label'], sp[name]):12.1%} "
          f"{accuracy_score(sp['Manuell'], sp[name]):14.1%}")
print(f"Ungültige Few-Shot-Antworten: {(sp['Few-Shot'] == 'UNGÜLTIG').sum()} von {len(sp)}")

falsch = sp[sp["Label"] != sp["Manuell"]]
print(f"\nTickets mit falschem Label ({len(falsch)}): folgt die Vorhersage dem Label oder dem Inhalt?")
for name in verfahren:
    print(f"{name:12s} wie Label: {(falsch[name] == falsch['Label']).sum():3d}   "
          f"wie Inhalt: {(falsch[name] == falsch['Manuell']).sum():3d}   "
          f"weder noch: {((falsch[name] != falsch['Label']) & (falsch[name] != falsch['Manuell'])).sum():3d}")
richtig = sp[sp["Label"] == sp["Manuell"]]
print(f"Tickets mit korrektem Label ({len(richtig)}):")
for name in verfahren:
    print(f"{name:12s} richtig: {(richtig[name] == richtig['Label']).sum():3d} von {len(richtig)}")

print("\nKonfusionsmatrix Few-Shot gegen die manuelle Kategorie (Zeilen = Manuell, Spalten = Vorhersage)")
print(pd.DataFrame(confusion_matrix(sp["Manuell"], sp["Few-Shot"], labels=KATEGORIEN),
                   index=namen, columns=namen).to_string())

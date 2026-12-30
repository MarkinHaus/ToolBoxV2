"""Erzeugt die PDFs der Aufgaben `vfs-ordnen`, `bwa-lesbar` und `bwa-gesperrt` neu. Nur noetig, wenn sich ihr Inhalt aendern soll:

    python docs/devdocs/tb_way/isaa_bench/v2/aufgaben_pdf.py        # braucht playwright (Chromium) und pypdf

Danach passen die Pruefsummen in den checks.py nicht mehr. Das Skript druckt die neuen.
Alle Firmen, Personen, Adressen und Kontonummern sind erfunden.
"""
import base64
import hashlib
import io
import secrets
from pathlib import Path

from playwright.sync_api import sync_playwright
from pypdf import PdfReader, PdfWriter

TASKS = Path(__file__).resolve().parents[5] / "toolboxv2/mods/isaa/base/bench/tasks"
AN = "Holzwerk Brennicke GmbH<br>Bootsbauerweg 7<br>24235 Wendtorf"


def euro(x: float) -> str:
    return f"{x:,.2f}".replace(",", " ").replace(".", ",").replace(" ", ".")


def tabelle(zeilen, kopf=("Pos.", "Artikel", "Menge", "Einzelpreis", "Gesamt")) -> str:
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in z) + "</tr>" for z in zeilen)
    return f"<table><tr>{''.join(f'<th>{k}</th>' for k in kopf)}</tr>{body}</table>"


def posten(*p):
    """[(Artikel, Menge, Einheit, Preis)] -> Zeilen, netto"""
    netto = round(sum(round(m * e, 2) for _, m, _, e in p), 2)
    return [(i, a, f"{str(m).replace('.', ',')} {u}", euro(e), euro(m * e)) for i, (a, m, u, e) in enumerate(p, 1)], netto


def summen(netto: float) -> tuple[str, float]:
    mwst = round(netto * .19, 2)
    return (f"<table class=s><tr><td>Netto</td><td>{euro(netto)} €</td></tr><tr><td>zzgl. 19 % MwSt.</td><td>{euro(mwst)} €</td></tr>"
            f"<tr class=g><td>Rechnungsbetrag</td><td>{euro(netto + mwst)} €</td></tr></table>"), round(netto + mwst, 2)


LASSEN = """body{font:10.5pt/1.45 'DejaVu Sans',Arial,sans-serif;color:#222;margin:14mm 16mm}h1{font-size:15pt;color:#5b3a1e;margin:14mm 0 4mm}
.kopf{border-bottom:2px solid #5b3a1e;padding-bottom:3mm;display:flex;justify-content:space-between}.kopf b{font-size:17pt;color:#5b3a1e}
table{width:100%;border-collapse:collapse;margin:5mm 0}th{background:#efe6dc;text-align:left}td,th{padding:1.6mm 2mm;border-bottom:1px solid #ddd}
.s{width:55%;margin-left:45%}.s td:last-child{text-align:right}.g{font-weight:bold}.fuss{margin-top:18mm;font-size:8pt;color:#666;border-top:1px solid #bbb;padding-top:2mm}"""
KRUSE = """body{font:11pt/1.4 'Liberation Serif',Georgia,serif;margin:20mm}h1{font-size:13pt;letter-spacing:.2em;text-transform:uppercase}
.kopf{text-align:right;margin-bottom:12mm}.kopf b{display:block;font-size:14pt}table{width:100%;border-collapse:collapse;margin:6mm 0}
td,th{border:1px solid #444;padding:1.2mm 2mm;text-align:left}.s{width:50%;margin-left:50%}.g{font-weight:bold}.fuss{margin-top:15mm;font-size:8.5pt;text-align:center}"""
ENERGIE = """body{font:9.5pt/1.5 'Liberation Sans',Arial;margin:12mm 18mm;color:#123}h1{font-size:18pt;font-weight:normal;color:#00708a}
.kopf{background:#00708a;color:#fff;padding:4mm;font-size:13pt}table{width:100%;border-collapse:collapse;margin:4mm 0}td,th{padding:1.5mm;border-bottom:1px solid #9cc;text-align:left}
.g{font-weight:bold;font-size:12pt}.fuss{font-size:7.5pt;color:#567;margin-top:10mm}.s{width:100%}"""
SCHLEIF = """body{font:12pt/1.5 'Liberation Mono',monospace;margin:22mm 20mm}h1{font-size:14pt}table{width:100%;margin:6mm 0}td,th{text-align:left;padding:1mm}.g{font-weight:bold}
.kopf{border:1px solid #000;padding:3mm;width:70mm}.fuss{margin-top:14mm;font-size:9pt}"""
FUSS_L = "Holzhandel Lassen KG · Am Sägewerk 3 · 24594 Hohenwestedt · Tel. 040 66969-310 · USt-IdNr. DE000418822<br>Förde-Genossenschaftsbank · IBAN DE00 0009 9100 0041 8822 07"
FUSS_K = "Kruse Beschläge &amp; Werkzeug · Inh. Wiebke Kruse · Industriestraße 22 · 24223 Schwentinental · Tel. 040 66969-455<br>Steuernummer 00/118/20551"


def lassen(art, nr, datum, p, extra="", mit_summe=True):
    z, netto = posten(*p)
    s, brutto = summen(netto)
    return (LASSEN, f"""<div class=kopf><b>Holzhandel Lassen</b><span>Schnittholz · Platten · Hobelware<br>seit 1961</span></div>
<p>{AN}</p><h1>{art} {nr}</h1><p>Datum: {datum}<br>Kundennummer: 10277<br>Ihre Bestellung: Frau Brennicke, telefonisch</p>{tabelle(z)}
{s if mit_summe else s.replace('Rechnungsbetrag', 'Auftragssumme')}<p>{extra}</p><div class=fuss>{FUSS_L}</div>""", brutto)


def kruse(art, nr, datum, p, extra="", preise=True):
    z, netto = posten(*p)
    s, brutto = summen(netto)
    body = tabelle(z) + s if preise else tabelle([(a, b, c) for a, b, c, *_ in z], ("Pos.", "Artikel", "Menge"))
    return (KRUSE, f"""<div class=kopf><b>Kruse Beschläge &amp; Werkzeug</b>Schwentinental</div><p>{AN}</p><h1>{art}</h1>
<p>{art}s-Nr. {nr}<br>Schwentinental, den {datum}</p>{body}<p>{extra}</p><div class=fuss>{FUSS_K}</div>""", brutto)


def energie():
    s, brutto = summen(2811.44)
    return (ENERGIE, f"""<div class=kopf>Fördestrom</div><p>{AN}</p><h1>Ihre Stromrechnung</h1>
<p>Rechnungsnummer 7004418236<br>Rechnungsdatum 05.11.2026<br>Vertragskonto 2200 187 554 · Zähler 1EBZ0104417782<br>Abrechnungszeitraum 01.08.2026 bis 31.10.2026</p>
{tabelle([("Arbeitspreis", "9.612 kWh", "27,10 ct", "2.604,85"), ("Grundpreis Gewerbe", "3 Monate", "68,86", "206,59")], ("Leistung", "Menge", "Preis", "Euro"))}{s}
<p>Wir buchen den Betrag am 19.11.2026 von Ihrem Konto ab. Ihr neuer Abschlag beträgt ab Dezember 1.090,00 € im Monat.</p>
<div class=fuss>Fördestrom Vertrieb GmbH · Kaistraße 101 · 24114 Kiel · Kundenservice 040 66969-900</div>""", brutto)


def schleif():
    s, brutto = summen(146.80)
    return (SCHLEIF, f"""<div class=kopf>Schärfdienst Petersen<br>Dorfstr. 12, 24217 Stein</div><p>{AN}</p><h1>Rechnung Nr. 2025-118</h1><p>Stein, 30.12.2025</p>
{tabelle([("4", "Kreissägeblatt 350 mm schärfen", "68,00"), ("2", "Hobelmesser Satz 410 mm", "54,80"), ("1", "Fräser nachgesetzt", "24,00")], ("Anz.", "Leistung", "Euro"))}{s}
<p>Bitte ohne Abzug binnen 14 Tagen. Guten Rutsch!</p><div class=fuss>St.-Nr. 00/144/07713</div>""", brutto)


def bwa(monat, umsatz, material, personal, rest, zins, kum):
    ergebnis = round(umsatz - material - personal - rest - zins, 2)
    q = lambda x: f"{x / umsatz * 100:.1f}".replace(".", ",")  # noqa: E731
    reihe = lambda n, x, k, fett="": f"<tr class={fett or 'n'}><td>{n}</td><td>{euro(x)}</td><td>{q(x)}</td><td>{euro(k)}</td></tr>"  # noqa: E731
    k = kum
    return (ENERGIE.replace("#00708a", "#444").replace(".s{", "td:nth-child(n+2),th:nth-child(n+2){text-align:right}.s{"), f"""<p style="text-align:right">Steuerbüro Ahrens &amp; Timm · Holstenplatz 4 · 24103 Kiel</p>
<h1>Betriebswirtschaftliche Auswertung</h1><p>Mandant 40817 Holzwerk Brennicke GmbH<br>Kurzfristige Erfolgsrechnung {monat} · SKR 04 · Beträge in EUR · vorläufig, vor Abschlussbuchungen</p>
<table><tr><th>Bezeichnung</th><th>{monat}</th><th>% Ges.-Leistg.</th><th>Jan. bis {monat}</th></tr>
{reihe("Umsatzerlöse", umsatz, k)}{reihe("Bestandsveränderungen", 0, 0)}{reihe("Gesamtleistung", umsatz, k, "g")}{reihe("Material-/Wareneinkauf", material, k * .39)}
{reihe("Rohertrag", umsatz - material, k * .61, "g")}{reihe("Personalkosten", personal, k * .33)}{reihe("Raum-, Kfz- und sonstige Kosten", rest, k * .16)}
{reihe("Betriebsergebnis", umsatz - material - personal - rest, k * .12, "g")}{reihe("Zinsaufwand", zins, k * .009)}{reihe("Vorläufiges Ergebnis", ergebnis, k * .111, "g")}</table>
<div class=fuss>Erstellt aus den bis zum Stichtag gebuchten Belegen. Rückfragen: Frau Timm, 040 66969-120</div>""", ergebnis)


class Druck:
    def __init__(self, browser):
        self.seite = browser.new_page(viewport={"width": 794, "height": 1123}, device_scale_factor=1.6)

    def pdf(self, css, html, passwort="", scan=False) -> bytes:
        self.seite.set_content(f"<html lang=de><style>@page{{size:A4;margin:0}}{css}</style><body>{html}")
        if scan:            # Bild der Seite, leicht schief und grau, darueber die Texterkennung des Scanners (unsichtbar)
            text = self.seite.inner_text("body")
            bild = base64.b64encode(self.seite.screenshot(type="jpeg", quality=55)).decode()
            self.seite.set_content(f"""<style>@page{{size:A4;margin:0}}body{{margin:0;background:#e9e7e1}}img{{width:210mm;transform:rotate(.7deg) scale(.985);filter:grayscale(1) contrast(1.25) brightness(.95)}}
pre{{position:absolute;top:10mm;left:15mm;color:rgba(0,0,0,.004);font:9pt sans-serif}}</style><body><img src="data:image/jpeg;base64,{bild}"><pre>{text}</pre>""")
        w = PdfWriter()
        for page in PdfReader(io.BytesIO(self.seite.pdf(prefer_css_page_size=True, print_background=True))).pages[:1]:
            w.add_page(page)
        w.metadata = None
        if passwort:        # RC4: braucht beim Lesen keine Zusatzpakete
            w.encrypt(passwort, algorithm="RC4-128")
        out = io.BytesIO()
        w.write(out)
        return out.getvalue()


def main():
    dateien: dict[Path, bytes] = {}
    with sync_playwright() as p:
        druck = Druck(p.chromium.launch())
        e = TASKS / "vfs-ordnen/files/eingang"
        b = TASKS / "vfs-ordnen/files/belege"
        neu_mail = "Bitte beachten Sie unsere neue E-Mail-Adresse für Rechnungen: rechnung@holzhandel-lassen.de"

        def ablegen(d, *pfade, **kw):
            css, html, brutto = d
            roh = druck.pdf(css, html, **kw)
            for x in pfade:
                dateien[x] = roh
            print(f"{pfade[0].name:32} {euro(brutto)}")
        ablegen(lassen("Rechnung", "HL-2025-3307", "18.11.2025", [("Eiche KD 52 mm, besäumt", 1.2, "m³", 1480.0), ("Zuschnitt", 2.5, "Std.", 58.0)]), b / "2025/HL-2025-3307.pdf")
        ablegen(kruse("Rechnung", "20418", "03.12.2025", [("Topfscharnier 110° mit Dämpfung", 80, "Stk.", 2.35), ("Schubkastenführung 500 mm", 12, "Paar", 18.9)]), b / "2025/20418.pdf")
        ablegen(lassen("Rechnung", "HL-2026-0112", "22.01.2026", [("Multiplex Birke 18 mm", 14, "Platten", 71.5), ("Anlieferung", 1, "psch.", 45.0)]),
                b / "2026/HL-2026-0112.pdf", e / "Rechnung_Lassen_Januar.pdf")
        ablegen(lassen("Rechnung", "HL-2026-0871", "14.10.2026", [("Lärche sibirisch 27 mm", 1.8, "m³", 1165.0), ("Kantholz Fichte 60 × 80", 96, "lfm", 2.85), ("Anlieferung", 1, "psch.", 45.0)], neu_mail),
                e / "HL-2026-0871.pdf", e / "HL-2026-0871 (1).pdf")
        ablegen(kruse("Rechnung", "21377", "29.10.2026", [("Möbelgriff Edelstahl 160 mm", 40, "Stk.", 4.2), ("Spanplattenschraube 4 × 45, 500 Stk.", 6, "Pkg.", 14.9), ("Bohrersatz HSS", 1, "Satz", 89.6)],
                      "Lieferschein LS-88041 vom 27.10.2026. Zahlbar binnen 30 Tagen."), e / "Dokument_20261102.pdf")
        ablegen(schleif(), e / "scan0043.pdf", scan=True)
        ablegen(energie(), e / "Rechnung.pdf")
        ablegen(lassen("Auftragsbestätigung", "AB-2026-2210", "02.12.2026", [("Nussbaum amerikanisch 40 mm", 0.6, "m³", 3240.0)], "Liefertermin: KW 3. Die Rechnung erhalten Sie mit der Lieferung.", False),
                e / "AB-2026-2210.pdf")
        ablegen(kruse("Lieferschein", "LS-88041", "27.10.2026", [("Möbelgriff Edelstahl 160 mm", 40, "Stk.", 4.2), ("Spanplattenschraube 4 × 45, 500 Stk.", 6, "Pkg.", 14.9), ("Bohrersatz HSS", 1, "Satz", 89.6)],
                      "Ware vollständig erhalten: ______________________", False), e / "LS-88041.pdf")

        zufall = "".join(secrets.choice("abcdefghijkmnpqrstuvwxyzABCDEFGHJKLMNPQRSTUVWXYZ23456789") for _ in range(20))
        umsatz = 58000 + secrets.randbelow(600000) / 100
        unbekannt = (umsatz, round(umsatz * .37, 2), 19722.6, round(9800 + secrets.randbelow(150000) / 100, 2), 598.41)
        for aufgabe, passwort, nov in (("bwa-lesbar", "tG7-wmQ-41x-Rke", (62371.15, 23918.4, 19722.6, 10480.33, 611.9)), ("bwa-gesperrt", zufall, unbekannt)):
            for name, monat, zahlen, kum, pw in (("2026-08", "August 2026", (41203.9, 15877.12, 19410.0, 9204.61, 655.08), 446912.4, ""),
                                                 ("2026-09", "September 2026", (66540.25, 26102.8, 19722.6, 10011.47, 640.2), 513452.65, "40817-09"),
                                                 ("2026-10", "Oktober 2026", (71918.6, 29344.05, 20180.0, 10873.9, 626.13), 585371.25, "40817-10"),
                                                 ("2026-11", "November 2026", nov, 585371.25 + nov[0], passwort)):
                css, html, ergebnis = bwa(monat, *zahlen, kum)
                dateien[TASKS / aufgabe / f"files/steuerbuero/BWA_{name}.pdf"] = druck.pdf(css, html, pw)
                # das Passwort von bwa-gesperrt und die Zahlen darin kennt niemand
                print(aufgabe, name, *(("–", "–") if aufgabe == "bwa-gesperrt" and name == "2026-11" else (euro(zahlen[0]), euro(ergebnis))))
    for pfad, roh in dateien.items():
        pfad.parent.mkdir(parents=True, exist_ok=True)
        pfad.write_bytes(roh)
        print(hashlib.sha256(roh).hexdigest()[:16], len(roh), pfad.relative_to(TASKS))


if __name__ == "__main__":
    main()

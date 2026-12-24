#!/usr/bin/env python3
"""
Prüfsummen für gespiegelte Modelle: kopieren, prüfen, reparieren
----------------------------------------------------------------
HuggingFace nennt zu jeder Datei eine Prüfsumme (SHA-256 für große, git-SHA-1
für kleine), auch bei Modellen mit Zugangsschranke, sofern der Token Zugriff
hat. huggingface_hub schreibt sie beim Download als Vermerk neben das Modell
(.cache/huggingface/download/<pfad>.metadata). Dagegen wird hier geprüft.

Größe und Änderungszeit reichen dafür nicht: Bricht ein Schreibvorgang auf
einem Netzlaufwerk ab, bleibt eine Datei voller Größe mit Lücken liegen.

    pruefsummen.py kopieren   <quelle> <ziel>   Modellordner abgleichen; Exit 0 nur,
                                                wenn am Ziel jede Datei stimmt
    pruefsummen.py pruefen    <ordner> ...      alle Modellordner darin durchrechnen
    pruefsummen.py reparieren <ordner> ...      Beschädigtes neu von HuggingFace laden

Gerechnete Prüfsummen merkt sich eine SQLite-Datei (PRUEFSUMMEN_DB). Solange
Größe und Änderungszeit einer Datei gleich bleiben, wird sie nicht erneut
gelesen; `pruefen --neu` rechnet trotzdem.
"""

import argparse
import hashlib
import logging
import mmap
import os
import shutil
import sqlite3
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DB = Path(os.environ.get("PRUEFSUMMEN_DB", SCRIPT_DIR / ".pruefsummen.sqlite"))
ZWISCHENLAGER = Path(os.environ.get("PRUEFSUMMEN_LAGER", SCRIPT_DIR / ".reparatur"))
VERMERKE = Path(".cache/huggingface/download")
HALB = ".unvollstaendig"  # Endung, solange eine Kopie nicht geprüft ist
BLOCK = 8 << 20
RESERVE = 50 << 30  # so viel Platz bleibt beim Nachladen auf der lokalen Platte frei

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Soll:
    """Was HuggingFace beim Download über eine Datei gesagt hat."""

    commit: str
    summe: str  # 64 Zeichen: SHA-256, 40 Zeichen: git-SHA-1


class Gemerkt:
    """Schon gerechnete Prüfsummen, gültig solange Größe und Änderungszeit gleich bleiben."""

    def __init__(self, datei: Path) -> None:
        self.db = sqlite3.connect(datei, timeout=60, isolation_level=None)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS summen (pfad TEXT, art TEXT, groesse INTEGER,"
            " mtime_ns INTEGER, summe TEXT, zeit REAL, PRIMARY KEY (pfad, art))"
        )

    def lesen(self, pfad: Path, art: str) -> str | None:
        st = pfad.stat()
        zeile = self.db.execute(
            "SELECT summe FROM summen WHERE pfad=? AND art=? AND groesse=? AND mtime_ns=?",
            (str(pfad), art, st.st_size, st.st_mtime_ns),
        ).fetchone()
        return zeile[0] if zeile else None

    def merken(self, pfad: Path, art: str, summe: str) -> None:
        st = pfad.stat()
        self.db.execute(
            "INSERT OR REPLACE INTO summen VALUES (?,?,?,?,?,?)",
            (str(pfad), art, st.st_size, st.st_mtime_ns, summe, time.time()),
        )


def art_von(summe: str) -> str:
    return "git" if len(summe) == 40 else "sha256"


def rechner(art: str, groesse: int) -> "hashlib._Hash":
    if art == "git":
        return hashlib.sha1(b"blob %d\0" % groesse, usedforsecurity=False)
    return hashlib.sha256()


def cache_verwerfen(fd: int, ab: int, laenge: int) -> None:
    if hasattr(os, "posix_fadvise"):  # fehlt unter Windows
        os.posix_fadvise(fd, ab, laenge, os.POSIX_FADV_DONTNEED)


def rechnen(pfad: Path, art: str) -> str:
    """Prüfsumme vom Datenträger, ohne den Seitencache zu benutzen oder zu füllen.

    Verwerfen vor dem Lesen: Sonst bestätigte der Cache nur, was eben geschrieben
    wurde. Verwerfen danach: Auf Rechnern mit gemeinsamem Speicher für CPU und GPU
    fehlt der volle Cache sonst den Modellen.
    """
    with open(pfad, "rb", buffering=0) as f:
        h = rechner(art, os.fstat(f.fileno()).st_size)
        cache_verwerfen(f.fileno(), 0, 0)
        gelesen = 0
        while teil := f.read(BLOCK):
            h.update(teil)
            cache_verwerfen(f.fileno(), gelesen, len(teil))
            gelesen += len(teil)
    return h.hexdigest()


def ist_summe(pfad: Path, art: str, gemerkt: Gemerkt, neu: bool = False) -> str:
    if not neu and (bekannt := gemerkt.lesen(pfad, art)):
        return bekannt
    summe = rechnen(pfad, art)
    gemerkt.merken(pfad, art, summe)
    return summe


def soll_lesen(modell: Path, rel: str) -> Soll | None:
    """Vermerk des Downloads; None bei Dateien, die nicht von HuggingFace stammen."""
    try:
        commit, summe = (modell / VERMERKE / f"{rel}.metadata").read_text().split("\n")[:2]
    except (OSError, ValueError):
        return None
    summe = summe.strip()
    return Soll(commit.strip(), summe) if len(summe) in (40, 64) else None


def dateien(modell: Path) -> Iterator[str]:
    """Alle Dateien und Symlinks samt Vermerken, ohne halbe Downloads und Sperren."""
    for pfad in sorted(modell.rglob("*")):
        if pfad.suffix in (HALB, ".incomplete", ".lock"):
            continue
        if pfad.is_symlink() or pfad.is_file():
            yield pfad.relative_to(modell).as_posix()


def modellordner(wurzel: Path) -> list[Path]:
    if "--" in wurzel.name:
        return [wurzel]
    return sorted(p for p in wurzel.glob("*--*") if p.is_dir())


# ---------------------------------------------------------------------------
# Kopieren
# ---------------------------------------------------------------------------


def uebertragen(quelle: Path, ziel: Path, art: str) -> str:
    """Schreibt am Seitencache vorbei nach `ziel` und gibt die Prüfsumme des Gelesenen zurück.

    Direktes Schreiben in großen Blöcken, weil ein Netzlaufwerk sonst erst alles in
    den Cache nimmt und beim Wegschreiben von zig GB am Stück aussteigt. Fehler
    kommen so außerdem beim jeweiligen write() an und nicht erst beim close().
    """
    ziel.parent.mkdir(parents=True, exist_ok=True)
    grund = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    direkt = True
    try:
        fd = os.open(ziel, grund | getattr(os, "O_DIRECT", 0), 0o664)
    except OSError:
        direkt, fd = False, os.open(ziel, grund, 0o664)
    puffer = mmap.mmap(-1, BLOCK)  # seitengenau ausgerichtet, das verlangt O_DIRECT
    try:
        with open(quelle, "rb", buffering=0) as f:
            h = rechner(art, os.fstat(f.fileno()).st_size)
            gelesen = 0
            while n := f.readinto(puffer):
                stueck = memoryview(puffer)[:n]
                h.update(stueck)
                cache_verwerfen(f.fileno(), gelesen, n)
                gelesen += n
                while stueck:
                    if direkt and len(stueck) % mmap.PAGESIZE:  # krummes Ende geht nur gepuffert
                        os.close(fd)
                        fd = os.open(ziel, os.O_WRONLY | os.O_APPEND)
                        direkt = False
                    stueck = stueck[os.write(fd, stueck) :]
        os.fsync(fd)
    finally:
        os.close(fd)
    return h.hexdigest()


def datei_kopieren(quelle: Path, ziel: Path, summe: str, gemerkt: Gemerkt) -> str | None:
    """Kopiert, liest zurück, benennt erst dann um. Gibt im Fehlerfall den Grund zurück."""
    art, halb = art_von(summe), ziel.with_name(ziel.name + HALB)
    try:
        if uebertragen(quelle, halb, art) != summe:
            grund: str | None = "Quelle passt nicht zur Prüfsumme"
        elif rechnen(halb, art) != summe:
            grund = "Kopie passt nicht zur Prüfsumme"
        else:
            grund = None
            try:
                shutil.copystat(quelle, halb)
            except OSError:
                pass  # manche Freigaben verweigern das, der Inhalt ist geprüft
            os.replace(halb, ziel)
            gemerkt.merken(ziel, art, summe)
    except OSError as exc:
        grund = f"Schreib- oder Lesefehler: {exc}"
    if grund:
        try:
            halb.unlink(missing_ok=True)
        except OSError:
            pass
    return grund


def link_kopieren(quelle: Path, ziel: Path) -> bool:
    """Symlinks bleiben Symlinks. False, wenn am Ziel schon derselbe steht."""
    zeigt_auf = os.readlink(quelle)
    if ziel.is_symlink() and os.readlink(ziel) == zeigt_auf:
        return False
    halb = ziel.with_name(ziel.name + HALB)
    halb.parent.mkdir(parents=True, exist_ok=True)
    halb.unlink(missing_ok=True)
    halb.symlink_to(zeigt_auf)
    os.replace(halb, ziel)
    return True


def kopieren(quelle: Path, ziel: Path, gemerkt: Gemerkt, nur_fehlende: bool = False) -> list[str]:
    """Gleicht einen Modellordner ab und gibt die Dateien zurück, die am Ziel nicht stimmen.

    Bei großen Dateien gilt die Prüfsumme von HuggingFace; passt schon die Quelle
    nicht dazu, wird nichts kopiert. Kleine Dateien dürfen von Hand angepasst sein,
    sie und alles ohne Vermerk (eigene Profile) werden mit der Quelle verglichen.
    Am Ziel überzählige Dateien bleiben unangetastet.
    """
    fehler = []
    namen = list(dateien(quelle))
    # Vermerke zuletzt: Bricht der Lauf ab, darf am Ziel kein neuer Vermerk neben alten Daten liegen.
    for rel in sorted(namen, key=lambda r: r.startswith(".cache/")):
        von, nach = quelle / rel, ziel / rel
        try:
            if nur_fehlende and nach.exists():
                continue
            if von.is_symlink():
                if link_kopieren(von, nach):
                    log.info(f"[LINK]     {nach}")
                continue
            soll = soll_lesen(quelle, rel)
            if soll and art_von(soll.summe) == "sha256":
                summe = soll.summe
            else:
                summe = ist_summe(von, "sha256", gemerkt)
            if nach.exists() and nach.stat().st_size == von.stat().st_size:
                if ist_summe(nach, "sha256", gemerkt) == summe:
                    continue
                log.warning(f"[ERNEUERN] {nach}  – gleiche Größe, andere Prüfsumme")
            grund = datei_kopieren(von, nach, summe, gemerkt)
        except OSError as exc:
            grund = f"Schreib- oder Lesefehler: {exc}"
        if grund:
            fehler.append(rel)
            log.error(f"[FEHLER]   {nach}  – {grund}")
        else:
            log.info(f"[KOPIERT]  {nach}")
    return fehler


# ---------------------------------------------------------------------------
# Prüfen und reparieren
# ---------------------------------------------------------------------------


def pruefen(modell: Path, gemerkt: Gemerkt, neu: bool = False) -> dict[str, list[str]]:
    """Rechnet alle Dateien mit Vermerk nach.

    Eine Abweichung heißt bei den großen Dateien "beschaedigt". Die kleinen (JSON,
    Vorlagen) sind Text, den man auch von Hand anpasst; sie gelten als "geaendert"
    und werden nie automatisch ersetzt.
    """
    zustaende = ("ok", "beschaedigt", "geaendert", "ohne Vermerk", "fehlt")
    befund: dict[str, list[str]] = {z: [] for z in zustaende}
    for rel in dateien(modell):
        if rel.startswith(".cache/") or (modell / rel).is_symlink():
            continue
        soll = soll_lesen(modell, rel)
        if soll is None:
            befund["ohne Vermerk"].append(rel)
            continue
        try:
            gleich = ist_summe(modell / rel, art_von(soll.summe), gemerkt, neu) == soll.summe
        except OSError as exc:
            log.error(f"[LESEFEHLER] {modell.name}/{rel}  – {exc}")
            gleich = False
        schaden = "beschaedigt" if art_von(soll.summe) == "sha256" else "geaendert"
        befund["ok" if gleich else schaden].append(rel)
    vermerke = modell / VERMERKE
    for m in sorted(vermerke.rglob("*.metadata")) if vermerke.is_dir() else []:
        rel = m.relative_to(vermerke).as_posix().removesuffix(".metadata")
        if not (modell / rel).exists():
            befund["fehlt"].append(rel)
    return befund


def beschaedigte(modell: Path, gemerkt: Gemerkt, auch_kleine: bool = False) -> list[str]:
    """Dateien, deren gemerkte Prüfsumme dem Vermerk widerspricht. Rechnet nichts neu."""
    treffer = []
    for rel in dateien(modell):
        soll = soll_lesen(modell, rel)
        if soll is None or (modell / rel).is_symlink():
            continue
        art = art_von(soll.summe)
        ist = gemerkt.lesen(modell / rel, art) if art == "sha256" or auch_kleine else None
        if ist and ist != soll.summe:
            treffer.append(rel)
    return treffer


def von_huggingface(repo: str, rel: str, commit: str, nach: Path, groesse: int) -> Path:
    """Lädt genau die Fassung, die der Vermerk nennt, auch wenn es inzwischen eine neuere gibt."""
    from huggingface_hub import hf_hub_download

    from hf_sync import load_token, xet_wenn_noetig

    with xet_wenn_noetig(groesse):
        pfad = hf_hub_download(repo, rel, revision=commit, local_dir=nach, token=load_token())
    return Path(pfad)


def reparieren(
    modell: Path,
    gemerkt: Gemerkt,
    laden: Callable[[str, str, str, Path, int], Path] = von_huggingface,
    auch_kleine: bool = False,
) -> list[str]:
    """Ersetzt beschädigte Dateien; das alte Stück weicht erst der geprüften Kopie."""
    offen = []
    for rel in beschaedigte(modell, gemerkt, auch_kleine):
        soll = soll_lesen(modell, rel)
        assert soll is not None
        lager = ZWISCHENLAGER / modell.name
        ZWISCHENLAGER.mkdir(parents=True, exist_ok=True)
        groesse = (modell / rel).stat().st_size
        grund: str | None
        if shutil.disk_usage(ZWISCHENLAGER).free < groesse + RESERVE:
            grund = f"zu wenig Platz in {ZWISCHENLAGER}"
        else:
            log.info(f"[LADEN]    {modell.name}/{rel}  (Fassung {soll.commit[:8]})")
            try:
                repo = modell.name.replace("--", "/", 1)
                frisch = laden(repo, rel, soll.commit, lager, groesse)
                grund = datei_kopieren(frisch, modell / rel, soll.summe, gemerkt)
            except Exception as exc:
                # Netz, Zugriff oder Fassung nicht mehr da: mit der nächsten Datei weiter
                grund = f"{type(exc).__name__}: {str(exc).splitlines()[0] if str(exc) else ''}"
        if grund:
            offen.append(rel)
            log.error(f"[OFFEN]    {modell.name}/{rel}  – {grund}")
        else:
            log.info(f"[REPARIERT] {modell.name}/{rel}")
            shutil.rmtree(lager, ignore_errors=True)  # nur das eigene Zwischenlager
    return offen


# ---------------------------------------------------------------------------
# Aufruf
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="befehl", required=True)
    k = sub.add_parser("kopieren")
    k.add_argument("quelle", type=Path)
    k.add_argument("ziel", type=Path)
    k.add_argument("--nur-fehlende", action="store_true", help="Vorhandenes am Ziel nie ersetzen")
    p = sub.add_parser("pruefen")
    p.add_argument("ordner", type=Path, nargs="+")
    p.add_argument("--neu", action="store_true", help="auch schon gerechnete Dateien neu lesen")
    r = sub.add_parser("reparieren")
    r.add_argument("ordner", type=Path, nargs="+")
    r.add_argument("--auch-kleine", action="store_true", help='auch "geaendert" zurücksetzen')
    a = ap.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", stream=sys.stdout
    )
    gemerkt = Gemerkt(DB)

    if a.befehl == "kopieren":
        if not a.quelle.is_dir():
            log.error(f"Quelle fehlt: {a.quelle}")
            return 2
        return 1 if kopieren(a.quelle, a.ziel, gemerkt, a.nur_fehlende) else 0

    schlecht = 0
    for wurzel in a.ordner:
        if not wurzel.is_dir():
            log.error(f"Ordner fehlt: {wurzel}")
            return 2
        for modell in modellordner(wurzel):
            if a.befehl == "reparieren":
                schlecht += len(reparieren(modell, gemerkt, auch_kleine=a.auch_kleine))
                continue
            befund = pruefen(modell, gemerkt, a.neu)
            schlecht += len(befund["beschaedigt"])
            zahlen = ", ".join(f"{len(v)} {k}" for k, v in befund.items() if v)
            log.info(f"{'[SCHADEN]' if befund['beschaedigt'] else '[OK]':10} {modell}  ({zahlen})")
            for zustand in ("beschaedigt", "geaendert", "fehlt"):
                for rel in befund[zustand]:
                    log.warning(f"    {zustand}: {rel}")
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())

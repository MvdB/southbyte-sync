#!/usr/bin/env python3
"""
Prüfsummen für gespiegelte Modelle: kopieren, prüfen, reparieren
----------------------------------------------------------------
HuggingFace nennt zu jeder Datei eine Prüfsumme (SHA-256 für große, git-SHA-1
für kleine), auch bei Modellen mit Zugangsschranke, sofern der Token Zugriff
hat. huggingface_hub schreibt sie beim Download als Vermerk neben das Modell
(.cache/huggingface/download/<pfad>.metadata). Dagegen wird hier geprüft.
`reparieren` fragt zusätzlich HuggingFace selbst: In einem alten Spiegel kann auch
der Vermerk veraltet sein, dann bestätigt er eine veraltete Datei.

Größe und Änderungszeit reichen dafür nicht: Bricht ein Schreibvorgang auf
einem Netzlaufwerk ab, bleibt eine Datei voller Größe mit Lücken liegen.

    pruefsummen.py kopieren   <quelle> <ziel>   Modellordner abgleichen; Exit 0 nur,
                                                wenn am Ziel jede Datei stimmt
    pruefsummen.py pruefen    <ordner> ...      alle Modellordner darin durchrechnen
    pruefsummen.py reparieren <ordner> ...      Beschädigtes und Veraltetes neu laden

Gerechnete Prüfsummen merkt sich eine SQLite-Datei (PRUEFSUMMEN_DB). Solange
Größe und Änderungszeit einer Datei gleich bleiben, wird sie nicht erneut
gelesen; `pruefen --neu` rechnet trotzdem.
"""

import argparse
import hashlib
import json
import logging
import mmap
import os
import shutil
import sqlite3
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DB = Path(os.environ.get("PRUEFSUMMEN_DB", SCRIPT_DIR / ".pruefsummen.sqlite"))
ZWISCHENLAGER = Path(os.environ.get("PRUEFSUMMEN_LAGER", SCRIPT_DIR / ".reparatur"))
VERMERKE = Path(".cache/huggingface/download")
HALB = ".unvollstaendig"  # Endung, solange eine Kopie nicht geprüft ist
BLOCK = 8 << 20
SYNC_STAND = SCRIPT_DIR / ".sync_state.json"  # je Modell der Commit, den hf_sync.py zuletzt holte
TAG = 86400
AUSFALL = "Schreib- oder Lesefehler"
AUSFAELLE_HOECHSTENS = 3  # in Folge, danach ist das Laufwerk weg und nicht nur kurz still
RESERVE = 50 << 30  # so viel Platz bleibt beim Kopieren und Nachladen auf jeder Platte frei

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
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS abgleich (modell TEXT PRIMARY KEY, offen INTEGER, zeit REAL)"
        )

    def erledigt(self, modell: Path) -> bool:
        """Mit HuggingFace abgeglichen; ein Rest wird frühestens nach einem Tag erneut versucht."""
        zeile = self.db.execute(
            "SELECT offen, zeit FROM abgleich WHERE modell=?", (str(modell),)
        ).fetchone()
        return bool(zeile) and (zeile[0] == 0 or time.time() - zeile[1] < TAG)

    def abgeglichen(self, modell: Path, offen: int) -> None:
        self.db.execute(
            "INSERT OR REPLACE INTO abgleich VALUES (?,?,?)", (str(modell), offen, time.time())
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
        ziel.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(ziel.parent).free < quelle.stat().st_size + RESERVE:
            return f"zu wenig Platz in {ziel.parent}"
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
        grund = f"{AUSFALL}: {exc}"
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
            grund = f"{AUSFALL}: {exc}"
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


class Hub:
    """Was `reparieren` von HuggingFace braucht."""

    def __init__(self) -> None:
        from huggingface_hub import HfApi

        from hf_sync import load_token

        self.token = load_token()
        self.api = HfApi()

    def soll(self, repo: str, commit: str) -> dict[str, Soll]:
        """Alle Dateien einer Fassung mit ihrer Prüfsumme."""
        info = self.api.model_info(repo, revision=commit, files_metadata=True, token=self.token)
        summen = {s.rfilename: s.lfs.sha256 if s.lfs else s.blob_id for s in info.siblings or []}
        return {rel: Soll(commit, summe) for rel, summe in summen.items() if summe}

    def commits(self, repo: str) -> list[str]:
        return [c.commit_id for c in self.api.list_repo_commits(repo, token=self.token)]

    def laden(self, repo: str, rel: str, commit: str, nach: Path, groesse: int) -> Path:
        from huggingface_hub import hf_hub_download

        from hf_sync import xet_wenn_noetig

        with xet_wenn_noetig(groesse):
            pfad = hf_hub_download(repo, rel, revision=commit, local_dir=nach, token=self.token)
        return Path(pfad)


def letzte_fassung(modell: Path) -> str | None:
    """Der Commit, auf dem der Modellordner stehen soll.

    Maßgeblich ist, was hf_sync.py zuletzt geholt hat. Fehlt der Eintrag, gilt der
    jüngste Vermerk: Ein Download schreibt alle Vermerke neu, ältere daneben sind Reste.
    """
    try:
        stand = json.loads(SYNC_STAND.read_text(encoding="utf-8"))
        if commit := stand.get(modell.name.replace("--", "/", 1), {}).get("sha"):
            return str(commit)
    except (OSError, json.JSONDecodeError):
        pass
    juengster: tuple[float, str | None] = (0.0, None)
    for vermerk in (modell / VERMERKE).rglob("*.metadata"):
        zeilen = vermerk.read_text().split("\n")
        try:
            juengster = max(juengster, (float(zeilen[2]), zeilen[0]), key=lambda x: x[0])
        except (IndexError, ValueError):
            continue
    return juengster[1]


def vermerken(modell: Path, rel: str, soll: Soll) -> None:
    if soll_lesen(modell, rel) != soll:
        ziel = modell / VERMERKE / f"{rel}.metadata"
        ziel.parent.mkdir(parents=True, exist_ok=True)
        halb = ziel.with_name(ziel.name + HALB)
        halb.write_text(f"{soll.commit}\n{soll.summe}\n{time.time()}\n")
        os.replace(halb, ziel)


def datei_ersetzen(modell: Path, rel: str, soll: Soll, gemerkt: Gemerkt, hub: Hub) -> str | None:
    """Lädt eine Datei neu und tauscht sie geprüft aus. Gibt im Fehlerfall den Grund zurück."""
    lager = ZWISCHENLAGER / modell.name
    ZWISCHENLAGER.mkdir(parents=True, exist_ok=True)
    groesse = (modell / rel).stat().st_size
    if shutil.disk_usage(ZWISCHENLAGER).free < groesse + RESERVE:
        return f"zu wenig Platz in {ZWISCHENLAGER}"
    log.info(f"[LADEN]    {modell.name}/{rel}  (Fassung {soll.commit[:8]})")
    try:
        frisch = hub.laden(modell.name.replace("--", "/", 1), rel, soll.commit, lager, groesse)
    except Exception as exc:  # Netz oder Zugriff: Die nächste Datei kann trotzdem gehen
        return f"{type(exc).__name__}: {(str(exc).splitlines() or [''])[0]}"
    grund = datei_kopieren(frisch, modell / rel, soll.summe, gemerkt)
    if not grund:
        shutil.rmtree(lager, ignore_errors=True)  # nur das eigene Zwischenlager
    return grund


def reparieren(modell: Path, gemerkt: Gemerkt, hub: Hub) -> list[str]:
    """Bringt einen Modellordner auf eine einheitliche, unbeschädigte Fassung.

    Verglichen wird mit HuggingFace in der Fassung von `letzte_fassung`. Große
    Dateien, die abweichen, werden ersetzt. Eine kleine nur, wenn ihr Inhalt einer
    früheren Fassung entspricht, also veraltet ist; sonst hat sie jemand angepasst,
    und sie bleibt. Das alte Stück weicht immer erst der geprüften Kopie.
    """
    repo, commit = modell.name.replace("--", "/", 1), letzte_fassung(modell)
    if commit is None:
        log.warning(f"[OHNE STAND] {modell.name}  – nicht von HuggingFace oder ohne Vermerke")
        return []
    try:
        fassung = hub.soll(repo, commit)
    except Exception as exc:
        log.error(f"[OFFEN]    {modell.name}  – {type(exc).__name__}, Fassung {commit[:8]}")
        return ["(Fassung nicht abrufbar)"]

    offen: list[str] = []
    frueher: list[dict[str, Soll]] | None = None
    for rel, soll in sorted(fassung.items()):
        datei = modell / rel
        if datei.is_symlink() or not datei.exists():
            continue  # bewusst nicht geladen oder von hf_sync.py aufgeräumt
        art = art_von(soll.summe)
        ist = ist_summe(datei, art, gemerkt)
        if ist != soll.summe:
            if art == "git":
                if frueher is None:
                    frueher = [hub.soll(repo, c) for c in hub.commits(repo)]
                if not any(rel in f and f[rel].summe == ist for f in frueher):
                    log.info(f"[GEÄNDERT] {modell.name}/{rel}  – kein Original, bleibt so")
                    continue
            if grund := datei_ersetzen(modell, rel, soll, gemerkt, hub):
                if grund.startswith(AUSFALL):
                    raise OSError(f"{rel}: {grund}")  # nicht erst morgen wieder versuchen
                offen.append(rel)
                log.error(f"[OFFEN]    {modell.name}/{rel}  – {grund}")
                continue
            log.info(f"[REPARIERT] {modell.name}/{rel}")
        vermerken(modell, rel, soll)
    return offen


def alle_reparieren(modelle: list[Path], gemerkt: Gemerkt, hub: Hub, neu: bool = False) -> int:
    """Repariert der Reihe nach und gibt zurück, wie viel offen blieb.

    Antwortet Laufwerk oder Netz nicht, kommt das nächste Modell dran. Das betroffene
    gilt nicht als abgeglichen, der nächste Lauf versucht es also gleich wieder. Fallen
    mehrere in Folge aus, endet der Lauf: Jeder Zugriff wartet sonst minutenlang.
    """
    schlecht = ausfaelle = 0
    for modell in modelle:
        if not neu and gemerkt.erledigt(modell):
            continue
        try:
            offen = reparieren(modell, gemerkt, hub)
        except Exception as exc:
            log.error(f"[OFFEN]    {modell.name}  – {type(exc).__name__}: {exc}")
            schlecht, ausfaelle = schlecht + 1, ausfaelle + 1
            if ausfaelle == AUSFAELLE_HOECHSTENS:
                log.error(f"[ABBRUCH]  {ausfaelle} Modelle in Folge nicht lesbar, Rest später")
                break
            continue
        gemerkt.abgeglichen(modell, len(offen))
        schlecht, ausfaelle = schlecht + len(offen), 0
    return schlecht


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
    r.add_argument("--neu", action="store_true", help="auch schon abgeglichene Modelle")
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

    hub = Hub() if a.befehl == "reparieren" else None
    schlecht = 0
    for wurzel in a.ordner:
        if not wurzel.is_dir():
            log.error(f"Ordner fehlt: {wurzel}")
            return 2
        if hub:
            schlecht += alle_reparieren(modellordner(wurzel), gemerkt, hub, a.neu)
            continue
        for modell in modellordner(wurzel):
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

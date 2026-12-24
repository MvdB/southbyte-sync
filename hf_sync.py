#!/usr/bin/env python3
"""
HuggingFace 'LocalCache' Collection Sync
-----------------------------------------
Lädt alle Modelle aus der HF-Collection "LocalCache" herunter und prüft
auf Aktualisierungen. Bereits heruntergeladene, aktuelle Modelle werden
übersprungen.

Verzeichnisstruktur:
    ./mistralai--Mistral-7B-v0.1/
    ./meta-llama--Llama-3-8B/
    ...

Konfiguration:
    .env Datei im selben Verzeichnis mit HF_TOKEN=hf_...
    HF_PRUNE_MODE=move|delete|report steuert, was mit Dateien passiert,
    die es stromaufwärts nicht mehr gibt (Vorgabe: move).
    HF_MIN_FREE_GB so viel Platz bleibt auf der Platte immer frei (Vorgabe: 200).

Aufruf:
    hf_sync.py           synchronisieren
    hf_sync.py --platz   nur zeigen, was aussteht und ob es auf die Platte passt
"""

import argparse
import json
import logging
import os
import shutil
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi, constants, hf_hub_download, snapshot_download
from huggingface_hub.utils import (
    GatedRepoError,
    RepositoryNotFoundError,
    filter_repo_objects,
)

from pruefsummen import DB, VERMERKE, Gemerkt, pruefen, soll_lesen

# ---------------------------------------------------------------------------
# Pfade und .env
# ---------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).parent
ENV_FILE = SCRIPT_DIR / ".env"
STATE_FILE = SCRIPT_DIR / ".sync_state.json"
LOG_FILE = SCRIPT_DIR / "hf_sync.log"

# Muss vor dem Konfigurationsblock stehen: die Konstanten dort werden beim Import
# ausgewertet, ein später geladenes .env käme zu spät und würde stillschweigend
# ignoriert. Ohne override, damit ein einmaliges `HF_PRUNE_MODE=report ./hf_sync.sh`
# auch wirklich greift statt still vom .env-Wert überschrieben zu werden.
load_dotenv(ENV_FILE)

# ---------------------------------------------------------------------------
# Konfiguration
# ---------------------------------------------------------------------------

COLLECTION_NAME = os.environ.get("HF_COLLECTION", "LocalCache")  # überschreibbar per .env

# Dateimuster, die NICHT heruntergeladen werden (None = alles herunterladen)
# Entkommentieren um z.B. TF/Flax-Gewichte zu überspringen:
# IGNORE_PATTERNS = ["*.msgpack", "flax_model*", "tf_model*", "rust_model*"]
IGNORE_PATTERNS: list[str] | None = None

# Pro Modell nur bestimmte Dateien holen (nicht eingetragen = ganzes Repo).
# Für Repos, die ein Dutzend Quantisierungs-Varianten derselben Gewichte
# ausliefern: dort lädt man sonst hunderte GB für die drei Dateien, die man
# tatsächlich braucht. Schlüssel ist die exakte model_id aus der Collection.
ALLOW_PATTERNS: dict[str, list[str]] = {
    # "Abiray/Minimax-H3-nvfp4-INT4-INT8-Convrot": [
    #     "MiniMax_H3_FL2VA_pruned_nvfp4.safetensors",
    #     "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
    #     "vae/*",
    # ],
}

# Umgang mit Dateien, die es stromaufwärts nicht mehr gibt: snapshot_download
# räumt nie auf, umbenannte oder zurückgezogene Dateien lägen sonst für immer
# herum. Umschaltbar über HF_PRUNE_MODE in der .env oder der Umgebung:
#   move    – nach RETIRE_DIR verschieben (Hausregel: in $HOME wird nichts gelöscht)
#   delete  – lokal entfernen
#   report  – nur melden, nichts anfassen (auch der Rückfall bei Tippfehlern)
PRUNE_MODE = os.environ.get("HF_PRUNE_MODE", "move").strip().lower()


def reserve_lesen(wert: str) -> int:
    """GB aus der Umgebung in Bytes; bei Unsinn gilt die Vorgabe, nie "keine Reserve"."""
    try:
        gb = float(wert)
    except ValueError:
        gb = -1.0
    return int((gb if 0 <= gb < float("inf") else 200.0) * (1 << 30))


# So viel bleibt auf der Platte immer frei. Ein Modell, das darunter führen würde,
# wird nicht angefangen; der nächste Lauf versucht es wieder. Großzügig, weil auf
# derselben Platte meist noch anderes wächst (Container-Images, Messläufe).
RESERVE = reserve_lesen(os.environ.get("HF_MIN_FREE_GB", "200"))

# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

# Ziel für PRUNE_MODE="move": datiert, damit ein Fehlgriff nachvollziehbar bleibt.
RETIRE_DIR = Path.home() / "southbyte" / "_retired" / "hf_models-prune" / date.today().isoformat()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(LOG_FILE, encoding="utf-8"),
    ],
)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Hilfsfunktionen
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Fern:
    """Eine Datei, wie HuggingFace sie gerade ausliefert."""

    groesse: int
    summe: str | None


def load_token() -> str:
    """Liest HF_TOKEN aus .env-Datei."""
    if ENV_FILE.exists():
        load_dotenv(ENV_FILE, override=True)
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        log.error(f"HF_TOKEN nicht gefunden. Bitte '{ENV_FILE}' anlegen:")
        log.error("  HF_TOKEN=hf_dein_token_hier")
        sys.exit(1)
    return token


def load_state() -> dict:
    """Liest den lokalen Status (welcher SHA wurde zuletzt heruntergeladen)."""
    if STATE_FILE.exists():
        try:
            data: dict = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            return data
        except json.JSONDecodeError:
            log.warning("Beschädigte State-Datei – wird zurückgesetzt.")
    return {}


def save_state(state: dict) -> None:
    STATE_FILE.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


def local_dir_for(model_id: str) -> Path:
    """'mistralai/Mistral-7B-v0.1' → './mistralai--Mistral-7B-v0.1'"""
    return SCRIPT_DIR / model_id.replace("/", "--")


def allow_patterns_for(model_id: str) -> list[str] | None:
    """Dateimuster für dieses Modell, None = ganzes Repo herunterladen."""
    return ALLOW_PATTERNS.get(model_id) or None


def human(num: int) -> str:
    """Bytes menschenlesbar: 1234567 → '1.2 MB'."""
    size = float(num)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def downloaded_files(local_dir: Path) -> dict[str, Path]:
    """Vom Sync selbst geholte Dateien: Repo-Pfad → zugehörige Sidecar-Datei.

    huggingface_hub legt zu jedem Download ein `.cache/huggingface/download/
    <pfad>.metadata` an. Was keinen Sidecar hat, stammt nicht von uns – etwa die
    lokal gepflegten vllm_profile.conf – und wird beim Aufräumen nie angefasst.
    """
    meta_root = local_dir / ".cache" / "huggingface" / "download"
    if not meta_root.is_dir():
        return {}
    return {
        sidecar.relative_to(meta_root).as_posix().removesuffix(".metadata"): sidecar
        for sidecar in meta_root.rglob("*.metadata")
    }


def drop_empty_dirs(removed: Path, stop: Path) -> None:
    """Räumt die Verzeichnisse über einer entfernten Datei weg, solange sie leer sind."""
    parent = removed.parent
    while parent != stop and stop in parent.parents:
        try:
            parent.rmdir()
        except OSError:
            return
        parent = parent.parent


def prune_removed(model_id: str, remote_files: set[str]) -> tuple[int, int]:
    """Entfernt lokale Dateien, die es im Repo nicht mehr gibt.

    Gibt (Anzahl, Bytes) zurück. Eine leere Remote-Liste gilt als Aussetzer der
    API und nie als "stromaufwärts ist alles weg" – dann passiert gar nichts.
    """
    local_dir = local_dir_for(model_id)
    if not remote_files or not local_dir.is_dir():
        return 0, 0

    meta_root = local_dir / ".cache" / "huggingface" / "download"
    count = 0
    freed = 0

    for rel, sidecar in sorted(downloaded_files(local_dir).items()):
        if rel in remote_files or ".." in Path(rel).parts:
            continue

        target = local_dir / rel
        if not target.exists():
            if PRUNE_MODE in ("move", "delete"):
                sidecar.unlink(missing_ok=True)  # verwaister Sidecar, Datei ist längst weg
            continue

        size = target.stat().st_size

        if PRUNE_MODE not in ("move", "delete"):
            log.info(f"[PRUNE?]   {model_id}  {rel}  ({human(size)}) – nur gemeldet")
            count += 1
            freed += size
            continue

        try:
            if PRUNE_MODE == "move":
                dest = RETIRE_DIR / local_dir.name / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(target), str(dest))
                whereto = f"→ {dest}"
            else:
                target.unlink()
                whereto = "gelöscht"
            sidecar.unlink(missing_ok=True)
        except OSError as exc:
            log.warning(f"[PRUNE]    {model_id}  {rel} – fehlgeschlagen: {exc}")
            continue

        drop_empty_dirs(target, local_dir)
        drop_empty_dirs(sidecar, meta_root)
        count += 1
        freed += size
        log.info(f"[PRUNE]    {model_id}  {rel}  ({human(size)}) {whereto}")

    return count, freed


def find_collection(api: HfApi, username: str, token: str):
    """Sucht die 'LocalCache'-Collection des Nutzers und lädt sie vollständig."""
    collections = list(api.list_collections(owner=username, token=token))
    if not collections:
        log.error(f"Keine Collections für '{username}' gefunden.")
        sys.exit(1)

    # Exakter Treffer zuerst
    match = None
    for col in collections:
        if col.title.strip().lower() == COLLECTION_NAME.lower():
            match = col
            break

    # Teilübereinstimmung
    if match is None:
        matches = [c for c in collections if COLLECTION_NAME.lower() in c.title.strip().lower()]
        if matches:
            log.warning(
                f"Kein exakter Treffer für '{COLLECTION_NAME}', verwende '{matches[0].title}'."
            )
            match = matches[0]

    if match is None:
        available = [f"  • {c.title}" for c in collections]
        log.error(f"Collection '{COLLECTION_NAME}' nicht gefunden.")
        log.error("Verfügbare Collections:\n" + "\n".join(available))
        sys.exit(1)

    # Vollständige Collection laden (list_collections kürzt Items ab)
    return api.get_collection(match.slug, token=token)


@contextmanager
def xet_wenn_noetig(groesste_datei: int) -> Iterator[None]:
    """Schaltet xet nur für Dateien ein, die HuggingFace über HTTP nicht mehr ausliefert.

    Ab 50 GB verweigert der Hub den HTTP-Weg. Wer xet sonst abgeschaltet hat
    (HF_HUB_DISABLE_XET), käme an solche Dateien nie heran.
    """
    vorher = constants.HF_HUB_DISABLE_XET
    if groesste_datei > constants.MAX_HTTP_DOWNLOAD_SIZE:
        constants.HF_HUB_DISABLE_XET = False
    try:
        yield
    finally:
        constants.HF_HUB_DISABLE_XET = vorher


def pruefen_und_nachladen(model_id: str, token: str, gemerkt: Gemerkt) -> bool:
    """Rechnet ein Modell gegen die Prüfsummen von HuggingFace nach.

    Eine beschädigte Datei wird einmal neu geladen. False, wenn sie danach immer
    noch nicht stimmt. Schon geprüfte, unveränderte Dateien kosten nichts.
    """
    local_dir = local_dir_for(model_id)
    befund = pruefen(local_dir, gemerkt)
    for rel in befund["geaendert"]:
        log.info(f"[GEÄNDERT] {model_id}  {rel}  – weicht vom Original ab, bleibt so")
    for rel in befund["beschaedigt"]:
        soll = soll_lesen(local_dir, rel)
        if soll is None:
            continue
        log.warning(f"[SCHADEN]  {model_id}  {rel}  – falsche Prüfsumme, lade neu")
        with xet_wenn_noetig((local_dir / rel).stat().st_size):
            try:
                hf_hub_download(
                    model_id,
                    rel,
                    revision=soll.commit,
                    local_dir=str(local_dir),
                    token=token,
                    force_download=True,
                )
            except Exception as exc:
                log.error(f"[FAIL]     {model_id}  {rel}  → {exc}")
    if befund["beschaedigt"] and pruefen(local_dir, gemerkt)["beschaedigt"]:
        log.error(f"[FAIL]     {model_id}  → Prüfsumme stimmt auch nach dem Neuladen nicht.")
        return False
    return True


def get_remote_info(api: HfApi, model_id: str, token: str) -> tuple[str | None, dict[str, Fern]]:
    """Commit-SHA und Dateiliste (Pfad → Größe und Prüfsumme) des Modells auf HuggingFace.

    Beides kommt aus demselben model_info-Aufruf; die Dateiliste ist die
    Grundlage fürs Aufräumen und bleibt bei jedem Fehler leer, damit ein
    Aussetzer nie als Löschsignal durchgeht.
    """
    try:
        info = api.model_info(model_id, token=token, files_metadata=True)
        sha: str | None = info.sha
        return sha, {
            s.rfilename: Fern(s.size or 0, s.lfs.sha256 if s.lfs else s.blob_id)
            for s in (info.siblings or [])
        }
    except RepositoryNotFoundError:
        log.error(f"[{model_id}] Repository nicht gefunden (privat oder gelöscht?).")
        return None, {}
    except GatedRepoError:
        log.error(f"[{model_id}] Zugriff verweigert (gated model – Lizenz akzeptieren?).")
        return None, {}
    except Exception as exc:
        log.warning(f"[{model_id}] SHA konnte nicht abgerufen werden: {exc}")
        return None, {}


def ist_aktuell(model_id: str, remote_sha: str | None, state: dict) -> bool:
    """Liegt das Modell lokal in genau der Fassung, die HuggingFace gerade ausliefert?"""
    local_dir = local_dir_for(model_id)
    stored = state.get(model_id, {})
    return bool(
        remote_sha
        and stored.get("sha") == remote_sha
        # Muster gehören zum Zustand: ändert man sie, passt der SHA weiterhin,
        # das lokale Dateiset aber nicht mehr. Ohne diesen Vergleich bliebe die
        # Änderung bis zum nächsten Remote-Commit wirkungslos.
        and stored.get("allow") == allow_patterns_for(model_id)
        and local_dir.exists()
        and any(local_dir.iterdir())
    )


def ausstehend(
    model_id: str, remote_sha: str | None, remote_files: dict[str, Fern], state: dict
) -> int:
    """Bytes, die der nächste Download dieses Modells höchstens zusätzlich belegt.

    Eine ersetzte Datei zählt voll, weil die alte erst weicht, wenn die neue
    fertig ist. Was ein abgebrochener Lauf schon geladen hat, belegt den Platz
    bereits und wird fortgesetzt.
    """
    if ist_aktuell(model_id, remote_sha, state):
        return 0
    local_dir = local_dir_for(model_id)
    summe = 0
    for rel in filter_repo_objects(
        remote_files,
        allow_patterns=allow_patterns_for(model_id),
        ignore_patterns=IGNORE_PATTERNS,
    ):
        fern, datei, soll = remote_files[rel], local_dir / rel, soll_lesen(local_dir, rel)
        vorhanden = (
            soll is not None
            and soll.summe == fern.summe
            and datei.is_file()
            and datei.stat().st_size == fern.groesse
        )
        summe += 0 if vorhanden else fern.groesse
    halbe = sum(
        f.stat().st_blocks * 512
        for f in (local_dir / VERMERKE).rglob("*.incomplete")
        if f.is_file()
    )
    return max(0, summe - halbe)


def passt(bedarf: int) -> bool:
    """Bleibt nach dem Download noch die Reserve frei? Ohne Bedarf immer ja."""
    return bedarf == 0 or shutil.disk_usage(SCRIPT_DIR).free - bedarf >= RESERVE


def platz_melden(bedarf: dict[str, int]) -> None:
    """Sagt vor dem ersten Download, was dazukommt und was danach übrig bleibt."""
    platte = shutil.disk_usage(SCRIPT_DIR)
    offen = {m: b for m, b in bedarf.items() if b}
    for model_id, b in offen.items():
        log.info(f"[AUSSTEHEND] {model_id}  ({human(b)})")
    gesamt = sum(offen.values())
    log.info(
        f"[PLATZ]    frei {human(platte.free)} von {human(platte.total)}"
        f" · ausstehend {human(gesamt)} in {len(offen)} Modell(en)"
        f" · Reserve {human(RESERVE)}"
    )
    if gesamt and platte.free - gesamt < RESERVE:
        fehlt = RESERVE - (platte.free - gesamt)
        log.warning(
            f"[PLATZ]    Nicht alles passt, es fehlen {human(fehlt)}."
            " Geladen wird nur, was die Reserve nicht angreift."
        )


def sync_model(
    model_id: str,
    token: str,
    remote_sha: str | None,
    state: dict,
    groesste_datei: int = 0,
) -> str:
    """
    Lädt ein Modell herunter oder überspringt es wenn aktuell.
    Gibt zurück: 'skipped' | 'downloaded' | 'updated' | 'failed'
    """
    local_dir = local_dir_for(model_id)
    stored = state.get(model_id, {})
    stored_sha = stored.get("sha")
    allow = allow_patterns_for(model_id)
    patterns_changed = stored.get("allow") != allow
    is_present = local_dir.exists() and any(local_dir.iterdir())

    # Aktuell prüfen
    if remote_sha and ist_aktuell(model_id, remote_sha, state):
        log.info(f"[OK]       {model_id}  (sha {remote_sha[:8]}…)")
        return "skipped"

    # Status-Ausgabe
    if not is_present:
        log.info(f"[DOWNLOAD] {model_id}" + (f"  ({len(allow)} Muster)" if allow else ""))
    elif patterns_changed:
        log.info(f"[UPDATE]   {model_id}  (Dateimuster geändert)")
    else:
        old = stored_sha[:8] + "…" if stored_sha else "?"
        new = remote_sha[:8] + "…" if remote_sha else "?"
        log.info(f"[UPDATE]   {model_id}  ({old} → {new})")

    local_dir.mkdir(parents=True, exist_ok=True)

    try:
        kwargs: dict = dict(
            repo_id=model_id,
            local_dir=str(local_dir),
            token=token,
        )
        if allow:
            kwargs["allow_patterns"] = allow
        if IGNORE_PATTERNS:
            kwargs["ignore_patterns"] = IGNORE_PATTERNS

        with xet_wenn_noetig(groesste_datei):
            snapshot_download(**kwargs)

    except GatedRepoError:
        log.error(f"[FAIL]     {model_id}  → gated, bitte Lizenz auf HF akzeptieren.")
        return "failed"
    except RepositoryNotFoundError:
        log.error(f"[FAIL]     {model_id}  → nicht gefunden.")
        return "failed"
    except KeyboardInterrupt:
        log.warning("Abgebrochen (Strg+C). Bisher gespeicherte Fortschritte bleiben erhalten.")
        save_state(state)
        sys.exit(0)
    except Exception as exc:
        log.error(f"[FAIL]     {model_id}  → {exc}")
        return "failed"

    entry: dict = {"sha": remote_sha, "local_dir": str(local_dir)}
    if allow:  # nur schreiben wenn gesetzt, damit bestehende Einträge unverändert bleiben
        entry["allow"] = allow
    state[model_id] = entry
    save_state(state)

    was_update = is_present
    return "updated" if was_update else "downloaded"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description="Spiegelt eine HuggingFace-Collection.")
    p.add_argument(
        "--platz",
        action="store_true",
        help="nur zeigen, was aussteht und ob es auf die Platte passt",
    )
    nur_platz = p.parse_args().platz

    log.info("=" * 60)
    log.info(f"HF LocalCache Sync  —  Collection: '{COLLECTION_NAME}'")
    log.info("=" * 60)

    if PRUNE_MODE not in ("move", "delete", "report"):
        log.warning(f"Unbekannter HF_PRUNE_MODE '{PRUNE_MODE}' – es wird nur gemeldet.")

    token = load_token()
    api = HfApi()
    state = load_state()
    gemerkt = Gemerkt(DB)

    # Nutzer identifizieren
    try:
        user_info = api.whoami(token=token)
        username = user_info["name"]
    except Exception as exc:
        log.error(f"Authentifizierung fehlgeschlagen: {exc}")
        sys.exit(1)
    log.info(f"Angemeldet als: {username}")

    # Collection laden
    collection = find_collection(api, username, token)
    model_items = [item for item in collection.items if item.item_type == "model"]
    skipped_types = [item for item in collection.items if item.item_type != "model"]

    log.info(f"Collection '{collection.title}': {len(model_items)} Modelle")
    if skipped_types:
        log.info(
            "Übersprungen (kein Modell): "
            + ", ".join(f"{i.item_id} ({i.item_type})" for i in skipped_types)
        )

    # Modelle synchronisieren
    # Erst alle Größen holen, dann laden: Nur so steht vorher fest, ob es reicht.
    fern = {item.item_id: get_remote_info(api, item.item_id, token) for item in model_items}
    bedarf = {m: ausstehend(m, sha, files, state) for m, (sha, files) in fern.items()}
    platz_melden(bedarf)
    if nur_platz:
        return

    counts = {"skipped": 0, "downloaded": 0, "updated": 0, "held": 0, "failed": 0}
    pruned_files = 0
    pruned_bytes = 0

    for model_id, (remote_sha, remote_files) in fern.items():
        if not remote_files:  # Größe unbekannt, Grund steht schon im Protokoll
            counts["failed"] += 1
            continue
        # Erneut messen: Seit der Übersicht kann die Platte voller geworden sein.
        if not passt(bedarf[model_id]):
            log.error(
                f"[PLATZ]    {model_id}  → braucht {human(bedarf[model_id])},"
                f" frei sind {human(shutil.disk_usage(SCRIPT_DIR).free)}. Nicht geladen,"
                f" sonst blieben weniger als {human(RESERVE)} frei."
            )
            counts["held"] += 1
            continue
        groesste = max(f.groesse for f in remote_files.values())
        result = sync_model(model_id, token, remote_sha, state, groesste)
        if result != "failed" and not pruefen_und_nachladen(model_id, token, gemerkt):
            result = "failed"
        counts[result] += 1

        # Auch nach [OK] aufräumen: Dateien, die ein früherer Lauf schon mit dem
        # aktuellen SHA liegen ließ, würden sonst nie auffallen.
        if result != "failed":
            n, freed = prune_removed(model_id, set(remote_files))
            pruned_files += n
            pruned_bytes += freed

    # Zusammenfassung
    log.info("")
    log.info("=" * 60)
    log.info("Zusammenfassung:")
    log.info(f"  Aktuell (übersprungen): {counts['skipped']}")
    log.info(f"  Neu heruntergeladen:    {counts['downloaded']}")
    log.info(f"  Aktualisiert:           {counts['updated']}")
    log.info(f"  Zu wenig Platz:         {counts['held']}")
    log.info(f"  Fehlgeschlagen:         {counts['failed']}")
    if PRUNE_MODE == "move":
        aufraeumen = f"verschoben nach {RETIRE_DIR}"
    elif PRUNE_MODE == "delete":
        aufraeumen = "gelöscht"
    else:
        aufraeumen = "nur gemeldet"
    log.info(
        f"  Entfernt stromaufwärts: {pruned_files} Datei(en), {human(pruned_bytes)} – {aufraeumen}"
    )
    log.info("=" * 60)

    if counts["failed"] or counts["held"]:
        sys.exit(1)


if __name__ == "__main__":
    main()

"""Die Fälle, in denen ein Spiegel lautlos Daten verliert. Aufruf: python -m unittest test_pruefsummen"""

import hashlib
import logging
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pruefsummen as ps

GROSS = bytes(range(256)) * 40_000 + b"krummes Ende"  # über 8 MiB, nicht seitengenau
LUECKE = GROSS[:4096] + bytes(8192) + GROSS[12288:]


class Spiegel(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.CRITICAL)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.wurzel = Path(tmp.name)
        self.quelle, self.ziel = self.wurzel / "lokal/a--b", self.wurzel / "nas/a--b"
        reserve = mock.patch.object(ps, "RESERVE", 0)  # die Prüfmaschine darf voll sein
        reserve.start()
        self.addCleanup(reserve.stop)
        self.gemerkt = ps.Gemerkt(self.wurzel / "summen.sqlite")
        self.addCleanup(self.gemerkt.db.close)
        self.anlegen(self.quelle, "teil/gewichte.bin", GROSS)

    def anlegen(self, modell: Path, rel: str, inhalt: bytes, original: bytes | None = None) -> None:
        """Datei samt Vermerk; `original` ist, was HuggingFace ausgeliefert hat."""
        (modell / rel).parent.mkdir(parents=True, exist_ok=True)
        (modell / rel).write_bytes(inhalt)
        vermerk = modell / ps.VERMERKE / f"{rel}.metadata"
        vermerk.parent.mkdir(parents=True, exist_ok=True)
        vermerk.write_text(f"c0ffee\n{hashlib.sha256(original or inhalt).hexdigest()}\n1.0\n")

    def kopieren(self) -> list[str]:
        return ps.kopieren(self.quelle, self.ziel, self.gemerkt)

    def test_kopie_ist_vollstaendig(self) -> None:
        (self.quelle / "eigenes.conf").write_text("x=1")
        (self.quelle / "verweis").symlink_to("../c--d/config.json")
        self.assertEqual(self.kopieren(), [])
        self.assertEqual((self.ziel / "teil/gewichte.bin").read_bytes(), GROSS)
        self.assertEqual((self.ziel / "eigenes.conf").read_text(), "x=1")
        self.assertTrue((self.ziel / "verweis").is_symlink())
        self.assertEqual(ps.pruefen(self.ziel, self.gemerkt)["ok"], ["teil/gewichte.bin"])

    def test_luecke_bei_gleicher_groesse_wird_ersetzt(self) -> None:
        self.anlegen(self.ziel, "teil/gewichte.bin", LUECKE, original=GROSS)
        self.assertEqual(self.kopieren(), [])
        self.assertEqual((self.ziel / "teil/gewichte.bin").read_bytes(), GROSS)

    def test_neue_fassung_gleicher_groesse_kommt_an(self) -> None:
        self.assertEqual(self.kopieren(), [])
        self.anlegen(self.quelle, "teil/gewichte.bin", GROSS[::-1])
        self.assertEqual(self.kopieren(), [])
        self.assertEqual((self.ziel / "teil/gewichte.bin").read_bytes(), GROSS[::-1])

    def test_abgebrochenes_schreiben_faellt_auf(self) -> None:
        echt = ps.uebertragen

        def mit_luecke(quelle: Path, ziel: Path, art: str) -> str:
            summe = echt(quelle, ziel, art)
            if ziel.name.startswith("gewichte"):
                ziel.write_bytes(LUECKE)
            return summe

        for ersatz in (mit_luecke, mock.Mock(side_effect=OSError(5, "Input/output error"))):
            with mock.patch.object(ps, "uebertragen", ersatz):
                self.assertIn("teil/gewichte.bin", self.kopieren())
            self.assertFalse((self.ziel / "teil/gewichte.bin").exists())
            self.assertEqual(list(self.ziel.rglob(f"*{ps.HALB}")), [])
        self.assertEqual(self.kopieren(), [])

    def test_volles_ziel_wird_nicht_beschrieben(self) -> None:
        with mock.patch.object(ps, "RESERVE", 1 << 60):
            self.assertIn("teil/gewichte.bin", self.kopieren())
        self.assertFalse((self.ziel / "teil/gewichte.bin").exists())
        self.assertEqual(self.kopieren(), [])

    def test_beschaedigte_quelle_ersetzt_keine_gute_kopie(self) -> None:
        self.assertEqual(self.kopieren(), [])
        self.anlegen(self.quelle, "teil/gewichte.bin", LUECKE + b"!", original=GROSS)
        self.assertEqual(self.kopieren(), ["teil/gewichte.bin"])
        self.assertEqual((self.ziel / "teil/gewichte.bin").read_bytes(), GROSS)

    def reparieren(self, *fassungen: dict[str, bytes], liefert: bytes | None = None) -> list[str]:
        """HuggingFace nachgestellt: `fassungen` von neu nach alt, die erste ist der Sync-Stand."""

        def summe(rel: str, inhalt: bytes) -> str:
            if rel.endswith(".json"):
                return hashlib.sha1(b"blob %d\0" % len(inhalt) + inhalt).hexdigest()
            return hashlib.sha256(inhalt).hexdigest()

        class Nachbau(ps.Hub):
            def __init__(self) -> None:
                pass

            def soll(self, repo: str, commit: str) -> dict[str, ps.Soll]:
                f = fassungen[int(commit)]
                return {rel: ps.Soll(commit, summe(rel, i)) for rel, i in f.items()}

            def commits(self, repo: str) -> list[str]:
                return [str(n) for n in range(len(fassungen))]

            def laden(self, repo: str, rel: str, commit: str, nach: Path, groesse: int) -> Path:
                (nach / rel).parent.mkdir(parents=True, exist_ok=True)
                (nach / rel).write_bytes(liefert or fassungen[int(commit)][rel])
                return nach / rel

        stand = self.wurzel / "stand.json"
        stand.write_text('{"a/b": {"sha": "0"}}')
        with (
            mock.patch.object(ps, "ZWISCHENLAGER", self.wurzel / "lager"),
            mock.patch.object(ps, "SYNC_STAND", stand),
        ):
            return ps.reparieren(self.ziel, self.gemerkt, Nachbau())

    def test_reparieren_ersetzt_nur_mit_geprueftem(self) -> None:
        self.anlegen(self.ziel, "gewichte.bin", LUECKE, original=GROSS)
        falsch = self.reparieren({"gewichte.bin": GROSS}, liefert=GROSS[::-1])
        self.assertEqual(falsch, ["gewichte.bin"])
        self.assertEqual((self.ziel / "gewichte.bin").read_bytes(), LUECKE)
        self.assertEqual(self.reparieren({"gewichte.bin": GROSS}), [])
        self.assertEqual((self.ziel / "gewichte.bin").read_bytes(), GROSS)

    def test_veraltete_datei_mit_veraltetem_vermerk_wird_erneuert(self) -> None:
        self.anlegen(self.ziel, "gewichte.bin", GROSS)
        self.assertEqual(ps.pruefen(self.ziel, self.gemerkt)["ok"], ["gewichte.bin"])
        self.reparieren({"gewichte.bin": GROSS[::-1]}, {"gewichte.bin": GROSS})
        self.assertEqual((self.ziel / "gewichte.bin").read_bytes(), GROSS[::-1])
        self.assertEqual(ps.pruefen(self.ziel, self.gemerkt)["ok"], ["gewichte.bin"])

    def test_veralteter_vermerk_ersetzt_keine_aktuelle_datei(self) -> None:
        self.anlegen(self.ziel, "gewichte.bin", GROSS, original=GROSS[::-1])
        self.reparieren({"gewichte.bin": GROSS}, {"gewichte.bin": GROSS[::-1]}, liefert=b"falsch")
        self.assertEqual((self.ziel / "gewichte.bin").read_bytes(), GROSS)
        self.assertEqual(ps.pruefen(self.ziel, self.gemerkt)["ok"], ["gewichte.bin"])

    def test_schreibfehler_gilt_nicht_als_erledigt(self) -> None:
        self.anlegen(self.ziel, "gewichte.bin", LUECKE, original=GROSS)
        aussetzer = mock.Mock(side_effect=OSError(5, "Input/output error"))
        with mock.patch.object(ps, "uebertragen", aussetzer), self.assertRaises(OSError):
            self.reparieren({"gewichte.bin": GROSS})
        self.assertEqual((self.ziel / "gewichte.bin").read_bytes(), LUECKE)
        self.assertEqual(self.reparieren({"gewichte.bin": GROSS}), [])

    def alle(self, *ergebnisse: object) -> tuple[int, list[str], list[bool]]:
        """Ein Lauf über so viele Modelle: offene Posten, welche dran waren, welche erledigt sind."""
        modelle = [self.wurzel / f"nas/m{n}" for n in range(len(ergebnisse))]
        with mock.patch.object(ps, "reparieren", side_effect=ergebnisse) as lauf:
            offen = ps.alle_reparieren(modelle, self.gemerkt, mock.Mock())
        dran = [aufruf.args[0].name for aufruf in lauf.call_args_list]
        return offen, dran, [self.gemerkt.erledigt(m) for m in modelle]

    def test_aussetzer_haelt_die_uebrigen_modelle_nicht_auf(self) -> None:
        weg = OSError(5, "Input/output error")
        self.assertEqual(self.alle(weg, [], ["x"]), (2, ["m0", "m1", "m2"], [False, True, True]))
        self.assertEqual(self.alle([], [], []), (0, ["m0"], [True, True, True]))

    def test_totes_laufwerk_beendet_den_lauf(self) -> None:
        weg = OSError(5, "Input/output error")
        offen, dran, erledigt = self.alle(weg, weg, [], weg, weg, weg, [])
        self.assertEqual((offen, dran), (5, ["m0", "m1", "m2", "m3", "m4", "m5"]))
        self.assertEqual(erledigt, [False, False, True, False, False, False, False])

    def test_kleine_datei_veraltet_oder_angepasst(self) -> None:
        for inhalt, danach in ((b'{"a": 1}', b'{"a": 2}'), (b'{"a": 9}', b'{"a": 9}')):
            self.anlegen(self.ziel, "config.json", inhalt)
            self.reparieren({"config.json": b'{"a": 2}'}, {"config.json": b'{"a": 1}'})
            self.assertEqual((self.ziel / "config.json").read_bytes(), danach)

    def test_angepasste_kleine_datei_wird_mitkopiert(self) -> None:
        self.anlegen(self.quelle, "config.json", b"{}")
        vermerk = self.quelle / ps.VERMERKE / "config.json.metadata"
        vermerk.write_text(f"c0ffee\n{'0' * 40}\n1.0\n")
        self.assertEqual(self.kopieren(), [])
        self.assertEqual((self.ziel / "config.json").read_bytes(), b"{}")
        self.assertEqual(ps.pruefen(self.ziel, self.gemerkt)["geaendert"], ["config.json"])


if __name__ == "__main__":
    unittest.main()

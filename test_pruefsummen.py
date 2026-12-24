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

    def test_beschaedigte_quelle_ersetzt_keine_gute_kopie(self) -> None:
        self.assertEqual(self.kopieren(), [])
        self.anlegen(self.quelle, "teil/gewichte.bin", LUECKE + b"!", original=GROSS)
        self.assertEqual(self.kopieren(), ["teil/gewichte.bin"])
        self.assertEqual((self.ziel / "teil/gewichte.bin").read_bytes(), GROSS)

    def test_reparieren_ersetzt_nur_mit_geprueftem(self) -> None:
        self.anlegen(self.ziel, "teil/gewichte.bin", LUECKE, original=GROSS)
        ps.pruefen(self.ziel, self.gemerkt)

        def laden(inhalt: bytes):  # type: ignore[no-untyped-def]
            def holen(repo: str, rel: str, commit: str, nach: Path, groesse: int) -> Path:
                self.assertEqual((repo, commit), ("a/b", "c0ffee"))
                (nach / rel).parent.mkdir(parents=True, exist_ok=True)
                (nach / rel).write_bytes(inhalt)
                return nach / rel

            return holen

        with (
            mock.patch.object(ps, "ZWISCHENLAGER", self.wurzel / "lager"),
            mock.patch.object(ps, "RESERVE", 0),
        ):
            falsch = ps.reparieren(self.ziel, self.gemerkt, laden(GROSS[::-1]))
            self.assertEqual(falsch, ["teil/gewichte.bin"])
            self.assertEqual((self.ziel / "teil/gewichte.bin").read_bytes(), LUECKE)
            self.assertEqual(ps.reparieren(self.ziel, self.gemerkt, laden(GROSS)), [])
        self.assertEqual((self.ziel / "teil/gewichte.bin").read_bytes(), GROSS)
        self.assertEqual(ps.beschaedigte(self.ziel, self.gemerkt), [])

    def test_kleine_angepasste_datei_bleibt(self) -> None:
        self.anlegen(self.quelle, "config.json", b"{}")
        vermerk = self.quelle / ps.VERMERKE / "config.json.metadata"
        vermerk.write_text(f"c0ffee\n{'0' * 40}\n1.0\n")
        self.assertEqual(self.kopieren(), [])
        self.assertEqual((self.ziel / "config.json").read_bytes(), b"{}")
        self.assertEqual(ps.pruefen(self.ziel, self.gemerkt)["geaendert"], ["config.json"])
        self.assertEqual(ps.beschaedigte(self.ziel, self.gemerkt), [])
        self.assertEqual(ps.beschaedigte(self.ziel, self.gemerkt, True), ["config.json"])


if __name__ == "__main__":
    unittest.main()

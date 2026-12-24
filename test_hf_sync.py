"""Der Sync darf die Platte nie vollschreiben. Aufruf: python -m unittest test_hf_sync"""

import logging
import shutil
import sys
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import hf_sync as hs

GB = 1 << 30
Platte = namedtuple("Platte", "total used free")


class Platz(unittest.TestCase):
    def setUp(self) -> None:
        logging.disable(logging.CRITICAL)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.wurzel = Path(tmp.name)
        self.frei = 1000 * GB
        self.geladen: list[str] = []
        self.fern: dict[str, dict[str, hs.Fern]] = {}
        for ziel, name, ersatz in (
            (hs, "SCRIPT_DIR", self.wurzel),
            (hs, "STATE_FILE", self.wurzel / "stand.json"),
            (hs, "DB", self.wurzel / "summen.sqlite"),
            (hs, "RESERVE", 200 * GB),
            (hs, "ALLOW_PATTERNS", {}),
            (hs, "load_token", lambda: "t"),
            (hs, "HfApi", lambda: SimpleNamespace(whoami=lambda token: {"name": "n"})),
            (hs, "find_collection", self.collection),
            (hs, "get_remote_info", lambda api, m, token: ("neu", self.fern[m])),
            (hs, "snapshot_download", self.laden),
            (hs, "pruefen_und_nachladen", lambda *a: True),
            (shutil, "disk_usage", lambda pfad: Platte(4000 * GB, 0, self.frei)),
        ):
            p = mock.patch.object(ziel, name, ersatz)
            p.start()
            self.addCleanup(p.stop)

    def collection(self, *a: object) -> SimpleNamespace:
        posten = [SimpleNamespace(item_id=m, item_type="model") for m in self.fern]
        return SimpleNamespace(title="T", items=posten)

    def laden(self, repo_id: str, **kwargs: object) -> None:
        self.geladen.append(repo_id)
        self.frei -= sum(f.groesse for f in self.fern[repo_id].values())

    def modell(self, name: str, gb: int) -> None:
        self.fern[name] = {"gewichte.bin": hs.Fern(gb * GB, "a" * 64)}

    def lauf(self, *args: str) -> int:
        with mock.patch.object(sys, "argv", ["hf_sync.py", *args]):
            try:
                hs.main()
            except SystemExit as ende:
                return int(ende.code or 0)
        return 0

    def test_was_nicht_passt_wird_nicht_angefangen(self) -> None:
        for name, gb in (("a/erstes", 500), ("a/zu-gross", 400), ("a/klein", 100)):
            self.modell(name, gb)
        self.assertEqual(self.lauf(), 1)
        self.assertEqual(self.geladen, ["a/erstes", "a/klein"])
        self.assertEqual(self.frei, 400 * GB)

    def test_andere_fuellen_die_platte_waehrend_des_laufs(self) -> None:
        self.modell("a/erstes", 100)
        self.modell("a/zweites", 100)
        echt = self.laden

        def laden(repo_id: str, **kwargs: object) -> None:
            echt(repo_id)
            self.frei = 250 * GB

        with mock.patch.object(hs, "snapshot_download", laden):
            self.assertEqual(self.lauf(), 1)
        self.assertEqual(self.geladen, ["a/erstes"])

    def test_nur_platz_laedt_nichts(self) -> None:
        self.modell("a/b", 100)
        self.assertEqual(self.lauf("--platz"), 0)
        self.assertEqual(self.geladen, [])

    def test_unbekannte_groesse_wird_nicht_geladen(self) -> None:
        self.fern["a/b"] = {}
        self.assertEqual(self.lauf(), 1)
        self.assertEqual(self.geladen, [])

    def test_volle_platte_stoert_aktuelle_modelle_nicht(self) -> None:
        self.modell("a/b", 100)
        self.assertEqual(self.lauf(), 0)
        ordner = self.wurzel / "a--b"
        (ordner / "gewichte.bin").write_text("x")
        self.frei = 0
        self.assertEqual(self.lauf(), 0)
        self.assertEqual(self.geladen, ["a/b"])

    def test_nur_fehlendes_zaehlt(self) -> None:
        ordner = self.wurzel / "a--b"
        vermerke = ordner / hs.VERMERKE
        vermerke.mkdir(parents=True)
        for name, summe in (("da.bin", "a" * 64), ("alt.bin", "b" * 64)):
            (ordner / name).write_bytes(b"12345678")
            (vermerke / f"{name}.metadata").write_text(f"c0ffee\n{summe}\n1.0\n")
        halb = vermerke / "x.incomplete"
        halb.write_bytes(b"1" * 8192)
        belegt = halb.stat().st_blocks * 512
        fern = {
            "da.bin": hs.Fern(8, "a" * 64),
            "alt.bin": hs.Fern(8, "c" * 64),  # gleiche Größe, neuer Inhalt
            "fehlt.bin": hs.Fern(1_000_000, "d" * 64),
            "anderes.gguf": hs.Fern(5_000_000, "e" * 64),
        }
        with mock.patch.object(hs, "ALLOW_PATTERNS", {"a/b": ["*.bin"]}):
            self.assertEqual(hs.ausstehend("a/b", "neu", fern, {}), 1_000_008 - belegt)

    def test_unsinnige_reserve_heisst_vorgabe(self) -> None:
        for wert in ("", "viel", "-5", "nan", "inf"):
            self.assertEqual(hs.reserve_lesen(wert), 200 * GB, wert)
        self.assertEqual(hs.reserve_lesen("50"), 50 * GB)
        self.assertEqual(hs.reserve_lesen("0"), 0)


if __name__ == "__main__":
    unittest.main()
